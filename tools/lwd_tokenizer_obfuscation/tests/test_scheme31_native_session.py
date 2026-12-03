"""Native request/renderer/parser orchestration; no model weights are executed.

Only BaseRenderer's tensor/media computation is replaced with preprocessed
fixtures. OnlineRenderer.render_chat/preprocess_chat, native request validation,
tool adjustment, mode resolution, sampling conversion and packet codec are real.
"""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_scheme31_multimodal as mm_fixtures
from transformers import AutoTokenizer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.tool_parsers import _TOOL_PARSERS_TO_REGISTER, ToolParserManager

from paths import WORKSPACE

from mixed_tokenizer.build import construct_payload
from mixed_tokenizer.codec import digest_json
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_multimodal import (
    ProcessedInputBinding,
    ProcessedInputCodec,
)
from mixed_tokenizer.scheme31_native_session import (
    TrustedNativeSession,
    _validate_session_bindings,
)
from mixed_tokenizer.scheme31_requests import mixed_stop_strings


class ProcessedRenderer:
    def __init__(self, tokenizer, value):
        self.tokenizer = tokenizer
        self.value = value
        self.calls = []

    def get_tokenizer(self):
        return self.tokenizer

    async def render_chat_async(self, messages, chat_params, tok_params, **kwargs):
        self.calls.append((messages, chat_params, tok_params, kwargs))
        return [messages[0]], [copy.deepcopy(self.value)]


class RecordingRegistrar:
    def __init__(self, runtime, permutation):
        self.runtime = runtime
        self.permutation = permutation
        self.calls = []

    def register(self, kind, specification, **kwargs):
        self.calls.append((kind, specification, kwargs))
        return SimpleNamespace(mixed_request={"regex": "MIXED_ONLY"})


class NativeSessionTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        evidence = (
            WORKSPACE / "report/work/obfuscated_s1/evidence"
        )
        cls.source = evidence
        cls.tokenizer = AutoTokenizer.from_pretrained(evidence, local_files_only=True)
        table = list(range(256))
        table[ord("a")], table[ord("b")] = ord("b"), ord("a")
        cls.permutation = BytePermutation(bytes(table))
        payload = construct_payload(
            evidence, cls.permutation, "12940131-c727-44e1-8957-2c327331579f"
        )
        cls.runtime = MixedTokenizer(
            {"payload": payload, "sha256": digest_json(payload)}
        )

    def setUp(self):
        self.ids = self.tokenizer.encode("ready", add_special_tokens=False)
        self.native_input = {
            "type": "token",
            "prompt_token_ids": self.ids,
            "prompt": "PRIVATE_RENDERED_PROMPT",
        }
        self.codec = ProcessedInputCodec(
            ProcessedInputBinding(
                self.runtime.profile_id,
                self.runtime.artifact_digest,
                "b" * 64,
                "c" * 64,
                self.runtime.model_vocab_size,
                512,
                1024 * 1024,
            )
        )
        self.registrar = RecordingRegistrar(self.runtime, self.permutation)
        self.context_calls = []
        self.body = {
            "model": "fixture",
            "messages": [{"role": "user", "content": "PRIVATE_MESSAGE"}],
        }

    def make_session(self, *, reasoning=None, tools=False, value=None, **options):
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen3"),
            model="fixture",
            max_model_len=128,
            is_encoder_decoder=False,
            generation_config="auto",
            override_generation_config={},
            multimodal_config=None,
            enable_prompt_embeds=False,
        )
        self.base = ProcessedRenderer(self.tokenizer, value or self.native_input)
        self.online = OnlineRenderer(
            model_config,
            self.base,
            request_logger=None,
            chat_template=None,
            chat_template_content_format="auto",
            enable_auto_tools=tools,
            tool_parser="qwen3_xml" if tools else None,
            reasoning_parser=reasoning,
            tool_strict_level="parameter",
            default_chat_template_kwargs={"enable_thinking": True},
        )

        def publish(tokenizer, kwargs):
            self.context_calls.append((tokenizer, kwargs))
            return "d" * 64

        return TrustedNativeSession(
            self.online,
            self.codec,
            self.registrar,
            self.permutation,
            runtime=self.runtime,
            source_tokenizer=self.source,
            reasoning_context=publish,
            **options,
        )

    def test_session_requires_explicit_runtime(self):
        with self.assertRaises(TypeError):
            TrustedNativeSession(None, self.codec, self.registrar, self.permutation)

    def test_mapping_mismatch_rejects_before_native_reference_load(self):
        self.make_session()
        with (
            patch("vllm.tokenizers.get_tokenizer") as load,
            self.assertRaises(ValueError),
        ):
            _validate_session_bindings(
                self.online,
                self.codec,
                self.registrar,
                BytePermutation(bytes(range(256))),
                self.runtime,
                self.source,
            )
        load.assert_not_called()
        self.assertFalse(self.base.calls)

    def test_processed_codec_binding_mismatches_reject(self):
        import msgspec

        self.make_session()
        for values in (
            {"profile_id": "11111111-1111-4111-8111-111111111111"},
            {"artifact_sha256": "f" * 64},
            {"vocab_size": self.runtime.model_vocab_size + 1},
        ):
            codec = ProcessedInputCodec(
                msgspec.structs.replace(self.codec.binding, **values)
            )
            with (
                self.subTest(values=values),
                self.assertRaisesRegex(ValueError, "codec"),
            ):
                _validate_session_bindings(
                    self.online,
                    codec,
                    self.registrar,
                    self.permutation,
                    self.runtime,
                    self.source,
                )
        self.assertFalse(self.base.calls)

    def test_registrar_binding_and_map_mismatches_reject(self):
        self.make_session()
        different = copy.copy(self.runtime)
        different._profile_id = "11111111-1111-4111-8111-111111111111"
        for registrar in (
            RecordingRegistrar(different, self.permutation),
            RecordingRegistrar(self.runtime, BytePermutation(bytes(range(256)))),
            SimpleNamespace(),
        ):
            with (
                self.subTest(registrar=type(registrar).__name__),
                self.assertRaises(ValueError),
            ):
                _validate_session_bindings(
                    self.online,
                    self.codec,
                    registrar,
                    self.permutation,
                    self.runtime,
                    self.source,
                )
        self.assertFalse(self.base.calls)

    def test_plain_session_accepts_no_registrar(self):
        self.make_session()
        plain = TrustedNativeSession(
            self.online,
            self.codec,
            None,
            self.permutation,
            runtime=self.runtime,
            source_tokenizer=self.source,
        )
        self.assertIsNone(plain.registrar)
        self.assertIs(plain.permutation, self.permutation)

    def test_same_path_mutated_tokenizer_semantics_reject(self):
        from tokenizers.normalizers import Lowercase

        self.make_session()
        changed = copy.deepcopy(self.tokenizer)
        original_vocab = changed.get_vocab()
        changed.backend_tokenizer.normalizer = Lowercase()
        self.assertEqual(changed.get_vocab(), original_vocab)
        self.base.tokenizer = changed
        with self.assertRaisesRegex(ValueError, "semantics differ"):
            _validate_session_bindings(
                self.online,
                self.codec,
                self.registrar,
                self.permutation,
                self.runtime,
                self.source,
            )
        self.assertFalse(self.base.calls)

    def test_same_backend_changed_special_control_id_reject(self):
        self.make_session()
        changed = copy.deepcopy(self.tokenizer)
        changed.eos_token = changed.pad_token
        # This bound source uses the same pad/eos; use a different real marker.
        changed.eos_token = "<|im_start|>"
        self.base.tokenizer = changed
        with self.assertRaisesRegex(ValueError, "semantics differ"):
            _validate_session_bindings(
                self.online,
                self.codec,
                self.registrar,
                self.permutation,
                self.runtime,
                self.source,
            )

    def test_source_file_mismatch_rejects_before_reference_load(self):
        self.make_session()
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            (source / "tokenizer.json").write_text("{}")
            with (
                patch("vllm.tokenizers.get_tokenizer") as load,
                self.assertRaisesRegex(ValueError, "source"),
            ):
                _validate_session_bindings(
                    self.online,
                    self.codec,
                    self.registrar,
                    self.permutation,
                    self.runtime,
                    source,
                )
            load.assert_not_called()

    def test_native_cached_and_thread_pool_tokenizers_accept(self):
        from vllm.tokenizers.hf import get_cached_tokenizer, maybe_make_thread_pool

        self.make_session()
        for tokenizer in (
            get_cached_tokenizer(copy.deepcopy(self.tokenizer)),
            maybe_make_thread_pool(get_cached_tokenizer(copy.deepcopy(self.tokenizer))),
        ):
            self.base.tokenizer = tokenizer
            with self.subTest(wrapper=type(tokenizer).__name__):
                session = TrustedNativeSession(
                    self.online,
                    self.codec,
                    self.registrar,
                    self.permutation,
                    runtime=self.runtime,
                    source_tokenizer=self.source,
                )
                self.assertIs(session.tokenizer, tokenizer)

    def test_unsupported_native_tokenizer_binding_rejects(self):
        self.make_session()
        self.base.tokenizer = SimpleNamespace(
            name_or_path=str(self.source), get_vocab=lambda: {}
        )
        with self.assertRaisesRegex(ValueError, "binding interface"):
            _validate_session_bindings(
                self.online,
                self.codec,
                self.registrar,
                self.permutation,
                self.runtime,
                self.source,
            )

    async def test_requests_do_not_repeat_tokenizer_binding_work(self):
        session = self.make_session()
        with patch(
            "vllm.tokenizers.get_tokenizer", side_effect=AssertionError("reloaded")
        ):
            await session.prepare_chat(self.body)
            await session.prepare_chat(self.body)

    async def test_native_ids_sampling_and_plaintext_removed(self):
        session = self.make_session(default_sampling_params={"stop_token_ids": [9, 8]})
        result = await session.prepare_chat(
            {**self.body, "stop_token_ids": [8, 7], "temperature": 0.3}
        )
        restored = self.codec.decode(result.processed_input)
        self.assertEqual(restored["prompt_token_ids"], self.ids)
        self.assertNotIn("prompt", restored)
        self.assertNotIn(b"PRIVATE", result.processed_input)
        self.assertEqual(result.sampling_params.stop_token_ids, [8, 7, 9])
        self.assertEqual(result.sampling_params.temperature, 0.3)
        self.assertEqual(result.sampling_params.max_tokens, 128 - len(self.ids))
        self.assertFalse(result.sampling_params.detokenize)
        self.assertIsNone(result.reasoning_ended)
        self.assertIsNone(result.reasoning_parser_kwargs)
        self.assertTrue(self.base.calls[0][3]["skip_mm_cache"])

    async def test_native_generation_limits_preserved(self):
        session = self.make_session(default_sampling_params={"max_tokens": 70})
        self.online.model_config.override_generation_config = {"max_new_tokens": 40}
        result = await session.prepare_chat(
            {**self.body, "max_tokens": 60, "max_completion_tokens": 50}
        )
        self.assertEqual(result.sampling_params.max_tokens, 40)
        self.online.model_config.generation_config = "/trusted/generation.json"
        result = await session.prepare_chat({**self.body, "max_completion_tokens": 100})
        self.assertEqual(result.sampling_params.max_tokens, 70)

    async def test_request_modes_and_control_context_use_native_resolution(self):
        session = self.make_session(reasoning="qwen3")
        closed = self.tokenizer.encode("</think>", add_special_tokens=False)
        for ids, include, effort, expected in (
            (self.ids, True, "high", False),
            (closed, True, "high", True),
            (self.ids, False, "high", True),
            (self.ids, True, "none", True),
        ):
            self.base.value["prompt_token_ids"] = ids
            result = await session.prepare_chat(
                {**self.body, "include_reasoning": include, "reasoning_effort": effort}
            )
            self.assertEqual(result.reasoning_ended, expected)
            self.assertEqual(result.reasoning_parser_kwargs, {"context_id": "d" * 64})
            kwargs = self.context_calls[-1][1]["chat_template_kwargs"]
            self.assertEqual(kwargs["enable_thinking"], effort != "none")
            self.assertEqual(kwargs["reasoning_effort"], effort)

    async def test_actual_native_tool_schema_adjustment_and_admission(self):
        session = self.make_session(reasoning="qwen3", tools=True)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ]
        result = await session.prepare_chat(
            {
                **self.body,
                "tools": tools,
                "tool_choice": "required",
                "stop_token_ids": [9],
            }
        )
        self.assertEqual(len(self.registrar.calls), 1)
        kind, spec, options = self.registrar.calls[0]
        self.assertEqual(kind, "structural_tag")
        self.assertIn("read_file", str(spec))
        self.assertEqual(options, {"stop_token_ids": [9]})
        self.assertEqual(result.sampling_params.structured_outputs.regex, "MIXED_ONLY")
        self.assertNotIn("read_file", str(result.sampling_params))
        self.assertIn(
            "read_file", str(self.base.calls[0][1].chat_template_kwargs["tools"])
        )

    async def test_parser_owned_grammar_forces_constraint_start_using_native_method(
        self,
    ):
        session = self.make_session(reasoning="qwen3")
        original = self.online.render_chat

        async def native_grammar_result(request, **kwargs):
            result = await original(request, **kwargs)
            # This is the flag set by native grammar-capable parser adapters.
            request._grammar_from_parser = True
            return result

        self.online.render_chat = native_grammar_result
        result = await session.prepare_chat(self.body)
        self.assertTrue(result.reasoning_ended)

    async def test_explicit_constraint_and_missing_registrar_reject(self):
        session = self.make_session()
        result = await session.prepare_chat(
            {**self.body, "structured_outputs": {"choice": ["pass", "fail"]}}
        )
        self.assertEqual(self.registrar.calls[0][0:2], ("choice", ["pass", "fail"]))
        self.assertEqual(result.sampling_params.structured_outputs.regex, "MIXED_ONLY")
        session.registrar = None
        with self.assertRaisesRegex(ValueError, "registrar required"):
            await session.prepare_chat(
                {**self.body, "structured_outputs": {"regex": "g+"}}
            )

    async def test_text_stop_mapping_and_numeric_stop_independence(self):
        session = self.make_session(native_text_output=True)
        result = await session.prepare_chat(
            {
                **self.body,
                "stop_sequences": ["ab结束"],
                "stop_token_ids": [20],
                "include_stop_str_in_output": True,
            }
        )
        self.assertEqual(
            result.sampling_params.stop,
            mixed_stop_strings(["ab结束"], self.permutation),
        )
        self.assertEqual(result.sampling_params.stop_token_ids, [20])
        self.assertTrue(result.sampling_params.include_stop_str_in_output)
        self.assertTrue(result.sampling_params.detokenize)
        session.native_text_output = False
        with self.assertRaisesRegex(ValueError, "bound mixed output decoder"):
            await session.prepare_chat({**self.body, "stop": "ab"})

    async def test_native_multimodal_encoder_decoder_and_dispatch(self):
        encoder = mm_fixtures.ProcessedMultimodalTests.input("audio")
        encoder["encoder_prompt_token_ids"] = list(encoder["prompt_token_ids"])
        value = {
            "type": "enc_dec",
            "encoder_prompt": encoder,
            "decoder_prompt": {"type": "token", "prompt_token_ids": self.ids},
        }
        session = self.make_session(reasoning="qwen3", value=value)
        self.online.model_config.is_encoder_decoder = True
        captured = []

        class Engine:
            async def generate(self, native_input, params, request_id, **kwargs):
                captured.append((native_input, params, request_id, kwargs))
                yield "sampled IDs"

        outputs = [
            output async for output in session.generate(Engine(), self.body, "req-1")
        ]
        self.assertEqual(outputs, ["sampled IDs"])
        actual, params, request_id, kwargs = captured[0]
        self.assertEqual(actual["encoder_prompt"]["mm_hashes"], encoder["mm_hashes"])
        self.assertEqual(actual["decoder_prompt"]["prompt_token_ids"], self.ids)
        self.assertEqual(params.max_tokens, 128 - len(encoder["prompt_token_ids"]))
        self.assertEqual(request_id, "req-1")
        self.assertFalse(kwargs["reasoning_ended"])
        self.assertEqual(kwargs["reasoning_parser_kwargs"], {"context_id": "d" * 64})

    async def test_unadapted_extensions_reject_before_renderer(self):
        session = self.make_session()
        for fields in (
            {"n": 2},
            {"use_beam_search": True},
            {"echo": True},
            {"logprobs": True},
            {"top_logprobs": 2},
            {"prompt_logprobs": 0},
            {"bad_words": ["PRIVATE"]},
            {"vllm_xargs": {"private": "PRIVATE"}},
            {"kv_transfer_params": {"private": "PRIVATE"}},
            {"ec_transfer_params": {"private": "PRIVATE"}},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError) as caught:
                await session.prepare_chat({**self.body, **fields})
            self.assertNotIn("PRIVATE", str(caught.exception))
        self.assertFalse(self.base.calls)

    async def test_native_error_redacted_and_unpublished_context_rejected(self):
        session = self.make_session()
        with self.assertRaisesRegex(ValueError, "preprocessing rejected"):
            await session.prepare_chat(
                {
                    **self.body,
                    "tools": [{"type": "function", "function": {"name": "PRIVATE"}}],
                    "tool_choice": "required",
                }
            )
        session = self.make_session(reasoning="qwen3")
        session.reasoning_context = None
        with self.assertRaisesRegex(ValueError, "published control context"):
            await session.prepare_chat(self.body)

    def test_all_registered_tool_names_use_native_model_neutral_route(self):
        # Registry/selection coverage only: None deliberately skips native
        # tokenizer compatibility checks. Per-model protocol vocabularies,
        # HF response_template and Mistral tokenizer constructors still need
        # their real deployment configuration, not a fabricated Qwen substitute.
        model = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="fixture"), model="fixture"
        )
        for name in _TOOL_PARSERS_TO_REGISTER:
            with self.subTest(parser=name):
                try:
                    renderer = OnlineRenderer(
                        model,
                        SimpleNamespace(tokenizer=None),
                        request_logger=None,
                        chat_template=None,
                        chat_template_content_format="auto",
                        tool_parser=name,
                        enable_auto_tools=True,
                    )
                except ImportError as error:
                    # Do not fabricate a model parser when the native optional
                    # package is absent. A full deployment must install it.
                    if name not in {"cohere_command3", "cohere_command4"}:
                        raise
                    if "cohere_melody" not in str(error):
                        raise
                    self.skipTest("native cohere_melody dependency is unavailable")
                self.assertIs(
                    renderer.parser.tool_parser_cls,
                    ToolParserManager.get_tool_parser(name),
                )


if __name__ == "__main__":
    unittest.main()

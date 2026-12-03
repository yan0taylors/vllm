"""Native control-method replay, using an explicitly synthetic protocol vocab.

This is a differential test of the pinned native controllers, not deployment
coverage for 38 trained models. No network, model execution or plaintext cloud
decoder is used. Each controller keeps its original initialization and methods.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from vllm.parser.engine.adapters import ParserEngineReasoningAdapter
from vllm.reasoning import _REASONING_PARSERS_TO_REGISTER, ReasoningParserManager

from paths import WORKSPACE

from mixed_tokenizer.codec import canonical_json, digest_json
from mixed_tokenizer.scheme31_native_reasoning import (
    NATIVE_REASONING_CONFIG_ENV,
    NATIVE_REASONING_PARSER_NAME,
    STORE_FORMAT,
    TEXT_GATE_NAMES,
    MixedNativeReasoningParser,
    NativeControlError,
    SparseControlTokenizer,
    build_native_reasoning_context,
    create_native_reasoner,
    load_native_reasoning_context,
    publish_native_reasoning_context,
)


class SyntheticVocabulary(dict):
    """All queried protocol entries exist, assigned once for both tracks."""

    def __init__(self):
        super().__init__()
        self["UNEXPORTED_PRIVATE_ORDINARY_VOCAB_ENTRY"] = 1

    def _id(self, key):
        if not dict.__contains__(self, key):
            dict.__setitem__(self, key, len(self) + 2)
        return dict.__getitem__(self, key)

    def get(self, key, default=None):
        return self._id(key)

    def __getitem__(self, key):
        return self._id(key)

    def __contains__(self, key):
        self._id(key)
        return True


class SyntheticTokenizer:
    def __init__(self):
        self.vocab = SyntheticVocabulary()
        self.all_special_tokens = []
        self.all_special_ids = []
        self.init_kwargs = {"unrelated_private_text": "DO_NOT_EXPORT"}
        self.chat_template = "UNEXPORTED_PRIVATE_TEMPLATE"
        self.supports_grammar = False
        self.version = 11
        self.sequences = {}

    def get_vocab(self):
        return self.vocab

    def encode(self, text, **kwargs):
        return list(self.sequences.get(text, [self.vocab[text]]))

    def convert_tokens_to_ids(self, token):
        return self.vocab[token]

    def decode(self, *args, **kwargs):
        raise AssertionError("test must not decode plaintext")


class SyntheticRuntime:
    profile_id = "e6d31cf3-cd3f-4e81-8968-0589a41e8204"
    artifact_digest = "8" * 64
    model_vocab_size = 300000

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ordinary = set()

    @property
    def added_ids(self):
        return set(self.tokenizer.vocab.values()) - self.ordinary

    def token_bytes(self, tid):
        return f"opaque-control-{tid}".encode()

    def accept_added_id(self, tid):
        if tid not in self.added_ids:
            raise ValueError("not an added ID")
        return tid

    def encode_segment(self, data):
        for tid in self.ordinary:
            if data == self.token_bytes(tid):
                return [tid]
        raise ValueError("unassigned ordinary control bytes")


class NativeReasoningTests(unittest.TestCase):
    @staticmethod
    def build(name, kwargs=None, tokenizer=None):
        tokenizer = tokenizer or SyntheticTokenizer()
        runtime = SyntheticRuntime(tokenizer)
        reference_cls = ReasoningParserManager.get_reasoning_parser(name)
        reference = reference_cls(tokenizer, **(kwargs or {}))
        context = build_native_reasoning_context(
            runtime, tokenizer, name, parser_kwargs=kwargs
        )
        actual = create_native_reasoner(SimpleNamespace(mixed=runtime), context)
        return reference, actual, context, runtime, tokenizer

    def compare(self, reference, actual, tokenizer):
        self.assertEqual(
            isinstance(reference, ParserEngineReasoningAdapter),
            isinstance(actual, ParserEngineReasoningAdapter),
        )
        ids = list(tokenizer.vocab.values())
        sequences = [[], [299998], ids, list(reversed(ids))]
        sequences += [[299998, tid, 299997] for tid in ids]
        sequences += list(tokenizer.sequences.values())
        for seq in sequences:
            with self.subTest(sequence=seq):
                self.assertEqual(
                    reference.is_reasoning_end(seq), actual.is_reasoning_end(seq)
                )
                for delta in ([], seq, seq[-1:], seq[-2:]):
                    self.assertEqual(
                        reference.is_reasoning_end_streaming(seq, delta),
                        actual.is_reasoning_end_streaming(seq, delta),
                    )
                if isinstance(reference, ParserEngineReasoningAdapter):
                    self.assertEqual(
                        reference.reasoning_end_token_ids,
                        actual.reasoning_end_token_ids,
                    )
                    self.assertEqual(
                        reference.find_reasoning_end(seq),
                        actual.find_reasoning_end(seq),
                    )

    def test_all_38_registry_names_are_accounted_for_without_plaintext_decode(self):
        self.assertEqual(len(_REASONING_PARSERS_TO_REGISTER), 38)
        covered = []
        for name in _REASONING_PARSERS_TO_REGISTER:
            with self.subTest(parser=name):
                if name in TEXT_GATE_NAMES:
                    with self.assertRaisesRegex(
                        NativeControlError, "TEXT_GATE_REQUIRED"
                    ):
                        build_native_reasoning_context(None, None, name)
                    continue
                reference, actual, context, _, tokenizer = self.build(name)
                self.compare(reference, actual, tokenizer)
                raw = json.dumps(context)
                self.assertNotIn("UNEXPORTED_PRIVATE", raw)
                self.assertNotIn("DO_NOT_EXPORT", raw)
                self.assertNotIn("byte_permutation", raw)
                covered.append(name)
        self.assertEqual(len(covered), 36)

    def test_request_modes_reuse_native_algorithms_and_do_not_export_unused_kwargs(
        self,
    ):
        for name in sorted(set(_REASONING_PARSERS_TO_REGISTER) - TEXT_GATE_NAMES):
            for mode in (True, False):
                kwargs = {
                    "chat_template_kwargs": {
                        "enable_thinking": mode,
                        "thinking": mode,
                        "reasoning_effort": "high" if mode else "low",
                        "thinking_mode": "enabled" if mode else "disabled",
                        "private_prompt": "DO_NOT_EXPORT",
                    }
                }
                with self.subTest(parser=name, mode=mode):
                    reference, actual, context, _, tokenizer = self.build(name, kwargs)
                    self.compare(reference, actual, tokenizer)
                    self.assertNotIn("DO_NOT_EXPORT", json.dumps(context))

    def test_multiple_ids_startup_and_cross_step_boundaries_include_ordinary_ids(self):
        for name in ("kimi_k3", "plamo3", "olmo3", "minimax_m3"):
            tokenizer = SyntheticTokenizer()
            native = ReasoningParserManager.get_reasoning_parser(name)(tokenizer)
            for marker in (native.reasoning_start_str, native.reasoning_end_str):
                if marker:
                    tokenizer.sequences[marker] = [
                        tokenizer.vocab[marker + ":head"],
                        tokenizer.vocab[marker + ":tail"],
                    ]
            runtime = SyntheticRuntime(tokenizer)
            runtime.ordinary = {
                tid for seq in tokenizer.sequences.values() for tid in seq
            }
            reference = ReasoningParserManager.get_reasoning_parser(name)(tokenizer)
            context = build_native_reasoning_context(runtime, tokenizer, name)
            actual = create_native_reasoner(SimpleNamespace(mixed=runtime), context)
            self.compare(reference, actual, tokenizer)
            for key in ("reasoning_start_str", "reasoning_end_str"):
                if context["startup"][key]:
                    self.assertIn('"ordinary"', context["startup"][key])

    def test_glm_template_predicates_and_hy_suffix_omit_unrelated_text(
        self,
    ):
        tokenizer = SyntheticTokenizer()
        tokenizer.chat_template = (
            "UNEXPORTED_PRIVATE_TEMPLATE [gMASK]<sop> Reasoning Effort: "
            "<tool_call><arg_key><arg_value>"
        )
        reference, actual, context, _, tokenizer = self.build(
            "glm47", {"chat_template_kwargs": {"enable_thinking": False}}, tokenizer
        )
        self.compare(reference, actual, tokenizer)
        self.assertNotIn("UNEXPORTED_PRIVATE_TEMPLATE", json.dumps(context))
        tokenizer = SyntheticTokenizer()
        tokenizer.vocab["<think:checkpoint>"]
        reference, actual, context, _, tokenizer = self.build(
            "hy_v4", tokenizer=tokenizer
        )
        self.compare(reference, actual, tokenizer)
        self.assertIn("<think:checkpoint>", context["tokenizer"]["vocab"]["iteration"])
        self.assertNotIn("UNEXPORTED_PRIVATE", json.dumps(context))

    def test_context_binding_registry_and_unknown_cloud_queries_fail_closed(self):
        _, actual, context, runtime, _ = self.build("qwen3")
        facade = SimpleNamespace(mixed=runtime)
        sparse = actual.model_tokenizer
        self.assertIsInstance(sparse, SparseControlTokenizer)
        for action in (
            lambda: sparse.encode("user prompt"),
            lambda: sparse.decode([1]),
            lambda: sparse.get_vocab().get("unqueried ordinary word"),
            lambda: sparse.chat_template,
        ):
            with self.assertRaises(NativeControlError):
                action()
        for key, value in (
            ("profile_id", "e0870caa-1b83-4a6c-9629-90e1223aad9e"),
            ("native_source_sha256", "0" * 64),
            ("parser_name", "arbitrary.module.Class"),
        ):
            bad = copy.deepcopy(context)
            bad[key] = value
            bad.pop("context_id")
            bad["context_id"] = digest_json(bad)
            with self.assertRaises(NativeControlError):
                create_native_reasoner(facade, bad)
        duplicate = create_native_reasoner(facade, context)
        self.assertIsNot(duplicate._parser_engine, actual._parser_engine)
        with self.assertRaisesRegex(
            NativeControlError, "UNSUPPORTED_CONTROL_MODE_VALUE"
        ):
            build_native_reasoning_context(
                runtime,
                SyntheticTokenizer(),
                "hy_v3",
                parser_kwargs={"reasoning_effort": "PRIVATE_UNSTRUCTURED_TEXT"},
            )

    def test_registered_factory_loads_profile_and_request_context_reference(self):
        _, _, context, runtime, _ = self.build("qwen3")
        store = {
            "format": STORE_FORMAT,
            "default_context_id": context["context_id"],
            "contexts": {context["context_id"]: context},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "controls.json"
            path.write_bytes(canonical_json(store))
            with patch.dict(os.environ, {NATIVE_REASONING_CONFIG_ENV: str(path)}):
                cls = ReasoningParserManager.get_reasoning_parser(
                    NATIVE_REASONING_PARSER_NAME
                )
                parser = cls(SimpleNamespace(mixed=runtime))
                self.assertIsInstance(parser, ParserEngineReasoningAdapter)
                self.assertEqual(parser.mixed_control_context_id, context["context_id"])
                with self.assertRaises(NativeControlError):
                    MixedNativeReasoningParser(
                        SimpleNamespace(mixed=runtime), context_id="unknown"
                    )

    def test_atomic_context_publication_allows_new_requests_without_manifest_reload(
        self,
    ):
        _, _, first, runtime, tokenizer = self.build("qwen3")
        second = build_native_reasoning_context(
            runtime,
            tokenizer,
            "qwen3",
            parser_kwargs={"chat_template_kwargs": {"enable_thinking": False}},
        )
        with tempfile.TemporaryDirectory() as directory:
            contexts = Path(directory) / "contexts"
            first_id = publish_native_reasoning_context(first, contexts)
            self.assertEqual(
                publish_native_reasoning_context(first, contexts), first_id
            )
            manifest = Path(directory) / "store.json"
            manifest.write_bytes(
                canonical_json(
                    {
                        "format": STORE_FORMAT,
                        "default_context_id": first_id,
                        "contexts_dir": str(contexts),
                    }
                )
            )
            with patch.dict(os.environ, {NATIVE_REASONING_CONFIG_ENV: str(manifest)}):
                a = MixedNativeReasoningParser(SimpleNamespace(mixed=runtime))
                second_id = publish_native_reasoning_context(second, contexts)
                b = MixedNativeReasoningParser(
                    SimpleNamespace(mixed=runtime), context_id=second_id
                )
                self.assertFalse(a.is_reasoning_end([]))
                self.assertTrue(b.is_reasoning_end([]))
                loaded = load_native_reasoning_context(contexts, first_id, runtime)
                loaded["parser_name"] = "invalid"
                self.assertEqual(
                    load_native_reasoning_context(contexts, first_id, runtime)[
                        "parser_name"
                    ],
                    "qwen3",
                )

    def test_mistral_native_tokenizer_type_dispatch_is_preserved(self):
        from vllm.tokenizers.mistral import MistralTokenizer
        from vllm.utils.mistral import is_mistral_tokenizer

        class MistralFixture(SyntheticTokenizer):
            IS_MISTRAL_TOKENIZER = True

            @property
            def __class__(self):
                return MistralTokenizer

        tokenizer = MistralFixture()
        tokenizer.version = 9
        reference, actual, context, _, tokenizer = self.build(
            "mistral", tokenizer=tokenizer
        )
        self.assertTrue(context["mistral_tokenizer"])
        self.assertTrue(is_mistral_tokenizer(actual.model_tokenizer))
        self.assertTrue(actual._parser_engine._is_pre_v11)
        self.assertEqual(
            reference._parser_engine._is_pre_v11, actual._parser_engine._is_pre_v11
        )
        self.compare(reference, actual, tokenizer)

    def test_actual_qwen_tokenizer_native_reasoning_config_startup(self):
        from transformers import AutoTokenizer
        from vllm.config.reasoning import ReasoningConfig

        from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

        root = Path(__file__).resolve().parents[1]
        workspace = WORKSPACE
        demo = Path(
            os.environ.get("SCHEME31_T05_DEMO", root / "artifacts/scheme31-t05-demo")
        )
        source = workspace / "report/work/obfuscated_s1/evidence"
        native = AutoTokenizer.from_pretrained(source, local_files_only=True)
        facade = MixedVllmTokenizer(demo / "service/tokenizer")
        context = build_native_reasoning_context(facade.mixed, native, "qwen3")
        self.assertLess(len(context["tokenizer"]["vocab"]["queries"]), 40)
        self.assertLess(len(canonical_json(context)), 16000)
        parser = create_native_reasoner(facade, context)
        with (
            patch(
                "vllm.config.reasoning.cached_tokenizer_from_config",
                return_value=facade,
            ),
            patch(
                "vllm.config.reasoning.ReasoningParserManager.get_reasoning_parser",
                return_value=lambda tokenizer: create_native_reasoner(
                    tokenizer, context
                ),
            ),
        ):
            config = ReasoningConfig(reasoning_parser=NATIVE_REASONING_PARSER_NAME)
            config.initialize_token_ids(SimpleNamespace())
        self.assertEqual(
            config.reasoning_start_token_ids,
            native.encode("<think>", add_special_tokens=False),
        )
        self.assertEqual(
            config.reasoning_end_token_ids,
            native.encode("</think>", add_special_tokens=False),
        )
        self.assertEqual(
            config.natural_reasoning_end_token_ids, config.reasoning_end_token_ids
        )
        for ids in (
            [native.get_vocab()["<think>"]],
            [native.get_vocab()["</think>"]],
            [native.get_vocab()["<tool_call>"]],
        ):
            reference = ReasoningParserManager.get_reasoning_parser("qwen3")(native)
            self.assertEqual(
                reference.is_reasoning_end(ids), parser.is_reasoning_end(ids)
            )
        with self.assertRaises(ValueError):
            facade.encode("<think>")

    def test_real_manager_preserves_native_implicit_boundary_and_rollback(self):
        import numpy as np
        import xgrammar as xgr
        from vllm.sampling_params import SamplingParams, StructuredOutputsParams
        from vllm.v1.request import Request
        from vllm.v1.structured_output import StructuredOutputManager
        from vllm.v1.structured_output.backend_xgrammar import XgrammarGrammar

        reference, _, context, runtime, tokenizer = self.build("qwen3")
        manager = StructuredOutputManager(
            SimpleNamespace(
                parallel_config=SimpleNamespace(
                    distributed_executor_backend="external_launcher"
                ),
                scheduler_config=SimpleNamespace(max_num_seqs=4),
                model_config=SimpleNamespace(
                    skip_tokenizer_init=True, is_diffusion=False
                ),
                structured_outputs_config=SimpleNamespace(enable_in_reasoning=False),
                num_speculative_tokens=3,
            )
        )
        manager.reasoner_cls = MixedNativeReasoningParser
        manager.tokenizer = SimpleNamespace(mixed=runtime)
        manager.backend = SimpleNamespace(
            allocate_token_bitmask=lambda rows: xgr.allocate_token_bitmask(rows, 256)
        )
        tool_start = tokenizer.vocab["<tool_call>"]
        words = [bytes([i]) for i in range(255)] + [b"<eos>"]
        compiled = xgr.GrammarCompiler(
            xgr.TokenizerInfo(words, stop_token_ids=[255]), cache_enabled=False
        ).compile_grammar(xgr.Grammar.from_ebnf(f'root ::= Token({tool_start}) "g"'))
        request = Request(
            request_id="native-controls",
            prompt_token_ids=[tokenizer.vocab["<think>"]],
            sampling_params=SamplingParams(
                structured_outputs=StructuredOutputsParams(regex="g")
            ),
            pooling_params=None,
        )
        request.structured_output_request.reasoning_parser_kwargs = {
            "native_context": context
        }
        request.structured_output_request.grammar = XgrammarGrammar(
            matcher=xgr.GrammarMatcher(compiled), vocab_size=256, ctx=compiled
        )
        draft = [120, tool_start, 103]
        self.assertTrue(reference.find_reasoning_end(draft).implicit)
        self.assertEqual(manager._get_constraint_bounds(request, draft), (1, 2))
        self.assertEqual(manager.validate_tokens(request, draft), draft)
        rows = manager.grammar_bitmask(
            {request.request_id: request},
            [request.request_id],
            {request.request_id: draft},
        )
        self.assertTrue(np.all(rows[:2] == -1))
        self.assertEqual(
            request.structured_output_request.grammar.num_processed_tokens, 0
        )
        request.append_output_token_ids(draft)
        self.assertTrue(manager.accept_tokens(request, draft))
        self.assertEqual(
            request.structured_output_request.grammar.num_processed_tokens, 2
        )


if __name__ == "__main__":
    unittest.main()

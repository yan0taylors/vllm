"""Real native Qwen reasoner/manager transitions with mixed control metadata."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import xgrammar as xgr
from vllm.parser.engine.adapters import ParserEngineReasoningAdapter
from vllm.parser.qwen3 import Qwen3Parser
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.structured_output.backend_xgrammar import XgrammarGrammar

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.frontend import INPUT_PREFIX, serialize_envelope
from mixed_tokenizer.scheme31_reasoning import (
    REASONING_PARSER_NAME,
    REASONING_PROFILE_ENV,
    ControlVocabularyView,
    MixedQwenReasoningParser,
    build_reasoning_profile,
    validate_reasoning_profile,
)


class ReasoningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.markers = {
            "<think>": 256,
            "</think>": 257,
            "<tool_call>": 258,
            "</tool_call>": 259,
            "<|im_start|>": 260,
            "<|im_end|>": 261,
        }
        # Mixed spellings need not resemble original marker strings. The gate
        # checks bound IDs, while the cloud's ordinary tokenizer remains opaque.
        mixed_words = {tid: f"mixed-{tid}".encode() for tid in cls.markers.values()}
        cls.runtime = SimpleNamespace(
            profile_id="d19d31f0-7899-49d7-9b40-99b334c78421",
            artifact_digest="b" * 64,
            model_vocab_size=263,
            added_ids=frozenset(cls.markers.values()),
            token_bytes=mixed_words.__getitem__,
        )
        cls.original = SimpleNamespace(get_vocab=lambda: dict(cls.markers))
        cls.profile = build_reasoning_profile(cls.runtime, cls.original)

    def facade(self):
        return SimpleNamespace(
            mixed=self.runtime,
            get_vocab=Mock(side_effect=AssertionError("full mixed vocab read")),
            encode=Mock(side_effect=AssertionError("plaintext encode")),
            decode=Mock(side_effect=AssertionError("plaintext decode")),
        )

    def parser(self, **kwargs):
        return MixedQwenReasoningParser(
            self.facade(), reasoning_profile=self.profile, **kwargs
        )

    def manager_request(self, grammar='root ::= "g"', *, enable=False, k=3):
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                distributed_executor_backend="external_launcher"
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=4),
            model_config=SimpleNamespace(skip_tokenizer_init=True, is_diffusion=False),
            structured_outputs_config=SimpleNamespace(enable_in_reasoning=enable),
            num_speculative_tokens=k,
        )
        manager = StructuredOutputManager(config)
        manager.reasoner_cls = MixedQwenReasoningParser
        manager.tokenizer = self.facade()
        manager.backend = SimpleNamespace(
            allocate_token_bitmask=lambda rows: xgr.allocate_token_bitmask(rows, 263)
        )
        words = (
            [bytes([i]) for i in range(256)]
            + [s.encode() for s in self.markers]
            + [b"<eos>"]
        )
        compiled = xgr.GrammarCompiler(
            xgr.TokenizerInfo(words, stop_token_ids=[262]), cache_enabled=False
        ).compile_grammar(xgr.Grammar.from_ebnf(grammar))
        request = Request(
            request_id="thinking",
            prompt_token_ids=[260, 256],
            sampling_params=SamplingParams(
                structured_outputs=StructuredOutputsParams(regex="g")
            ),
            pooling_params=None,
        )
        request.structured_output_request.reasoning_parser_kwargs = {
            "reasoning_profile": self.profile
        }
        request.structured_output_request.grammar = XgrammarGrammar(
            matcher=xgr.GrammarMatcher(compiled), vocab_size=263, ctx=compiled
        )
        return manager, request

    @staticmethod
    def masks(manager, request, drafts=()):
        return manager.grammar_bitmask(
            {request.request_id: request},
            [request.request_id],
            {request.request_id: list(drafts)},
        ).copy()

    def test_manifest_contains_only_bound_ids_and_mixed_spellings(self):
        raw = json.dumps(self.profile)
        for marker in self.markers:
            self.assertNotIn(marker, raw)
        self.assertEqual(
            validate_reasoning_profile(self.profile, self.runtime), self.markers
        )
        for key, replacement in (
            ("profile_id", "771fe2e3-6625-45bf-bfdb-6ffb0942b545"),
            ("artifact_sha256", "a" * 64),
            ("model_vocab_size", 264),
        ):
            wrong = copy.deepcopy(self.profile)
            wrong[key] = replacement
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_reasoning_profile(wrong, self.runtime)
        for edit in ("id", "mixed_bytes_b64"):
            wrong = copy.deepcopy(self.profile)
            wrong["controls"]["think_end"][edit] = 256 if edit == "id" else "eA=="
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                validate_reasoning_profile(wrong, self.runtime)

    def test_native_adapter_identity_and_no_plaintext_tokenization(self):
        parser = self.parser()
        self.assertIsInstance(parser, ParserEngineReasoningAdapter)
        native = Qwen3Parser(self.original)
        for tokens in (
            [260, 256],
            [260, 256, 257],
            [260, 256, 258],
            [257, 261, 260, 256],
            [257, 261, 260],
        ):
            with self.subTest(tokens=tokens):
                self.assertEqual(
                    parser.is_reasoning_end(tokens), native.is_reasoning_end(tokens)
                )
        self.assertEqual(parser.reasoning_end_token_ids, frozenset({257, 258}))
        self.assertFalse(parser.find_reasoning_end([120, 257]).implicit)
        self.assertTrue(parser.find_reasoning_end([120, 258]).implicit)
        view = ControlVocabularyView(self.markers)
        view.get_vocab().clear()
        self.assertEqual(view.get_vocab(), self.markers)
        with self.assertRaises(ValueError):
            view.decode([256])
        with self.assertRaises(ValueError):
            view.encode("<think>")

    def test_initial_template_mode_and_request_state_are_independent(self):
        self.assertTrue(
            self.parser(
                chat_template_kwargs={"enable_thinking": False}
            ).is_reasoning_end([])
        )
        self.assertFalse(self.parser().is_reasoning_end([]))
        self.assertIsNot(self.parser()._parser_engine, self.parser()._parser_engine)
        manager, request = self.manager_request()
        request.prompt_token_ids = [260, 256, 257]
        self.assertEqual(manager._get_constraint_bounds(request, ()), (0, 0))

    def test_real_manager_masks_skip_thinking_then_constrain_body_and_rollback(self):
        manager, request = self.manager_request()
        initial = self.masks(manager, request)
        self.assertTrue(np.all(initial == -1))
        drafts = [120, 257, 103]
        self.assertEqual(manager.validate_tokens(request, drafts), drafts)
        masks = self.masks(manager, request, drafts)
        self.assertEqual(masks.shape[0], 4)
        self.assertTrue(np.all(masks[:2] == -1))
        self.assertFalse(np.all(masks[2] == -1))
        np.testing.assert_array_equal(self.masks(manager, request), initial)
        request.append_output_token_ids(drafts)
        self.assertTrue(manager.accept_tokens(request, drafts))
        self.assertTrue(request.structured_output_request.reasoning_ended)
        self.assertEqual(
            request.structured_output_request.grammar.num_processed_tokens, 1
        )

    def test_real_manager_implicit_tool_start_is_accepted_into_grammar(self):
        manager, request = self.manager_request('root ::= Token(258) "g"')
        self.assertEqual(
            manager._get_constraint_bounds(request, [120, 258, 103]), (1, 2)
        )
        self.assertEqual(
            manager.validate_tokens(request, [120, 258, 103]), [120, 258, 103]
        )
        self.masks(manager, request, [120, 258, 103])
        self.assertEqual(
            request.structured_output_request.grammar.num_processed_tokens, 0
        )
        request.append_output_token_ids([120, 258, 103])
        self.assertTrue(manager.accept_tokens(request, [120, 258, 103]))
        self.assertEqual(
            request.structured_output_request.grammar.num_processed_tokens, 2
        )

    def test_enable_in_reasoning_and_absent_parser_use_native_from_start(self):
        manager, request = self.manager_request(enable=True)
        self.assertEqual(
            manager._get_constraint_bounds(request, [120, 257, 103]), (0, 0)
        )
        self.assertEqual(manager.validate_tokens(request, [120, 257, 103]), [])
        manager.enable_in_reasoning = False
        manager.reasoner_cls = None
        self.assertEqual(manager._get_constraint_bounds(request, ()), (0, 0))

    def test_plugin_manifest_loading_fails_closed(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            MixedQwenReasoningParser(self.facade())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reasoner.json"
            path.write_bytes(canonical_json(self.profile))
            with patch.dict(os.environ, {REASONING_PROFILE_ENV: str(path)}):
                self.assertTrue(
                    MixedQwenReasoningParser(self.facade()).is_reasoning_end([257])
                )
        with self.assertRaises(ValueError):
            MixedQwenReasoningParser(self.original, reasoning_profile=self.profile)

    def test_native_startup_initializes_exact_ids_with_actual_envelope_only_facade(
        self,
    ):
        """Catch the HTTP startup path, which is outside the per-request manager."""
        from vllm.config.reasoning import ReasoningConfig

        from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

        root = Path(__file__).resolve().parents[1]
        demo = Path(
            os.environ.get("SCHEME31_T05_DEMO", root / "artifacts/scheme31-t05-demo")
        )
        facade = MixedVllmTokenizer(demo / "service/tokenizer")
        profile_path = demo / "service/reasoning-profile.json"
        profile = json.loads(profile_path.read_bytes())
        with (
            patch.dict(os.environ, {REASONING_PROFILE_ENV: str(profile_path)}),
            patch(
                "vllm.config.reasoning.cached_tokenizer_from_config",
                return_value=facade,
            ),
        ):
            parser = MixedQwenReasoningParser(facade)
            config = ReasoningConfig(reasoning_parser=REASONING_PARSER_NAME)
            config.initialize_token_ids(SimpleNamespace())
            self.assertTrue(config.enabled)
            self.assertEqual(
                config.reasoning_start_token_ids,
                [profile["controls"]["think_start"]["id"]],
            )
            expected_end = [profile["controls"]["think_end"]["id"]]
            self.assertEqual(config.reasoning_end_token_ids, expected_end)
            self.assertEqual(config.natural_reasoning_end_token_ids, expected_end)
            # Startup envelopes must not replace the engine's parsing markers.
            self.assertEqual(parser._parser_engine.reasoning_start_str, "<think>")
            self.assertEqual(parser._parser_engine.reasoning_end_str, "</think>")
            self.assertTrue(parser.is_reasoning_end(expected_end))
            self.assertTrue(
                parser.find_reasoning_end(
                    [profile["controls"]["tool_start"]["id"]]
                ).implicit
            )
            foreign = json.loads(parser.reasoning_end_str[len(INPUT_PREFIX) :])
            foreign["profile_id"] = "771fe2e3-6625-45bf-bfdb-6ffb0942b545"
            for end_string in (
                "</think>",
                "Finish reasoning now.</think>",
                serialize_envelope(foreign),
            ):
                with self.subTest(end_string=end_string), self.assertRaises(ValueError):
                    ReasoningConfig(
                        reasoning_parser=REASONING_PARSER_NAME,
                        reasoning_end_str=end_string,
                    ).initialize_token_ids(SimpleNamespace())
            # The fix changes only the plugin's startup properties; the public
            # tokenizer still refuses every ordinary/control plaintext prompt.
            for plaintext in ("<think>", "</think>", "<tool_call>", "hello"):
                with self.subTest(plaintext=plaintext), self.assertRaises(ValueError):
                    facade.encode(plaintext, add_special_tokens=False)


if __name__ == "__main__":
    unittest.main()

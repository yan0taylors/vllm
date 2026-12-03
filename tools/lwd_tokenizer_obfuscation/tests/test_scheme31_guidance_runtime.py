"""Guidance bridge, canonical forcing masks and native state transitions.

The small vocabulary checks runtime state transitions cheaply. Full native HF
comparisons cover added-token/padding conventions and the conjugate canonical
tokenization artifact. Schema semantics beyond this layer remain independently
validated; callback equality alone is not universal grammar equivalence.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import llguidance
import llguidance.hf
import numpy as np
import torch

from paths import WORKSPACE
from tokenizers import Tokenizer, models
from transformers import AutoTokenizer, TokenizersBackend
from vllm.v1.structured_output.backend_guidance import GuidanceBackend
from vllm.v1.structured_output.backend_types import StructuredOutputOptions

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_guidance_runtime import (
    build_guidance_tokenizer,
    validate_guidance_environment_binding,
)
from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY, groups_for_policy


def cycle():
    table = bytearray(range(256))
    for group in groups_for_policy(EXTENDED_POLICY):
        if group == b"<>":
            continue
        for index, value in enumerate(group):
            table[value] = group[(index + 1) % len(group)]
    return BytePermutation(bytes(table))


def byte_runtime(permutation=None):
    permutation = permutation or BytePermutation(bytes(range(256)))
    original = {i: bytes([i]) for i in range(256)} | {
        256: b"<eos>",
        257: b"<tool>",
        258: b"plain_added",
    }
    inverse = {permutation.table[i]: i for i in range(256)}
    return SimpleNamespace(
        model_vocab_size=260,
        vocab_bytes={i: permutation.apply(b) for i, b in original.items()},
        control_ids={"tokenizer_eos": [256], "generation_bos": [256]},
        special_ids={256},
        added_ids={256, 257, 258},
        encode_segment=lambda data: [inverse[b] for b in data],
    )


def backend(runtime):
    facade = TokenizersBackend(
        tokenizer_object=Tokenizer(models.WordLevel({"unused": 0}, unk_token="unused"))
    )
    facade.init_guidance_tokenizer = lambda width: build_guidance_tokenizer(
        runtime, width
    )
    config = SimpleNamespace(
        structured_outputs_config=SimpleNamespace(
            disable_any_whitespace=False, disable_additional_properties=False
        )
    )
    return GuidanceBackend(config, facade, runtime.model_vocab_size)


class GuidanceBridgeTests(unittest.TestCase):
    def setUp(self):
        self.permutation = cycle()
        self.native = backend(byte_runtime())
        self.mixed = backend(byte_runtime(self.permutation))

    def masks(self, grammars):
        values = []
        for grammar in grammars:
            mask = self.native.allocate_token_bitmask(1)
            grammar.fill_bitmask(mask, 0)
            self.assertEqual(grammar.ll_matcher.get_error(), "")
            values.append(mask)
        self.assertTrue(torch.equal(*values))
        self.assertEqual(
            grammars[0].ll_matcher.is_accepting(), grammars[1].ll_matcher.is_accepting()
        )
        self.assertEqual(
            grammars[0].ll_matcher.is_stopped(), grammars[1].ll_matcher.is_stopped()
        )
        return values[0]

    def test_padding_added_classification_and_eos_match_guidance_contract(self):
        tokenizer = self.mixed.ll_tokenizer
        self.assertEqual(tokenizer.vocab_size, 260)
        self.assertEqual(tokenizer.eos_tokens, [256])
        self.assertTrue(tokenizer.is_special_token(257))  # HF flag is false.
        self.assertFalse(tokenizer.is_special_token(258))
        self.assertTrue(tokenizer.is_special_token(259))
        self.assertEqual(tokenizer.decode_bytes([259]), b"<[259]>")
        self.assertEqual(
            tokenizer.decode_bytes([257]), self.permutation.apply(b"<tool>")
        )

    def test_raw_bytes_and_split_utf8_masks_remain_in_original_id_coordinates(self):
        text = "工具g"
        original = json.dumps(text, ensure_ascii=False)
        mixed = json.dumps(
            self.permutation.apply(text.encode()).decode(), ensure_ascii=False
        )
        grammars = [
            item.compile_grammar(StructuredOutputOptions.GRAMMAR, f"start: {literal}")
            for item, literal in ((self.native, original), (self.mixed, mixed))
        ]
        for tid in text.encode():
            self.masks(grammars)
            self.assertEqual(
                [g.accept_tokens("utf8", [tid]) for g in grammars], [True, True]
            )
        self.masks(grammars)

    def test_speculative_validation_padding_and_rollback_use_native_matcher(self):
        originals = ("[gik]+", "[" + self.permutation.apply(b"gik").decode() + "]+")
        grammars = [
            item.compile_grammar(StructuredOutputOptions.REGEX, regex)
            for item, regex in zip((self.native, self.mixed), originals, strict=True)
        ]
        start = self.masks(grammars).clone()
        drafts = [ord("g"), ord("i"), -1, -1]
        self.assertEqual(
            [g.validate_tokens(drafts) for g in grammars], [drafts[:2]] * 2
        )
        self.assertTrue(torch.equal(start, self.masks(grammars)))
        for grammar in grammars:
            self.assertTrue(grammar.accept_tokens("spec", drafts[:2]))
        self.masks(grammars)
        for grammar in grammars:
            grammar.rollback(2)
        self.assertTrue(torch.equal(start, self.masks(grammars)))

    def test_eos_stop_reset_and_request_matchers_are_independent(self):
        originals = ("g", self.permutation.apply(b"g").decode())
        grammars = [
            item.compile_grammar(StructuredOutputOptions.REGEX, regex)
            for item, regex in zip((self.native, self.mixed), originals, strict=True)
        ]
        pristine = self.mixed.compile_grammar(
            StructuredOutputOptions.REGEX, originals[1]
        )
        for grammar in grammars:
            grammar.accept_tokens("done", [ord("g")])
        self.masks(grammars)
        self.assertFalse(pristine.ll_matcher.is_stopped())
        for grammar in grammars:
            self.assertTrue(grammar.accept_tokens("done", [256]))
            self.assertTrue(grammar.is_terminated())
            grammar.rollback(1)
        self.masks(grammars)
        # Preserve the native reset contract; do not repair native wrapper flags.
        for grammar in grammars:
            grammar.reset()
        self.masks(grammars)

    def test_no_proof_range_gate_intercepts_native_numeric_allof(self):
        schema = json.dumps(
            {"allOf": [{"type": "integer", "minimum": 2}, {"maximum": 5}]}
        )
        grammars = [
            b.compile_grammar(StructuredOutputOptions.JSON, schema)
            for b in (self.native, self.mixed)
        ]
        self.masks(grammars)
        self.assertEqual(
            [g.accept_tokens("native", [ord("3")]) for g in grammars], [True, True]
        )
        self.masks(grammars)

    def test_native_tokenizer_path_keeps_original_hf_loader(self):
        native = TokenizersBackend(
            tokenizer_object=Tokenizer(
                models.WordLevel({"unused": 0}, unk_token="unused")
            )
        )
        marker = object()
        with patch(
            "vllm.v1.structured_output.backend_guidance.llguidance_hf.from_tokenizer",
            return_value=marker,
        ) as load:
            self.assertIs(GuidanceBackend._build_ll_tokenizer(native, 2), marker)
        load.assert_called_once_with(native, 2)

    def test_artifact_width_and_library_binding_fail_before_build(self):
        with self.assertRaisesRegex(ValueError, "width"):
            build_guidance_tokenizer(byte_runtime(), 261)
        with patch(
            "mixed_tokenizer.scheme31_guidance_runtime.version", return_value="1.7.5"
        ):
            with self.assertRaisesRegex(ValueError, "1.7.6"):
                build_guidance_tokenizer(byte_runtime(), 260)


class FullVocabularyGuidanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prototype = Path(__file__).resolve().parents[1]
        workspace = WORKSPACE
        bundle = prototype / "artifacts/t05f-review/base/tokenizer-build"
        cls.runtime = MixedTokenizer.from_file(bundle / "runtime/mixed_tokenizer.json")
        cls.permutation = load_trusted_mapping(
            bundle / "trusted/byte_permutation.json",
            profile_id=cls.runtime.profile_id,
            artifact_digest=cls.runtime.artifact_digest,
            permutation_commitment=cls.runtime.permutation_commitment,
        )
        cls.hf = AutoTokenizer.from_pretrained(
            workspace / "report/work/obfuscated_s1/evidence", local_files_only=True
        )
        cls.native = llguidance.hf.from_tokenizer(
            cls.hf, n_vocab=cls.runtime.model_vocab_size
        )
        from mixed_tokenizer.scheme31_guidance_tokenization import (
            build_guidance_tokenization,
        )

        cls.tokenization = build_guidance_tokenization(
            workspace / "report/work/obfuscated_s1/evidence",
            cls.runtime,
            cls.permutation,
        )
        cls.mixed = build_guidance_tokenizer(
            cls.runtime,
            cls.runtime.model_vocab_size,
            cls.tokenization,
        )

    def test_every_native_byte_entry_and_special_classification_matches(self):
        self.assertEqual(self.native.eos_tokens, self.mixed.eos_tokens)
        for tid in range(self.runtime.model_vocab_size):
            raw = self.native.decode_bytes([tid])
            expected = (
                self.permutation.apply(raw) if tid in self.runtime.vocab_bytes else raw
            )
            self.assertEqual(self.mixed.decode_bytes([tid]), expected, tid)
            self.assertEqual(
                self.mixed.is_special_token(tid), self.native.is_special_token(tid), tid
            )

    def matcher_pair(self, text, *, no_forcing=False):
        specs = (text, self.permutation.apply(text.encode()).decode())
        prefix = '%llguidance {"no_forcing":true}\n' if no_forcing else ""
        return [
            llguidance.LLMatcher(
                tokenizer,
                prefix + "start: " + json.dumps(spec, ensure_ascii=False),
                log_level=0,
            )
            for tokenizer, spec in zip((self.native, self.mixed), specs, strict=True)
        ]

    def test_default_forcing_previous_counterexamples_have_identical_masks(self):
        for text in ("  hello", "    def fn", "<think>abc</think>"):
            with self.subTest(text=text):
                left, right = self.matcher_pair(text)
                self.assertEqual((left.get_error(), right.get_error()), ("", ""))
                self.assertEqual(left.compute_bitmask(), right.compute_bitmask())

    def test_explicit_no_forcing_removes_callback_counterexample(self):
        left, right = self.matcher_pair("  hello", no_forcing=True)
        for tid in self.hf.encode("  hello", add_special_tokens=False):
            self.assertEqual(left.compute_bitmask(), right.compute_bitmask())
            self.assertTrue(left.consume_token(tid))
            self.assertTrue(right.consume_token(tid))
        self.assertEqual(left.compute_bitmask(), right.compute_bitmask())
        self.assertEqual((left.get_error(), right.get_error()), ("", ""))

    def test_nfc_callback_has_identical_native_ids(self):
        text = "cafe\u0301"
        self.assertEqual(
            self.native.tokenize_str(text),
            self.mixed.tokenize_bytes(self.permutation.apply(text.encode())),
        )

    def test_service_binding_rejects_backend_and_profile_mismatch(self):
        from mixed_tokenizer.scheme31_guidance import prepare_guidance_config

        options = SimpleNamespace(
            disable_any_whitespace=False, disable_additional_properties=False
        )
        config = prepare_guidance_config(self.runtime, options)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "guidance.json"
            with patch.dict(os.environ, {"MIXED_SCHEME31_REGISTRY": str(path)}):
                path.write_text(json.dumps(config))
                validate_guidance_environment_binding(
                    self.runtime, self.runtime.model_vocab_size
                )
                path.write_text(json.dumps(config | {"backend": "xgrammar"}))
                with self.assertRaises(ValueError):
                    validate_guidance_environment_binding(
                        self.runtime, self.runtime.model_vocab_size
                    )
                path.write_text(json.dumps(config | {"artifact_digest": "0" * 64}))
                with self.assertRaisesRegex(ValueError, "differs"):
                    validate_guidance_environment_binding(
                        self.runtime, self.runtime.model_vocab_size
                    )
                # Standalone construction deliberately does not bind service env.
                self.assertEqual(
                    build_guidance_tokenizer(
                        self.runtime, self.runtime.model_vocab_size
                    ).vocab_size,
                    self.runtime.model_vocab_size,
                )


class GuidanceThinkingManagerTests(unittest.TestCase):
    """Reuse the native Qwen ID-gate fixture with the actual Guidance matcher."""

    @classmethod
    def setUpClass(cls):
        # This existing fixture supplies real bound MixedQwenReasoningParser
        # state and the real StructuredOutputManager; no gate is mocked.
        from test_scheme31_reasoning import ReasoningTests

        ReasoningTests.setUpClass()
        cls.fixture = ReasoningTests(methodName="runTest")

    def manager_request(self, enable=False):
        manager, request = self.fixture.manager_request(enable=enable)
        words = (
            {i: bytes([i]) for i in range(256)}
            | {tid: text.encode() for text, tid in self.fixture.markers.items()}
            | {262: b"<eos>"}
        )
        runtime = SimpleNamespace(
            model_vocab_size=263,
            vocab_bytes=words,
            control_ids={"tokenizer_eos": [262], "generation_bos": [260]},
            special_ids=set(range(256, 263)),
            added_ids=set(range(256, 263)),
            encode_segment=lambda data: list(data),
        )
        manager.backend = backend(runtime)
        request.structured_output_request.grammar = manager.backend.compile_grammar(
            StructuredOutputOptions.REGEX, "g"
        )
        return manager, request

    def test_thinking_skips_schema_then_body_and_speculative_masks_match(self):
        manager, request = self.manager_request()
        initial = self.fixture.masks(manager, request)
        self.assertTrue(np.all(initial == -1))
        drafts = [120, 257, 103]
        self.assertEqual(manager.validate_tokens(request, drafts), drafts)
        masks = self.fixture.masks(manager, request, drafts)
        self.assertEqual(masks.shape[0], 4)
        self.assertTrue(np.all(masks[:2] == -1))
        self.assertFalse(np.all(masks[2] == -1))
        np.testing.assert_array_equal(self.fixture.masks(manager, request), initial)
        request.append_output_token_ids(drafts)
        self.assertTrue(manager.accept_tokens(request, drafts))
        self.assertTrue(request.structured_output_request.reasoning_ended)
        self.assertTrue(
            request.structured_output_request.grammar.ll_matcher.is_stopped()
        )

    def test_enable_in_reasoning_or_absent_parser_enforces_schema_from_start(self):
        manager, request = self.manager_request(enable=True)
        self.assertEqual(
            manager._get_constraint_bounds(request, [120, 257, 103]), (0, 0)
        )
        self.assertEqual(manager.validate_tokens(request, [120, 257, 103]), [])
        manager.enable_in_reasoning = False
        manager.reasoner_cls = None
        self.assertEqual(manager._get_constraint_bounds(request, ()), (0, 0))


if __name__ == "__main__":
    unittest.main()

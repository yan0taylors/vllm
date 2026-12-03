"""Canonical forcing regression against native HF and LLTokenizer APIs.

The original tokenizer and pi exist only in this test's trusted setup. Runtime
checks instantiate solely from the mixed artifact and exported document. These
checks repair canonical tokenization, not every Guidance grammar semantic.
"""

from __future__ import annotations

import copy
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import llguidance
import llguidance.hf
from tokenizers import Regex, normalizers, pre_tokenizers, processors
from transformers import AutoTokenizer

from paths import WORKSPACE

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_guidance_runtime import build_guidance_tokenizer
from mixed_tokenizer.scheme31_guidance_tokenization import (
    TOKENIZATION_ENV,
    GuidanceTokenization,
    _backend_text_oracle,
    _digest,
    _native_unicode_tables,
    _translate_split_pattern,
    build_guidance_tokenization,
)


class CanonicalGuidanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prototype = Path(__file__).resolve().parents[1]
        bundle = prototype / "artifacts/t05f-review/base/tokenizer-build"
        cls.source = WORKSPACE / "report/work/obfuscated_s1/evidence"
        cls.runtime = MixedTokenizer.from_file(bundle / "runtime/mixed_tokenizer.json")
        cls.permutation = load_trusted_mapping(
            bundle / "trusted/byte_permutation.json",
            profile_id=cls.runtime.profile_id,
            artifact_digest=cls.runtime.artifact_digest,
            permutation_commitment=cls.runtime.permutation_commitment,
        )
        cls.document = build_guidance_tokenization(
            cls.source, cls.runtime, cls.permutation
        )
        cls.callback = GuidanceTokenization(cls.document, cls.runtime)
        cls.hf = AutoTokenizer.from_pretrained(cls.source, local_files_only=True)
        cls.native = llguidance.hf.from_tokenizer(
            cls.hf, n_vocab=cls.runtime.model_vocab_size
        )
        cls.mixed = build_guidance_tokenizer(
            cls.runtime, cls.runtime.model_vocab_size, cls.document
        )

    def mapped(self, text):
        return self.permutation.apply(text.encode()).decode()

    def assert_tokenization(self, text):
        expected = self.hf.encode(text, add_special_tokens=False)
        self.assertEqual(self.native.tokenize_str(text), expected)
        self.assertEqual(self.callback(self.mapped(text)), expected)
        self.assertEqual(self.mixed.tokenize_str(self.mapped(text)), expected)

    def test_spaces_contractions_added_tokens_and_boundaries_keep_ids(self):
        for text in (
            "",
            "  hello",
            "    def fn",
            "\t  def fn():\r\n  pass\n",
            "hello\n\n ",
            "I'm I'M we've WE'VE we'll we're she'd he'd it'ſ",
            "a'b'v'z",
            "123456789",
            "<think>abc</think>",
            "x<|im_start|>assistant\n中文<|im_end|>y",
            '<tool_call>{"name":"run"}</tool_call>',
            "<|endoftext|><think></think>",
            " cafe\u0301 工具测试",
            "a\u0345\u0301",
            "\u1100\u1161\u11a8",
            "😀\u200d🧑",
        ):
            with self.subTest(text=text):
                self.assert_tokenization(text)

    def test_seeded_random_unicode_and_combining_sequences_keep_ids(self):
        rng = random.Random(310176)
        marks = list(_native_unicode_tables()[1])
        for index in range(120):
            points = [rng.randrange(0x110000) for _ in range(rng.randrange(1, 18))]
            text = "".join(chr(p) for p in points if not 0xD800 <= p <= 0xDFFF)
            if index % 2:
                text = "  a" + text + "".join(chr(rng.choice(marks)) for _ in range(4))
            if index % 5 == 0:
                text += "<think>x</think>"
            with self.subTest(index=index):
                self.assert_tokenization(text)

    def test_every_native_decomposition_and_composition_in_mixed_coordinates(self):
        nfc = _backend_text_oracle("NFC")
        decomposition, marks, _composition = _native_unicode_tables()
        for point, expanded in decomposition.items():
            for text in (chr(point), "".join(map(chr, expanded))):
                self.assertEqual(
                    self.callback.normalize(self.mapped(text)),
                    self.mapped(nfc(text)),
                    point,
                )
        rng = random.Random(134)
        values = list(marks)
        for _ in range(500):
            text = "a" + "".join(chr(rng.choice(values)) for _ in range(6))
            self.assertEqual(
                self.callback.normalize(self.mapped(text)),
                self.mapped(nfc(text)),
            )

    def test_native_default_forcing_masks_and_committed_paths_match(self):
        for text in (
            "  hello",
            "    def fn",
            "工具测试",
            "<think>abc</think>",
            "café",
            "a\u0345\u0301",
        ):
            grammars = [
                "start: " + json.dumps(value, ensure_ascii=False)
                for value in (text, self.mapped(text))
            ]
            left, right = [
                llguidance.LLMatcher(tokenizer, grammar)
                for tokenizer, grammar in zip((self.native, self.mixed), grammars)
            ]
            # Walk the native allowed ID path, not a guessed canonical spelling;
            # grammar literals may themselves be non-NFC.
            with self.subTest(text=text):
                for _ in range(80):
                    a, b = left.compute_bitmask(), right.compute_bitmask()
                    self.assertEqual(a, b)
                    # Native error prose contains original/mixed token bytes;
                    # compare error outcome, not plaintext diagnostic spelling.
                    self.assertEqual(bool(left.get_error()), bool(right.get_error()))
                    self.assertEqual(left.is_stopped(), right.is_stopped())
                    if left.is_stopped():
                        break
                    allowed = [
                        i
                        for i in range(self.runtime.model_vocab_size)
                        if a[i // 8] & (1 << (i % 8))
                    ]
                    self.assertTrue(allowed)
                    token_id = allowed[0]
                    self.assertEqual(
                        left.consume_token(token_id), right.consume_token(token_id)
                    )
                else:
                    self.fail("finite literal failed to finish")

    def test_invalid_utf8_uses_the_same_native_greedy_fallback(self):
        cases = [bytes([i]) for i in range(0x80, 256)]
        cases += [
            b"a\xe4\xb8",
            b"\xff\x00\xc0\xaf",
            b"\xed\xa0\x80",
            b"g\xf0\x9f\x98",
            b"\x80 hello\x81",
        ]
        for data in cases:
            with self.subTest(data=data.hex()):
                self.assertEqual(
                    self.native.tokenize_bytes(data),
                    self.mixed.tokenize_bytes(self.permutation.apply(data)),
                )

    def test_identity_normalizer_and_unsupported_deployment_forms(self):
        native = AutoTokenizer.from_pretrained(self.source, local_files_only=True)
        native.backend_tokenizer.normalizer = None
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=native):
            document = build_guidance_tokenization(
                self.source, self.runtime, self.permutation
            )
        callback = GuidanceTokenization(document, self.runtime)
        self.assertEqual(document["normalizer"], {"kind": "identity"})
        for text in ("cafe\u0301", "  hello", "<think>工具</think>"):
            self.assertEqual(
                callback(self.mapped(text)),
                native.encode(text, add_special_tokens=False),
            )
        native.backend_tokenizer.normalizer = normalizers.NFKC()
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=native):
            with self.assertRaisesRegex(ValueError, "only NFC"):
                build_guidance_tokenization(self.source, self.runtime, self.permutation)

    def test_scoped_casefold_and_native_split_flags_keep_canonical_ids(self):
        """Use real LLTokenizer and all Qwen IDs as a canonical callback oracle.

        Only the trusted fixture's preprocessing is replaced, so the ranked
        vocabulary/weights are not fabricated to force a passing comparison.
        The final model-specific integration suite separately uses each model's
        own complete vocabulary and actual declared preprocessing.
        """
        patterns = (
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            r"(?i:k(?-i:g)|[s])|[^k]+",
        )
        for pattern, behavior, invert in (
            (patterns[0], "isolated", False),
            (patterns[1], "removed", True),
            (patterns[2], "isolated", False),
            (r"[\p{L}&&[^\p{Han}]]+|\p{Han}+", "removed", True),
        ):
            native = AutoTokenizer.from_pretrained(self.source, local_files_only=True)
            native.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
                [
                    pre_tokenizers.Split(
                        Regex(pattern), behavior=behavior, invert=invert
                    ),
                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
                ]
            )
            with patch(
                "transformers.AutoTokenizer.from_pretrained", return_value=native
            ):
                document = build_guidance_tokenization(
                    self.source, self.runtime, self.permutation
                )
            callback = GuidanceTokenization(document, self.runtime)
            reference = llguidance.hf.from_tokenizer(
                native, n_vocab=self.runtime.model_vocab_size
            )
            for text in (
                "I'm I'M we'll WE'LL it'ſ he's HE'S",
                "  Kg Kg kg KG kG ſ s S",
                "中文MixedCase日本語 123456789",
                "  cafe\u0301 café\n\n//  ",
                "<think>中文\n\n  hello</think>",
                "αΑ σΣς\tГгKKk",
            ):
                with self.subTest(
                    pattern=pattern, behavior=behavior, invert=invert, text=text
                ):
                    self.assertEqual(
                        callback(self.mapped(text)), reference.tokenize_str(text)
                    )

    def test_identity_postprocessor_retains_native_ids_and_rejects_insertions(self):
        native = AutoTokenizer.from_pretrained(self.source, local_files_only=True)
        for pair in ("$A:0 $B:0", "$A:0 $B:1"):
            native.backend_tokenizer.post_processor = processors.TemplateProcessing(
                single="$A:0", pair=pair, special_tokens=[]
            )
            with patch(
                "transformers.AutoTokenizer.from_pretrained", return_value=native
            ):
                document = build_guidance_tokenization(
                    self.source, self.runtime, self.permutation
                )
            callback = GuidanceTokenization(document, self.runtime)
            reference = llguidance.hf.from_tokenizer(
                native, n_vocab=self.runtime.model_vocab_size
            )
            for text in ("  hello", "中文测试", "cafe\u0301", "<think>工具</think>"):
                with self.subTest(pair=pair, text=text):
                    self.assertEqual(
                        callback(self.mapped(text)), reference.tokenize_str(text)
                    )
        # A declared inserted ID is an actual tokenizer operation; it cannot be
        # silently dropped just because this fixture can disable special tokens.
        native.backend_tokenizer.post_processor = processors.TemplateProcessing(
            single="<|im_start|> $A",
            pair="$A $B",
            special_tokens=[("<|im_start|>", 248068)],
        )
        with (
            patch("transformers.AutoTokenizer.from_pretrained", return_value=native),
            self.assertRaisesRegex(ValueError, "ID-preserving"),
        ):
            build_guidance_tokenization(self.source, self.runtime, self.permutation)

    def test_all_native_split_behaviors_and_invert_are_retained(self):
        for behavior in (
            "removed",
            "isolated",
            "merged_with_previous",
            "merged_with_next",
            "contiguous",
        ):
            for invert in (False, True):
                native = AutoTokenizer.from_pretrained(
                    self.source, local_files_only=True
                )
                native.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
                    [
                        pre_tokenizers.Split(
                            Regex(r"(?i:k)|[a-z]+"), behavior=behavior, invert=invert
                        ),
                        pre_tokenizers.ByteLevel(
                            add_prefix_space=False, use_regex=False
                        ),
                    ]
                )
                with patch(
                    "transformers.AutoTokenizer.from_pretrained", return_value=native
                ):
                    document = build_guidance_tokenization(
                        self.source, self.runtime, self.permutation
                    )
                callback = GuidanceTokenization(document, self.runtime)
                reference = llguidance.hf.from_tokenizer(
                    native, n_vocab=self.runtime.model_vocab_size
                )
                for text in ("12kg!! K3xyz K中文", "kKK!kg123abc", "cafe\u0301"):
                    with self.subTest(behavior=behavior, invert=invert, text=text):
                        self.assertEqual(
                            callback(self.mapped(text)), reference.tokenize_str(text)
                        )

    def test_inline_flags_scope_uses_original_native_predicates(self):
        calls = []

        def oracle(expression):
            calls.append(expression)
            return (ord("k"), ord("K"), 0x212A)

        with patch(
            "mixed_tokenizer.scheme31_guidance_tokenization._native_atom_points",
            side_effect=oracle,
        ):
            transformed = _translate_split_pattern(
                r"(?i:k(?-i:q))q(?i)k(?-i)q", lambda point: point
            )
        self.assertEqual(calls, [r"(?i:\u006b)", r"(?i:\u006b)"])
        self.assertNotIn("(?i", transformed)
        self.assertNotIn("(?-i", transformed)
        self.assertEqual(transformed.count(r"\u0071"), 3)
        with patch(
            "mixed_tokenizer.scheme31_guidance_tokenization._native_atom_points",
            side_effect=oracle,
        ):
            _translate_split_pattern(r"(?i:[^k])", lambda point: point)
        self.assertEqual(calls[-1], r"(?i:[^k])")

    def test_legacy_isolated_documents_keep_their_previous_interpretation(self):
        legacy = copy.deepcopy(self.document)
        operations = legacy["pretokenizer"].pop("operations")
        legacy["pretokenizer"] = {
            "kind": "native-split-sequence-bytelevel",
            "patterns": [entry["pattern"] for entry in operations],
        }
        legacy["sha256"] = _digest(legacy)
        callback = GuidanceTokenization(legacy, self.runtime)
        for text in ("I'm 中文", "  cafe\u0301", "<think>ok</think>"):
            self.assertEqual(
                callback(self.mapped(text)), self.native.tokenize_str(text)
            )

    def test_binding_digest_and_cloud_loading_without_private_permutation(self):
        for key in (
            "profile_id",
            "artifact_digest",
            "permutation_commitment",
            "source_tokenizer_sha256",
        ):
            wrong = copy.deepcopy(self.document)
            wrong[key] = "wrong"
            wrong["sha256"] = _digest(wrong)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "binding"):
                GuidanceTokenization(wrong, self.runtime)
        broken = copy.deepcopy(self.document)
        broken["normalizer"]["composition"].pop()
        with self.assertRaisesRegex(ValueError, "binding"):
            GuidanceTokenization(broken, self.runtime)
        self.assertNotIn("table_base64", self.document)
        self.assertNotIn("inverse", self.document)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "guidance-tokenization.json"
            path.write_bytes(canonical_json(self.document))
            with (
                patch.dict(os.environ, {TOKENIZATION_ENV: str(path)}),
                patch(
                    "mixed_tokenizer.scheme31_guidance_tokenization.build_guidance_tokenization",
                    side_effect=AssertionError("cloud attempted trusted export"),
                ),
            ):
                tokenizer = build_guidance_tokenizer(
                    self.runtime, self.runtime.model_vocab_size
                )
                self.assertEqual(
                    tokenizer.tokenize_str(self.mapped("  hello")),
                    self.native.tokenize_str("  hello"),
                )


if __name__ == "__main__":
    unittest.main()

"""Native Unicode table and full-vocabulary mask regressions.

Native llguidance remains the semantic oracle, including rejected syntax.
These finite tests do not assert equivalence for every regex accepted by Rust.
"""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import llguidance
import llguidance.hf
from test_scheme31_guidance_frontend import mapping

from paths import WORKSPACE
from transformers import AutoTokenizer

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_frontend import map_text
from mixed_tokenizer.scheme31_guidance_debug import compare_guidance_masks
from mixed_tokenizer.scheme31_guidance_frontend import rewrite_guidance_constraint
from mixed_tokenizer.scheme31_guidance_runtime import build_guidance_tokenizer
from mixed_tokenizer.scheme31_guidance_unicode import (
    RULES_PATH,
    RULES_SHA256,
    SCALARS,
    difference,
    intersect,
    load_unicode_rules,
    rewrite_unicode_regex,
    union,
)


class UnicodeRulesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules, cls.pi = load_unicode_rules(), mapping()

    def native_accepts(self, pattern, text):
        grammar = llguidance.grammar_from("regex", pattern)
        self.assertFalse(llguidance.LLMatcher.validate_grammar(grammar))
        matcher = llguidance.LLMatcher(llguidance.LLTokenizer("byte"), grammar)
        return matcher.consume_tokens(list(text.encode())) and matcher.is_accepting()

    def test_offline_data_has_exact_lockfile_identity_and_known_orbits(self):
        self.assertEqual(
            hashlib.sha256(RULES_PATH.read_bytes()).hexdigest(), RULES_SHA256
        )
        self.assertEqual(self.rules.document["unicode_version"], "16.0.0")
        self.assertEqual(set(self.rules.folds[ord("k")]), {ord("K"), ord("K")})
        self.assertEqual(set(self.rules.folds[ord("s")]), {ord("S"), ord("ſ")})
        self.assertEqual(len(self.rules.tables["script"]), 170)

    def test_range_algebra_complements_keep_surrogates_excluded(self):
        self.assertEqual(intersect(((1, 5),), ((3, 9),)), ((3, 5),))
        self.assertEqual(difference(((1, 9),), ((3, 5),)), ((1, 2), (6, 9)))
        self.assertEqual(union(((1, 3),), ((4, 6),)), ((1, 6),))
        self.assertEqual(
            intersect(difference(SCALARS, ((0, 127),)), ((0xD800, 0xDFFF),)), ()
        )
        for family in self.rules.tables.values():
            for ranges in family.values():
                self.assertEqual(intersect(ranges, ((0xD800, 0xDFFF),)), ())

    def test_property_aliases_and_native_unicode_age_semantics(self):
        for left, right in [
            ("L", "Letter"),
            ("sc=Grek", "Greek"),
            ("Is_Greek", "Script:Greek"),
            ("gc=Lu", "Uppercase_Letter"),
            ("scx=Hani", "Script_Extensions=Han"),
        ]:
            self.assertEqual(self.rules.property(left), self.rules.property(right))
        self.assertTrue(intersect(self.rules.property("age=1.1"), ((65, 65),)))
        self.assertEqual(self.rules.property("gc=Any"), SCALARS)

    def test_native_language_matches_for_properties_orbits_and_set_operations(self):
        cases = [
            (r"\w+", ["code中文", "é", "!", "K", "１２"]),
            (r"\d+", ["12", "１２", "١٢", "中文"]),
            (r"\s+", [" ", "\u00a0", "\u3000", "x"]),
            (r"\p{Greek}+", ["αβ", "Α", "中", "a"]),
            (r"\p{gc=Lu}", ["A", "É", "Α", "a"]),
            (r"\p{Age=1.1}", ["A", "中", "\ue000", "\U00011380"]),
            (r"\p{Any}", ["A", "中", "\ue000", "\U0010ffff"]),
            (r"(?i)k", ["k", "K", "K", "q", "中"]),
            (r"(?i)s", ["s", "S", "ſ", "k"]),
            (r"(?i)[^k]", ["k", "K", "K", "q", "中"]),
            (r"(?i)[a-z&&[^ks]]", ["a", "K", "K", "ſ", "z"]),
            (r"[\p{Greek}--\p{Lu}]", ["α", "Α", "β", "中"]),
            (r"[a-z~~g-p]", ["a", "g", "p", "q", "中"]),
            (r"(?i:\p{gc!=Lu})", ["k", "K", "中", "1"]),
            (r"[[:alpha:]--[k]]", ["k", "K", "q", "中"]),
            (r"(?-u:\w+)", ["git", "中文", "é", "_"]),
            ("(?x: k s )", ["ks", "k s", "qs"]),
            ("(?x:k\u00a0s)", ["ks", "k\u00a0s"]),
            (r"(?i:k)(?-i:s)", ["Ks", "Ks", "KS"]),
            (r"(?s:.)", ["\n", "中", "a"]),
        ]
        for original, values in cases:
            transformed = rewrite_unicode_regex(original, self.pi)
            for value in values:
                with self.subTest(regex=original, value=value):
                    self.assertEqual(
                        self.native_accepts(original, value),
                        self.native_accepts(transformed, map_text(value, self.pi)),
                    )

    def test_native_rejected_boundaries_and_invalid_bytes_are_not_input_gates(self):
        for original in [
            r"\bword\b",
            r"\Bword",
            r"(?-u:\xFF)",
            r"(?-u:\x80)",
            r"(?-u:\W)",
            r"[",
            r"(?=foo)",
            "(?x: k # comment\n s )",
            r"\p{^Lu}",
        ]:
            transformed = rewrite_guidance_constraint("regex", original, self.pi)
            self.assertTrue(
                llguidance.LLMatcher.validate_grammar(
                    llguidance.grammar_from("regex", original)
                )
            )
            self.assertTrue(
                llguidance.LLMatcher.validate_grammar(
                    llguidance.grammar_from("regex", transformed)
                )
            )

    def test_json_ascii_shorthands_differ_from_standalone_unicode(self):
        source = r"\w+"
        standalone = rewrite_unicode_regex(source, self.pi)
        json_pattern = rewrite_unicode_regex(source, self.pi, json_pattern=True)
        self.assertTrue(self.native_accepts(standalone, map_text("中文", self.pi)))
        self.assertFalse(self.native_accepts(json_pattern, map_text("中文", self.pi)))

    def test_lark_suffix_casefold_resolves_before_mapping(self):
        for source in ["start: /k/i", 'start: "k"i', "start: /[a-z&&[^k]]/i"]:
            transformed = rewrite_guidance_constraint("grammar", source, self.pi)
            self.assertFalse(
                llguidance.LLMatcher.validate_grammar(
                    llguidance.grammar_from("grammar", transformed)
                )
            )


class FullVocabularyUnicodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        runtime = (
            root
            / "artifacts/t05f-review/base/tokenizer-build/runtime/mixed_tokenizer.json"
        )
        source = WORKSPACE / "report/work/obfuscated_s1/evidence"
        if not runtime.exists() or not (source / "tokenizer.json").exists():
            raise unittest.SkipTest("complete Qwen vocabulary fixture is unavailable")
        cls.runtime = MixedTokenizer.from_file(runtime)
        cls.pi = load_trusted_mapping(
            root
            / "artifacts/t05f-review/base/tokenizer-build/trusted/byte_permutation.json",
            profile_id=cls.runtime.profile_id,
            artifact_digest=cls.runtime.artifact_digest,
            permutation_commitment=cls.runtime.permutation_commitment,
        )
        cls.hf = AutoTokenizer.from_pretrained(
            source, local_files_only=True, trust_remote_code=False
        )
        cls.a = llguidance.hf.from_tokenizer(cls.hf, cls.runtime.model_vocab_size)
        cls.b = build_guidance_tokenizer(cls.runtime, cls.runtime.model_vocab_size)

    def test_actual_full_masks_cover_classes_casefold_flags_and_native_rejections(self):
        cases = [
            ("regex", r"\w+", ["中文git", "!"]),
            ("regex", r"\d+", ["１２", "1", "x"]),
            ("regex", r"\s+", ["\u00a0", "\u3000", "x"]),
            ("regex", r"\p{Greek}+", ["αβ", "Α", "x"]),
            ("regex", r"\p{L}+", ["中文é", "x", "1"]),
            ("regex", r"(?i)k", ["k", "K", "K", "q"]),
            ("regex", r"(?i)s", ["s", "S", "ſ", "q"]),
            ("regex", r"(?i)é", ["É", "é", "q"]),
            ("regex", r"(?i)[a-z&&[^ks]]", ["g", "K", "K", "ſ"]),
            ("regex", r"[\p{Greek}--\p{Lu}]+", ["αβ", "Α", "中"]),
            ("regex", r"[^\p{Greek}]+", ["中文", "α", "!"]),
            ("regex", r"[[:alpha:]~~[g-q]]+", ["abc", "g", "中"]),
            ("regex", r"(?-u:\w+)", ["git", "中"]),
            ("grammar", "start: /k/i", ["k", "K", "K"]),
            ("grammar", 'start: "s"i', ["s", "S", "ſ"]),
            ("json", {"type": "string", "pattern": r"^\w+$"}, ['"git"', '"中文"']),
            ("json", {"type": "string", "pattern": r"^\s+$"}, ['"\u00a0"', '"x"']),
            ("json", {"type": "string", "pattern": r"^(?i:k)$"}, ['"k"', '"K"', '"K"']),
        ]
        for kind, spec, values in cases:
            with self.subTest(kind=kind, spec=spec):
                transformed = rewrite_guidance_constraint(kind, spec, self.pi)
                original = llguidance.grammar_from(kind, spec)
                rewritten = llguidance.grammar_from(kind, transformed)
                paths = [
                    self.hf.encode(value, add_special_tokens=False) + [self.a.eos_token]
                    for value in values
                ]
                result = compare_guidance_masks(
                    self.a, self.b, original, rewritten, paths
                )
                self.assertEqual(
                    result["status"],
                    "PASS_SAMPLED",
                    json.dumps(result, ensure_ascii=False),
                )


if __name__ == "__main__":
    unittest.main()

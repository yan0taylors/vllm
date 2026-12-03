"""134-byte semantic frontend regressions; product admission is tested separately."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import xgrammar as xgr
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_profiles import (
    EXTENDED_POLICY,
    generate_restricted_mapping,
    groups_for_policy,
    validate_restricted_mapping,
)
from mixed_tokenizer.scheme31_schema import UnsupportedConstraint, rewrite_constraint

CORPUS = Path(__file__).parent / "data/scheme31_extended_cases.json"
# Independent policy oracle: do not derive expected movable letters from code.
ASCII_GROUPS = (b"gijkoqvx", b"GIJKOQVX", b"!&", b"()", b"<>", b"^`")
HIGH_GROUPS = (
    bytes(range(0x80, 0x90)),
    bytes(range(0x90, 0xA0)),
    bytes(range(0xA0, 0xB8)),
    bytes(range(0xB8, 0xC0)),
    bytes(range(0xC2, 0xE0)),
    bytes(range(0xE5, 0xEA)),
    bytes((0xE1, 0xE2, 0xE3, 0xEA, 0xEB, 0xEC, 0xEE, 0xEF)),
    bytes((0xF1, 0xF2, 0xF3)),
)


def permutation134() -> BytePermutation:
    table = bytearray(range(256))
    for group in ASCII_GROUPS + HIGH_GROUPS:
        for old, new in zip(group, group[1:] + group[:1]):
            table[old] = new
    return BytePermutation(bytes(table))


class ExtendedProfileTests(unittest.TestCase):
    def test_exact_134_groups_and_ascii_case_folding(self):
        self.assertEqual(EXTENDED_POLICY, "jf_casefold_cjk134")
        self.assertEqual(groups_for_policy(EXTENDED_POLICY), ASCII_GROUPS + HIGH_GROUPS)
        self.assertEqual(len(b"".join(ASCII_GROUPS + HIGH_GROUPS)), 134)
        permutation = permutation134()
        validate_restricted_mapping(permutation, EXTENDED_POLICY)
        validate_restricted_mapping(permutation, "jf_cjk")
        for byte in range(128):
            for operation in (str.lower, str.upper):
                self.assertEqual(
                    chr(permutation.table[ord(operation(chr(byte)))]),
                    operation(chr(permutation.table[byte])),
                )
        self.assertEqual(permutation.table[ord("=")], ord("="))

    def test_independent_uppercase_shuffle_is_rejected(self):
        table = bytearray(permutation134().table)
        table[ord("G")], table[ord("I")] = table[ord("I")], table[ord("G")]
        # Still a valid old JF map, but it breaks the new implicit case operator.
        validate_restricted_mapping(BytePermutation(bytes(table)), "jf_cjk")
        with self.assertRaisesRegex(ValueError, "case folding"):
            validate_restricted_mapping(BytePermutation(bytes(table)), EXTENDED_POLICY)

    def test_generator_draws_letter_permutation_once(self):
        with patch(
            "mixed_tokenizer.scheme31_profiles.secrets.randbelow",
            side_effect=lambda n: n - 1,
        ) as draw:
            identity = generate_restricted_mapping(EXTENDED_POLICY)
        self.assertEqual(identity.table, bytes(range(256)))
        groups_drawn = (ASCII_GROUPS[0],) + ASCII_GROUPS[2:] + HIGH_GROUPS
        self.assertEqual(
            [c.args[0] for c in draw.call_args_list],
            [n for group in groups_drawn for n in range(len(group), 1, -1)],
        )
        for _ in range(16):
            validate_restricted_mapping(
                generate_restricted_mapping(EXTENDED_POLICY), EXTENDED_POLICY
            )


class ExtendedFrontendTests(unittest.TestCase):
    def setUp(self):
        self.permutation = permutation134()

    def rewrite(self, kind, value):
        return rewrite_constraint(kind, value, self.permutation, policy=EXTENDED_POLICY)

    def mapped(self, text):
        return bytes(self.permutation.table[b] for b in text.encode()).decode()

    def test_all_160_recorded_requests_rewrite_without_mutating_A(self):
        cases = json.loads(CORPUS.read_text())
        self.assertEqual(len(cases), 160)
        self.assertEqual(len({c["category"] for c in cases}), 32)
        for case in cases:
            with self.subTest(case=case["id"]):
                kind, value = next(iter(case["request"].items()))
                original = copy.deepcopy(value)
                rewritten = self.rewrite(kind, value)
                self.assertEqual(value, original)
                self.assertIsInstance(rewritten, type(value))

    def test_chinese_regex_literals_preserve_native_rule_shape(self):
        schema = {"type": "string", "pattern": "^(新增|修复)(测试|文档)$"}
        mixed = self.rewrite("json", schema)
        self.assertNotIn("\\u", mixed["pattern"])
        self.assertEqual(
            mixed["pattern"],
            "^("
            + self.mapped("新增")
            + "|"
            + self.mapped("修复")
            + ")("
            + self.mapped("测试")
            + "|"
            + self.mapped("文档")
            + ")$",
        )
        vocab = xgr.TokenizerInfo(
            [b'"', b"a", b"<eos>"], vocab_type=xgr.VocabType.RAW, stop_token_ids=[2]
        )
        compiler = xgr.GrammarCompiler(vocab, cache_enabled=False, max_threads=1)
        original = compiler.compile_json_schema(json.dumps(schema, ensure_ascii=False))
        obfuscated = compiler.compile_json_schema(json.dumps(mixed, ensure_ascii=False))
        self.assertEqual(
            len(json.loads(original.serialize_json())["grammar"]["rules"]), 3
        )
        self.assertEqual(
            len(json.loads(obfuscated.serialize_json())["grammar"]["rules"]), 3
        )
        for text in ('"新增测试"', '"新增文档"', '"修复测试"', '"修复文档"'):
            left, right = xgr.GrammarMatcher(original), xgr.GrammarMatcher(obfuscated)
            self.assertTrue(left.accept_string(text))
            self.assertTrue(right.accept_string(self.mapped(text)))
            self.assertTrue(left.is_completed() and right.is_completed())

    def test_schema_composition_references_annotations_are_preserved(self):
        schema = {
            "$defs": {"good": {"const": "good"}},
            "title": "private metadata",
            "oneOf": [{"type": ["string", "null"]}, {"$ref": "#/$defs/good"}],
        }
        mixed = self.rewrite("json", schema)
        self.assertEqual(list(mixed), list(schema))
        self.assertEqual(mixed["title"], schema["title"])
        self.assertEqual(mixed["oneOf"], schema["oneOf"])
        self.assertEqual(list(mixed["$defs"]), ["good"])
        self.assertEqual(mixed["$defs"]["good"]["const"], self.mapped("good"))
        ref = {"properties": {"good": {"type": "string"}}, "$ref": "#/properties/good"}
        self.assertEqual(
            self.rewrite("json", ref)["$ref"], "#/properties/" + self.mapped("good")
        )
        self.assertEqual(self.rewrite("json", {"$ref": "#"}), {"$ref": "#"})

    def test_regex_frontends_keep_distinct_whitespace_semantics(self):
        standalone = self.rewrite("regex", r"\s")
        inside_json = self.rewrite("json", {"type": "string", "pattern": r"\s"})[
            "pattern"
        ]
        # NBSP belongs only to RegexToEBNF's standalone shorthand. Its mapped
        # codepoint may differ, so verify the native accepted language directly.
        compiler = xgr.GrammarCompiler(
            xgr.TokenizerInfo(
                [b" ", b"x", b"<eos>"], vocab_type=xgr.VocabType.RAW, stop_token_ids=[2]
            ),
            cache_enabled=False,
            max_threads=1,
        )
        a = compiler.compile_regex(standalone)
        b = compiler.compile_json_schema(
            json.dumps({"type": "string", "pattern": inside_json})
        )
        mapped_nbsp = self.mapped("\u00a0")
        self.assertTrue(xgr.GrammarMatcher(a).accept_string(mapped_nbsp))
        self.assertFalse(xgr.GrammarMatcher(b).accept_string('"' + mapped_nbsp + '"'))

    def test_casefold_flags_explicit_IDs_and_macro_controls(self):
        grammar = 'root ::= Token(15, 16) Regex("g", flags="i", json_string=false)'
        transformed = self.rewrite("grammar", grammar)
        self.assertIn("Token(15, 16)", transformed)
        self.assertIn('flags="i", json_string=false', transformed)
        self.assertIn(r"\\x69", transformed)
        self.assertEqual(self.rewrite("grammar", 'start: "g"i'), 'start: "i"i')

    def test_structural_tags_map_delimiters_and_preserve_envelopes(self):
        value = {
            "type": "structural_tag",
            "format": {
                "type": "tag",
                "begin": "<g>",
                "content": {"type": "json_schema", "json_schema": {"const": "g"}},
                "end": "</g>",
            },
        }
        mixed = self.rewrite("structural_tag", value)
        self.assertEqual(mixed["format"]["begin"], self.mapped("<g>"))
        self.assertEqual(
            mixed["format"]["content"]["json_schema"]["const"], self.mapped("g")
        )
        self.assertEqual(
            json.loads(self.rewrite("structural_tag", json.dumps(value))), mixed
        )

    def test_unknown_semantics_and_payloads_are_rejected_without_echo(self):
        secret = "never-log-this-schema"
        cases = [
            ("json", {"$ref": "https://example.invalid/" + secret}),
            ("json", {"$ref": "#/$defs/a~1b", "$defs": {"a/b": {"const": secret}}}),
            ("json", {"$dynamicRef": "#" + secret}),
            ("json", {secret: "value"}),
            ("json", {"type": "string", "pattern": secret, "minLength": 2}),
            ("regex", "(?=" + secret + ")"),
            ("grammar", 'root ::= UnknownMacro("' + secret + '")'),
            ("grammar", "%import common." + secret + '\nstart: "a"'),
            ("structural_tag", {"type": "structural_tag", "format": {"type": secret}}),
        ]
        for kind, value in cases:
            with (
                self.subTest(kind=kind),
                self.assertRaises(UnsupportedConstraint) as caught,
            ):
                self.rewrite(kind, value)
            self.assertNotIn(secret, str(caught.exception))

    def test_resource_limits_and_duplicate_JSON_keys_fail_closed(self):
        nested = {"type": "string"}
        for _ in range(70):
            nested = {"items": nested}
        for kind, value in [
            ("json", nested),
            ("regex", "a" * 65_537),
            ("regex", "a{100001}"),
            ("regex", "(" * 70 + "a" + ")" * 70),
            ("regex", r"[\u0000-\u{10ffff}]"),
            ("json", '{"type":"string","type":"integer"}'),
            ("json", '{"const":NaN}'),
        ]:
            with self.subTest(kind=kind), self.assertRaises(UnsupportedConstraint):
                self.rewrite(kind, value)

    def test_old_profiles_keep_their_existing_rejection_contract(self):
        for kind, value in [
            ("grammar", 'root ::= "g"'),
            ("json", {}),
            ("json", {"type": ["string", "null"]}),
        ]:
            with self.subTest(kind=kind), self.assertRaises(UnsupportedConstraint):
                rewrite_constraint(kind, value, self.permutation, policy="jf_cjk")


if __name__ == "__main__":
    unittest.main()

"""Schema/regex semantic oracles; these do not substitute for compiled-mask proof."""

from __future__ import annotations

import copy
import itertools
import json
import re
import unittest

import xgrammar as xgr

from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_schema import UnsupportedConstraint, rewrite_constraint

try:
    from .test_scheme31_profiles import (
        CJK_EXPECTED,
        J0_EXPECTED,
        JF_EXPECTED,
        UTF8_EXPECTED,
        cycle,
    )
except ImportError:
    from test_scheme31_profiles import (
        CJK_EXPECTED,
        J0_EXPECTED,
        JF_EXPECTED,
        UTF8_EXPECTED,
        cycle,
    )


def mapped(text: str, permutation: BytePermutation) -> str:
    # Independent indexing, deliberately not the module's text helper.
    return bytes(permutation.table[b] for b in text.encode()).decode()


class SchemaRewriteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.permutation = cycle(JF_EXPECTED + UTF8_EXPECTED)

    def rewrite(self, schema: object, policy: str = "jf_utf8") -> dict:
        return rewrite_constraint("json", schema, self.permutation, policy=policy)

    def test_S01_properties_required_control_words_and_order(self) -> None:
        original = {
            "type": "object",
            "properties": {
                "zh": {"type": "string", "enum": ["string", "gh", "中文"]},
                "gh": {"type": "integer", "minimum": 0, "maximum": 17},
                "jk": {"type": "boolean"},
            },
            "required": ["zh", "gh"],
            "additionalProperties": False,
        }
        frozen = copy.deepcopy(original)
        actual = self.rewrite(original)
        self.assertEqual(original, frozen)
        self.assertEqual(actual["type"], "object")
        self.assertEqual(
            list(actual["properties"]),
            [mapped(key, self.permutation) for key in original["properties"]],
        )
        self.assertEqual(
            actual["required"],
            [mapped(name, self.permutation) for name in original["required"]],
        )
        string = actual["properties"][mapped("zh", self.permutation)]
        self.assertEqual(string["type"], "string")
        self.assertEqual(string["enum"][0], mapped("string", self.permutation))
        self.assertNotEqual(string["enum"][0], "string")
        self.assertFalse(actual["additionalProperties"])

    def test_S02_nested_values_and_serialization_commute(self) -> None:
        value = {
            "gh": [
                "".join(chr(i) for i in range(128)),
                "中文😀",
                {"type": "string", "gh": None},
            ],
            "zh": [True, False, None, 12, -7, 3.5, -2.5e27],
        }
        for policy, groups in (
            ("jf_utf8", JF_EXPECTED + UTF8_EXPECTED),
            ("j0_utf8", J0_EXPECTED + UTF8_EXPECTED),
            ("jf_cjk", JF_EXPECTED + CJK_EXPECTED),
        ):
            permutation = cycle(groups)
            actual = rewrite_constraint(
                "json", {"const": value}, permutation, policy=policy
            )["const"]
            original_json = json.dumps(
                value, ensure_ascii=False, separators=(",", ":")
            ).encode()
            expected = bytes(permutation.table[b] for b in original_json)
            self.assertEqual(
                json.dumps(actual, ensure_ascii=False, separators=(",", ":")).encode(),
                expected,
            )
            # Restoring the wire bytes before JSON parsing recovers nested data.
            self.assertEqual(json.loads(permutation.restore(expected)), value)
        enum = self.rewrite({"enum": [value, "gh", 42, False, None]})
        self.assertEqual(enum["enum"][2:], [42, False, None])
        # A generic native JSON string can emit an unchanged Unicode escape.
        # Restore the original wire bytes first. Parsing then restoring the
        # parsed Unicode scalar would erroneously apply the inverse a second way.
        escaped_wire = b'"\\u4e2d"'
        self.assertEqual(self.permutation.apply(escaped_wire), escaped_wire)
        self.assertEqual(json.loads(self.permutation.restore(escaped_wire)), "中")
        incorrectly_parsed_first = self.permutation.restore(
            json.loads(escaped_wire).encode()
        ).decode()
        self.assertNotEqual(incorrectly_parsed_first, "中")

    def test_S03_references_and_definitions_fail_closed(self) -> None:
        for schema in (
            {"$ref": "#/$defs/gh~1x~0y"},
            {"$defs": {"gh": {"type": "string"}}, "type": "string"},
            {"type": "object", "properties": {"gh": {"$ref": "#/$defs/secret"}}},
        ):
            with (
                self.subTest(schema=schema),
                self.assertRaises(UnsupportedConstraint) as error,
            ):
                self.rewrite(schema)
            self.assertNotIn("gh~1x", str(error.exception))

    def test_S08_all_fourteen_formats_and_policy_rejection(self) -> None:
        formats = [
            "email",
            "date",
            "time",
            "date-time",
            "duration",
            "ipv4",
            "ipv6",
            "hostname",
            "uuid",
            "uri",
            "uri-reference",
            "uri-template",
            "json-pointer",
            "relative-json-pointer",
        ]
        for name in formats:
            schema = {"type": "string", "format": name}
            self.assertEqual(self.rewrite(schema), schema)
            # Native parsing accepts the preserved format. Artifact helpers may
            # still fail the independent certificate and are not claimed here.
            self.assertIsInstance(
                xgr.Grammar.from_json_schema(json.dumps(self.rewrite(schema))),
                xgr.Grammar,
            )
            with self.assertRaises(UnsupportedConstraint):
                rewrite_constraint(
                    "json", schema, cycle(J0_EXPECTED), policy="j0_ascii"
                )
        for name in ("unknown", "xml", 1, None):
            with self.assertRaises(UnsupportedConstraint):
                self.rewrite({"type": "string", "format": name})

    def test_S09_arrays_anyof_and_simple_numeric_constraints(self) -> None:
        schema = {
            "type": "array",
            "prefixItems": [{"const": "gh"}],
            "items": {
                "anyOf": [{"type": "integer", "multipleOf": 2}, {"type": "null"}]
            },
            "minItems": 1,
            "maxItems": 3,
        }
        actual = self.rewrite(schema)
        self.assertEqual(
            actual["prefixItems"], [{"const": mapped("gh", self.permutation)}]
        )
        self.assertEqual(actual["items"], schema["items"])
        self.assertEqual((actual["minItems"], actual["maxItems"]), (1, 3))
        self.assertEqual(
            self.rewrite({"type": "string", "minLength": 0, "maxLength": 10}),
            {"type": "string", "minLength": 0, "maxLength": 10},
        )

    def test_S09_S10_known_ignored_fallback_and_unknown_keywords_rejected(self) -> None:
        cases = [
            {"type": "string", "pattern": "g+", "minLength": 4},
            {"type": "string", "format": "email", "maxLength": 3},
            {"type": "string", "pattern": "g", "format": "email"},
            {"const": "g", "enum": ["h"]},
            {"const": "g", "minLength": 3},
            {"type": "integer", "enum": ["gh"]},
            {"enum": []},
            {"type": "string", "unknown_secret_field": "secret"},
            {"type": ["string", "null"]},
            {"anyOf": [{"type": "string"}], "type": "string"},
        ]
        for key in (
            "oneOf",
            "allOf",
            "not",
            "if",
            "then",
            "else",
            "dependentRequired",
            "dependentSchemas",
            "contains",
            "minContains",
            "maxContains",
            "uniqueItems",
            "patternProperties",
            "propertyNames",
            "minProperties",
            "maxProperties",
            "title",
            "description",
            "default",
            "examples",
            "$schema",
        ):
            cases.append({"type": "object", key: []})
        for schema in cases:
            with (
                self.subTest(schema=schema),
                self.assertRaises(UnsupportedConstraint) as error,
            ):
                self.rewrite(schema)
            self.assertNotIn("unknown_secret_field", str(error.exception))

    def test_invalid_inputs_cycles_bounds_and_safe_messages(self) -> None:
        cases = [
            None,
            False,
            {},
            [],
            {"type": 1},
            {"type": "mystery"},
            {"type": "string", "minimum": 0},
            {"type": "object", "properties": []},
            {"type": "object", "required": ["missing"]},
            {
                "type": "object",
                "properties": {"gh": {"type": "null"}},
                "required": ["gh", "gh"],
            },
            {"type": "string", "minLength": True},
            {"type": "string", "maxLength": -1},
            {"type": "string", "minLength": 2, "maxLength": 1},
            {"type": "array", "prefixItems": {}},
            {"type": "number", "minimum": float("inf")},
            {"type": "number", "multipleOf": 0},
            {"const": {3: "bad-key"}},
            {"const": float("nan")},
            {"const": "\ud800"},
            {"enum": "not-array"},
            {"const": b"bytes"},
        ]
        cyclic = []
        cyclic.append(cyclic)
        cases.append({"const": cyclic})
        for schema in cases:
            with (
                self.subTest(kind=type(schema).__name__),
                self.assertRaises(UnsupportedConstraint),
            ):
                self.rewrite(schema)
        for text in (
            '{"const":"g","const":"h"}',
            '{"const":NaN}',
            "{",
            '{"const":Infinity}',
        ):
            with self.assertRaises(UnsupportedConstraint):
                self.rewrite(text)
        self.assertEqual(
            self.rewrite('{"const":"gh"}'), {"const": mapped("gh", self.permutation)}
        )

    def test_S11_S12_choices_supported_other_native_families_rejected(self) -> None:
        choices = ["gh", "中文", "", "\\x", "<g>"]
        self.assertEqual(
            rewrite_constraint("choice", choices, self.permutation, policy="jf_utf8"),
            [mapped(text, self.permutation) for text in choices],
        )
        for kind in (
            "grammar",
            "lark",
            "structural_tag",
            "json_object",
            "tokens",
            "xml",
        ):
            with self.assertRaises(UnsupportedConstraint):
                rewrite_constraint(
                    kind, "private-request", self.permutation, policy="jf_utf8"
                )
        for value in ([], "gh", [42], ["\ud800"]):
            with self.assertRaises(UnsupportedConstraint):
                rewrite_constraint("choice", value, self.permutation, policy="jf_utf8")

    def test_native_whole_object_enum_and_chinese_const_parse(self) -> None:
        schemas = [
            {"enum": [{"tag": "gh", "ok": True}, {"tag": "jh", "ok": False}]},
            {"const": "中文"},
        ]
        for schema in schemas:
            original = xgr.Grammar.from_json_schema(
                json.dumps(schema, ensure_ascii=False)
            )
            mixed = xgr.Grammar.from_json_schema(
                json.dumps(self.rewrite(schema), ensure_ascii=False)
            )
            self.assertIsInstance(original, xgr.Grammar)
            self.assertIsInstance(mixed, xgr.Grammar)


class RegexRewriteTests(unittest.TestCase):
    def rewrite(
        self,
        pattern: str,
        permutation: BytePermutation | None = None,
        policy: str = "jf_ascii",
    ) -> str:
        return rewrite_constraint(
            "regex", pattern, permutation or cycle(JF_EXPECTED), policy=policy
        )

    def test_S04_nonmonotone_ranges_full_ascii_membership(self) -> None:
        # g/h swap: [f-g] must become {f,h}, never the endpoint-derived [f-h].
        table = bytearray(range(256))
        table[ord("g")], table[ord("h")] = ord("h"), ord("g")
        permutation = BytePermutation(bytes(table))
        for pattern in (
            r"[f-g]",
            r"[^f-g]",
            r"[a-zA-Z0-9_]",
            r"[\[\]\\\-\^]",
            r"[-gh]",
            r"[gh-]",
            r"[\x00-\x7f]",
            r"[\w-]",
            r"\d",
            r"\D",
            r"\w",
            r"\W",
        ):
            rewritten = self.rewrite(pattern, permutation)
            for point in range(128):
                text = chr(point)
                self.assertEqual(
                    bool(re.fullmatch(pattern, text, re.ASCII)),
                    bool(re.fullmatch(rewritten, mapped(text, permutation), re.ASCII)),
                    (pattern, point),
                )
            xgr.Grammar.from_regex(rewritten)
        self.assertIsNone(re.fullmatch(self.rewrite(r"[f-g]", permutation), "g"))
        self.assertIsNotNone(re.fullmatch(r"[f-h]", "g"))

    def test_S05_concatenation_alternation_repetition_empty_infinite(self) -> None:
        patterns = [
            r"[gh]*j[gh]*",
            r"(?:gh|jg)*h",
            r"g(hg)*",
            r"[gh]+j",
            r"g{0,0}",
            r"g{1,3}",
            r"g{2,}",
            r"g?j+",
            r"^g?h$",
            r"(?:|gh)*",
            r"g|",
            r"|h",
            "",
            r"g+?",
            r"g{1,3}?",
        ]
        permutation = cycle(JF_EXPECTED)
        samples = [
            "".join(chars)
            for length in range(6)
            for chars in itertools.product("ghj", repeat=length)
        ]
        for pattern in patterns:
            rewritten = self.rewrite(pattern, permutation)
            xgr.Grammar.from_regex(rewritten)
            for text in samples:
                self.assertEqual(
                    bool(re.fullmatch(pattern, text)),
                    bool(re.fullmatch(rewritten, mapped(text, permutation))),
                    (pattern, text),
                )

    def test_S04_J0_maps_literals_to_metacharacters_with_safe_escaping(self) -> None:
        # An adversarial allowed swap turns a literal into syntax punctuation.
        table = bytearray(range(256))
        table[ord("g")], table[ord("*")] = ord("*"), ord("g")
        permutation = BytePermutation(bytes(table))
        for pattern in ("g+", r"[g-z]", r"\*g", r"(g|h){2}"):
            rewritten = self.rewrite(pattern, permutation, "j0_ascii")
            xgr.Grammar.from_regex(rewritten)
            for text in ("g", "gg", "*g", "gh", "hg", "hh", "*", "z"):
                self.assertEqual(
                    bool(re.fullmatch(pattern, text)),
                    bool(re.fullmatch(rewritten, mapped(text, permutation))),
                )

    def test_S07_chinese_and_supplementary_literals_supported(self) -> None:
        permutation = cycle(JF_EXPECTED + UTF8_EXPECTED)
        for pattern in (
            "中文+",
            "(?:中文|😀)*",
            r"\u4e2d文",
            r"\u{1f600}",
            "\U0010ffff",
            r"\x00",
        ):
            rewritten = self.rewrite(pattern, permutation, "jf_utf8")
            xgr.Grammar.from_regex(rewritten)
        text = "中文😀"
        rewritten = self.rewrite(text, permutation, "jf_utf8")
        self.assertEqual(rewritten, mapped(text, permutation))
        self.assertIsNotNone(re.fullmatch(rewritten, mapped(text, permutation)))

    def test_S06_S07_unsupported_and_malformed_regexes_rejected(self) -> None:
        cases = [
            ".",
            r"\s",
            r"\S",
            r"[\D]",
            r"[\W]",
            r"(?i)gh",
            r"(?i:gh)",
            r"(?=gh)g",
            r"(?<=g)h",
            r"(?<name>gh)",
            r"(gh)\1",
            r"\bgh",
            r"\p{L}",
            r"\q",
            r"\0",
            r"\cA",
            r"[中-文]",
            r"[^中]",
            r"[😀]",
            r"\ud800",
            r"\u{110000}",
            r"\u{}",
            r"\x0",
            r"\uZZZZ",
            "\ud800",
            "\x00",
            "[",
            "[]",
            "[^]",
            "(g",
            "g)",
            "g**",
            "g++",
            "*g",
            "g{,3}",
            "g{3,1}",
            "g{100001}",
            "g{1,2,3}",
            "g{1",
            "[z-a]",
            r"[\w-z]",
            "g^h",
            "g$h",
            "g]",
            "\\",
        ]
        for pattern in cases:
            with (
                self.subTest(pattern=pattern),
                self.assertRaises(UnsupportedConstraint),
            ):
                self.rewrite(pattern)

    def test_regex_anchors_escape_parsing_and_resource_limits(self) -> None:
        for pattern, literal in ((r"\^g\$", "^g$"), (r"\\", "\\"), (r"g\$", "g$")):
            self.assertIsNotNone(
                re.fullmatch(self.rewrite(pattern), mapped(literal, cycle(JF_EXPECTED)))
            )
        for pattern in ("(" * 80 + "g" + ")" * 80, "g" * 65537, None, 3):
            with self.assertRaises(UnsupportedConstraint):
                self.rewrite(pattern)


if __name__ == "__main__":
    unittest.main()

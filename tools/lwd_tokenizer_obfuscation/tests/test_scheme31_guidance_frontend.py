"""Guidance frontend contracts: semantic operands, no proof-range admission.

These cheapest-level tests guard transformation errors that precede backend
matching. Real complete-mask A/B coverage lives in verify_scheme31_guidance.py
and deliberately includes categories outside the finite theorem.
"""

from __future__ import annotations

import copy
import json
import unittest

import llguidance

from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_frontend import RewriteBudget, map_text
from mixed_tokenizer.scheme31_guidance_frontend import (
    rewrite_guidance_constraint,
    rewrite_guidance_regex,
)
from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY, groups_for_policy


def mapping():
    table = bytearray(range(256))
    for group in groups_for_policy(EXTENDED_POLICY):
        for before, after in zip(group, group[1:] + group[:1]):
            table[before] = after
    # Match the deployed T05 control profile's fixed XML angle brackets.
    table[60], table[62] = 60, 62
    return BytePermutation(bytes(table))


class GuidanceFrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.permutation = mapping()

    def rewrite(self, kind, specification):
        return rewrite_guidance_constraint(kind, specification, self.permutation)

    def test_guidance_extra_numeric_and_composed_features_reach_native(self):
        schemas = [
            {"type": "integer", "multipleOf": 8, "minimum": 0, "maximum": 64},
            {"type": "number", "multipleOf": 0.25},
            {"allOf": [{"type": "integer", "minimum": 0}, {"maximum": 3}]},
            {"type": "string", "pattern": "^[a-z]+$", "minLength": 3},
            {"type": "string", "format": "email", "maxLength": 20},
        ]
        for schema in schemas:
            with self.subTest(schema=schema):
                original = copy.deepcopy(schema)
                transformed = self.rewrite("json", schema)
                self.assertEqual(schema, original)
                grammar = llguidance.LLMatcher.grammar_from_json_schema(transformed)
                self.assertFalse(llguidance.LLMatcher.validate_grammar(grammar))
                self.assertEqual(list(schema), list(transformed))

    def test_required_property_and_local_pointer_are_renamed_together(self):
        schema = {
            "type": "object",
            "properties": {
                "git/name": {"type": "string"},
                "query": {"$ref": "#/properties/git~1name"},
            },
            "required": ["git/name", "query"],
            "$defs": {"kind": {"const": "git"}},
        }
        transformed = self.rewrite("json", schema)
        name = map_text("git/name", self.permutation)
        query = map_text("query", self.permutation)
        self.assertIn(name, transformed["properties"])
        self.assertEqual(
            transformed["properties"][query]["$ref"],
            "#/properties/" + name.replace("/", "~1"),
        )
        self.assertEqual(list(transformed["$defs"]), ["kind"])
        self.assertEqual(transformed["required"], [name, query])

    def test_native_controls_and_unknown_keywords_are_not_proof_gates(self):
        original = {
            "type": "string",
            "format": "unknown_native_format",
            "x-custom": {"secret": "git"},
            "x-guidance": {
                "lenient": True,
                "json_allowed_escapes": 'nrbtf\\"u',
                "key_separator": "[gq]:",
            },
        }
        transformed = self.rewrite("json", original)
        self.assertEqual(transformed["format"], original["format"])
        self.assertEqual(transformed["x-custom"], original["x-custom"])
        self.assertEqual(
            transformed["x-guidance"]["json_allowed_escapes"],
            original["x-guidance"]["json_allowed_escapes"],
        )
        self.assertNotEqual(
            transformed["x-guidance"]["key_separator"],
            original["x-guidance"]["key_separator"],
        )

    def test_json_and_standalone_shorthand_dialects_are_distinct(self):
        self.assertNotIn(r"\w", self.rewrite("regex", r"\w+"))
        json_pattern = self.rewrite("json", {"pattern": r"^\w+\s*$"})["pattern"]
        self.assertNotIn(r"\w", json_pattern)
        self.assertNotIn(r"\s", json_pattern)
        self.assertNotIn(r"\p", self.rewrite("regex", r"\p{Greek}+"))

    def test_nonmonotonic_ranges_map_the_whole_set_including_escaped_endpoints(self):
        # q -> v, x -> g in this map: simply mapping the endpoints would reverse
        # a legal interval. The rewritten native regex must accept each image.
        for source, values in [
            ("[q-x]", "qrstuvwx"),
            (r"[\u0067-\u006b]", "ghijk"),
            (r"[\u4e00-\u4e04]", "一丁丂七丄"),
        ]:
            rewritten = self.rewrite("regex", source)
            for value in values:
                matcher = llguidance.LLMatcher(
                    llguidance.LLTokenizer("byte"),
                    llguidance.grammar_from("regex", rewritten),
                )
                self.assertTrue(
                    matcher.consume_tokens(
                        list(map_text(value, self.permutation).encode())
                    )
                )
                self.assertTrue(matcher.is_accepting(), (source, value, rewritten))

    def test_lark_preserves_control_ids_captures_and_maps_stop_data(self):
        source = '%llguidance {"no_forcing":true}\nstart: <[3]> item\nitem[capture="group", suffix="git", max_tokens=8]: /[g-q]+/'
        transformed = self.rewrite("grammar", source)
        self.assertIn("<[3]>", transformed)
        self.assertIn('capture="group"', transformed)
        self.assertIn(
            "suffix=" + json.dumps(map_text("git", self.permutation)), transformed
        )
        self.assertIn("max_tokens=8", transformed)
        self.assertIn('"no_forcing":true', transformed)

    def test_named_special_reference_follows_mixed_spelling_numeric_stays_fixed(self):
        source = 'start: <think> <[15]> "go"'
        rewritten = self.rewrite("grammar", source)
        self.assertIn(map_text("<think>", self.permutation), rewritten)
        self.assertIn("<[15]>", rewritten)
        self.assertNotIn("<think>", rewritten)

    def test_lark_inline_schema_ranges_and_and_not_stay_native(self):
        original = 'start: "g".."x" %json {"type":"integer","multipleOf":4}\nITEM: /[a-z]+/ & ~"git"'
        transformed = self.rewrite("grammar", original)
        self.assertNotIn('"g".."x"', transformed)
        self.assertIn('"multipleOf":4', transformed)
        self.assertIn(" & ~", transformed)
        self.assertFalse(
            llguidance.LLMatcher.validate_grammar(
                llguidance.grammar_from("grammar", transformed)
            )
        )

    def test_choice_remains_choice_and_legacy_tag_schema_uses_guidance(self):
        values = ["git", "中文"]
        self.assertEqual(
            self.rewrite("choice", values),
            [map_text(v, self.permutation) for v in values],
        )
        tags = {
            "structures": [
                {
                    "begin": "<tool>",
                    "end": "</tool>",
                    "schema": {"type": "integer", "multipleOf": 3},
                }
            ],
            "triggers": ["<tool>"],
        }
        original = copy.deepcopy(tags)
        transformed = self.rewrite("structural_tag", tags)
        self.assertEqual(tags, original)
        self.assertEqual(transformed["structures"][0]["schema"]["multipleOf"], 3)
        self.assertEqual(
            transformed["triggers"], [map_text("<tool>", self.permutation)]
        )

    def test_resource_guard_is_separate_from_a_proof_range(self):
        with self.assertRaisesRegex(ValueError, "text limit"):
            rewrite_guidance_regex(
                "g" * 20, self.permutation, RewriteBudget(max_pattern_bytes=8)
            )


if __name__ == "__main__":
    unittest.main()

"""Native-format tests, using actual Guidance masks rather than Python regex.

The byte vocabulary keeps every token ID observable and makes the canonical
tokenizer callback exactly conjugate. It isolates format conversion from the
separate real-model normalizer/pre-tokenizer integration.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import unittest
from pathlib import Path

import llguidance

from mixed_tokenizer.permutation import BytePermutation

from paths import WORKSPACE

from mixed_tokenizer.scheme31_guidance_debug import compare_guidance_masks
from mixed_tokenizer.scheme31_guidance_formats import (
    _NATIVE_URI_REGEX,
    NATIVE_FORMAT_SOURCE_SHA256,
    rewrite_guidance_format,
)
from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY, groups_for_policy


def cycle(*, preserve_xml=True):
    table = bytearray(range(256))
    for group in groups_for_policy(EXTENDED_POLICY):
        if preserve_xml and group == b"<>":
            continue
        for before, after in zip(group, group[1:] + group[:1]):
            table[before] = after
    return BytePermutation(bytes(table))


class ByteTokenizer:
    """One ID per byte, plus EOS; no normalization can hide a mask difference."""

    def __init__(self, permutation):
        self.eos_token_id = 256
        self.bos_token_id = None
        self.special_token_ids = [256]
        self.tokens = [permutation.apply(bytes([b])) for b in range(256)] + [b"<eos>"]
        self.inverse = {permutation.table[b]: b for b in range(256)}

    def __call__(self, text):
        if isinstance(text, str):
            text = text.encode("utf-8")
        return [self.inverse[b] for b in text]


def tokenizer(permutation):
    return llguidance.LLTokenizer(
        llguidance.TokenizerWrapper(ByteTokenizer(permutation))
    )


def replace_uri(schema, permutation):
    """Exercise the helper's caller contract without a production schema gate."""
    result = copy.deepcopy(schema)
    pattern = rewrite_guidance_format(result.get("format"), permutation)
    if pattern is not None:
        result.pop("format")
        if "pattern" in result:
            result.setdefault("allOf", []).append({"pattern": pattern})
        else:
            result["pattern"] = pattern
    return result


class GuidanceFormatTests(unittest.TestCase):
    def test_uri_snapshot_exactly_matches_pinned_native_source(self):
        source = (
            WORKSPACE
            / "sources/llguidance-v1.7.6/parser/src/json/formats.rs"
        )
        if not source.is_file():
            self.skipTest("pinned upstream source checkout is not installed")
        raw = source.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), NATIVE_FORMAT_SOURCE_SHA256)
        arm = raw.decode().split('"uri" => concat!(', 1)[1].split('"unknown" =>', 1)[0]
        exact = "".join(re.findall(r'r"([^"]*)"', arm))
        self.assertEqual(_NATIVE_URI_REGEX, exact)
        self.assertEqual(exact.count(r"v[0-9a-fA-F]+\."), 1)

    def test_fixed_v_and_other_formats_retain_native_handling(self):
        identity = BytePermutation(bytes(range(256)))
        self.assertIsNone(rewrite_guidance_format("uri", identity))
        for name in (
            "date-time",
            "time",
            "date",
            "duration",
            "email",
            "hostname",
            "ipv4",
            "ipv6",
            "uuid",
            "unknown",
            "not_a_native_format",
            5,
            None,
        ):
            with self.subTest(format=name):
                self.assertIsNone(rewrite_guidance_format(name, cycle()))

    def test_uri_full_masks_preserve_implicit_prefix_and_string_intersections(self):
        schemas = [
            {"type": "string", "format": "uri"},
            {"format": "uri"},
            {
                "type": "string",
                "format": "uri",
                "pattern": "^https:",
                "minLength": 12,
                "maxLength": 50,
            },
            {
                "type": "string",
                "format": "uri",
                "allOf": [{"minLength": 12}, {"maxLength": 50}],
            },
        ]
        outputs = [
            "http://[v1.a]",
            "https://[vF.tool]",
            "git://[vA.repo]",
            "http://[q1.a]",
            "http://[V1.a]",
            "bad http://[v1.a]",
            "http://[v1.a]\n",
            "http://tool.example/path?q=git#v",
        ]
        paths = [list(json.dumps(text).encode()) for text in outputs] + [list(b"12")]
        paths.append(list(rb'"http:\/\/[v1.a]"'))
        native = tokenizer(BytePermutation(bytes(range(256))))
        for preserve_xml in (False, True):
            permutation = cycle(preserve_xml=preserve_xml)
            mixed = tokenizer(permutation)
            for schema in schemas:
                with self.subTest(preserve_xml=preserve_xml, schema=schema):
                    original = copy.deepcopy(schema)
                    converted = replace_uri(schema, permutation)
                    result = compare_guidance_masks(
                        native,
                        mixed,
                        llguidance.LLMatcher.grammar_from_json_schema(schema),
                        llguidance.LLMatcher.grammar_from_json_schema(converted),
                        paths,
                        max_prefixes=4096,
                    )
                    self.assertEqual(result["status"], "PASS_SAMPLED", result)
                    self.assertEqual(schema, original)

    def test_unchanged_uri_reproduces_the_counterexample(self):
        schema = {"type": "string", "format": "uri"}
        grammar = llguidance.LLMatcher.grammar_from_json_schema(schema)
        result = compare_guidance_masks(
            tokenizer(BytePermutation(bytes(range(256)))),
            tokenizer(cycle()),
            grammar,
            grammar,
            [list(b'"http://[v1.a]"')],
            max_prefixes=128,
        )
        self.assertEqual(result["status"], "MASK_MISMATCH", result)

    def test_other_native_formats_need_no_expansion_in_restricted_family(self):
        samples = {
            "date-time": "2026-11-19T12:13:14Z",
            "time": "12:13:14Z",
            "date": "2026-11-19",
            "duration": "P3Y2M1DT4H5M6S",
            "email": "git+query@tool.example",
            "hostname": "git-tool.example",
            "ipv4": "192.168.1.1",
            "ipv6": "2001:db8:0:0:0:0:0:1",
            "uuid": "123e4567-e89b-12d3-a456-426614174000",
            "unknown": "git中文",
        }
        native = tokenizer(BytePermutation(bytes(range(256))))
        mixed = tokenizer(cycle())
        for name, value in samples.items():
            with self.subTest(format=name):
                schema = {"type": "string", "format": name}
                grammar = llguidance.LLMatcher.grammar_from_json_schema(schema)
                result = compare_guidance_masks(
                    native,
                    mixed,
                    grammar,
                    grammar,
                    [
                        list(json.dumps(value, ensure_ascii=False).encode()),
                        list(b'"!"'),
                    ],
                    max_prefixes=256,
                )
                self.assertEqual(result["status"], "PASS_SAMPLED", result)


if __name__ == "__main__":
    unittest.main()

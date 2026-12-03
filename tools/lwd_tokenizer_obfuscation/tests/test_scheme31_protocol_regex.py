"""Native predicate/control-flow equivalence, including every text prefix."""

import json
import unittest

import regex
from regex import _main as native

from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY, groups_for_policy
from mixed_tokenizer.scheme31_protocol_regex import (
    ProtocolRegexCompiler,
    ProtocolRegexUnsupported,
    load_protocol_regex,
)


class ProtocolRegexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        table = bytearray(range(256))
        for group in groups_for_policy(EXTENDED_POLICY):
            for source, target in zip(group, group[1:] + group[:1]):
                table[source] = target
        cls.compiler = ProtocolRegexCompiler(BytePermutation(bytes(table)))

    def compare(self, pattern, text, flags=0):
        native = regex.compile(pattern, flags)
        payload = self.compiler.compile(pattern, flags)
        mixed = load_protocol_regex(json.loads(json.dumps(payload)))
        self.assertEqual(mixed.pattern, "")
        self.assertEqual(native.groupindex, mixed.groupindex)
        for length in range(len(text) + 1):
            prefix = text[:length]
            mapped = self.compiler.map_text(prefix)
            for method in ("search", "match", "fullmatch"):
                for partial in (False, True):
                    a = getattr(native, method)(prefix, partial=partial)
                    b = getattr(mixed, method)(mapped, partial=partial)
                    with self.subTest(
                        pattern=pattern, prefix=length, method=method, partial=partial
                    ):
                        self.assertEqual(a is None, b is None)
                        if a is None:
                            continue
                        self.assertEqual(a.regs, b.regs)
                        self.assertEqual(a.partial, b.partial)
                        self.assertEqual(a.lastindex, b.lastindex)
                        for group in range(native.groups + 1):
                            value = a.group(group)
                            self.assertEqual(
                                None
                                if value is None
                                else self.compiler.map_text(value),
                                b.group(group),
                            )
                            self.assertEqual(
                                [self.compiler.map_text(v) for v in a.captures(group)],
                                b.captures(group),
                            )

    def test_literals_groups_quantifiers_and_unicode(self):
        self.compare(r"(?P<body>中文[g-q]{1,3}?)(?:!|&)(.*)$", "x中文gj!后\ufffd\n")
        self.compare(r"\A[^g-q]+?(?>g{1,2})q*+\Z", "中文ggqq")
        self.compare(r"(?P<a>g+)(?(a)中文|否)", "gg中文")

    def test_properties_whitespace_and_class_set_operations(self):
        self.compare(r"(?P<a>\p{L}+)(\s+)(\P{N}*)", "中文g\u0085\u00a0\u2003后!")
        self.compare(r"(?V1)[\p{L}--[g-q]]+[\p{N}&&\p{Nd}]*", "中文a１２")
        self.compare(r"(?a:\w+\s+\W*)", "gq \u00a0中文")

    def test_lookaround_backreferences_recursion_and_reverse(self):
        self.compare(r"(?<=中文)(?P<x>g+)(?=!)(?:!)(?P=x)(?!q)", "中文gg!gg后")
        self.compare(r"(?P<node>g(?:中文|(?&node))*q)", "gg中文qq")
        self.compare(r"(?(DEFINE)(?P<unit>中文[gq]))(?&unit)+", "中文g中文q")
        self.compare(r"(?P<a>中文|g)+", "g中文后", regex.REVERSE)

    def test_word_boundaries_dot_and_line_anchors(self):
        self.compare(r"\b\w+\b", "!中文 g\u0085后!")
        self.compare(r"\B", "")
        self.compare(r"(?m)^.+$", "中文\nq\u0085后\n")
        self.compare(r"(?s)g.*q", "g\n中文q")

    def test_replacement_and_surrogate_domain(self):
        self.compare("[\ud800-\udfff]+|\ufffd|中文", "\ud801\udfff\ufffd中文")

    def test_reject_unproved_features_and_no_plaintext_diagnostics(self):
        for pattern in (
            r"(?i:secret)",
            r"(?i)secret",
            r"(?w)\bsecret",
            r"\X",
            r"secret{e<=1}",
        ):
            with self.subTest(pattern=pattern):
                with self.assertRaises(ProtocolRegexUnsupported) as caught:
                    self.compiler.compile(pattern)
                self.assertNotIn("secret", str(caught.exception))
        with self.assertRaises(ProtocolRegexUnsupported):
            self.compiler.compile("secret", regex.IGNORECASE)
        with self.assertRaises(ProtocolRegexUnsupported):
            self.compiler.compile(b"secret")

    def test_json_roundtrip_integrity_and_source_absence(self):
        record = self.compiler.compile("中文gq")
        self.assertNotIn("中文gq", json.dumps(record, ensure_ascii=False))
        self.assertNotIn("pattern", record)
        record["code"][0] ^= 1
        with self.assertRaises(ProtocolRegexUnsupported):
            load_protocol_regex(record)

    def test_no_global_compiler_or_cache_mutation(self):
        compiler = native._compile
        cached = dict(native._cache)
        default = native._regex_core.DEFAULT_VERSION
        self.compiler.compile(r"(?V1)(?P<node>g(?:中文|(?&node))*q)")
        self.assertIs(native._compile, compiler)
        self.assertEqual(native._cache, cached)
        self.assertEqual(native._regex_core.DEFAULT_VERSION, default)
        for flags in (-1, 1 << 30):
            with self.assertRaises(ProtocolRegexUnsupported):
                self.compiler.compile("g", flags)


if __name__ == "__main__":
    unittest.main()

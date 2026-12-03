"""Native compiler concurrency/cache regressions for scheme 3.1.

These tests exercise XGrammar itself, not a simulated cache. Public cache byte
accounting establishes that entries are retained, reused and evicted; it is not
a native hit counter. Certificates still inspect the complete compiled graph
and all effective token ID masks, independently of how an artifact was built.
"""

from __future__ import annotations

import concurrent.futures
import json
import unittest

import torch
import xgrammar as xgr

from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_certificate import (
    CertificateError,
    build_raw_tokenizer_info,
    certify_compiled_pair,
    compiled_fingerprint,
    verify_compiled_binding,
)
from mixed_tokenizer.scheme31_profiles import groups_for_policy
from mixed_tokenizer.scheme31_schema import rewrite_constraint

PROFILE = "b13e9013-1acd-4943-94b5-c7cd2178f58c"
REGEX = "[gh]*j[gh]*"


def restricted_cycle(step=1):
    table = bytearray(range(256))
    for group in groups_for_policy("jf_cjk"):
        for index, value in enumerate(group):
            table[value] = group[(index + step) % len(group)]
    return BytePermutation(bytes(table))


class NativeCompilerCacheTests(unittest.TestCase):
    """Catch cache-history effects before changing the service's defaults."""

    @classmethod
    def setUpClass(cls):
        cls.permutation = restricted_cycle()
        # Byte tokens permit inspecting every transition. Merged tokens exercise
        # vocabulary-trie/cache paths; EOS and a padded slot test ID policy.
        cls.vocab = [bytes([value]) for value in range(256)] + [
            b"gh",
            b"jgh",
            b"<eos>",
        ]
        cls.eos = 258
        cls.width = 260
        cls.reference_info = build_raw_tokenizer_info(
            cls.vocab, vocab_size=cls.width, stop_token_ids=[cls.eos]
        )
        cls.mixed_info = build_raw_tokenizer_info(
            [cls.permutation.apply(word) for word in cls.vocab],
            vocab_size=cls.width,
            stop_token_ids=[cls.eos],
        )

    def compilers(self, *, threads=8, cache=True, limit=65536):
        options = {
            "max_threads": threads,
            "cache_enabled": cache,
            "cache_limit_bytes": limit,
        }
        return tuple(
            xgr.GrammarCompiler(info, **options)
            for info in (self.reference_info, self.mixed_info)
        )

    def pair(self, compilers, regex=REGEX):
        mixed = rewrite_constraint("regex", regex, self.permutation, policy="jf_cjk")
        return (
            compilers[0].compile_regex(regex),
            compilers[1].compile_regex(mixed),
        )

    def certify(self, pair):
        return certify_compiled_pair(*pair, self.permutation, profile_id=PROFILE)

    def assert_next_masks_equal(self, matchers):
        masks = [xgr.allocate_token_bitmask(1, self.width) for _ in matchers]
        needed = [
            matcher.fill_next_token_bitmask(mask)
            for matcher, mask in zip(matchers, masks, strict=True)
        ]
        self.assertEqual(needed[0], needed[1])
        # Bits past model_vocab_size are padding, not valid token IDs.
        for mask in masks:
            mask[0, -1] &= (1 << (self.width % 32)) - 1
        self.assertTrue(torch.equal(*masks))
        self.assertEqual(matchers[0].is_completed(), matchers[1].is_completed())
        self.assertEqual(matchers[0].is_terminated(), matchers[1].is_terminated())

    def assert_runtime_equal(self, pair):
        matchers = [
            xgr.GrammarMatcher(artifact, max_rollback_tokens=3) for artifact in pair
        ]
        self.assert_next_masks_equal(matchers)
        for token in (ord("g"), ord("h"), ord("j"), 256):
            self.assertEqual([m.accept_token(token) for m in matchers], [True, True])
            self.assert_next_masks_equal(matchers)
        for matcher in matchers:
            matcher.rollback(2)
        self.assert_next_masks_equal(matchers)
        for token in (ord("j"), self.eos):
            self.assertEqual([m.accept_token(token) for m in matchers], [True, True])
        self.assertTrue(all(m.is_terminated() for m in matchers))
        for matcher in matchers:
            matcher.reset()
        self.assert_next_masks_equal(matchers)

    def test_thread_and_cache_options_preserve_cold_and_hot_actual_masks(self):
        baseline = self.pair(self.compilers(threads=1, cache=False))
        certificate = self.certify(baseline)
        fingerprints = [compiled_fingerprint(a) for a in baseline]
        for threads, cache in ((8, False), (1, True), (8, True)):
            with self.subTest(threads=threads, cache=cache):
                compilers = self.compilers(threads=threads, cache=cache)
                cold = self.pair(compilers)
                occupied = [c.get_cache_size_bytes() for c in compilers]
                hot = self.pair(compilers)
                self.assertEqual(
                    occupied, [c.get_cache_size_bytes() for c in compilers]
                )
                if cache:
                    self.assertTrue(all(size > 0 for size in occupied))
                else:
                    self.assertEqual(occupied, [0, 0])
                for pair in (cold, hot):
                    self.certify(pair)
                    verify_compiled_binding(pair[1], certificate, PROFILE)
                    self.assertEqual(
                        [compiled_fingerprint(a) for a in pair], fingerprints
                    )
                    self.assert_runtime_equal(pair)

    def test_distinct_schema_keys_share_rule_cache_without_changing_masks(self):
        # These are different whole-grammar keys but normalize to the same FSM.
        # XGrammar has no public rule hit counter. Account for retained rule
        # bytes separately from the two complete artifacts, then verify both.
        compilers = self.compilers()
        first = self.pair(compilers)
        first_sizes = [c.get_cache_size_bytes() for c in compilers]
        second = self.pair(compilers, "[gh]*[j][gh]*")
        fresh = self.pair(self.compilers(cache=False), "[gh]*[j][gh]*")
        second_sizes = [c.get_cache_size_bytes() for c in compilers]
        for index, (a, b) in enumerate(zip(first, second, strict=True)):
            self.assertEqual(
                json.loads(a.serialize_json())["grammar"]["per_rule_fsms"],
                json.loads(b.serialize_json())["grammar"]["per_rule_fsms"],
            )
            rule_bytes = first_sizes[index] - a.memory_size_bytes
            self.assertGreater(rule_bytes, 0)
            self.assertEqual(
                second_sizes[index] - a.memory_size_bytes - b.memory_size_bytes,
                rule_bytes,
            )
            # The original regex text is retained in Grammar, so two equivalent
            # source spellings need not have the same full-product fingerprint.
            self.assertEqual(
                compiled_fingerprint(b), compiled_fingerprint(fresh[index])
            )
        self.certify(second)
        self.assert_runtime_equal(second)

    def test_shared_native_compilers_handle_same_and_different_schema_concurrency(self):
        compilers = self.compilers()
        cases = (REGEX, "[hg]*j[hg]*", "[gh]*k[gh]*", "[gh]*")
        expected = {
            regex: [compiled_fingerprint(a) for a in self.pair(self.compilers(), regex)]
            for regex in cases
        }

        # Multiple callers share each compiler; every returned artifact is
        # certified before any request-specific Matcher would be created.
        def compile_and_validate(regex):
            pair = self.pair(compilers, regex)
            self.certify(pair)
            self.assertEqual([compiled_fingerprint(a) for a in pair], expected[regex])
            return regex

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            actual = list(pool.map(compile_and_validate, cases * 3))
        self.assertEqual(actual, list(cases * 3))

    def test_clear_rebuild_and_matcher_state_are_independent_of_cache_lifetime(self):
        compilers = self.compilers()
        before = self.pair(compilers)
        certificate = self.certify(before)
        active = xgr.GrammarMatcher(before[1])
        untouched = xgr.GrammarMatcher(before[1])
        self.assertTrue(active.accept_token(ord("j")))
        self.assertTrue(active.is_completed())
        self.assertFalse(untouched.is_completed())
        for compiler in compilers:
            self.assertGreater(compiler.get_cache_size_bytes(), 0)
            compiler.clear_cache()
            self.assertEqual(compiler.get_cache_size_bytes(), 0)
        rebuilt = self.pair(compilers)
        verify_compiled_binding(rebuilt[1], certificate, PROFILE)
        self.certify(rebuilt)
        self.assert_runtime_equal(rebuilt)
        # Clearing a compiler does not invalidate a request holding its ctx.
        self.assertTrue(active.accept_token(self.eos))
        self.assertTrue(active.is_terminated())
        self.assertFalse(untouched.is_completed())

    def test_small_native_budget_evicts_and_rebuilt_products_still_certify(self):
        compilers = self.compilers(limit=1000)
        originals = []
        for regex in (REGEX, "[gh]*k[gh]*", "[gh]*l[gh]*", "[gh]*m[gh]*"):
            pair = self.pair(compilers, regex)
            self.certify(pair)
            originals.append(pair)
        for index, compiler in enumerate(compilers):
            self.assertEqual(compiler.cache_limit_bytes, 1000)
            # Native LRU evicts before adding a newly computed item and may
            # exceed the nominal bound by that item. Do not claim a hard cap.
            self.assertLess(
                compiler.get_cache_size_bytes(),
                sum(pair[index].memory_size_bytes for pair in originals),
            )
        rebuilt = self.pair(compilers)
        self.certify(rebuilt)
        self.assertEqual(
            [compiled_fingerprint(a) for a in rebuilt],
            [compiled_fingerprint(a) for a in originals[0]],
        )
        self.assert_runtime_equal(rebuilt)

    def test_different_mapping_compilers_cannot_reuse_each_others_certificate(self):
        first_compilers = self.compilers()
        first = self.pair(first_compilers)
        certificate = self.certify(first)
        permutation = restricted_cycle(-1)
        alternate_info = build_raw_tokenizer_info(
            [permutation.apply(word) for word in self.vocab],
            vocab_size=self.width,
            stop_token_ids=[self.eos],
        )
        alternate = xgr.GrammarCompiler(
            alternate_info, max_threads=8, cache_enabled=True, cache_limit_bytes=65536
        ).compile_regex(
            rewrite_constraint("regex", REGEX, permutation, policy="jf_cjk")
        )
        certify_compiled_pair(first[0], alternate, permutation, profile_id=PROFILE)
        with self.assertRaises(CertificateError):
            verify_compiled_binding(alternate, certificate, PROFILE)
        first_compilers[1].clear_cache()
        self.assert_runtime_equal(self.pair(first_compilers))

    def test_known_native_trie_divergence_still_rejects_with_threads_and_cache(self):
        table = bytearray(range(256))
        table[ord("g")], table[ord("h")] = table[ord("h")], table[ord("g")]
        permutation = BytePermutation(bytes(table))
        vocab = [b"a", b"ag", b"ahxag", b"<eos>"]
        infos = [
            build_raw_tokenizer_info(words, vocab_size=4, stop_token_ids=[3])
            for words in (vocab, [permutation.apply(word) for word in vocab])
        ]
        for threads, cache in ((8, False), (1, True), (8, True)):
            with self.subTest(threads=threads, cache=cache):
                compilers = [
                    xgr.GrammarCompiler(
                        info,
                        max_threads=threads,
                        cache_enabled=cache,
                        cache_limit_bytes=65536,
                    )
                    for info in infos
                ]
                for _ in range(2):
                    pair = [
                        compiler.compile_regex(regex)
                        for compiler, regex in zip(
                            compilers, ("ahxag", "agxah"), strict=True
                        )
                    ]
                    masks = [xgr.allocate_token_bitmask(1, 4) for _ in pair]
                    for artifact, mask in zip(pair, masks, strict=True):
                        xgr.GrammarMatcher(artifact).fill_next_token_bitmask(mask)
                    self.assertFalse(torch.equal(*masks))
                    with self.assertRaises(CertificateError):
                        certify_compiled_pair(*pair, permutation, profile_id=PROFILE)


if __name__ == "__main__":
    unittest.main()

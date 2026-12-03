"""Complete-map fast proofs retain native and nondeterministic graph semantics."""

from __future__ import annotations

import copy
import unittest

import xgrammar as xgr

from mixed_tokenizer import scheme31_certificate as proof
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_schema import rewrite_constraint
from mixed_tokenizer.scheme31_verified import ValidatedPairContext, ValidatedTokenizer

PROFILE = "b13e9013-1acd-4943-94b5-c7cd2178f58c"


def graph_product(rows, *, start=0, ends=(), masks=None):
    """An isolated graph fixture; native serialization is covered separately."""
    return proof._Compiled({}, None, rows, start, frozenset(ends), masks or {}, "", 0)


def renumber(product, mapping):
    rows = [{} for _ in product.graph]
    for source, row in enumerate(product.graph):
        rows[mapping[source]] = {
            byte: tuple(sorted(mapping[target] for target in destinations))
            for byte, destinations in row.items()
        }
    return graph_product(
        rows,
        start=mapping[product.start],
        ends=[mapping[state] for state in product.ends],
        masks={mapping[state]: mask for state, mask in product.masks.items()},
    )


class CompleteGraphProofTests(unittest.TestCase):
    def check_graph(self, left, right, *, limits=None):
        return proof._isomorphism(
            left,
            right,
            bytes(range(256)),
            proof._Budget(limits or proof.CertificateLimits()),
        )

    def test_renumbered_unique_path_has_the_complete_expected_bijection(self):
        left = graph_product(
            [{103: (index + 1,)} for index in range(12)] + [{}],
            ends=[12],
            masks={index: 1 for index in range(12)},
        )
        expected = list(reversed(range(13)))
        self.assertEqual(self.check_graph(left, renumber(left, expected)), expected)

    def test_symmetric_nfa_still_uses_a_valid_complete_mapping(self):
        left = graph_product(
            [{103: (1, 2)}, {104: (3,)}, {104: (3,)}, {}],
            ends=[3],
            masks={0: 1, 1: 2, 2: 2},
        )
        right = renumber(left, [2, 0, 1, 3])
        actual = self.check_graph(left, right)
        self.assertTrue(
            proof._complete_mapping_matches(
                left,
                right,
                [left.graph, right.graph],
                actual,
                proof._Budget(proof.CertificateLimits()),
            )
        )

    def test_direct_mapping_rejects_each_semantic_fault_including_multiplicity(self):
        left = graph_product(
            [{103: (1, 1, 2)}, {104: (2,)}, {}],
            ends=[2],
            masks={0: 1, 1: 2},
        )
        faults = []
        for change in (
            lambda value: setattr(value, "start", 1),
            lambda value: setattr(value, "ends", frozenset([1])),
            lambda value: value.masks.update({0: 3}),
            lambda value: value.graph[0].update({103: (1, 2, 2)}),
            lambda value: value.graph[1].update({105: (2,)}),
        ):
            altered = copy.deepcopy(left)
            change(altered)
            faults.append(altered)
        for right in faults:
            with self.subTest(right=right):
                self.assertFalse(
                    proof._complete_mapping_matches(
                        left,
                        right,
                        [left.graph, right.graph],
                        [0, 1, 2],
                        proof._Budget(proof.CertificateLimits()),
                    )
                )
                with self.assertRaises(proof.CertificateError):
                    self.check_graph(left, right)
        self.assertFalse(
            proof._complete_mapping_matches(
                left,
                left,
                [left.graph, left.graph],
                [0, 1, 1],
                proof._Budget(proof.CertificateLimits()),
            )
        )

    def test_identity_does_not_bypass_existing_candidate_budget(self):
        product = graph_product([{103: (1,)}, {}], ends=[1], masks={0: 1})
        with self.assertRaises(proof.CertificateError) as raised:
            self.check_graph(
                product, product, limits=proof.CertificateLimits(max_graph_candidates=1)
            )
        self.assertEqual(raised.exception.code, "RESOURCE_LIMIT")

    def test_larger_native_infinite_fsm_certificate_and_runtime_masks(self):
        table = bytearray(range(256))
        table[103], table[104] = table[104], table[103]
        permutation = BytePermutation(bytes(table))
        vocab = [bytes([value]) for value in range(256)] + [b"<eos>"]
        contexts = [
            ValidatedTokenizer(
                proof.build_raw_tokenizer_info(
                    words, vocab_size=257, stop_token_ids=[256]
                )
            )
            for words in (vocab, [permutation.apply(word) for word in vocab])
        ]
        pair = ValidatedPairContext(*contexts, permutation, profile_id=PROFILE)
        pattern = "[gh]*j" * 48 + "[gh]*"
        mixed_pattern = rewrite_constraint(
            "regex", pattern, permutation, policy="jf_cjk"
        )
        products = [
            context.create_compiler(max_threads=8, cache_enabled=True).compile_regex(
                regex
            )
            for context, regex in zip(contexts, (pattern, mixed_pattern), strict=True)
        ]
        certificate = pair.certify(*products)
        self.assertEqual(certificate["checks"]["states"], 49)
        contexts[1].verify(products[1], certificate, PROFILE)
        matchers = [xgr.GrammarMatcher(product) for product in products]
        for token_id in [ord("g"), ord("j")] * 48 + [256]:
            masks = [xgr.allocate_token_bitmask(1, 257) for _ in matchers]
            flags = [
                matcher.fill_next_token_bitmask(mask)
                for matcher, mask in zip(matchers, masks, strict=True)
            ]
            self.assertEqual(flags[0], flags[1])
            self.assertEqual(masks[0].tolist(), masks[1].tolist())
            self.assertTrue(all(matcher.accept_token(token_id) for matcher in matchers))
        self.assertTrue(all(matcher.is_terminated() for matcher in matchers))


if __name__ == "__main__":
    unittest.main()

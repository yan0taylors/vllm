"""Actual native product correspondence, provenance and failure boundaries."""

from __future__ import annotations

import copy
import json
import unittest
from unittest.mock import patch

import xgrammar as xgr
from mixed_tokenizer import scheme31_certificate as proof
from mixed_tokenizer import scheme31_product_compare as product
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_verified import ValidatedPairContext, ValidatedTokenizer

PROFILE = "71e24ed4-c973-44c1-a458-d226b38e28f8"


class ProductComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        table = bytearray(range(256))
        table[103], table[104] = 104, 103
        cls.permutation = BytePermutation(bytes(table))
        words = [bytes([i]) for i in range(128)] + [b"(g)", b"()g", b"<eos>"]
        cls.reference = ValidatedTokenizer(
            xgr.TokenizerInfo(words, stop_token_ids=[130])
        )
        cls.mixed = ValidatedTokenizer(
            xgr.TokenizerInfo(
                [cls.permutation.apply(word) for word in words], stop_token_ids=[130]
            )
        )
        cls.pair = ValidatedPairContext(
            cls.reference, cls.mixed, cls.permutation, profile_id=PROFILE
        )
        cls.context = product.ProductPairContext(
            cls.reference,
            cls.mixed,
            cls.permutation,
            profile_id=PROFILE,
            validated_pair=cls.pair,
        )
        cls.compilers = [
            owner.create_compiler(max_threads=8, cache_enabled=True)
            for owner in (cls.reference, cls.mixed)
        ]

    def compile(self, method, original, rewritten):
        return (
            getattr(self.compilers[0], method)(original),
            getattr(self.compilers[1], method)(rewritten),
        )

    def test_actual_multirule_and_recursive_products_are_compared(self):
        cases = [
            ("compile_json_schema", {"type": "string"}, {"type": "string"}),
            (
                "compile_json_schema",
                {
                    "type": "object",
                    "properties": {"g": {"type": "string"}},
                    "required": ["g"],
                    "additionalProperties": False,
                },
                {
                    "type": "object",
                    "properties": {"h": {"type": "string"}},
                    "required": ["h"],
                    "additionalProperties": False,
                },
            ),
            (
                "compile_grammar",
                'root ::= "g" | "(" root ")"',
                'root ::= "h" | "(" root ")"',
            ),
            (
                "compile_json_schema",
                {"type": "string", "pattern": "g+"},
                {"type": "string", "pattern": "h+"},
            ),
        ]
        for method, left, right in cases:
            with self.subTest(method=method, request=left):
                a, b = self.compile(method, left, right)
                report = self.context.compare(a, b)
                self.assertEqual(report["status"], product.MATCH)
                self.assertFalse(report["runtime_proof"])
                self.assertEqual(report["runtime_equivalence"], "UNKNOWN")
                certificate = self.context.certify(a, b)
                product.validate_product_certificate(certificate, PROFILE)
                self.assertLess(len(json.dumps(certificate)), 2500)
                self.assertFalse(certificate["runtime_proof"])
                product.verify_product_binding(b, certificate, PROFILE, self.mixed)

    def test_same_language_different_lowering_remains_indeterminate(self):
        a, b = self.compile(
            "compile_json_schema",
            {"type": "string", "pattern": "^(新增|修复)(测试|文档)$"},
            {
                "type": "string",
                "pattern": r"^(\u65b0\u589e|\u4fee\u590d)(\u6d4b\u8bd5|\u6587\u6863)$",
            },
        )
        report = self.context.compare(a, b)
        self.assertEqual(report["status"], "INDETERMINATE")
        self.assertTrue(report["unknowns"])
        with self.assertRaisesRegex(proof.CertificateError, "PRODUCT_INDETERMINATE"):
            self.context.certify(a, b)

    def test_native_cache_divergence_is_not_hidden_by_graph_equivalence(self):
        words = [b"a", b"ag", b"ahxag", b"<eos>"]
        owners = [
            ValidatedTokenizer(xgr.TokenizerInfo(vocab, stop_token_ids=[3]))
            for vocab in (words, [self.permutation.apply(w) for w in words])
        ]
        context = product.ProductPairContext(
            *owners, self.permutation, profile_id=PROFILE
        )
        a = owners[0].create_compiler(cache_enabled=False).compile_regex("ahxag")
        b = owners[1].create_compiler(cache_enabled=False).compile_regex("agxah")
        report = context.compare(a, b)
        self.assertEqual(report["status"], "COMPILED_PRODUCT_DIFF")
        with self.assertRaisesRegex(proof.CertificateError, "PRODUCT_DIFFERENT"):
            context.certify(a, b)

    def test_foreign_unowned_and_rebound_products_reject_before_serialization(self):
        a, b = self.compile("compile_regex", "g+", "h+")
        foreign_owner = ValidatedTokenizer(self.mixed.tokenizer_info)
        foreign = foreign_owner.create_compiler().compile_regex("h+")
        unowned = xgr.CompiledGrammar.deserialize_json(
            b.serialize_json(), self.mixed.tokenizer_info
        )
        rebound = copy.copy(b)
        rebound._init_handle(self.compilers[1].compile_regex("a+")._handle)
        for candidate in (foreign, unowned, rebound):
            with self.subTest(candidate=type(candidate)):
                with patch.object(
                    product,
                    "_read_product",
                    side_effect=AssertionError("must not read"),
                ):
                    with self.assertRaisesRegex(
                        proof.CertificateError, "COMPILED_TOKENIZER_OWNERSHIP"
                    ):
                        self.context.compare(a, candidate)

    def test_wrong_same_metadata_vocabulary_cannot_use_the_original_owner(self):
        words = list(self.mixed.tokenizer_info.decoded_vocab)
        words[103] = b"wrong"
        owner = ValidatedTokenizer(xgr.TokenizerInfo(words, stop_token_ids=[130]))
        self.assertEqual(
            json.loads(owner.tokenizer_info.dump_metadata()),
            json.loads(self.mixed.tokenizer_info.dump_metadata()),
        )
        a = self.compilers[0].compile_regex("g")
        b = owner.create_compiler().compile_regex("h")
        with self.assertRaisesRegex(
            proof.CertificateError, "COMPILED_TOKENIZER_OWNERSHIP"
        ):
            self.context.compare(a, b)

    def test_validated_pair_reuse_never_repeats_full_ti_validation(self):
        with (
            patch.object(
                proof, "_tokenizer", side_effect=AssertionError("repeated TI snapshot")
            ),
            patch.object(
                proof,
                "_validate_tokenizer_relation",
                side_effect=AssertionError("repeated TI relation"),
            ),
        ):
            context = product.ProductPairContext(
                self.reference,
                self.mixed,
                self.permutation,
                profile_id=PROFILE,
                validated_pair=self.pair,
            )
            for left, right in (("g+", "h+"), ("g*", "h*"), ("g?", "h?")):
                a, b = self.compile("compile_regex", left, right)
                context.certify(a, b)

    def test_wrong_pair_profile_or_owner_is_not_reused(self):
        with self.assertRaisesRegex(proof.CertificateError, "PRODUCT_PAIR_BINDING"):
            product.ProductPairContext(
                self.mixed,
                self.reference,
                self.permutation,
                profile_id=PROFILE,
                validated_pair=self.pair,
            )

    def test_codepoint_domain_includes_surrogates_and_rejects_invalid_permutation(self):
        self.assertEqual(
            product._mapped_character_class((0, 0, 0x10FFFF), self.permutation.table),
            (0, (0, 0x10FFFF)),
        )
        self.assertEqual(
            product._mapped_character_class(
                (0, 0xD800, 0xDFFF), self.permutation.table
            ),
            (0, (0xD800, 0xDFFF)),
        )
        table = bytearray(range(256))
        table[65], table[0xC2] = 0xC2, 65
        bad = BytePermutation(bytes(table))
        words = [b"A", b"a", b"<eos>"]
        owners = [
            ValidatedTokenizer(xgr.TokenizerInfo(vocab, stop_token_ids=[2]))
            for vocab in (words, [bad.apply(w) for w in words])
        ]
        with self.assertRaisesRegex(proof.CertificateError, "PRODUCT_CODEPOINT_DOMAIN"):
            product.ProductPairContext(*owners, bad, profile_id=PROFILE)

    def test_nonbyte_auxiliary_actions_keep_original_token_ids_and_repeat_bounds(self):
        for grammar in ("root ::= Token(103)", "root ::= ExcludeToken(103)"):
            with self.subTest(grammar=grammar):
                a, b = self.compile("compile_grammar", grammar, grammar)
                self.assertEqual(self.context.compare(a, b)["status"], product.MATCH)
                changed = self.compilers[1].compile_grammar(
                    grammar.replace("103", "104")
                )
                self.assertNotEqual(
                    self.context.compare(a, changed)["status"], product.MATCH
                )
        a, b = self.compile(
            "compile_grammar",
            'root ::= item{20,40}\nitem ::= "g"',
            'root ::= item{20,40}\nitem ::= "h"',
        )
        self.assertEqual(self.context.compare(a, b)["status"], product.MATCH)

    def test_serialized_and_graph_resource_limits_reject(self):
        a, b = self.compile("compile_regex", "g+", "h+")
        for limits in (
            product.ProductComparisonLimits(max_serialized_bytes=16),
            product.ProductComparisonLimits(max_states=1),
        ):
            context = product.ProductPairContext(
                self.reference,
                self.mixed,
                self.permutation,
                profile_id=PROFILE,
                validated_pair=self.pair,
                limits=limits,
            )
            with self.assertRaisesRegex(
                proof.CertificateError, "PRODUCT_RESOURCE_LIMIT"
            ):
                context.compare(a, b)
        with self.assertRaises(ValueError):
            product.ProductComparisonLimits(timeout_seconds=float("inf"))

    def test_small_evidence_integrity_and_optional_debug_binding(self):
        a, b = self.compile("compile_regex", "g+", "h+")
        cert = self.context.certify(a, b)
        for key, value in (
            ("runtime_proof", True),
            ("comparator_version", "other"),
            ("comparison_report_sha256", "0" * 64),
        ):
            modified = copy.deepcopy(cert)
            modified[key] = value
            with self.assertRaises(proof.CertificateError):
                product.validate_product_certificate(modified, PROFILE)
        with self.assertRaisesRegex(proof.CertificateError, "PRODUCT_COMPILED_BINDING"):
            product.verify_product_binding(
                self.compilers[1].compile_regex("x+"), cert, PROFILE, self.mixed
            )
        changed = copy.deepcopy(cert)
        changed["stop_token_ids"].clear()
        self.assertEqual(self.context.certify(a, b), cert)

    def test_serialization_error_does_not_expose_schema_or_mapping(self):
        a, b = self.compile("compile_regex", "g+", "h+")
        with patch.object(
            type(a),
            "serialize_json",
            side_effect=RuntimeError("SECRET_SCHEMA pi=[1,2]"),
        ):
            with self.assertRaises(proof.CertificateError) as caught:
                self.context.compare(a, b)
        self.assertEqual(str(caught.exception), "PRODUCT_SERIALIZATION_INVALID")

    def test_regex_flags_execution_edges_and_full_id_cache_are_not_skipped(self):
        a, b = self.compile(
            "compile_json_schema",
            {"type": "string", "pattern": "g+"},
            {"type": "string", "pattern": "h+"},
        )
        left = json.loads(a.serialize_json())
        base = json.loads(b.serialize_json())
        grammar = base["grammar"]
        offset = next(
            offset
            for offset in grammar["grammar_expr_indptr"]
            if grammar["grammar_expr_data"][offset] == 12
        )
        changed = copy.deepcopy(base)
        changed["grammar"]["grammar_expr_data"][offset + 2] ^= 1
        samples = [changed]
        changed = copy.deepcopy(base)
        edge = next(
            edge
            for edge in changed["grammar"]["per_rule_fsms"][1][0][0]["edges"]["data_"]
            if edge[0] >= 0 and edge[0] == edge[1]
        )
        edge[0] = edge[1] = (edge[0] + 1) % 128
        samples.append(changed)
        changed = copy.deepcopy(base)
        changed["adaptive_token_mask_cache"][0][1].update(
            store_type=0,
            accepted_indices=[],
            rejected_indices=[],
            accepted_bitset=[],
            uncertain_indices=[],
        )
        samples.append(changed)
        # This is a normalization unit test, not an external-artifact admission.
        # Public compare() rejects such arbitrary proxies at ownership checks.
        for changed in samples:
            result = product._compare_snapshots(
                left,
                changed,
                product._snapshot_view(self.reference),
                product._snapshot_view(self.mixed),
                self.permutation.table,
            )
            self.assertNotEqual(result["status"], product.MATCH)


if __name__ == "__main__":
    unittest.main()

"""Bulk mask conversion preserves the word formula and strict scalar types."""

from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

import xgrammar as xgr

from mixed_tokenizer import scheme31_certificate as proof


def bitset(words, *, width=96):
    return {
        "store_type": 2,
        "accepted_indices": [],
        "rejected_indices": [],
        "accepted_bitset": [width, (width + 31) // 32, *words],
        "uncertain_indices": [],
    }


class BulkMaskTests(unittest.TestCase):
    def tokenizer(self, width=96):
        return proof._Tokenizer(
            {}, (), tuple(reversed(range(width))), width, (), (), (1 << width) - 1, ""
        )

    def test_bulk_words_match_independent_shift_formula_and_use_id_order(self):
        for words in (
            [0, 0, 0],
            [0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF],
            [0x80000001, 0x00100000, 0x80000000],
        ):
            expected = sum(word << (32 * index) for index, word in enumerate(words))
            self.assertEqual(
                proof._mask_bits(bitset(words), self.tokenizer()), expected
            )
        # A partial last word must still reject bits beyond the defined ID set.
        with self.assertRaises(proof.CertificateError) as raised:
            proof._mask_bits(bitset([0, 0, 2], width=65), self.tokenizer(65))
        self.assertEqual(raised.exception.code, "CACHE_NONORDINARY_ID")

    def test_wrong_word_type_and_range_keep_the_existing_error_code(self):
        for value in (True, False, 1.0, "1", None, -1, 1 << 32, 1 << 100):
            with self.subTest(value=value):
                with self.assertRaises(proof.CertificateError) as raised:
                    proof._mask_bits(bitset([0, value, 0]), self.tokenizer())
                self.assertEqual(raised.exception.code, "CACHE_BITSET_WORD")

    def test_boolean_header_is_not_an_integer_width(self):
        for header in ([True, 1, 0], [1, True, 0]):
            mask = bitset([0], width=1)
            mask["accepted_bitset"] = header
            with self.assertRaises(proof.CertificateError) as raised:
                proof._mask_bits(mask, self.tokenizer(1))
            self.assertEqual(raised.exception.code, "CACHE_BITSET_WIDTH")


class NativeJsonDecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ti = proof.build_raw_tokenizer_info(
            [bytes([value]) for value in range(256)] + [b"<eos>"],
            vocab_size=257,
            stop_token_ids=[256],
        )
        cls.compiled = xgr.GrammarCompiler(
            cls.ti, max_threads=1, cache_enabled=False
        ).compile_regex("[gh]*j[gh]*")

    def test_native_tokenizer_and_compiled_snapshots_match_stdlib_decode(self):
        native_decoder = proof._native_json_decode
        if native_decoder is None:
            self.skipTest("optional msgspec decoder is unavailable")
        for serialized in (self.ti.serialize_json(), self.compiled.serialize_json()):
            fast = proof._json(serialized, proof._Budget(proof.CertificateLimits()))
            with patch.object(proof, "_native_json_decode", None):
                slow = proof._json(serialized, proof._Budget(proof.CertificateLimits()))
            self.assertEqual(fast, slow)
        fast_snapshot = proof._compiled(
            self.compiled, proof._Budget(proof.CertificateLimits())
        )
        with patch.object(proof, "_native_json_decode", None):
            slow_snapshot = proof._compiled(
                self.compiled, proof._Budget(proof.CertificateLimits())
            )
        self.assertEqual(fast_snapshot, slow_snapshot)

    def test_malformed_json_and_typed_masks_reject_with_either_decoder(self):
        native_decoder = proof._native_json_decode
        for decoder in (native_decoder, None):
            with patch.object(proof, "_native_json_decode", decoder):
                for serialized in ("{", "[1,2]", '{"__VERSION__":"wrong"}'):
                    with self.assertRaises(proof.CertificateError):
                        proof._json(
                            serialized, proof._Budget(proof.CertificateLimits())
                        )
                # JSON true must remain a boolean; it cannot reuse the valid
                # integer-1 interpretation in either parser or bulk packing.
                import json

                mask = bitset([0, True, 0])
                envelope = {"__VERSION__": proof.SERIALIZATION_VERSION, "mask": mask}
                parsed = proof._json(
                    json.dumps(envelope), proof._Budget(proof.CertificateLimits())
                )
                self.assertIs(parsed["mask"]["accepted_bitset"][3], True)
                with self.assertRaises(proof.CertificateError):
                    proof._mask_bits(
                        copy.deepcopy(parsed["mask"]), BulkMaskTests().tokenizer()
                    )


if __name__ == "__main__":
    unittest.main()

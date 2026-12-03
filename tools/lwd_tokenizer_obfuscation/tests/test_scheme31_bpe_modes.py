"""Guard native whole-piece BPE and explicitly bound token-rank semantics.

The native HF model is the oracle for ignore_merges. Small counterexamples
distinguish that behavior from ordinary merge-list BPE without a model forward.
"""

import copy
import unittest
from uuid import uuid4

from tokenizers import Tokenizer, models

from mixed_tokenizer.bpe import ByteBPE, MergeRule
from mixed_tokenizer.codec import digest_json, encode_bytes
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.runtime import CONTROL_ROLES, MixedTokenizer


class NativeBPEModeTests(unittest.TestCase):
    def test_exact_piece_override_matches_native_hf_with_and_without_merges(self):
        vocab = {"a": 0, "b": 1, "c": 2, "ab": 3, "bc": 4, "abc": 5}
        # abc exists, but the merge list can only produce a + bc. This is
        # observable in GLM's ignore_merges mode and cannot be dropped offline.
        merges = [("b", "c"), ("a", "b")]
        rules = [MergeRule(b"b", b"c", 0, 4), MergeRule(b"a", b"b", 1, 3)]
        table = bytearray(range(256))
        table[97], table[103] = table[103], table[97]
        pi = BytePermutation(bytes(table))
        for enabled in (False, True):
            native = Tokenizer(models.BPE(vocab, merges, ignore_merges=enabled))
            mixed = ByteBPE(
                {pi.apply(k.encode()): v for k, v in vocab.items()},
                [
                    MergeRule(pi.apply(r.left), pi.apply(r.right), r.rank, r.result_id)
                    for r in rules
                ],
                ignore_merges=enabled,
            )
            for text in ("", "abc", "ab", "bca", "abcabc", "aaabc"):
                with self.subTest(enabled=enabled, text=text):
                    self.assertEqual(
                        mixed.encode_segment(pi.apply(text.encode())),
                        native.encode(text).ids,
                    )
        self.assertEqual(Tokenizer(models.BPE(vocab, merges)).encode("abc").ids, [0, 4])
        self.assertEqual(
            Tokenizer(models.BPE(vocab, merges, ignore_merges=True)).encode("abc").ids,
            [5],
        )

    def test_v2_semantics_are_bound_while_v1_keeps_ordinary_merge_behavior(self):
        payload = {
            "format": "mixed-byte-bpe-v1",
            "profile_id": str(uuid4()),
            "source": {
                "model_id": "unit/bpe",
                "revision": "fixture",
                "files_sha256": {"tokenizer.json": "1" * 64},
            },
            "permutation_commitment": "2" * 64,
            "model_vocab_size": 257,
            "ordinary_vocab": [[i, encode_bytes(bytes([i]))] for i in range(256)]
            + [[256, encode_bytes(b"ab")]],
            "merges": [],
            "added_tokens": [],
            "control_ids": {role: [] for role in CONTROL_ROLES},
            "input_contract": "canonical-presegmented-bytes-v1",
        }

        def runtime(value):
            return MixedTokenizer({"payload": value, "sha256": digest_json(value)})

        self.assertEqual(runtime(payload).encode_segment(b"ab"), [97, 98])
        extended = copy.deepcopy(payload)
        extended.update(
            format="mixed-byte-bpe-v2",
            bpe_options={"ignore_merges": True, "rank_kind": "merge_order"},
        )
        self.assertEqual(runtime(extended).encode_segment(b"ab"), [256])
        with self.assertRaises(ValueError):
            runtime(dict(payload, bpe_options=extended["bpe_options"]))
        changed = copy.deepcopy(extended)
        changed["bpe_options"]["ignore_merges"] = False
        with self.assertRaisesRegex(ValueError, "checksum"):
            MixedTokenizer({"payload": changed, "sha256": digest_json(extended)})

    def test_token_rank_allows_equivalent_splits_only_in_explicit_mode(self):
        vocab = {b"a": 0, b"b": 1, b"c": 2, b"ab": 3, b"bc": 4, b"abc": 5}
        rules = [
            MergeRule(b"a", b"b", 3, 3),
            MergeRule(b"b", b"c", 4, 4),
            MergeRule(b"a", b"bc", 5, 5),
            MergeRule(b"ab", b"c", 5, 5),
        ]
        with self.assertRaisesRegex(ValueError, "duplicates a rank"):
            ByteBPE(vocab, rules)
        bpe = ByteBPE(vocab, rules, ignore_merges=True, token_rank=True)
        self.assertEqual(bpe.encode_segment(b"abcabc"), [5, 5])
        with self.assertRaisesRegex(ValueError, "result ID"):
            ByteBPE(vocab, [MergeRule(b"a", b"b", 0, 3)], token_rank=True)


if __name__ == "__main__":
    unittest.main()

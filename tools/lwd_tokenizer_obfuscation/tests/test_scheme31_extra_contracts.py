"""Additional S3 coverage, without widening the frozen certificate/service path.

The pure-ID tests are native equivalence diagnostics, followed by an explicit
certificate rejection.  They do not register that feature as Demo-supported.
"""

from __future__ import annotations

import hashlib
import json
import random
import unittest
from pathlib import Path

import torch
import xgrammar as xgr

# Independent test expectations, already checked against production groups by
# P01/P02. Importing constants does not discover/run their test classes here.
from test_scheme31_profiles import CJK_EXPECTED, J0_EXPECTED, JF_EXPECTED, UTF8_EXPECTED
from transformers import AutoTokenizer

from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.scheme31_certificate import (
    CertificateError,
    build_raw_tokenizer_info,
    certify_compiled_pair,
)
from mixed_tokenizer.scheme31_profiles import validate_restricted_mapping
from mixed_tokenizer.scheme31_schema import rewrite_constraint

from paths import WORKSPACE

EVIDENCE_ROOT = Path(
    os.environ.get(
        "SCHEME31_EVIDENCE_ROOT",
        Path(__file__).resolve().parents[1] / "artifacts/evidence",
    )
)
REPORT = EVIDENCE_ROOT / "scheme31/extra_contracts_results.json"
PROFILE = "711d5ffb-4766-4822-8f6a-47ed9361ee75"
RESULTS = {}


def _record(name, result):
    RESULTS[name] = result
    REPORT.write_text(
        json.dumps(
            {"status": "PASS" if len(RESULTS) == 4 else "RUNNING", "groups": RESULTS},
            ensure_ascii=False,
            indent=2,
        )
    )


def setUpModule():
    RESULTS.clear()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({"status": "RUNNING", "groups": {}}))


def _permutation(groups=(), *, reverse=False, shuffled=False):
    table = bytearray(range(256))
    # Determinism is strictly a test fixture. Production uses secrets and has
    # no seed argument. Fresh Random instances prevent global PRNG interference.
    rng = random.Random(310020261111)
    for group in groups:
        targets = list(group)
        if shuffled:
            rng.shuffle(targets)
        elif reverse:
            targets.reverse()
        else:
            targets = targets[1:] + targets[:1]
        for original, target in zip(group, targets):
            table[original] = target
    return BytePermutation(bytes(table))


def _compiler(ti):
    return xgr.GrammarCompiler(ti, max_threads=1, cache_enabled=False)


def _valid_mask(matcher, width):
    bitmap = xgr.allocate_token_bitmask(1, width)
    needed = matcher.fill_next_token_bitmask(bitmap)
    # Set() can set undefined storage-tail bits. Compare every assigned ID,
    # including special/padding IDs, without treating an unassigned bit as ID.
    if width % 32:
        bitmap[0, -1] &= (1 << (width % 32)) - 1
    return needed, bitmap


class ExtraContractsTests(unittest.TestCase):
    def test_P03_RP0_through_RP7_all_bytes_and_65536_ordered_pairs(self):
        fixtures = [
            ("RP0", "jf_ascii", _permutation()),
            ("RP1", "jf_ascii", _permutation(JF_EXPECTED)),
            ("RP2", "jf_ascii", _permutation(JF_EXPECTED, reverse=True)),
            ("RP3", "jf_utf8", _permutation(JF_EXPECTED + UTF8_EXPECTED)),
            ("RP4", "jf_cjk", _permutation(JF_EXPECTED + CJK_EXPECTED)),
            ("RP5", "j0_utf8", _permutation(J0_EXPECTED + UTF8_EXPECTED)),
            ("RP6", "jf_cjk_leads", _permutation((bytes(range(229, 234)),))),
            ("RP7", "jf_cjk", _permutation(JF_EXPECTED + CJK_EXPECTED, shuffled=True)),
        ]
        self.assertEqual(
            fixtures[-1][2].table,
            _permutation(JF_EXPECTED + CJK_EXPECTED, shuffled=True).table,
        )
        details = []
        for name, policy, permutation in fixtures:
            with self.subTest(profile=name):
                validate_restricted_mapping(permutation, policy)
                self.assertEqual(sorted(permutation.table), list(range(256)))
                alphabet = bytes(range(256))
                self.assertEqual(
                    permutation.restore(permutation.apply(alphabet)), alphabet
                )
                pairs = 0
                for left in range(256):
                    for right in range(256):
                        original = bytes((left, right))
                        transformed = permutation.apply(original)
                        self.assertEqual(len(transformed), 2)
                        self.assertEqual(permutation.restore(transformed), original)
                        self.assertEqual(
                            transformed,
                            permutation.apply(bytes([left]))
                            + permutation.apply(bytes([right])),
                        )
                        pairs += 1
                self.assertEqual(pairs, 65_536)
                details.append(
                    {
                        "profile": name,
                        "bytes": 256,
                        "ordered_pairs": pairs,
                        "fixture_sha256": hashlib.sha256(permutation.table).hexdigest(),
                        "result": "PASS",
                    }
                )
        self.assertEqual(len(details), 8)
        _record("P03", details)

    def test_G02_full_qwen_actual_native_gate_for_five_repetitions(self):
        source = WORKSPACE / "report/work/obfuscated_s1/evidence"
        reference = load_reference(source)
        hf = AutoTokenizer.from_pretrained(source, local_files_only=True)
        original_ti = xgr.TokenizerInfo.from_huggingface(
            hf, vocab_size=reference.vocab_size
        )
        permutation = _permutation(JF_EXPECTED + CJK_EXPECTED)
        mixed_ti = build_raw_tokenizer_info(
            [permutation.apply(value) for value in original_ti.decoded_vocab],
            vocab_size=reference.vocab_size,
            stop_token_ids=original_ti.stop_token_ids,
        )
        expected = {
            "[gh]*": "CERTIFIED",
            "[gh]+": "SINGLE_ROOT_REQUIRED",
            # Unlike the literal empty regex, this syntax retains a native
            # helper even though its accepted language is the empty string.
            "[gh]{0,0}": "SINGLE_ROOT_REQUIRED",
            "[gh]{1,8}": "SINGLE_ROOT_REQUIRED",
            "[gh]{2,}": "SINGLE_ROOT_REQUIRED",
        }
        details = []
        for regex, outcome in expected.items():
            with self.subTest(regex=regex):
                transformed = rewrite_constraint(
                    "regex", regex, permutation, policy="jf_cjk"
                )
                a = _compiler(original_ti).compile_regex(regex)
                b = _compiler(mixed_ti).compile_regex(transformed)
                native = json.loads(a.serialize_json())
                try:
                    certificate = certify_compiled_pair(
                        a, b, permutation, profile_id=PROFILE
                    )
                except CertificateError as error:
                    self.assertEqual(error.code, outcome)
                    details.append(
                        {
                            "regex": regex,
                            "result": "EXPECTED_REJECTION",
                            "code": error.code,
                            "native_rules": len(native["grammar"]["rules"]),
                            "native_vocab_width": original_ti.vocab_size,
                            "meaning": "mathematical FSM; actual native helper outside certificate",
                        }
                    )
                else:
                    self.assertEqual(outcome, "CERTIFIED")
                    a_match, b_match = xgr.GrammarMatcher(a), xgr.GrammarMatcher(b)
                    na, ba = _valid_mask(a_match, original_ti.vocab_size)
                    nb, bb = _valid_mask(b_match, original_ti.vocab_size)
                    self.assertEqual(na, nb)
                    self.assertTrue(torch.equal(ba, bb))
                    details.append(
                        {
                            "regex": regex,
                            "result": "PASS",
                            "certificate": certificate,
                            "native_rules": len(native["grammar"]["rules"]),
                        }
                    )
        self.assertEqual(len(details), 5)
        self.assertEqual(sum(d["result"] == "PASS" for d in details), 1)
        _record("G02", details)

    def test_G01_numeric_token_Sequence_Or_native_operations_and_certificate_rejection(
        self,
    ):
        vocab = [b"g", b"h", b"j", b"q", "中文".encode(), b"\xff", b"", b"<eos>"]
        permutation = _permutation(JF_EXPECTED + CJK_EXPECTED)
        a_ti = build_raw_tokenizer_info(vocab, vocab_size=8, stop_token_ids=[7])
        b_ti = build_raw_tokenizer_info(
            [permutation.apply(v) for v in vocab], vocab_size=8, stop_token_ids=[7]
        )
        token = lambda i: {"type": "token", "token": i}
        exclude = lambda ids: {"type": "exclude_token", "exclude_tokens": ids}
        any_tokens = lambda ids: {"type": "any_tokens", "exclude_tokens": ids}
        sequence = lambda *items: {"type": "sequence", "elements": list(items)}
        either = lambda *items: {"type": "or", "elements": list(items)}
        cases = [
            (
                "Sequence(Token,Or,ExcludeToken)",
                sequence(token(0), either(token(1), token(2)), exclude([3, 7])),
                [[], [0], [0, 1], [0, 1, 2], [0, 2, 4]],
            ),
            (
                "Or(Sequence,Sequence(ExcludeToken,Token))",
                either(
                    sequence(token(0), any_tokens([3, 7])),
                    sequence(exclude([0, 7]), token(2)),
                ),
                [[], [0], [0, 1], [0, 1, 2], [1], [1, 2]],
            ),
            (
                "Sequence(AnyTokens,Token)",
                sequence(any_tokens([3, 7]), token(3)),
                [[], [0], [0, 1], [0, 1, 3]],
            ),
        ]
        details = []
        for name, content, prefixes in cases:
            tag = {"type": "structural_tag", "format": content}
            ca = _compiler(a_ti).compile_structural_tag(tag)
            cb = _compiler(b_ti).compile_structural_tag(tag)
            probes = 0
            for prefix in prefixes:
                a, b = xgr.GrammarMatcher(ca), xgr.GrammarMatcher(cb)
                for token_id in prefix:
                    self.assertTrue(a.accept_token(token_id))
                    self.assertTrue(b.accept_token(token_id))
                na, ba = _valid_mask(a, 8)
                nb, bb = _valid_mask(b, 8)
                self.assertEqual(na, nb)
                self.assertTrue(torch.equal(ba, bb))
                self.assertEqual(a.is_completed(), b.is_completed())
                # Every real/special/stop ID is probed on forks of every prefix,
                # not only the tokens selected by a generation sample.
                for token_id in range(8):
                    left, right = a.fork(), b.fork()
                    accepted_left = left.accept_token(token_id)
                    accepted_right = right.accept_token(token_id)
                    self.assertEqual(accepted_left, accepted_right)
                    self.assertEqual(left.is_terminated(), right.is_terminated())
                    self.assertEqual(left.is_completed(), right.is_completed())
                    if not left.is_terminated():
                        nl, bl = _valid_mask(left, 8)
                        nr, br = _valid_mask(right, 8)
                        self.assertEqual(nl, nr)
                        self.assertTrue(torch.equal(bl, br))
                    if accepted_left:
                        left.rollback(1)
                        right.rollback(1)
                        nl, bl = _valid_mask(left, 8)
                        nr, br = _valid_mask(right, 8)
                        self.assertEqual(nl, nr)
                        self.assertTrue(torch.equal(bl, br))
                        self.assertTrue(torch.equal(bl, ba))
                    probes += 1
            with self.assertRaises(CertificateError) as rejected:
                certify_compiled_pair(ca, cb, permutation, profile_id=PROFILE)
            details.append(
                {
                    "case": name,
                    "native_result": "PASS",
                    "prefixes": len(prefixes),
                    "all_id_operation_probes": probes,
                    "certificate": "EXPECTED_REJECTION",
                    "code": rejected.exception.code,
                    "service_support": "NOT_IMPLEMENTED",
                }
            )
        _record("G01_compositions", details)

    def test_R04_raw_byte_integrity_and_unsupported_text_boundaries(self):
        permutation = _permutation(JF_EXPECTED + CJK_EXPECTED)
        vocab = [b"\x00", b"\xff", b"\xc0\x80", b"\xe4", b"\xbd\xa0", b"g", b"<eos>"]
        a = build_raw_tokenizer_info(vocab, vocab_size=8, stop_token_ids=[6])
        b = build_raw_tokenizer_info(
            [permutation.apply(v) for v in vocab], vocab_size=8, stop_token_ids=[6]
        )
        self.assertEqual(a.decoded_vocab, vocab + [b""])
        self.assertEqual(b.decoded_vocab, [permutation.apply(v) for v in vocab] + [b""])
        ca = _compiler(a).compile_regex("g")
        cb = _compiler(b).compile_regex(
            rewrite_constraint("regex", "g", permutation, policy="jf_cjk")
        )
        certify_compiled_pair(ca, cb, permutation, profile_id=PROFILE)
        _, mask = _valid_mask(xgr.GrammarMatcher(ca), 8)
        allowed = [i for i in range(8) if (int(mask[0, i // 32]) >> (i % 32)) & 1]
        self.assertEqual(allowed, [5])
        rejected = []
        for kind, value, label in [
            ("regex", "g\x00h", "raw NUL regex"),
            ("regex", b"\xff", "bytes instead of regex text"),
            ("regex", "\ud800", "surrogate regex"),
            ("json", {"const": b"\xff"}, "non-JSON bytes const"),
            ("json", {"const": "\udfff"}, "surrogate JSON const"),
        ]:
            with self.assertRaises(ValueError):
                rewrite_constraint(kind, value, permutation, policy="jf_cjk")
            rejected.append({"boundary": label, "result": "EXPECTED_REJECTION"})
        _record(
            "R04",
            {
                "raw_tokenizer_bytes": "PASS",
                "literal_mask": "PASS",
                "text_boundaries": rejected,
                "scope": "RAW vocabulary bytes preserved; invalid schema text not admitted",
            },
        )


if __name__ == "__main__":
    unittest.main()

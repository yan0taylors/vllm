"""Actual XGrammar certificates, plus deliberate serialized-artifact faults.

No language-only oracle substitutes for the native compiled cache.  The small
fixtures make faults inspectable; the mandatory Qwen test uses all real tokens
and model padding slots from the pinned T01 source asset.
"""

from __future__ import annotations

import copy
import json
import os
import unittest
from pathlib import Path

import torch
import xgrammar as xgr

from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.scheme31_certificate import (
    CertificateError,
    CertificateLimits,
    build_raw_tokenizer_info,
    certify_compiled_pair,
    compiled_fingerprint,
    tokenizer_info_digest,
    verify_compiled_binding,
)
from mixed_tokenizer.scheme31_profiles import groups_for_policy
from mixed_tokenizer.scheme31_schema import rewrite_constraint

from paths import WORKSPACE

PROFILE = "b13e9013-1acd-4943-94b5-c7cd2178f58c"


def cycle(policy="jf_cjk"):
    table = bytearray(range(256))
    for group in groups_for_policy(policy):
        for index, value in enumerate(group):
            table[value] = group[(index + 1) % len(group)]
    return BytePermutation(bytes(table))


def compiler(ti):
    return xgr.GrammarCompiler(ti, max_threads=1, cache_enabled=False)


class ArtifactView:
    """Fault-injection view; native deserialization would reject some mutations."""

    def __init__(self, original, mutate):
        self.tokenizer_info = original.tokenizer_info
        self.data = json.loads(original.serialize_json())
        mutate(self.data)

    def serialize_json(self):
        return json.dumps(self.data)


class CertificateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.permutation = cycle()
        # Duplicate spellings, empty real token, half UTF-8, explicit EOS and
        # trailing padding are deliberately present without invented sentinels.
        cls.vocab = [bytes([i]) for i in range(256)] + [
            b"gh",
            b"jgh",
            b"gh",
            b"",
            b"<eos>",
        ]
        cls.stop = 260
        cls.ref_ti = build_raw_tokenizer_info(
            cls.vocab, vocab_size=264, stop_token_ids=[cls.stop]
        )
        cls.mix_ti = build_raw_tokenizer_info(
            [cls.permutation.apply(v) for v in cls.vocab],
            vocab_size=264,
            stop_token_ids=[cls.stop],
        )
        cls.regex = "[gh]*j[gh]*"
        cls.ref = compiler(cls.ref_ti).compile_regex(cls.regex)
        cls.mix = compiler(cls.mix_ti).compile_regex(
            rewrite_constraint("regex", cls.regex, cls.permutation, policy="jf_cjk")
        )

    def certify(self, ref=None, mix=None, **kwargs):
        return certify_compiled_pair(
            ref or self.ref,
            mix or self.mix,
            self.permutation,
            profile_id=PROFILE,
            **kwargs,
        )

    def assertRejected(self, value, expected, **kwargs):
        with self.assertRaises(CertificateError) as raised:
            self.certify(mix=value, **kwargs)
        self.assertEqual(raised.exception.code, expected)

    def test_general_infinite_fsm_native_and_bound_registry(self):
        result = self.certify()
        self.assertEqual(
            result["checks"],
            {"states": 2, "byte_edges": 5, "cache_states": 2, "ids_per_mask": 264},
        )
        verify_compiled_binding(self.mix, result, PROFILE)
        self.assertNotIn("permutation", result)
        self.assertEqual(result["special_token_ids"], [259, 261, 262, 263])

    def test_empty_regex_native_nullable_terminal_root(self):
        a = compiler(self.ref_ti).compile_regex("")
        b = compiler(self.mix_ti).compile_regex("")
        result = self.certify(ref=a, mix=b)
        self.assertEqual(result["checks"]["states"], 1)
        self.assertEqual(result["checks"]["cache_states"], 0)
        ma, mb = xgr.GrammarMatcher(a), xgr.GrammarMatcher(b)
        self.assertTrue(ma.is_completed() and mb.is_completed())
        ba, bb = xgr.allocate_token_bitmask(1, 264), xgr.allocate_token_bitmask(1, 264)
        self.assertEqual(ma.fill_next_token_bitmask(ba), mb.fill_next_token_bitmask(bb))
        self.assertTrue(torch.equal(ba, bb))
        self.assertFalse(ma.accept_token(ord("g")))
        self.assertFalse(mb.accept_token(ord("g")))
        self.assertTrue(ma.accept_token(self.stop))
        self.assertTrue(mb.accept_token(self.stop))
        self.assertTrue(ma.is_terminated() and mb.is_terminated())

    def test_native_operations_all_id_masks_failure_fork_rollback_reset(self):
        # Same numeric overrides, including an ordinary ID, are independent of
        # TI EOS classification and are applied after the same cache union.
        options = {"override_stop_tokens": [self.stop, 256]}
        a, b = (
            xgr.GrammarMatcher(self.ref, **options),
            xgr.GrammarMatcher(self.mix, **options),
        )

        def compare(left, right):
            ba, bb = (
                xgr.allocate_token_bitmask(1, 264),
                xgr.allocate_token_bitmask(1, 264),
            )
            self.assertEqual(
                left.fill_next_token_bitmask(ba), right.fill_next_token_bitmask(bb)
            )
            self.assertTrue(torch.equal(ba, bb))
            self.assertEqual(left.is_completed(), right.is_completed())
            self.assertEqual(left.is_terminated(), right.is_terminated())

        compare(a, b)
        # Failed input must preserve next-mask and completion, not just language.
        for token_id in [ord("a"), 263, self.stop]:
            self.assertFalse(a.accept_token(token_id))
            self.assertFalse(b.accept_token(token_id))
            compare(a, b)
        for token_id in [ord("g"), ord("h"), ord("j"), ord("g")]:
            self.assertTrue(a.accept_token(token_id))
            self.assertTrue(b.accept_token(token_id))
            compare(a, b)
        fa, fb = a.fork(), b.fork()
        self.assertTrue(fa.accept_token(self.stop))
        self.assertTrue(fb.accept_token(self.stop))
        self.assertTrue(fa.is_terminated() and fb.is_terminated())
        a.rollback(2)
        b.rollback(2)
        compare(a, b)
        a.reset()
        b.reset()
        compare(a, b)

    def test_all_three_cache_representations_use_token_ids(self):
        serialized = json.loads(self.mix_ti.serialize_json())
        sorted_ids = [row[0] for row in serialized["sorted_decoded_vocab"]]
        ordinary = set(sorted_ids)
        for kind in (0, 1, 2):

            def mutate(d, kind=kind):
                for _, mask in d["adaptive_token_mask_cache"]:
                    accepted = {sorted_ids[i] for i in mask["accepted_indices"]}
                    mask["store_type"] = kind
                    mask["accepted_indices"] = (
                        [i for i, t in enumerate(sorted_ids) if t in accepted]
                        if kind == 0
                        else []
                    )
                    mask["rejected_indices"] = (
                        [
                            i
                            for i, t in enumerate(sorted_ids)
                            if t in ordinary - accepted
                        ]
                        if kind == 1
                        else []
                    )
                    words = [0] * ((264 + 31) // 32)
                    for token_id in accepted:
                        words[token_id // 32] |= 1 << (token_id % 32)
                    mask["accepted_bitset"] = (
                        [264, len(words), *words] if kind == 2 else [0, 0]
                    )

            view = ArtifactView(self.mix, mutate)
            self.certify(mix=view)
            self.assertEqual(compiled_fingerprint(view), compiled_fingerprint(self.mix))
            native = xgr.CompiledGrammar.deserialize_json(
                view.serialize_json(), self.mix_ti
            )
            for options in ({}, {"override_stop_tokens": [self.stop, 256]}):
                a, b = (
                    xgr.GrammarMatcher(self.mix, **options),
                    xgr.GrammarMatcher(native, **options),
                )
                for complete in (False, True):
                    if complete:
                        self.assertTrue(a.accept_token(ord("j")))
                        self.assertTrue(b.accept_token(ord("j")))
                    ba, bb = (
                        xgr.allocate_token_bitmask(1, 264),
                        xgr.allocate_token_bitmask(1, 264),
                    )
                    self.assertEqual(
                        a.fill_next_token_bitmask(ba), b.fill_next_token_bitmask(bb)
                    )
                    # Native rejected-list storage sets unused bits in the last
                    # word, outside the defined width. DynamicBitset::All also
                    # masks these bits when calculating need_apply.
                    ba[0, -1] &= (1 << (264 % 32)) - 1
                    bb[0, -1] &= (1 << (264 % 32)) - 1
                    self.assertTrue(torch.equal(ba, bb))

    def test_state_renumbering_and_native_deserialization(self):
        def mutate(d):
            g = d["grammar"]
            fsm = g["complete_fsm"]
            ptr, data = fsm["edges"]["indptr_"], fsm["edges"]["data_"]
            rows = [[lo, hi, 1 - target] for lo, hi, target in data[ptr[1] : ptr[2]]]
            first_count = len(rows)
            rows += [[lo, hi, 1 - target] for lo, hi, target in data[ptr[0] : ptr[1]]]
            fsm["edges"] = {"data_": rows, "indptr_": [0, first_count, len(rows)]}
            p = g["per_rule_fsms"][0][0]
            p[0], p[1], p[2] = copy.deepcopy(fsm), 1, [0]
            for key, _ in d["adaptive_token_mask_cache"]:
                key[2] = 1 - key[2]

        view = ArtifactView(self.mix, mutate)
        native = xgr.CompiledGrammar.deserialize_json(
            view.serialize_json(), self.mix_ti
        )
        result = self.certify(mix=native)
        self.assertEqual(result["state_mapping"], [1, 0])
        matcher = xgr.GrammarMatcher(native)
        self.assertTrue(matcher.accept_token(ord("j")))
        self.assertTrue(matcher.is_completed())

    def test_cache_order_does_not_change_fingerprint(self):
        view = ArtifactView(
            self.mix, lambda d: d["adaptive_token_mask_cache"].reverse()
        )
        self.assertEqual(compiled_fingerprint(view), compiled_fingerprint(self.mix))

    def test_corrupted_cache_bit_is_rejected(self):
        def mutate(d):
            d["adaptive_token_mask_cache"][0][1]["accepted_indices"].pop()

        self.assertRejected(ArtifactView(self.mix, mutate), "GRAPH_OR_CACHE_MISMATCH")

    def test_missing_cache_and_unknown_extra_cache_rejected(self):
        self.assertRejected(
            ArtifactView(self.mix, lambda d: d["adaptive_token_mask_cache"].pop()),
            "CACHE_STATE_MISSING",
        )
        self.assertRejected(
            ArtifactView(
                self.mix,
                lambda d: d["adaptive_token_mask_cache"].append(
                    d["adaptive_token_mask_cache"][0]
                ),
            ),
            "CACHE_STATE_DUPLICATE_OR_UNUSED",
        )

    def test_uncertain_cache_rejected(self):
        self.assertRejected(
            ArtifactView(
                self.mix,
                lambda d: d["adaptive_token_mask_cache"][0][1].update(
                    uncertain_indices=[0]
                ),
            ),
            "UNCERTAIN_CACHE_UNSUPPORTED",
        )

    def test_corrupted_edge_and_per_rule_mismatch_rejected(self):
        def mutate(d):
            g = d["grammar"]
            g["complete_fsm"]["edges"]["data_"][0][0:2] = [32, 32]
            g["per_rule_fsms"][0][0][0] = copy.deepcopy(g["complete_fsm"])

        self.assertRejected(ArtifactView(self.mix, mutate), "GRAPH_OR_CACHE_MISMATCH")
        self.assertRejected(
            ArtifactView(
                self.mix,
                lambda d: d["grammar"]["complete_fsm"]["edges"]["data_"][0].__setitem__(
                    0, 32
                ),
            ),
            "PER_RULE_FSM_MISMATCH",
        )

    def test_auxiliary_grammar_capabilities_fail_closed(self):
        for index, value in [
            (2, 0),
            (4, 3),
            (5, 3),
            (6, "capture"),
            (7, True),
            (8, 0.5),
        ]:
            self.assertRejected(
                ArtifactView(
                    self.mix,
                    lambda d, index=index, value=value: d["grammar"]["rules"][
                        0
                    ].__setitem__(index, value),
                ),
                "AUXILIARY_RULE_UNSUPPORTED",
            )
        for regex in ["[gh]+", "(gh|jg)*h", "g*h*", "(g|hh)*", "(gh)*", "g(hg)*"]:
            compiled = compiler(self.mix_ti).compile_regex(regex)
            self.assertRejected(compiled, "SINGLE_ROOT_REQUIRED")

    def test_nullable_and_dfa_flags_are_verified(self):
        self.assertRejected(
            ArtifactView(
                self.mix, lambda d: d["grammar"].update(allow_empty_rule_ids=[0])
            ),
            "NULLABLE_FSM_MISMATCH",
        )
        self.assertRejected(
            ArtifactView(
                self.mix,
                lambda d: d["grammar"]["per_rule_fsms"][0][0].__setitem__(3, True),
            ),
            "FSM_DFA_FLAG_MISMATCH",
        )
        duplicate_ends = ArtifactView(
            self.mix,
            lambda d: d["grammar"]["per_rule_fsms"][0][0].__setitem__(2, [1, 1]),
        )
        self.assertRejected(duplicate_ends, "FSM_END_ORDER")
        # Native deserialization normalizes ends; certify the real canonical
        # object, not the pre-normalized caller-supplied serialization.
        native = xgr.CompiledGrammar.deserialize_json(
            duplicate_ends.serialize_json(), self.mix_ti
        )
        self.certify(mix=native)

    def test_unicode_lookahead_helper_is_explicitly_outside_certificate(self):
        # The known native Unicode lookahead hazard is not patched here. Its
        # helper/lookahead path never passes the external byte-FSM gate.
        grammar = "root ::= item [Ā-ā]\nitem ::= [gh]+\n"
        compiled = compiler(self.mix_ti).compile_grammar(grammar)
        rules = json.loads(compiled.serialize_json())["grammar"]["rules"]
        self.assertGreater(len(rules), 1)
        self.assertTrue(any(rule[2] >= 0 for rule in rules))
        self.assertRejected(compiled, "SINGLE_ROOT_REQUIRED")

    def test_pure_numeric_token_native_operations_but_certificate_rejects(self):
        # This independently checks the pure-ID principle. The present byte-FSM
        # verifier still rejects these auxiliary edges; this is not a supported
        # service registration path and must be reported separately.
        for spec in (
            {"type": "token", "token": ord("g")},
            {"type": "exclude_token", "exclude_tokens": [ord("a")]},
            {"type": "any_tokens", "exclude_tokens": [ord("a")]},
        ):
            tag = {"type": "structural_tag", "format": spec}
            ca = compiler(self.ref_ti).compile_structural_tag(tag)
            cb = compiler(self.mix_ti).compile_structural_tag(tag)
            a, b = xgr.GrammarMatcher(ca), xgr.GrammarMatcher(cb)
            for after in (False, True):
                if after:
                    self.assertTrue(a.accept_token(ord("g")))
                    self.assertTrue(b.accept_token(ord("g")))
                ba, bb = (
                    xgr.allocate_token_bitmask(1, 264),
                    xgr.allocate_token_bitmask(1, 264),
                )
                a.fill_next_token_bitmask(ba)
                b.fill_next_token_bitmask(bb)
                self.assertTrue(torch.equal(ba, bb))
                self.assertEqual(a.is_completed(), b.is_completed())
            a.rollback(1)
            b.rollback(1)
            self.assertEqual(a.is_completed(), b.is_completed())
            self.assertEqual(
                a.fork().accept_token(ord("g")), b.fork().accept_token(ord("g"))
            )
            with self.assertRaises(CertificateError):
                self.certify(ref=ca, mix=cb)

    def test_resource_limits_and_timeout_fail_closed(self):
        for invalid in (0, -1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                CertificateLimits(timeout_seconds=invalid)
        with self.assertRaises(ValueError):
            CertificateLimits(max_states=2.5)
        for limits in [
            CertificateLimits(max_states=1),
            CertificateLimits(max_edges=1),
            CertificateLimits(max_cache_entries=1),
            CertificateLimits(max_vocab_bytes=1),
            CertificateLimits(max_serialized_bytes=1),
            CertificateLimits(max_graph_candidates=1),
            CertificateLimits(timeout_seconds=1e-12),
        ]:
            self.assertRejected(self.mix, "RESOURCE_LIMIT", limits=limits)

    def test_tokenizer_width_stop_and_same_width_wrong_bytes(self):
        for width, stops, vocab in [
            (265, [260], self.vocab),
            (264, [259], self.vocab),
            (264, [260], list(reversed(self.vocab))),
        ]:
            ti = build_raw_tokenizer_info(vocab, vocab_size=width, stop_token_ids=stops)
            bad = compiler(ti).compile_regex(self.regex)
            with self.assertRaises(CertificateError):
                self.certify(mix=bad)
        with self.assertRaises(CertificateError):
            build_raw_tokenizer_info(
                {0: b"a", 2: b"b"}, vocab_size=3, stop_token_ids=[]
            )
        self.assertNotEqual(
            tokenizer_info_digest(self.ref_ti), tokenizer_info_digest(self.mix_ti)
        )

    def test_registry_tampering_and_profile_mismatch_rejected(self):
        result = self.certify()
        with self.assertRaises(CertificateError):
            verify_compiled_binding(
                self.mix, result, "1ed8d397-7a4e-43d4-ab63-59e206990dba"
            )
        result["vocab_size"] += 1
        with self.assertRaises(CertificateError):
            verify_compiled_binding(self.mix, result, PROFILE)

    def test_native_substring_trie_bug_remains_a_certificate_rejection(self):
        table = bytearray(range(256))
        table[ord("g")], table[ord("h")] = table[ord("h")], table[ord("g")]
        permutation = BytePermutation(bytes(table))
        vocab = [b"a", b"ag", b"ahxag", b"<eos>"]
        a = build_raw_tokenizer_info(vocab, vocab_size=4, stop_token_ids=[3])
        b = build_raw_tokenizer_info(
            [permutation.apply(v) for v in vocab], vocab_size=4, stop_token_ids=[3]
        )
        ca = compiler(a).compile_regex("ahxag")
        cb = compiler(b).compile_regex("agxah")
        ma, mb = xgr.GrammarMatcher(ca), xgr.GrammarMatcher(cb)
        ba, bb = xgr.allocate_token_bitmask(1, 4), xgr.allocate_token_bitmask(1, 4)
        ma.fill_next_token_bitmask(ba)
        mb.fill_next_token_bitmask(bb)
        self.assertFalse(
            torch.equal(ba, bb), "pinned native defect changed; re-audit required"
        )
        with self.assertRaises(CertificateError):
            certify_compiled_pair(ca, cb, permutation, profile_id=PROFILE)


class FullQwenCertificateTests(unittest.TestCase):
    def test_full_qwen_infinite_fsm_agent_enum_and_chinese_const(self):
        source = WORKSPACE / "report/work/obfuscated_s1/evidence"
        # Missing pinned assets is a test failure, never a silent native skip.
        reference = load_reference(source)
        vocab = dict(reference.vocab)
        for token in reference.tokenizer["added_tokens"]:
            vocab[token["id"]] = token["content"].encode("utf-8")
        permutation = cycle()
        from transformers import AutoTokenizer

        hf = AutoTokenizer.from_pretrained(source, local_files_only=True)
        ref_ti = xgr.TokenizerInfo.from_huggingface(hf, vocab_size=reference.vocab_size)
        raw_reference = build_raw_tokenizer_info(
            vocab,
            vocab_size=reference.vocab_size,
            stop_token_ids=reference.control_ids["tokenizer_eos"],
        )
        self.assertEqual(ref_ti.decoded_vocab, raw_reference.decoded_vocab)
        self.assertEqual(ref_ti.stop_token_ids, raw_reference.stop_token_ids)
        self.assertEqual(ref_ti.special_token_ids, raw_reference.special_token_ids)
        mix_ti = build_raw_tokenizer_info(
            {i: permutation.apply(v) for i, v in vocab.items()},
            vocab_size=reference.vocab_size,
            stop_token_ids=reference.control_ids["tokenizer_eos"],
        )
        cases = [
            ("regex", "[gh]*j[gh]*"),
            (
                "json",
                {
                    "enum": [
                        {"tool": "grep", "arguments": {"query": "bug", "path": "src"}},
                        {"tool": "read", "arguments": {"path": "README.md"}},
                    ]
                },
            ),
            (
                "json",
                {"const": {"工具": "检索", "参数": {"查询": "错误", "路径": "源码"}}},
            ),
        ]
        results = []
        for kind, spec in cases:
            with self.subTest(kind=kind, schema=spec):
                transformed = rewrite_constraint(
                    kind, spec, permutation, policy="jf_cjk"
                )
                a, b = compiler(ref_ti), compiler(mix_ti)
                ca = (
                    a.compile_regex(spec)
                    if kind == "regex"
                    else a.compile_json_schema(spec)
                )
                cb = (
                    b.compile_regex(transformed)
                    if kind == "regex"
                    else b.compile_json_schema(transformed)
                )
                certificate = certify_compiled_pair(
                    ca, cb, permutation, profile_id=PROFILE
                )
                self.assertEqual(certificate["vocab_size"], 248320)
                self.assertEqual(len(vocab), 248077)
                self.assertEqual(len(ref_ti.decoded_vocab), 248320)
                verify_compiled_binding(cb, certificate, PROFILE)
                results.append(
                    {
                        "kind": kind,
                        "certificate": certificate,
                        "reference_serialized_bytes": len(ca.serialize_json().encode()),
                        "mixed_serialized_bytes": len(cb.serialize_json().encode()),
                    }
                )
        output = Path(
            os.environ.get(
                "SCHEME31_EVIDENCE_ROOT",
                Path(__file__).resolve().parents[1] / "artifacts/evidence",
            )
        ) / "scheme31/full_qwen_certificates.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"status": "PASS", "cases": results}, indent=2))


if __name__ == "__main__":
    unittest.main()

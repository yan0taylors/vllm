"""Multibyte rollback and evidence-integrity regressions; no service is started.

The subprocess cases stop before service construction: -O fails at the entry
guard, and the missing-demo case fails while loading its first local asset.
All source/scripts/tests are hashed before and after this suite's execution.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import torch
import xgrammar as xgr

from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_certificate import (
    build_raw_tokenizer_info,
    certify_compiled_pair,
)
from mixed_tokenizer.scheme31_profiles import groups_for_policy
from mixed_tokenizer.scheme31_schema import rewrite_constraint

from paths import TOOL_ROOT as ROOT, WORKSPACE

EVIDENCE_ROOT = Path(
    os.environ.get("SCHEME31_EVIDENCE_ROOT", ROOT / "artifacts/evidence")
)
REPORT = EVIDENCE_ROOT / "scheme31/evidence_guards_results.json"
PROFILE = "de99b41c-f00b-4025-8ddf-62b8779691a2"
RECORDS = []
SOURCE_BEFORE = {}
START = 0.0


def _source_hashes():
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for directory in ("src", "scripts", "tests")
        for path in sorted((ROOT / directory).rglob("*.py"))
    }


def setUpModule():
    global SOURCE_BEFORE, START
    if not __debug__:
        raise RuntimeError("guard test evidence requires assertions enabled")
    RECORDS.clear()
    START = time.perf_counter()
    SOURCE_BEFORE = _source_hashes()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({"status": "RUNNING", "source_before": SOURCE_BEFORE}))


def tearDownModule():
    after = _source_hashes()
    complete = len(RECORDS) == 4 and len({r["test"] for r in RECORDS}) == 4
    stable = SOURCE_BEFORE == after
    REPORT.write_text(
        json.dumps(
            {
                "status": "PASS" if complete and stable else "INCOMPLETE_OR_FAILED",
                "tests_recorded": len(RECORDS),
                "skips": 0,
                "records": RECORDS,
                "source_before": SOURCE_BEFORE,
                "source_after": after,
                "source_unchanged": stable,
                "elapsed_seconds": round(time.perf_counter() - START, 3),
                "socket_services_started": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if not stable:
        raise AssertionError("source changed during evidence-guard tests")


def _permutation():
    table = bytearray(range(256))
    for group in groups_for_policy("jf_cjk"):
        for index, byte in enumerate(group):
            table[byte] = group[(index + 1) % len(group)]
    return BytePermutation(bytes(table))


def _mask(matcher, width):
    value = xgr.allocate_token_bitmask(1, width)
    needed = matcher.fill_next_token_bitmask(value)
    if width % 32:
        value[0, -1] &= (1 << (width % 32)) - 1
    return needed, value


def _runner_module():
    spec = importlib.util.spec_from_file_location(
        "scheme31_original_evidence_runner", ROOT / "scripts/run_tests.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_result(runner, *, count=29, mode="pass"):
    # These are actual inner unittest results, not objects that merely claim
    # success. The outer suite has zero skips or expected failures.
    def successful(_self):
        return None

    methods = {f"test_{index:02d}": successful for index in range(count)}
    if mode == "skip":

        def skipped(self):
            self.skipTest("intentional evidence-negative fixture")

        methods["test_00"] = skipped
    elif mode == "expected_failure":

        @unittest.expectedFailure
        def expected_failure(self):
            self.fail("intentional evidence-negative fixture")

        methods["test_00"] = expected_failure
    case_type = type("EvidenceFixture", (unittest.TestCase,), methods)
    if mode == "duplicate_ids":
        suite = unittest.TestSuite([case_type("test_00") for _ in range(count)])
    else:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(case_type)
    return unittest.TextTestRunner(
        stream=io.StringIO(), resultclass=runner.EvidenceResult
    ).run(suite)


class EvidenceGuardsTests(unittest.TestCase):
    def test_multibyte_accept_failure_fork_and_one_token_rollback(self):
        vocab = [bytes([i]) for i in range(256)] + [
            b"gh",
            b"jgh",
            b"jga",
            b"",
            b"<eos>",
        ]
        permutation = _permutation()
        ti_a = build_raw_tokenizer_info(vocab, vocab_size=264, stop_token_ids=[260])
        ti_b = build_raw_tokenizer_info(
            [permutation.apply(v) for v in vocab], vocab_size=264, stop_token_ids=[260]
        )
        ca = xgr.GrammarCompiler(
            ti_a, max_threads=1, cache_enabled=False
        ).compile_regex("[gh]*j[gh]*")
        cb = xgr.GrammarCompiler(
            ti_b, max_threads=1, cache_enabled=False
        ).compile_regex(
            rewrite_constraint("regex", "[gh]*j[gh]*", permutation, policy="jf_cjk")
        )
        certify_compiled_pair(ca, cb, permutation, profile_id=PROFILE)
        a, b = xgr.GrammarMatcher(ca), xgr.GrammarMatcher(cb)
        initial = _mask(a, 264)

        def compare(left, right, expected=None):
            na, ba = _mask(left, 264)
            nb, bb = _mask(right, 264)
            self.assertEqual(na, nb)
            self.assertTrue(torch.equal(ba, bb))
            self.assertEqual(left.is_completed(), right.is_completed())
            self.assertEqual(left.is_terminated(), right.is_terminated())
            if expected is not None:
                self.assertEqual(na, expected[0])
                self.assertTrue(torch.equal(ba, expected[1]))

        compare(a, b, initial)
        # j and g advance before a fails. The entire token must roll back,
        # without preserving its partly consumed bytes or a completion event.
        self.assertFalse(a.accept_token(258))
        self.assertFalse(b.accept_token(258))
        self.assertFalse(a.is_completed())
        compare(a, b, initial)
        # ID257 is one token containing three bytes and crosses the j edge.
        self.assertTrue(a.accept_token(257))
        self.assertTrue(b.accept_token(257))
        self.assertTrue(a.is_completed())
        compare(a, b)
        fa, fb = a.fork(), b.fork()
        fa.rollback(1)
        fb.rollback(1)
        self.assertFalse(fa.is_completed())
        compare(fa, fb, initial)
        # Fork rollback leaves the original completed matcher untouched.
        self.assertTrue(a.is_completed() and b.is_completed())
        a.rollback(1)
        b.rollback(1)
        self.assertFalse(a.is_completed())
        compare(a, b, initial)
        RECORDS.append(
            {
                "test": self.id(),
                "result": "PASS",
                "good_token_id": 257,
                "good_token_bytes": 3,
                "partial_failure_token_id": 258,
                "rollback_tokens": 1,
                "mask_width": 264,
            }
        )

    def test_evidence_complete_rejects_incomplete_real_results(self):
        runner = _runner_module()
        metrics = copy.deepcopy(runner.REQUIRED_METRICS)
        positive = _synthetic_result(runner)
        self.assertTrue(runner.evidence_complete(positive, metrics))
        checked = []
        for label, result in [
            ("empty", _synthetic_result(runner, count=0)),
            ("skip", _synthetic_result(runner, mode="skip")),
            ("expectedFailure", _synthetic_result(runner, mode="expected_failure")),
            ("duplicateIDs", _synthetic_result(runner, mode="duplicate_ids")),
            ("insufficient_test_count", _synthetic_result(runner, count=28)),
        ]:
            self.assertFalse(runner.evidence_complete(result, metrics), label)
            checked.append(label)
        for key, expected in runner.REQUIRED_METRICS.items():
            insufficient = copy.deepcopy(metrics)
            insufficient[key] = (
                expected[:-1] if isinstance(expected, list) else expected - 1
            )
            self.assertFalse(runner.evidence_complete(positive, insufficient), key)
            checked.append("insufficient_metric:" + key)
        self.assertFalse(runner.evidence_complete(positive, {}))
        incomplete_records = _synthetic_result(runner)
        incomplete_records.records.pop()
        self.assertFalse(runner.evidence_complete(incomplete_records, metrics))
        RECORDS.append(
            {
                "test": self.id(),
                "result": "PASS",
                "negative_cases": checked,
                "missing_metrics_rejected": True,
                "missing_record_rejected": True,
                "positive_control_tests": positive.testsRun,
            }
        )

    def _invoke_e2e(self, root, *, optimized=False):
        command = [sys.executable]
        if optimized:
            command.append("-O")
        command.extend(
            [
                "-B",
                str(ROOT / "scripts/run_scheme31_e2e.py"),
                "--source-dir",
                str(WORKSPACE / "report/work/obfuscated_s1/evidence"),
                "--native-model",
                str(WORKSPACE / "prototype/artifacts/task02-tiny-model"),
                "--demo",
                str(root / "missing-demo"),
                "--logs",
                str(root / "logs"),
                "--report",
                str(root / "report.json"),
            ]
        )
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return subprocess.run(
            command,
            check=False,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_optimized_python_refused_at_e2e_entry(self):
        with tempfile.TemporaryDirectory(prefix="scheme31-optimized-") as temporary:
            directory = Path(temporary)
            result = self._invoke_e2e(directory, optimized=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("E2E evidence requires assertions enabled", result.stderr)
            self.assertFalse((directory / "report.json").exists())
            self.assertFalse((directory / "logs").exists())
            RECORDS.append(
                {
                    "test": self.id(),
                    "result": "PASS",
                    "subprocess_returncode": result.returncode,
                    "rejection": "assertions disabled",
                    "service_started": False,
                }
            )

    def test_missing_demo_replaces_stale_pass_before_asset_failure(self):
        with tempfile.TemporaryDirectory(prefix="scheme31-stale-pass-") as temporary:
            directory = Path(temporary)
            report_path = directory / "report.json"
            report_path.write_text(
                json.dumps({"status": "PASS", "old_evidence_marker": True})
            )
            result = self._invoke_e2e(directory)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("FileNotFoundError", result.stderr)
            self.assertIn(
                "missing-demo/service/tokenizer/mixed_tokenizer.json", result.stderr
            )
            current = json.loads(report_path.read_text())
            self.assertNotEqual(current["status"], "PASS")
            self.assertNotIn("old_evidence_marker", current)
            self.assertEqual(current["records"], [])
            # The missing first asset fails before any legacy.server invocation.
            self.assertEqual(list((directory / "logs").iterdir()), [])
            RECORDS.append(
                {
                    "test": self.id(),
                    "result": "PASS",
                    "subprocess_returncode": result.returncode,
                    "status_after_failure": current["status"],
                    "service_started": False,
                    "limitation": "early asset failures leave RUNNING rather than unified FAILED",
                }
            )


if __name__ == "__main__":
    unittest.main()

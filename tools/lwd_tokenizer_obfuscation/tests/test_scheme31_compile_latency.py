"""Check measurement policy and first-use accounting without timing a model."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mixed_tokenizer.permutation import BytePermutation

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location(
    "scheme31_latency_test_target", SCRIPTS / "measure_scheme31_compile_latency.py"
)
latency = importlib.util.module_from_spec(spec)
spec.loader.exec_module(latency)


class CompileLatencyAccountingTests(unittest.TestCase):
    def test_policy_comes_from_actual_demo_and_conflicts_reject(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                latency.load_demo_policy(root)
            (root / "preparation.json").write_text(json.dumps({"policy": "jf_cjk"}))
            self.assertEqual(latency.load_demo_policy(root), "jf_cjk")
            (root / "service").mkdir()
            (root / "service/scheme31-config.json").write_text(
                json.dumps({"policy": latency.EXTENDED_POLICY})
            )
            with self.assertRaises(ValueError):
                latency.load_demo_policy(root)
            (root / "preparation.json").write_text(
                json.dumps({"policy": latency.EXTENDED_POLICY})
            )
            self.assertEqual(latency.load_demo_policy(root), latency.EXTENDED_POLICY)

    def test_new_cases_extend_but_do_not_replace_legacy_baselines(self):
        old = latency.benchmark_cases("jf_cjk", True)
        new = latency.benchmark_cases(latency.EXTENDED_POLICY, True)
        self.assertEqual(len(old), 8)
        self.assertEqual(new[: len(old)], old)
        self.assertEqual(len(new), 12)
        self.assertEqual(
            {name for name, _, _ in new[len(old) :]},
            {"nested_agent_json", "chinese_pattern", "json_pointer", "casefold_macro"},
        )
        self.assertEqual(
            latency.benchmark_cases(latency.EXTENDED_POLICY, False), latency.EXAMPLES
        )

    def test_first_use_cannot_be_hidden_by_fast_repeated_cold_samples(self):
        rows = [
            {"scenario": "first_use", "added_business_ms": 301},
            {"scenario": "cold", "added_business_ms": 90},
            {"scenario": "hot", "added_business_ms": 1},
        ]
        result = latency.threshold_result(rows, 300)
        self.assertFalse(result["passed"])
        self.assertEqual(result["observed_first_use_and_cold_max_added_ms"], 301)
        self.assertEqual(result["gate_scenarios"], ["first_use", "cold"])
        rows[0]["added_business_ms"] = 299
        self.assertTrue(latency.threshold_result(rows, 300)["passed"])
        rows[1]["added_business_ms"] = 300
        self.assertFalse(latency.threshold_result(rows, 300)["passed"])
        with self.assertRaises(ValueError):
            latency.threshold_result(rows[1:], 300)

    def test_added_product_cases_are_native_valid(self):
        # Check both native validity and the production rewrite entry point.
        # Native-only validity would miss unsupported inline-flag fixture forms.
        for name, kind, schema in latency.PRODUCT_EXTENDED_EXAMPLES:
            with self.subTest(name=name):
                latency.native_frontend({kind: schema})
                rewritten = latency.rewriter_module.rewrite_constraint(
                    kind,
                    schema,
                    BytePermutation(bytes(range(256))),
                    policy=latency.EXTENDED_POLICY,
                )
                latency.native_frontend({kind: rewritten})

    def test_rewrite_timer_observes_the_shared_live_registration_call_site(self):
        timings = latency.Timings()
        timings.active = True
        original = latency.rewriter_module.rewrite_constraint

        def measured(*args, **kwargs):
            return timings.call("rewrite_ms", original, *args, **kwargs)

        with patch.object(latency.rewriter_module, "rewrite_constraint", measured):
            latency.registration_module.rewrite_native_constraint(
                "regex",
                "[gi]*",
                BytePermutation(bytes(range(256))),
                policy=latency.EXTENDED_POLICY,
            )
        self.assertEqual(timings.values["rewrite_ms_calls"], 1)


if __name__ == "__main__":
    unittest.main()

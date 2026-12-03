"""Regression guards for complete-output and full-token-path test evidence."""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import xgrammar as xgr

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CoverageGuardsTests(unittest.TestCase):
    def test_prefix_acceptance_is_not_complete_output_membership(self):
        runner = script("run_scheme31_product_coverage")
        info = xgr.TokenizerInfo([b"a", b"b", b"<eos>"], stop_token_ids=[2])
        compiled = xgr.GrammarCompiler(info).compile_regex("ab")
        self.assertEqual(
            runner.accepts(compiled, text="a"),
            {"accepted": True, "completed": False},
        )
        self.assertEqual(
            runner.accepts(compiled, text="ab"),
            {"accepted": True, "completed": True},
        )

    def test_equal_rejection_after_complete_prefix_is_not_a_valid_witness(self):
        runner = script("run_scheme31_product_coverage")
        info = xgr.TokenizerInfo([b"a", b"b", b"<eos>"], stop_token_ids=[2])
        compiled = xgr.GrammarCompiler(info).compile_regex("a")
        trace = runner.replay(compiled, compiled, [0, 1], [2])
        self.assertTrue(trace["acceptance_equal"])
        self.assertTrue(trace["witness_completed"])
        self.assertFalse(trace["witness_all_tokens_accepted"])
        self.assertTrue(
            runner.replay(compiled, compiled, [0], [2])["witness_all_tokens_accepted"]
        )

    def test_optimized_python_cannot_publish_coverage_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-O",
                    str(ROOT / "scripts" / "run_scheme31_product_coverage.py"),
                    "--source-dir",
                    directory,
                    "--demo",
                    directory,
                    "--output",
                    str(Path(directory) / "out"),
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(
                "coverage evidence requires assertions enabled", result.stderr
            )
            self.assertFalse((Path(directory) / "out").exists())

    def test_new_policy_cannot_write_incompatible_legacy_static_artifacts(self):
        prepare = script("prepare_scheme31_demo")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out"
            with self.assertRaisesRegex(ValueError, "requires dynamic admission"):
                prepare.prepare(
                    SimpleNamespace(
                        legacy_static=True,
                        policy=prepare.EXTENDED_POLICY,
                        output=output,
                    )
                )
            self.assertFalse(output.exists())

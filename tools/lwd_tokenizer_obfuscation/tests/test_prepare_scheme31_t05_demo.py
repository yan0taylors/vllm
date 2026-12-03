"""Small orchestration checks; full tokenizer/model artifacts are integration work."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mixed_tokenizer.permutation import BytePermutation

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location(
    "prepare_t05_test", SCRIPTS / "prepare_scheme31_t05_demo.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PreparationTests(unittest.TestCase):
    def args(self, output):
        return Namespace(
            source_dir=Path("source"),
            native_model=Path("native"),
            output=output,
            test_cycle=False,
        )

    def test_complete_native_defaults_and_xml_subgroup_are_explicit(self):
        args = module.base_arguments(self.args(Path("new-deployment")))
        self.assertEqual(args.policy, "jf_casefold_cjk134")
        self.assertTrue(args.preserve_xml_delimiters)
        self.assertFalse(args.legacy_static)
        self.assertFalse(args.test_cycle)
        self.assertFalse(args.debug_full_validation)
        self.assertEqual(args.compiler_threads, 8)
        self.assertEqual(args.compiler_cache_mb, 512)
        self.assertFalse(args.disable_compiler_cache)
        self.assertEqual(args.validation_cache_capacity, 128)
        self.assertEqual(args.verified_cache_capacity, 128)
        self.assertEqual(args.admission_store_capacity, 1024)

    def test_wrapper_exports_bounded_metadata_and_preserves_base_report(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "fresh"
            runtime = SimpleNamespace(
                profile_id="profile",
                artifact_digest="digest",
                permutation_commitment="commitment",
            )

            def build(args):
                (args.output / "service").mkdir(parents=True)
                (args.output / "preparation.json").write_text(
                    json.dumps(
                        {
                            "status": "PREPARED_FOR_ONLINE_VERIFICATION",
                            "offline_schema_compilations": 0,
                        }
                    )
                )

            with (
                patch.object(module.base, "prepare", side_effect=build) as base_prepare,
                patch.object(module.MixedTokenizer, "from_file", return_value=runtime),
                patch.object(
                    module,
                    "load_trusted_mapping",
                    return_value=BytePermutation(bytes(range(256))),
                ),
                patch.object(
                    module.AutoTokenizer, "from_pretrained", return_value=object()
                ),
                patch.object(
                    module.scheme31_reasoning,
                    "build_reasoning_profile",
                    return_value={"numeric": 12},
                ),
                patch.object(
                    module, "build_text_config", return_value={"images": [1, 2, 3]}
                ),
            ):
                result = module.prepare(self.args(output))
            base_prepare.assert_called_once()
            self.assertEqual(result["offline_schema_compilations"], 0)
            self.assertEqual(result["effective_movable_set_size"], 132)
            self.assertEqual(result["actual_changed_bytes"], 0)
            self.assertEqual(
                result["default_request_template_kwargs"], {"enable_thinking": False}
            )
            self.assertEqual(
                result["reasoning_enabled_trusted_options"],
                {"reasoning_parser": "qwen3"},
            )
            self.assertEqual(
                json.loads((output / "service/reasoning-profile.json").read_text()),
                {"numeric": 12},
            )
            self.assertEqual(
                json.loads((output / "service/text-config.json").read_text()),
                {"images": [1, 2, 3]},
            )
            self.assertIn(
                "--reasoning-parser-plugin", result["reasoning_enabled_server_args"]
            )

    def test_exclusive_metadata_write_does_not_overwrite_previous_deployment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.json"
            path.write_text("original")
            with self.assertRaises(FileExistsError):
                module._write_new(path, {"replacement": True})
            self.assertEqual(path.read_text(), "original")


if __name__ == "__main__":
    unittest.main()

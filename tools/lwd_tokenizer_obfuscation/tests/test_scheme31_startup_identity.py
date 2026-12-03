"""Artifact software identity is portable but detects semantic code changes."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mixed_tokenizer.scheme31_startup_identity import (
    _source_identity,
    software_identity,
)


class StartupSoftwareIdentityTests(unittest.TestCase):
    def test_capabilities_select_only_their_optional_artifact_dependencies(self):
        with (
            patch(
                "mixed_tokenizer.scheme31_startup_identity._source_identity",
                return_value={"sha256": "fixed", "files": 1, "bytes": 1},
            ),
            patch(
                "mixed_tokenizer.scheme31_startup_identity.metadata.version",
                return_value="1.0.0",
            ),
            patch(
                "mixed_tokenizer.scheme31_startup_identity.find_spec",
                return_value=SimpleNamespace(origin="/site/xgrammar/__init__.py"),
            ),
        ):
            plain = software_identity()
            grammar = software_identity({"structured_outputs": True})
            reasoning = software_identity({"reasoning": True})
            multimodal = software_identity({"multimodal": True})
        self.assertEqual(
            set(plain["dependencies"]), {"vllm", "tokenizers", "transformers"}
        )
        self.assertIn("xgrammar", grammar["dependencies"])
        self.assertIn("xgrammar", grammar["python_sources"])
        self.assertIn("regex", reasoning["dependencies"])
        self.assertNotIn("torch", reasoning["dependencies"])
        self.assertTrue(
            {"torch", "numpy", "Pillow", "msgspec"} <= set(multimodal["dependencies"])
        )
        self.assertNotIn("xgrammar", multimodal["dependencies"])

    def test_vllm_platform_build_suffix_alone_does_not_invalidate_artifacts(self):
        with (
            patch(
                "mixed_tokenizer.scheme31_startup_identity._source_identity",
                return_value={"sha256": "fixed", "files": 1, "bytes": 1},
            ),
            patch(
                "mixed_tokenizer.scheme31_startup_identity.metadata.version"
            ) as version,
        ):
            version.side_effect = lambda name: "0.32.0+cpu" if name == "vllm" else "1.0"
            cpu = software_identity()
            version.side_effect = lambda name: (
                "0.32.0+ascend" if name == "vllm" else "1.0"
            )
            ascend = software_identity()
        self.assertEqual(cpu, ascend)
        self.assertEqual(cpu["dependencies"]["vllm"], "0.32.0")

    def test_unrelated_service_sources_do_not_invalidate_selected_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            package = Path(temporary)
            (package / "interpreter.py").write_text("TOKEN_ID = 42\n")
            unrelated = package / "scheduler.py"
            unrelated.write_text("BATCH_SIZE = 4\n")
            before = _source_identity(package, ("interpreter.py",))
            unrelated.write_text("BATCH_SIZE = 8\n")
            (package / "startup_catalog.py").write_text("CACHE_SIZE = 16\n")
            self.assertEqual(before, _source_identity(package, ("interpreter.py",)))

    def test_dependency_upgrade_changes_public_software_identity(self):
        with (
            patch(
                "mixed_tokenizer.scheme31_startup_identity._source_identity",
                return_value={"sha256": "fixed", "files": 1, "bytes": 1},
            ),
            patch(
                "mixed_tokenizer.scheme31_startup_identity.metadata.version",
                return_value="1.0.0",
            ) as version,
        ):
            before = software_identity()
            version.side_effect = lambda name: (
                "1.0.1" if name == "tokenizers" else "1.0.0"
            )
            after = software_identity()
        self.assertNotEqual(before, after)
        self.assertEqual(after["dependencies"]["tokenizers"], "1.0.1")

    def test_missing_required_dependency_cannot_reuse_a_known_identity(self):
        with (
            patch(
                "mixed_tokenizer.scheme31_startup_identity.metadata.version",
                side_effect=metadata.PackageNotFoundError("vllm"),
            ),
            self.assertRaises(metadata.PackageNotFoundError),
        ):
            software_identity()

    def test_same_sources_relocated_to_another_machine_root_have_same_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            trusted = Path(temporary) / "trusted"
            cloud = Path(temporary) / "cloud"
            (trusted / "parser").mkdir(parents=True)
            (trusted / "parser" / "control.py").write_text("TOKEN_ID = 42\n")
            shutil.copytree(trusted, cloud)
            self.assertEqual(_source_identity(trusted), _source_identity(cloud))

    def test_source_change_invalidates_identity_within_the_same_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            package = Path(temporary)
            source = package / "grammar.py"
            source.write_text("TOKEN_ID = 42\n")
            before = _source_identity(package)
            source.write_text("TOKEN_ID = 43\n")
            self.assertNotEqual(before["sha256"], _source_identity(package)["sha256"])

    def test_platform_binaries_and_bytecode_do_not_change_source_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            package = Path(temporary)
            (package / "runtime.py").write_text("VALUE = 1\n")
            before = _source_identity(package)
            (package / "native.so").write_bytes(b"CPU build")
            (package / "__pycache__").mkdir()
            (package / "__pycache__" / "generated.py").write_text("BUILD = 'NPU'\n")
            self.assertEqual(before, _source_identity(package))

    def test_source_rename_changes_identity_even_with_identical_contents(self):
        with tempfile.TemporaryDirectory() as temporary:
            package = Path(temporary)
            source = package / "native_parser.py"
            source.write_text("VALUE = 1\n")
            before = _source_identity(package)
            source.rename(package / "different_parser.py")
            self.assertNotEqual(before["sha256"], _source_identity(package)["sha256"])


if __name__ == "__main__":
    unittest.main()

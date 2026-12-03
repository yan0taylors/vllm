"""Startup-manifest version checks, rebuild selection and producer records."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mixed_tokenizer import scheme31_startup as startup


class SoftwareProjectionTests(unittest.TestCase):
    def test_grammar_backend_is_bound(self):
        manifest = {
            "capabilities": {"structured_outputs": True, "native_text": True},
            "effective_config": {"grammar": {"backend": "guidance"}},
        }
        capabilities = startup._manifest_software_capabilities(manifest)
        self.assertEqual(capabilities["backend"], "guidance")
        self.assertTrue(capabilities["structured_outputs"])

    def test_deferred_backend_catalog_skips_the_backend_dependency(self):
        manifest = {
            "capabilities": {"structured_outputs": True, "native_text": True},
            "constraint_backends": {"mode": "auto"},
            "effective_config": {"grammar": {"backend": "auto"}},
        }
        capabilities = startup._manifest_software_capabilities(manifest)
        self.assertFalse(capabilities["structured_outputs"])
        self.assertTrue(capabilities["backend_lifecycle"])

    def test_manifest_without_projection_is_not_compared(self):
        self.assertTrue(startup.software_identity_matches({}))


class StartupRebuildTests(unittest.TestCase):
    def setUp(self):
        startup._REBUILT_IN_PROCESS = False
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def _manifest(self, name, software):
        path = self.root / name
        document = {
            "format": startup.STARTUP_FORMAT,
            "binding": {"profile_id": "p", "artifact_sha256": "a"},
            "effective_config": {"software": software},
            "capabilities": {"native_text": True},
            "assets": {},
            "files_sha256": {},
        }
        path.write_text(json.dumps(document), encoding="utf-8")
        document["_manifest_path"] = str(path)
        return path, document

    def _producer(self, argv=None):
        (self.root / "producer.json").write_text(
            json.dumps(
                {
                    "format": startup.PRODUCER_FORMAT,
                    "demo": str(self.root / "demo"),
                    "source_tokenizer": str(self.root / "source"),
                    "output_root": str(self.root),
                    "service_config": str(self.root / "vllm.yaml"),
                    "env_file": None,
                    "argv": argv or ["--model", str(self.root / "source")],
                }
            ),
            encoding="utf-8",
        )

    def test_producer_command_uses_the_module_entry_point(self):
        command = startup._producer_command(
            {
                "demo": "/trusted/demo",
                "source_tokenizer": "/trusted/source",
                "output_root": "/trusted/output",
                "service_config": "/trusted/vllm.yaml",
                "env_file": "/trusted/service.env",
                "argv": ["--max-model-len", "8192"],
            }
        )
        self.assertEqual(command[1:3], ["-m", "mixed_tokenizer.scheme31_prepare_startup"])
        self.assertIn("--service-config", command)
        self.assertEqual(command[-3:], ["--", "--max-model-len", "8192"])

    def test_missing_producer_record_skips_automatic_rebuild(self):
        old_path, old = self._manifest("startup-old.json", {"vllm": "old"})
        self.assertIsNone(
            startup._rebuild_startup_artifacts(
                SimpleNamespace(tokenizer_obfuscation_rebuild="auto"), old_path, old
            )
        )

    def test_rebuild_selects_the_new_matching_manifest(self):
        old_path, old = self._manifest("startup-old.json", {"vllm": "old"})
        new_path = self.root / "startup-new.json"
        self._producer()

        def load(path):
            document = json.loads(Path(path).read_text(encoding="utf-8"))
            document["_manifest_path"] = str(path)
            return document

        def run(command, **kwargs):
            self.assertIn("mixed_tokenizer.scheme31_prepare_startup", command)
            self.assertEqual(new_path.parent, self.root)
            new_path.write_text(
                json.dumps(
                    {
                        "format": startup.STARTUP_FORMAT,
                        "binding": {"profile_id": "p", "artifact_sha256": "a"},
                        "effective_config": {"software": {"vllm": "new"}},
                        "capabilities": {"native_text": True},
                        "assets": {},
                        "files_sha256": {},
                    }
                ),
                encoding="utf-8",
            )
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with (
            patch.object(startup, "load_startup_manifest", side_effect=load),
            patch.object(
                startup,
                "software_identity_matches",
                side_effect=lambda manifest: manifest["_manifest_path"].endswith(
                    "startup-new.json"
                ),
            ),
            patch.object(startup, "_startup_lock", lambda _directory: _nullcontext()),
            patch.object(startup.subprocess, "run", side_effect=run),
        ):
            rebuilt = startup._rebuild_startup_artifacts(
                SimpleNamespace(tokenizer_obfuscation_rebuild="auto"), old_path, old
            )
        self.assertEqual(rebuilt, new_path.resolve())

    def test_rebuild_runs_at_most_once_per_process(self):
        old_path, old = self._manifest("startup-old.json", {"vllm": "old"})
        self._producer()
        startup._REBUILT_IN_PROCESS = True
        self.assertIsNone(
            startup._rebuild_startup_artifacts(
                SimpleNamespace(tokenizer_obfuscation_rebuild="auto"), old_path, old
            )
        )

    def test_timeout_is_reported(self):
        old_path, old = self._manifest("startup-old.json", {"vllm": "old"})
        self._producer()
        with (
            patch.object(
                startup,
                "_startup_lock",
                lambda _directory: _nullcontext(),
            ),
            patch.object(
                startup.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired("rebuild", 1800),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "timed out"):
                startup._rebuild_startup_artifacts(
                    SimpleNamespace(tokenizer_obfuscation_rebuild="auto"), old_path, old
                )

    def test_failed_rebuild_includes_the_tail_of_the_subprocess_output(self):
        old_path, old = self._manifest("startup-old.json", {"vllm": "old"})
        self._producer()
        with (
            patch.object(startup, "_startup_lock", lambda _directory: _nullcontext()),
            patch.object(
                startup.subprocess,
                "run",
                return_value=SimpleNamespace(
                    returncode=2, stdout="line one\nlast line", stderr=""
                ),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "last line"):
                startup._rebuild_startup_artifacts(
                    SimpleNamespace(tokenizer_obfuscation_rebuild="auto"), old_path, old
                )


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    unittest.main()

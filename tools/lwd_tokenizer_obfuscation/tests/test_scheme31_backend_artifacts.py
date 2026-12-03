"""Exercise real portable files; mock only native model configuration loading.

The contract is one common tokenizer/text set, separately bound small backend
attachments, and no attachment reads at auto startup. Malformed selection
indexes fail early; an unselected corrupt attachment fails only when selected.
"""

from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_scheme31_prepare_startup as fixtures

from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_backend_artifacts import selection_options
from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY
from mixed_tokenizer.scheme31_rewriter import TrustedConstraintRewriter
from mixed_tokenizer.scheme31_startup import load_startup_manifest
from mixed_tokenizer.scheme31_startup_catalog import prepare_model_startup


class BackendArtifactTests(unittest.TestCase):
    def test_auto_keeps_supported_backend_without_exporting_native_rejected_candidate(
        self,
    ):
        with patch(
            "mixed_tokenizer.scheme31_backend_artifacts.native_guidance_available",
            return_value=False,
        ):
            manifest = load_startup_manifest(self.prepare("auto"))
        entries = manifest["constraint_backends"]["backends"]
        self.assertFalse(entries["guidance"]["native_supported"])
        self.assertNotIn("tokenization", entries["guidance"])
        self.assertIn("config", entries["xgrammar"])
        self.tokenization_export.assert_not_called()

    def test_explicit_native_rejected_backend_is_not_silently_replaced(self):
        with (
            patch(
                "mixed_tokenizer.scheme31_backend_artifacts.native_guidance_available",
                return_value=False,
            ),
            self.assertRaisesRegex(ValueError, "native Guidance does not support"),
        ):
            self.prepare("guidance")

    def setUp(self):
        self.fixture = fixtures.StartupPreparationTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        f = self.fixture
        f.namespace._scheme31_backend_catalog = True
        f.config.model_config = SimpleNamespace(hf_config=None, is_diffusion=False)
        f.config.structured_outputs_config = SimpleNamespace(
            backend="auto",
            disable_any_whitespace=False,
            disable_additional_properties=False,
            enable_in_reasoning=False,
        )
        runtime = MixedTokenizer(f.artifact)
        TrustedConstraintRewriter(
            runtime,
            BytePermutation(bytes(range(256))),
            policy=EXTENDED_POLICY,
        ).write_dynamic_config(
            f.demo / "service/scheme31-config.json", f.root / "unused"
        )
        self.catalog = f.root / "catalog"
        # These file/index tests use a synthetic byte vocabulary, not a Qwen
        # tokenizer. Canonical tokenization itself has separate real-HF tests.
        from importlib.metadata import version

        from mixed_tokenizer.scheme31_guidance_tokenization import FORMAT, _digest

        tokenization = {
            "format": FORMAT,
            "profile_id": runtime.profile_id,
            "artifact_digest": runtime.artifact_digest,
            "permutation_commitment": runtime.permutation_commitment,
            "tokenizer_version": version("tokenizers"),
            "llguidance_version": "1.7.6",
            "normalizer": {"kind": "identity"},
            "pretokenizer": {"kind": "qwen-split-bytelevel", "pattern": r"[\s\S]+"},
            "source_tokenizer_sha256": runtime.source_files_sha256["tokenizer.json"],
            "added_tokens": [{"id": 256, "text": "<eos>", "special": True}],
        }
        tokenization["sha256"] = _digest(tokenization)
        exporter = patch(
            "mixed_tokenizer.scheme31_guidance_tokenization.build_guidance_tokenization",
            return_value=tokenization,
        )
        self.tokenization_export = exporter.start()
        self.addCleanup(exporter.stop)

    def prepare(self, backend):
        f = self.fixture
        f.config.structured_outputs_config.backend = backend
        f.capabilities["structured_outputs"] = backend != "auto"
        f.effective = {
            "grammar": selection_options(f.config.structured_outputs_config),
            "model_is_diffusion": False,
            "native_tokenizer_options": {
                "tokenizer_mode": "auto",
                "trust_remote_code": False,
                "revision": None,
            },
            "vocab_size": 257,
        }
        with (
            patch(
                "mixed_tokenizer.scheme31_startup_catalog.parse_native_service_args",
                return_value=(f.namespace, f.config),
            ),
            patch(
                "mixed_tokenizer.scheme31_startup_catalog.effective_config_snapshot",
                return_value=copy.deepcopy(f.effective),
            ),
            patch(
                "mixed_tokenizer.scheme31_startup_catalog.requested_capabilities",
                return_value=copy.deepcopy(f.capabilities),
            ),
            patch(
                "mixed_tokenizer.scheme31_startup_catalog._hf_digest",
                return_value="a" * 64,
            ),
            patch(
                "mixed_tokenizer.scheme31_startup_catalog.prepare_startup",
                side_effect=lambda demo, source, output, argv: f.build(output=output),
            ),
        ):
            return prepare_model_startup(f.demo, f.source, self.catalog, [])

    def test_three_modes_share_common_files_and_two_backend_configs(self):
        paths = [self.prepare(mode) for mode in ("xgrammar", "guidance", "auto")]
        records = [load_startup_manifest(path) for path in paths]
        for key in ("tokenizer", "text_config"):
            self.assertEqual(len({r["assets"][key] for r in records}), 1)
        self.assertEqual(len(list(paths[0].parent.glob("tokenizers/*"))), 1)
        self.assertEqual(len(list(paths[0].parent.glob("grammar/configs/*"))), 2)
        self.assertEqual(len(list(paths[0].parent.glob("grammar/tokenization/*"))), 1)
        for index, backend in enumerate(("xgrammar", "guidance")):
            self.assertEqual(
                records[index]["constraint_backends"]["backends"][backend],
                records[2]["constraint_backends"]["backends"][backend],
            )
        self.assertEqual(self.prepare("auto"), paths[2])

    def test_auto_common_load_does_not_read_backend_attachments(self):
        path = self.prepare("auto")
        record = load_json(path)
        for entry in record["constraint_backends"]["backends"].values():
            (path.parent / entry["config"]).unlink()
        # An incomplete transfer is diagnosed when the backend is requested;
        # it must not prevent an ordinary request from using common artifacts.
        self.assertEqual(
            load_startup_manifest(path)["constraint_backends"]["mode"], "auto"
        )

    def test_corrupt_selected_attachment_is_rejected_before_activation(self):
        from mixed_tokenizer.scheme31_backend_route import (
            activate_backend,
            initialize_backend_route,
        )

        path = self.prepare("auto")
        record = load_startup_manifest(path)
        entry = record["constraint_backends"]["backends"]["guidance"]
        (path.parent / entry["config"]).write_text("{}")
        initialize_backend_route(record)
        with self.assertRaisesRegex(ValueError, "checksum|digest"):
            activate_backend(record, "guidance")

    def test_catalog_rejects_path_escape_and_selection_mismatch_without_compilers(self):
        path = self.prepare("auto")
        original = load_json(path)
        for kind in ("path", "mode"):
            record = copy.deepcopy(original)
            if kind == "path":
                record["constraint_backends"]["backends"]["guidance"]["config"] = (
                    "../escape"
                )
            else:
                record["constraint_backends"]["selection_config"]["backend"] = (
                    "guidance"
                )
            path.write_bytes(canonical_json(record))
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                load_startup_manifest(path)

    def test_offline_reuse_checks_deferred_files_before_claiming_complete_bundle(self):
        path = self.prepare("auto")
        entry = load_json(path)["constraint_backends"]["backends"]["guidance"]
        (path.parent / entry["config"]).write_text("{}")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.prepare("auto")

    def test_forcing_attachment_is_deferred_and_reuse_checks_it(self):
        path = self.prepare("auto")
        document = load_json(path)
        entry = document["constraint_backends"]["backends"]["guidance"]
        attachment = path.parent / entry["tokenization"]["config"]
        attachment.write_text("changed")
        # Ordinary cloud startup reads only the candidate descriptor.
        load_startup_manifest(path)
        from mixed_tokenizer.scheme31_backend_artifacts import (
            tokenization_attachment_path,
        )

        with self.assertRaisesRegex(ValueError, "tokenization.*checksum"):
            tokenization_attachment_path(path.parent, entry)
        with self.assertRaisesRegex(ValueError, "tokenization.*checksum"):
            self.prepare("auto")

    def test_missing_forcing_descriptor_cannot_fall_back_to_legacy_callback(self):
        path = self.prepare("auto")
        record = load_json(path)
        del record["constraint_backends"]["backends"]["guidance"]["tokenization"]
        path.write_bytes(canonical_json(record))
        with self.assertRaisesRegex(ValueError, "requires.*tokenization"):
            load_startup_manifest(path)

    def test_selected_forcing_header_is_bound_before_backend_construction(self):
        from mixed_tokenizer.deployment import file_digest
        from mixed_tokenizer.scheme31_backend_route import (
            activate_backend,
            reset_backend_route,
        )

        path = self.prepare("auto")
        record = load_startup_manifest(path)
        entry = record["constraint_backends"]["backends"]["guidance"]
        attachment = path.parent / entry["tokenization"]["config"]
        document = load_json(attachment)
        document["profile_id"] = "wrong-model-profile"
        attachment.write_bytes(canonical_json(document))
        entry["tokenization"]["sha256"] = file_digest(attachment)
        self.addCleanup(reset_backend_route)
        with self.assertRaisesRegex(ValueError, "tokenization"):
            activate_backend(record, "guidance")


if __name__ == "__main__":
    unittest.main()

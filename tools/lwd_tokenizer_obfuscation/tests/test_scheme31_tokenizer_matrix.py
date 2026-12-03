"""Matrix evidence must keep full IDs, identical weights and reference scope."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import prepare_model_tokenizer_fixture as fixture
import validate_scheme31_model_tokenizer as single
import validate_scheme31_tokenizer_matrix as matrix


def row(source, name="example"):
    return {
        "name": name,
        "source_dir": str(source),
        "model_id": "official/model",
        "revision": "fixed",
        "tokenizer_mode": "hf",
        "selected_backends": list(matrix.BACKENDS),
        "reference_backends": {
            backend: {"kind": "unchanged_native"} for backend in matrix.BACKENDS
        },
    }


class MatrixContractTests(unittest.TestCase):
    def test_source_paths_resolve_from_matrix_not_current_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "source").mkdir()
            path = root / "matrix.json"
            matrix.write_json(
                path, {"format": matrix.FORMAT, "models": [row("source")]}
            )
            loaded = matrix.load_matrix(path)
            self.assertEqual(
                loaded["models"][0]["source_dir"], str((root / "source").resolve())
            )

    def test_duplicate_or_traversal_model_names_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "matrix.json"
            for rows in ([row(root), row(root)], [row(root, "../outside")]):
                with self.subTest(rows=rows):
                    matrix.write_json(path, {"format": matrix.FORMAT, "models": rows})
                    with self.assertRaises(ValueError):
                        matrix.load_matrix(path)

    def test_native_unsupported_cannot_be_selected_or_enabled_by_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = row(root)
            config["reference_backends"]["guidance"] = {
                "kind": "native_unsupported",
                "reason": "Native rejects slow tokenizer",
            }
            path = root / "matrix.json"
            matrix.write_json(path, {"format": matrix.FORMAT, "models": [config]})
            with self.assertRaisesRegex(ValueError, "native supported"):
                matrix.load_matrix(path)
            config["selected_backends"] = ["xgrammar"]
            matrix.write_json(path, {"format": matrix.FORMAT, "models": [config]})
            self.assertEqual(
                matrix.load_matrix(path)["models"][0],
                config | {"source_dir": str(root.resolve())},
            )
            config["reference_backends"]["guidance"]["environment"] = {"BRIDGE": "1"}
            matrix.write_json(path, {"format": matrix.FORMAT, "models": [config]})
            with self.assertRaisesRegex(ValueError, "environment overrides"):
                matrix.load_matrix(path)

    def test_native_unsupported_is_neither_generation_pass_nor_failure(self):
        config = row("unused")
        config["selected_backends"] = ["xgrammar"]
        config["reference_backends"]["guidance"] = {
            "kind": "native_unsupported",
            "reason": "native loader unsupported",
        }
        result = matrix.annotate_reference({"native_baseline": "unchanged"}, config)
        self.assertEqual(result["native_baseline"], "unchanged")
        self.assertEqual(result["selected_backends"], ["xgrammar"])
        self.assertEqual(
            result["native_unsupported"][0]["status"], "NATIVE_UNSUPPORTED"
        )

    def test_single_backend_selection_is_explicit_and_cannot_duplicate(self):
        self.assertEqual(single.selected_backends(["xgrammar"]), ("xgrammar",))
        for selection in ([], ["guidance", "guidance"], ["unknown"]):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                single.selected_backends(selection)

    def test_reviewed_trusted_code_flag_is_explicit_and_defaults_off(self):
        regular = single.service_arguments("/tiny", "/source", "hf")
        trusted = single.service_arguments(
            "/tiny", "/source", "kimi_k3", trust_remote_code=True
        )
        self.assertNotIn("--trust-remote-code", regular)
        self.assertIn("--trust-remote-code", trusted)


class FullVocabularyTinyTests(unittest.TestCase):
    def test_full_padded_width_same_seed_and_reuse_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source"
            source.mkdir()
            matrix.write_json(
                source / "config.json",
                {
                    "architectures": ["OriginalNetwork"],
                    "vocab_size": 19,
                    "bos_token_id": 0,
                    "eos_token_id": 2,
                },
            )
            matrix.write_json(source / "generation_config.json", {"eos_token_id": [2]})
            reference = SimpleNamespace(
                vocab={0: b"a", 1: b"b"},
                tokenizer={
                    "model": {"type": "BPE"},
                    "added_tokens": [{"id": 2, "content": "<end>"}],
                },
                vocab_size=19,
                control_ids={"tokenizer_pad": [2]},
                source_binding={
                    "model_id": "official/model",
                    "revision": "fixed",
                    "files_sha256": {},
                },
            )
            with patch.object(matrix, "checked_reference", return_value=reference):
                a = matrix.build_tiny(row(source), root / "a", seed=31)
                b = matrix.build_tiny(row(source), root / "b", seed=31)
                self.assertEqual(a["weights_sha256"], b["weights_sha256"])
                self.assertEqual(
                    a["vocabulary_tensor_shapes"]["lm_head.weight"], [19, 32]
                )
                self.assertEqual(a["padded_slots"], 16)
                self.assertEqual(matrix.build_tiny(row(source), root / "a", seed=31), a)
                with self.assertRaisesRegex(ValueError, "existing tiny"):
                    matrix.build_tiny(row(source), root / "a", seed=32)
                (root / "a/generation_config.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "existing tiny"):
                    matrix.build_tiny(row(source), root / "a", seed=31)
            self.assertFalse((root / "a/tokenizer.json").exists())
            self.assertFalse(a["original_model_forward_tested"])


class MatrixEvidenceTests(unittest.TestCase):
    def test_xgrammar_only_fixture_does_not_export_guidance_tokenization(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            native_model = root / "native"
            native_model.mkdir()
            for name in ("config.json", "generation_config.json", "model.safetensors"):
                (native_model / name).write_bytes(b"fixture")
            runtime = SimpleNamespace(
                model_vocab_size=19, profile_id="profile", artifact_digest="digest"
            )

            def deployment(_runtime_path, output):
                output.mkdir(parents=True)

            with (
                patch.object(
                    fixture,
                    "build_bundle",
                    return_value=SimpleNamespace(runtime_path=root / "runtime.json"),
                ),
                patch.object(fixture.MixedTokenizer, "from_file", return_value=runtime),
                patch.object(
                    fixture, "build_tokenizer_deployment", side_effect=deployment
                ),
                patch.object(single, "weight_audit", return_value={"status": "PASS"}),
                patch.object(fixture, "build_text_config", return_value={}),
                patch.object(fixture, "TrustedConstraintRewriter"),
                patch.object(
                    fixture,
                    "build_guidance_tokenization",
                    side_effect=AssertionError("unsupported backend invoked"),
                ) as guidance,
            ):
                result = fixture.prepare(
                    root / "source",
                    native_model,
                    root / "output",
                    backends=["xgrammar"],
                )
            guidance.assert_not_called()
            self.assertEqual(result["prepared_backends"], ["xgrammar"])
            self.assertFalse((root / "output/guidance-tokenization.json").exists())

    def test_one_model_error_preserves_other_result_and_source_change_invalidates(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = {
                "format": matrix.FORMAT,
                "models": [row(root, "a"), row(root, "b")],
            }
            matrix.write_json(root / "matrix-config.json", config)
            for name in ("a", "b"):
                (root / name / "http").mkdir(parents=True)

            def verify(args):
                if args.output.parent.name == "a":
                    raise ValueError("unsupported native tokenizer")
                matrix.write_json(
                    args.output / "results.json",
                    {
                        "all_checks_passed": True,
                        "status_counts": {"PASS": 35},
                        "native_baseline": "unchanged",
                    },
                )
                return True

            with (
                patch.object(single, "verify", side_effect=verify),
                patch.object(
                    single,
                    "source_hashes",
                    side_effect=[{"file": "before"}, {"file": "after"}],
                ),
            ):
                result = matrix.verify_matrix(config, root)
            self.assertEqual(
                [r["status"] for r in result["rows"]], ["VALIDATION_ERROR", "PASS"]
            )
            self.assertFalse(result["source_unchanged"])
            self.assertFalse(result["all_models_passed"])
            self.assertIn("unsupported native tokenizer", result["rows"][0]["error"])


if __name__ == "__main__":
    unittest.main()

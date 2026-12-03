"""Portable trusted preparation, with native inference kept in integration tests.

The small complete byte vocabulary exercises real artifact validation, hashing,
copying and text metadata. Native argument resolution is tested separately by
the startup integration suite; only that heavy configuration boundary is mocked
here. Compiler calls are forbidden for an unconstrained deployment.
"""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mixed_tokenizer import scheme31_prepare_startup as prepare
from mixed_tokenizer.codec import canonical_json, digest_json, encode_bytes, load_json
from mixed_tokenizer.deployment import build_tokenizer_deployment, file_digest
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.runtime import MixedTokenizer


class StartupPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.demo = self.root / "trusted-demo"
        self.source = self.root / "private-source"
        self.output = self.root / "portable"
        self.source.mkdir()
        (self.source / "tokenizer.json").write_text("PRIVATE_ORIGINAL_TOKENIZER")
        profile = "11111111-1111-4111-8111-111111111111"
        permutation = BytePermutation(bytes(range(256)))
        payload = {
            "format": "mixed-byte-bpe-v1",
            "profile_id": profile,
            "source": {
                "model_id": "test/byte-model",
                "revision": "fixture",
                "files_sha256": {
                    "tokenizer.json": file_digest(self.source / "tokenizer.json")
                },
            },
            "model_vocab_size": 257,
            "ordinary_vocab": [
                [value, encode_bytes(bytes([value]))] for value in range(256)
            ],
            "merges": [],
            "added_tokens": [
                {
                    "id": 256,
                    "bytes": encode_bytes(b"<eos>"),
                    "flags": {
                        "special": True,
                        "normalized": False,
                        "single_word": False,
                        "lstrip": False,
                        "rstrip": False,
                    },
                }
            ],
            "control_ids": {
                role: [256]
                for role in (
                    "tokenizer_eos",
                    "model_eos",
                    "generation_eos",
                    "generation_bos",
                    "generation_pad",
                )
            },
            "input_contract": "canonical-presegmented-bytes-v1",
            "permutation_commitment": permutation.commitment(profile),
        }
        self.artifact = {"payload": payload, "sha256": digest_json(payload)}
        self.demo.mkdir()
        artifact_path = self.demo / "artifact.json"
        artifact_path.write_bytes(canonical_json(self.artifact))
        build_tokenizer_deployment(artifact_path, self.demo / "service/tokenizer")
        mapping = self.demo / "tokenizer-build/trusted/byte_permutation.json"
        mapping.parent.mkdir(parents=True)
        mapping.write_bytes(
            canonical_json(
                {
                    "format": "trusted-byte-permutation-v1",
                    "profile_id": profile,
                    "artifact_sha256": self.artifact["sha256"],
                    "table_base64": encode_bytes(permutation.table),
                }
            )
        )
        self.capabilities = {
            "structured_outputs": False,
            "native_text": True,
            "reasoning": False,
            "multimodal": False,
            "control_queries": False,
        }
        self.effective = {"max_model_len": 512, "vocab_size": 257}
        self.config = SimpleNamespace(
            structured_outputs_config=SimpleNamespace(disable_any_whitespace=False)
        )
        self.namespace = SimpleNamespace(
            reasoning_parser="", default_chat_template_kwargs={}
        )

    def build(self, **kwargs):
        with (
            patch.object(
                prepare,
                "parse_native_service_args",
                return_value=(self.namespace, self.config),
            ),
            patch(
                "mixed_tokenizer.scheme31_startup.effective_config_snapshot",
                return_value=copy.deepcopy(self.effective),
            ),
            patch(
                "mixed_tokenizer.scheme31_startup.requested_capabilities",
                return_value=copy.deepcopy(self.capabilities),
            ),
        ):
            return prepare.prepare_startup(
                self.demo,
                self.source,
                kwargs.get("output", self.output),
                kwargs.get("service_argv", ["--model", "local-model"]),
            )

    def test_plain_bundle_never_prepares_grammar_reasoner_or_multimodal(self):
        (self.demo / "service/tokenizer/private-backup.json").write_text(
            "PRIVATE_ORIGINAL_TOKENIZER"
        )
        with (
            patch.object(prepare, "_prepare_grammar", side_effect=AssertionError),
            patch.object(prepare, "_prepare_reasoner", side_effect=AssertionError),
            patch.object(prepare, "_prepare_multimodal", side_effect=AssertionError),
            patch("xgrammar.GrammarCompiler", side_effect=AssertionError),
            patch(
                "vllm.tokenizers.cached_tokenizer_from_config",
                side_effect=AssertionError,
            ),
        ):
            path = self.build()
        manifest = load_json(path)
        self.assertEqual(set(manifest["assets"]), {"tokenizer", "text_config"})
        self.assertFalse((self.output / "tokenizer/private-backup.json").exists())
        for file in self.output.rglob("*"):
            if file.is_file():
                self.assertNotIn(b"PRIVATE_ORIGINAL_TOKENIZER", file.read_bytes())
                self.assertNotIn(b"table_base64", file.read_bytes())
                self.assertNotIn(str(self.source).encode(), file.read_bytes())

    def test_reuse_preserves_files_and_rejects_tampered_immutable_asset(self):
        path = self.build()
        before = {
            name: (path.parent / name).stat().st_mtime_ns
            for name in load_json(path)["files_sha256"]
        }
        with patch.object(prepare, "load_trusted_mapping", side_effect=AssertionError):
            self.assertEqual(
                self.build(service_argv=["--model", "moved-model", "--port", "9000"]),
                path,
            )
        self.assertEqual(
            before,
            {name: (path.parent / name).stat().st_mtime_ns for name in before},
        )
        (self.output / "text-config.json").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.build()

    def test_changed_effective_limit_and_wrong_source_reject_before_reuse(self):
        self.build()
        self.effective["max_model_len"] = 1024
        with self.assertRaisesRegex(ValueError, "different effective configuration"):
            self.build()
        (self.source / "tokenizer.json").write_text("DIFFERENT_NATIVE_IDS")
        with self.assertRaisesRegex(ValueError, "original tokenizer differs"):
            self.build()

    def test_manual_copy_uses_only_relative_paths_and_remains_reusable(self):
        import shutil

        path = self.build()
        cloud = self.root / "another-machine/installed"
        shutil.copytree(path.parent, cloud)
        manifest = load_json(cloud / "startup.json")
        for value in manifest["assets"].values():
            self.assertFalse(Path(value).is_absolute())
        self.assertEqual(self.build(output=cloud), cloud / "startup.json")

    def test_failed_optional_export_does_not_publish_partial_bundle(self):
        self.capabilities["multimodal"] = True
        with (
            patch.object(
                prepare, "_prepare_multimodal", side_effect=ValueError("dummy invalid")
            ),
            self.assertRaisesRegex(ValueError, "dummy invalid"),
        ):
            self.build()
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.output.parent.glob(".scheme31-prepare-*")))

    def test_default_grammar_export_has_no_ti_snapshot_or_evidence_database(self):
        from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY
        from mixed_tokenizer.scheme31_rewriter import TrustedConstraintRewriter

        runtime = MixedTokenizer(self.artifact)
        handler = TrustedConstraintRewriter(
            runtime, BytePermutation(bytes(range(256))), policy=EXTENDED_POLICY
        )
        handler.write_dynamic_config(
            self.demo / "service/scheme31-config.json",
            self.demo / "service/unused.sqlite3",
        )
        self.capabilities["structured_outputs"] = True
        with (
            patch("xgrammar.GrammarCompiler", side_effect=AssertionError),
            patch("xgrammar.TokenizerInfo", side_effect=AssertionError),
            patch(
                "mixed_tokenizer.scheme31_verified.ValidatedTokenizer",
                side_effect=AssertionError,
            ),
        ):
            path = self.build()
        manifest = load_json(path)
        grammar = load_json(path.parent / manifest["assets"]["admission_config"])
        self.assertEqual(grammar["format"], "scheme31-dynamic-v3")
        self.assertIsNone(grammar["tokenizer_info_digest"])
        self.assertIsNone(grammar["reference_tokenizer_info_digest"])
        self.assertNotIn("verification_options", grammar)
        self.assertNotIn("admission_store", manifest["assets"])
        self.assertFalse(list(path.parent.rglob("*.sqlite3")))
        from mixed_tokenizer.scheme31_startup import (
            _activate_assets,
            load_startup_manifest,
        )

        with patch.dict("os.environ", {"VLLM_CACHE_ROOT": str(self.root / "cache")}):
            _activate_assets(load_startup_manifest(path))
        self.assertFalse(list(self.root.rglob("*.sqlite3")))

    def test_local_debug_does_not_change_prepared_artifact_identity(self):
        from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY
        from mixed_tokenizer.scheme31_rewriter import TrustedConstraintRewriter

        runtime = MixedTokenizer(self.artifact)
        handler = TrustedConstraintRewriter(
            runtime, BytePermutation(bytes(range(256))), policy=EXTENDED_POLICY
        )
        handler.write_dynamic_config(
            self.demo / "service/scheme31-config.json",
            self.demo / "service/unused.sqlite3",
        )
        self.capabilities["structured_outputs"] = True
        first = self.build()
        before = first.read_bytes()
        self.namespace.tokenizer_obfuscation_debug_ti_validation = True
        with patch(
            "mixed_tokenizer.scheme31_verified.ValidatedTokenizer",
            side_effect=AssertionError,
        ):
            self.assertEqual(first, self.build())
        self.assertEqual(before, first.read_bytes())
        self.assertFalse(list(self.root.rglob("*.sqlite3")))

    def test_reasoning_budget_export_contains_only_native_ids_and_binding(self):
        runtime = MixedTokenizer(self.artifact)
        self.output.mkdir()
        self.config.reasoning_config = SimpleNamespace(
            enabled=True,
            reasoning_start_token_ids=[60, 100, 62],
            reasoning_end_token_ids=[60, 47, 100, 62],
            natural_reasoning_end_token_ids=[256],
            reasoning_start_str="DO_NOT_EXPORT_START",
            reasoning_end_str="DO_NOT_EXPORT_END",
        )
        assets = prepare._prepare_reasoning_ids(runtime, self.config, self.output)
        path = self.output / assets["reasoning_ids"]
        document = load_json(path)
        self.assertEqual(document["start_ids"], [60, 100, 62])
        self.assertEqual(document["end_ids"], [60, 47, 100, 62])
        self.assertEqual(document["natural_end_ids"], [256])
        self.assertTrue(document["present"])
        self.assertTrue(document["enabled"])
        self.assertNotIn(b"DO_NOT_EXPORT", path.read_bytes())
        self.config.reasoning_config.reasoning_end_token_ids = [257]
        with self.assertRaises(ValueError):
            prepare._prepare_reasoning_ids(runtime, self.config, self.output)
        self.config.reasoning_config = None
        prepare._prepare_reasoning_ids(runtime, self.config, self.output)
        absent = load_json(path)
        self.assertFalse(absent["present"])
        self.assertFalse(absent["enabled"])
        self.assertIsNone(absent["start_ids"])
        self.assertIsNone(absent["end_ids"])
        self.assertIsNone(absent["natural_end_ids"])

    def test_native_parser_preserves_auto_for_trusted_request_selection(self):
        from vllm.engine.arg_utils import AsyncEngineArgs

        engine_args = SimpleNamespace(create_engine_config=Mock(return_value=object()))
        with patch.object(
            AsyncEngineArgs, "from_cli_args", return_value=engine_args
        ) as from_cli:
            namespace, _ = prepare.parse_native_service_args(
                [
                    "--model",
                    "local-model",
                    "--enable-auto-tool-choice",
                    "--tool-call-parser",
                    "qwen3_xml",
                ],
                self.source,
            )
        self.assertEqual(namespace.structured_outputs_config.backend, "auto")
        self.assertTrue(namespace._scheme31_backend_catalog)
        self.assertTrue(namespace._tokenizer_obfuscation_preparing)
        self.assertTrue(engine_args._tokenizer_obfuscation_preparing)
        self.assertIs(from_cli.call_args.args[0], namespace)
        engine_args.create_engine_config.assert_called_once()

    def test_unadapted_backend_rejects_before_native_model_config_creation(self):
        from vllm.engine.arg_utils import AsyncEngineArgs

        with (
            patch.object(AsyncEngineArgs, "from_cli_args", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "requires XGrammar"),
        ):
            prepare.parse_native_service_args(
                [
                    "--model",
                    "local-model",
                    "--structured-outputs-config",
                    '{"backend":"outlines"}',
                ],
                self.source,
            )

    def test_guidance_selection_is_preserved_before_native_config_creation(self):
        from vllm.engine.arg_utils import AsyncEngineArgs

        engine_args = SimpleNamespace(create_engine_config=Mock(return_value=object()))
        with patch.object(AsyncEngineArgs, "from_cli_args", return_value=engine_args):
            namespace, _ = prepare.parse_native_service_args(
                [
                    "--model",
                    "local-model",
                    "--structured-outputs-config",
                    '{"backend":"guidance","disable_additional_properties":true}',
                ],
                self.source,
            )
        self.assertEqual(namespace.structured_outputs_config.backend, "guidance")
        self.assertTrue(
            namespace.structured_outputs_config.disable_additional_properties
        )

    def test_guidance_export_needs_no_xgrammar_config_or_compiler(self):
        from mixed_tokenizer.scheme31_guidance import GuidanceRegistry

        self.config.structured_outputs_config.backend = "guidance"
        self.config.structured_outputs_config.disable_additional_properties = True
        self.capabilities["structured_outputs"] = True
        with patch("xgrammar.TokenizerInfo", side_effect=AssertionError):
            path = self.build()
        manifest = load_json(path)
        document = load_json(path.parent / manifest["assets"]["admission_config"])
        registry = GuidanceRegistry(document)
        self.assertTrue(registry.disable_additional_properties)
        self.assertNotIn("admission_store", document)
        self.assertNotIn("compiler_options", document)
        self.assertNotIn("verification_options", document)
        # This is deliberately outside the old XGrammar proof gate.
        registry.validate_http_request(
            {
                "structured_outputs": {
                    "json": {"allOf": [{"type": "integer"}, {"multipleOf": 8}]}
                }
            }
        )


if __name__ == "__main__":
    unittest.main()

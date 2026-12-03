"""Startup policy and portable binding fail before accepting inference work.

These tests use a real tiny byte-tokenizer bundle. Native configuration parsing
and actual model execution have separate integration evidence; no model weights
are required to catch wrong-profile, stale-configuration or plaintext fallback.
"""

from __future__ import annotations

import copy
import os
import shutil
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_scheme31_prepare_startup as preparation_fixture

from mixed_tokenizer import scheme31_startup as startup
from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.deployment import file_digest
from mixed_tokenizer.service_guard import TextStopBinding


class StartupBindingTests(unittest.TestCase):
    def setUp(self):
        fixture = preparation_fixture.StartupPreparationTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.path = fixture.build()
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        for name in list(os.environ):
            if name.startswith("MIXED_"):
                del os.environ[name]
        os.environ["VLLM_CACHE_ROOT"] = str(fixture.root / "cache")

    def args(self, **kwargs):
        return SimpleNamespace(
            **{
                "enable_tokenizer_obfuscation": True,
                "tokenizer_obfuscation_artifacts": str(self.path),
                "tokenizer": "PRIVATE_ORIGINAL_TOKENIZER",
                "tokenizer_mode": "auto",
                "reasoning_parser": "",
                "reasoning_parser_plugin": None,
                "reasoning_config": None,
                "structured_outputs_config": {"backend": "auto"},
                "middleware": [],
                "enable_auto_tool_choice": False,
                "tool_call_parser": None,
            }
            | kwargs
        )

    def test_manual_copy_automatically_binds_plain_output_without_grammar(self):
        cloud = self.fixture.root / "second-host/release"
        shutil.copytree(self.path.parent, cloud)
        shutil.rmtree(self.path.parent)
        args = self.args(tokenizer_obfuscation_artifacts=str(cloud))
        with patch("xgrammar.GrammarCompiler", side_effect=AssertionError):
            startup.configure_server_args(args)
            binding = TextStopBinding.from_environment(None)
        self.assertEqual(args.tokenizer, str((cloud / "tokenizer").resolve()))
        self.assertEqual(args.tokenizer_mode, "mixed_bytes")
        self.assertEqual(
            binding.profile_id,
            load_json(cloud / "startup.json")["binding"]["profile_id"],
        )
        self.assertIn(
            "mixed_tokenizer.service_guard.MixedRequestGuard", args.middleware
        )
        self.assertNotIn("MIXED_SCHEME31_REGISTRY", os.environ)
        self.assertFalse(list(cloud.rglob("*.sqlite3")))

    def test_explicit_false_and_implicit_artifact_force_enable_with_warning(self):
        for value in (None, False):
            with self.subTest(value=value):
                args = self.args(enable_tokenizer_obfuscation=value)
                with self.assertLogs(startup.logger, level="WARNING") as records:
                    startup.configure_server_args(args)
                self.assertTrue(args.enable_tokenizer_obfuscation)
                self.assertIn("forcing", " ".join(records.output))

    def test_enabled_or_forced_missing_bundle_never_falls_back_to_native(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                args = self.args(
                    enable_tokenizer_obfuscation=enabled,
                    tokenizer_obfuscation_artifacts=None,
                    structured_outputs_config={"backend": "xgrammar"},
                )
                with self.assertRaisesRegex(ValueError, "requires --tokenizer"):
                    startup.configure_engine_args(args)

    def test_repeated_lifecycle_hooks_do_not_rehash_or_rebind(self):
        args = self.args()
        startup.configure_server_args(args)
        with patch.object(startup, "load_startup_manifest", side_effect=AssertionError):
            startup.configure_engine_args(args)
            startup.configure_server_args(args)
        self.assertEqual(len(args.middleware), 1)

    def test_modified_semantics_rejected_at_effective_configuration_boundary(self):
        args = self.args()
        startup.configure_engine_args(args)
        config = SimpleNamespace(
            model_config=SimpleNamespace(get_vocab_size=lambda: 257)
        )
        changed = dict(self.fixture.effective, max_model_len=1024)
        with (
            patch.object(startup, "effective_config_snapshot", return_value=changed),
            self.assertRaisesRegex(ValueError, "max_model_len"),
        ):
            startup.validate_engine_config(args, config)
        with (
            patch.object(
                startup,
                "effective_config_snapshot",
                return_value=self.fixture.effective,
            ),
            patch.object(
                startup,
                "requested_capabilities",
                return_value=self.fixture.capabilities,
            ),
        ):
            startup.validate_engine_config(args, config)

    def test_tamper_or_path_escape_rejected_before_binding(self):
        original = load_json(self.path)
        altered = copy.deepcopy(original)
        altered["assets"]["tokenizer"] = "../private-tokenizer"
        self.path.write_bytes(canonical_json(altered))
        with self.assertRaisesRegex(ValueError, "escapes"):
            startup.configure_engine_args(self.args())
        self.path.write_bytes(canonical_json(original))
        (self.path.parent / "text-config.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            startup.configure_engine_args(self.args())

    def test_custom_reasoning_end_ids_reused_without_plaintext_encode(self):
        manifest = load_json(self.path)
        record = {
            "format": "scheme31-reasoning-ids-v1",
            "binding": manifest["binding"],
            "enabled": True,
            "start_ids": [11],
            "end_ids": [12, 13],
            "natural_end_ids": [12],
        }
        file = self.path.parent / "reasoning-ids.json"
        file.write_bytes(canonical_json(record))
        manifest["assets"]["reasoning_ids"] = file.name
        manifest["files_sha256"][file.name] = file_digest(file)
        manifest["capabilities"]["reasoning"] = True
        self.path.write_bytes(canonical_json(manifest))
        args = self.args(
            reasoning_config={
                "reasoning_start_str": "<think>",
                "reasoning_end_str": "</think>Answer:",
            }
        )
        startup.configure_engine_args(args)
        with patch(
            "vllm.config.reasoning.cached_tokenizer_from_config",
            side_effect=AssertionError,
        ):
            args.reasoning_config.initialize_token_ids(None)
        self.assertEqual(args.reasoning_config.reasoning_start_token_ids, [11])
        self.assertEqual(args.reasoning_config.reasoning_end_token_ids, [12, 13])
        self.assertEqual(args.reasoning_config.natural_reasoning_end_token_ids, [12])
        self.assertEqual(args.reasoning_config.reasoning_end_str, "")

    def test_unsupported_backend_is_not_silently_changed(self):
        with self.assertRaisesRegex(ValueError, "requires XGrammar"):
            startup.configure_engine_args(
                self.args(structured_outputs_config={"backend": "outlines"})
            )

    def test_debug_switch_is_local_and_does_not_change_artifact_selection(self):
        args = self.args(tokenizer_obfuscation_debug_ti_validation=False)
        before = self.path.read_bytes()
        startup.configure_engine_args(args)
        self.assertEqual(os.environ["MIXED_TOKENIZER_DEBUG_TI_VALIDATION"], "0")
        debug_args = self.args(tokenizer_obfuscation_debug_ti_validation=True)
        startup.configure_engine_args(debug_args)
        self.assertEqual(os.environ["MIXED_TOKENIZER_DEBUG_TI_VALIDATION"], "1")
        self.assertEqual(before, self.path.read_bytes())
        self.assertEqual(args.tokenizer, debug_args.tokenizer)
        self.assertEqual(
            startup.requested_capabilities(args),
            startup.requested_capabilities(debug_args),
        )


if __name__ == "__main__":
    unittest.main()

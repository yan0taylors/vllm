"""Failed bindings name actual artifacts/options without changing startup work.

Pure diagnostics tests use already-computed dependency projections. Integration
tests reuse the real tiny tokenizer bundle to exercise failure boundaries and
prove that corruption remains distinct from a service-configuration mismatch.
"""

from __future__ import annotations

import copy
import os
import shlex
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_scheme31_prepare_startup as preparation_fixture

from mixed_tokenizer import scheme31_startup as startup
from mixed_tokenizer import scheme31_startup_diagnostics as diagnostics
from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.deployment import file_digest


class StartupDiagnosticFormattingTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {
            "_manifest_path": "/cloud copies/model/startup-123.json",
            "assets": {
                "tokenizer": "tokenizers/hash",
                "admission_config": "grammar/configs/hash.json",
                "mm_manifest": "processors/hash/manifest.json",
                "reasoning_ids": "reasoning/ids/hash.json",
                "reasoning_contexts": "reasoning/contexts",
                "control_queries": "state/controls/hash.json",
            },
        }
        self.logger = Mock()

    def failure(self, expected, actual, **kwargs):
        with self.assertRaises(ValueError) as caught:
            diagnostics.reject_configuration_mismatch(
                self.manifest, expected, actual, logger=self.logger, **kwargs
            )
        self.assertEqual(
            self.logger.error.call_args.args, ("%s", str(caught.exception))
        )
        return str(caught.exception)

    def test_nested_differences_name_assets_native_flags_and_both_values(self):
        expected = {
            "grammar": {"compiler_options": {"cache_limit_bytes": 512 * 1024**2}},
            "multimodal": {
                "max_model_len": 512,
                "dtype": "torch.float16",
                "processor_options": {"limit_per_prompt": {"image": {"count": 1}}},
            },
        }
        actual = copy.deepcopy(expected)
        actual["grammar"]["compiler_options"]["cache_limit_bytes"] = 64 * 1024**2
        actual["multimodal"]["max_model_len"] = 1024
        actual["multimodal"]["dtype"] = "torch.bfloat16"
        actual["multimodal"]["processor_options"]["limit_per_prompt"]["image"][
            "count"
        ] = 2
        message = self.failure(expected, actual)
        for value in (
            "effective_config.grammar.compiler_options.cache_limit_bytes",
            "VLLM_XGRAMMAR_CACHE_MB",
            "grammar/configs/hash.json",
            "effective_config.multimodal.processor_options.limit_per_prompt.image.count",
            "--limit-mm-per-prompt",
            "processors/hash/manifest.json",
            "生产值: 512; 当前启动值: 1024",
            "回到边侧可信域",
            "替换为新生成清单",
            "云侧 CLI 覆盖项",
            "不要在云侧执行",
        ):
            self.assertIn(value, message)
        command = shlex.split(message.splitlines()[-1])
        self.assertNotIn("state/controls/hash.json", message)
        self.assertEqual(command[command.index("--max-model-len") + 1], "1024")
        self.assertEqual(command[command.index("--dtype") + 1], "bfloat16")
        self.assertEqual(command[command.index("--demo") + 1], "<TRUSTED_DEMO>")
        self.assertNotIn("/cloud copies/model", message.splitlines()[-1])

    def test_new_component_expands_leaves_and_free_text_stays_hashed(self):
        text = "private instruction\n$(touch /tmp/not-executed)"
        message = self.failure(
            {"reasoning": None},
            {"reasoning": {"parser": "qwen3", "default_parser_kwargs": {"note": text}}},
        )
        self.assertIn("effective_config.reasoning.parser", message)
        self.assertIn('当前启动值: "qwen3"', message)
        self.assertIn("default_parser_kwargs.note", message)
        self.assertIn("<string sha256=", message)
        self.assertNotIn(text, message)
        self.assertNotIn("touch /tmp", message)

    def test_nested_list_configuration_text_is_redacted_recursively(self):
        secret = "PRIVATE_PROMPT_WITH_SHELL_$(example)"
        message = self.failure(
            {"reasoning": {"default_parser_kwargs": {"notes": []}}},
            {
                "reasoning": {
                    "default_parser_kwargs": {"notes": [secret, {"parser": secret}]}
                }
            },
        )
        self.assertNotIn(secret, message)
        self.assertEqual(message.count("<string sha256="), 2)

    def test_derived_and_environment_options_use_real_native_input_names(self):
        message = self.failure(
            {
                "grammar": {"max_recursion_depth": 100},
                "multimodal": {
                    "processor_options": {
                        "allow_missing_mm_embeddings": False,
                        "video_pruning": None,
                    }
                },
            },
            {
                "grammar": {"max_recursion_depth": 200},
                "multimodal": {
                    "processor_options": {
                        "allow_missing_mm_embeddings": True,
                        "video_pruning": ["evs", 0.5],
                    }
                },
            },
        )
        self.assertIn("XGRAMMAR_MAX_RECURSION_DEPTH", message)
        self.assertIn("--ec-transfer-config / --kv-transfer-config", message)
        self.assertIn("--video-pruning-method / --video-pruning-rate", message)
        self.assertNotIn("--allow-missing-mm-embeddings", message)

    def test_missing_and_null_differ_and_missing_asset_is_explicit(self):
        self.manifest["assets"].pop("reasoning_ids")
        self.manifest["assets"].pop("reasoning_contexts")
        message = self.failure({}, {"reasoning": None}, section="capabilities")
        self.assertIn("capabilities.reasoning", message)
        self.assertIn("reasoning_ids=<not generated>", message)
        self.assertIn("生产值: <absent>; 当前启动值: null", message)

    def test_model_and_software_digests_do_not_claim_recovered_configuration(self):
        message = self.failure(
            {
                "multimodal": {"model_config_sha256": "aaa"},
                "software": {"python_sources": {"vllm": {"sha256": "old"}}},
            },
            {
                "multimodal": {"model_config_sha256": "bbb"},
                "software": {"python_sources": {"vllm": {"sha256": "new"}}},
            },
        )
        self.assertIn(
            "--model / --revision / --hf-config-path / --hf-overrides", message
        )
        self.assertIn("producer and interpreter versions", message)
        self.assertIn('生产值: "aaa"; 当前启动值: "bbb"', message)
        self.assertNotIn("hidden_size", message)


class StartupDiagnosticBindingTests(unittest.TestCase):
    def setUp(self):
        self.fixture = preparation_fixture.StartupPreparationTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.path = self.fixture.build()
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        for name in list(os.environ):
            if name.startswith("MIXED_"):
                del os.environ[name]
        os.environ["VLLM_CACHE_ROOT"] = str(self.fixture.root / "cache")

    def args(self, **kwargs):
        return SimpleNamespace(
            **{
                "enable_tokenizer_obfuscation": True,
                "tokenizer_obfuscation_artifacts": str(self.path),
                "tokenizer_mode": "auto",
                "reasoning_parser": "",
                "reasoning_parser_plugin": None,
                "reasoning_config": None,
                "structured_outputs_config": {"backend": "auto"},
            }
            | kwargs
        )

    def config(self, **kwargs):
        return SimpleNamespace(
            **{
                "model_config": SimpleNamespace(get_vocab_size=lambda: 257),
                "reasoning_config": None,
            }
            | kwargs
        )

    def test_startup_failure_logs_nested_diff_and_stops_before_grammar_work(self):
        args = self.args()
        startup.configure_engine_args(args)
        expected = {"grammar": {"compiler_options": {"cache_limit_bytes": 512}}}
        actual = {"grammar": {"compiler_options": {"cache_limit_bytes": 256}}}
        args._tokenizer_obfuscation_manifest["effective_config"] = expected
        with (
            patch.object(startup, "effective_config_snapshot", return_value=actual),
            patch("xgrammar.GrammarCompiler", side_effect=AssertionError),
            self.assertLogs(startup.logger, level="ERROR") as logs,
            self.assertRaisesRegex(ValueError, "compiler_options.cache_limit_bytes"),
        ):
            startup.validate_engine_config(args, self.config())
        self.assertIn("admission_config=<not generated>", logs.output[0])
        self.assertIn("scheme31_prepare_startup", logs.output[0])

    def test_success_never_expands_diagnostics_or_adds_snapshot_calls(self):
        args = self.args()
        startup.configure_engine_args(args)
        with (
            patch.object(startup, "_reject_configuration", side_effect=AssertionError),
            patch.object(
                startup,
                "effective_config_snapshot",
                return_value=self.fixture.effective,
            ) as snapshot,
            patch.object(
                startup,
                "requested_capabilities",
                return_value=self.fixture.capabilities,
            ) as capabilities,
        ):
            startup.validate_engine_config(args, self.config())
        snapshot.assert_called_once()
        capabilities.assert_called_once()

    def test_missing_reasoner_and_wrong_backend_have_rebuild_guidance(self):
        cases = (
            ({"reasoning_parser": "qwen3"}, "capabilities.reasoning"),
            ({"structured_outputs_config": {"backend": "guidance"}}, "grammar.backend"),
        )
        for options, leaf in cases:
            with (
                self.subTest(options=options),
                self.assertLogs(startup.logger, level="ERROR") as logs,
                self.assertRaisesRegex(ValueError, leaf),
            ):
                startup.configure_engine_args(self.args(**options))
            self.assertIn(str(self.path), logs.output[0])
            self.assertIn("回到边侧可信域", logs.output[0])

    def test_reasoning_control_id_drift_names_specific_exported_file(self):
        args = self.args()
        startup.configure_engine_args(args)
        manifest = args._tokenizer_obfuscation_manifest
        record = {
            "present": True,
            "enabled": True,
            "start_ids": [11],
            "end_ids": [12],
            "natural_end_ids": [12],
        }
        ids_path = self.path.parent / "reasoning-ids.json"
        ids_path.write_bytes(canonical_json(record))
        manifest["assets"]["reasoning_ids"] = ids_path.name
        reasoning = SimpleNamespace(
            enabled=True,
            reasoning_start_token_ids=[11],
            reasoning_end_token_ids=[13],
            natural_reasoning_end_token_ids=[12],
        )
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
            self.assertLogs(startup.logger, level="ERROR") as logs,
            self.assertRaisesRegex(ValueError, "reasoning_ids.end_ids"),
        ):
            startup.validate_engine_config(
                args, self.config(reasoning_config=reasoning)
            )
        self.assertIn(str(ids_path), logs.output[0])
        self.assertIn("生产值: [12]; 当前启动值: [13]", logs.output[0])

    def test_corruption_is_not_misreported_as_service_configuration(self):
        manifest = load_json(self.path)
        file = self.path.parent / manifest["assets"]["text_config"]
        old = file_digest(file)
        file.write_text("corrupted")
        self.assertNotEqual(old, file_digest(file))
        with patch.object(startup, "_reject_configuration", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "checksum mismatch") as caught:
                startup.configure_engine_args(self.args())
        self.assertNotIn("scheme31_prepare_startup", str(caught.exception))


if __name__ == "__main__":
    unittest.main()

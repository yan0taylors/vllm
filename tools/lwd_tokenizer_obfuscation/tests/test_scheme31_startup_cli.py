"""Native YAML/default semantics and the restricted trusted CLI boundary."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mixed_tokenizer import scheme31_startup_cli as cli
from mixed_tokenizer.scheme31_startup import obfuscation_config_block_supported


class StartupCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.previous_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, self.previous_cwd)
        self.environment = patch.dict(os.environ)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        os.environ.pop("VLLM_USE_RUST_FRONTEND", None)
        self.base = [
            "--demo",
            "demo",
            "--source-tokenizer",
            "source",
            "--output",
            "out",
        ]

    def resolve(self, *args):
        return cli.resolve_preparation_request([*self.base, *args])

    def native(self, request):
        return cli._native_parser().parse_args(list(request.service_argv))

    def test_absent_default_files_use_native_defaults_and_direct_model(self):
        request = self.resolve("--model", "local-model")
        resolved = self.native(request)
        original = cli._native_parser().parse_args(["--model", "local-model"])
        self.assertEqual(resolved.dtype, original.dtype)
        self.assertEqual(resolved.max_model_len, original.max_model_len)
        self.assertIsNone(request.metadata["service_config"])
        self.assertIsNone(request.metadata["env_file"])
        self.assertEqual(request.metadata["loaded_environment_keys"], [])

    def test_default_files_are_found_and_cli_overrides_native_yaml(self):
        Path("vllm.yaml").write_text(
            "model: local-model\ndtype: float16\nmax-model-len: 512\nport: 8129\n"
            "max-num-seqs: 7\nstructured-outputs-config:\n  backend: xgrammar\n"
        )
        Path(".env").write_text("VLLM_XGRAMMAR_CACHE_MB=32\nSECRET_TOKEN=do-not-log\n")
        os.environ["VLLM_XGRAMMAR_CACHE_MB"] = "64"
        request = self.resolve("--dtype", "float32", "--max_model_len", "1k")
        resolved = self.native(request)
        self.assertEqual((resolved.dtype, resolved.max_model_len), ("float32", 1000))
        self.assertEqual((resolved.port, resolved.max_num_seqs), (8129, 7))
        self.assertEqual(os.environ["VLLM_XGRAMMAR_CACHE_MB"], "32")
        self.assertEqual(
            request.metadata["native_only_config_keys"], ["max-num-seqs", "port"]
        )
        self.assertEqual(request.metadata["ignored_environment_keys"], ["SECRET_TOKEN"])
        self.assertNotIn("do-not-log", json.dumps(request.metadata))

    def test_explicit_missing_files_fail_instead_of_silently_using_defaults(self):
        for name in ("--service-config", "--env-file"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                self.resolve(name, "missing.yaml")

    def test_old_separator_and_positional_model_keep_native_priority(self):
        Path("vllm.yaml").write_text("model: yaml-model\ndtype: float16\n")
        request = self.resolve("--", "cli-model", "--dtype=float32")
        resolved = self.native(request)
        self.assertEqual(resolved.model_tag, "cli-model")
        self.assertEqual(resolved.dtype, "float32")

    def test_direct_runtime_flags_and_config_bypass_are_rejected(self):
        invalid = (
            ["--port", "8000"],
            ["--max-num-seqs", "3"],
            ["--config", "vllm.yaml"],
            ["--tokenizer", "source"],
            ["--enable-tokenizer-obfuscation"],
            ["--tokenizer-obfuscation-debug-ti-validation"],
            ["--no-tokenizer-obfuscation-debug-ti-validation"],
            ["--model-impl", "auto"],
            ["--trust-remote-code"],
            ["--enforce-eager"],
        )
        for options in invalid:
            with (
                self.subTest(options=options),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.resolve(*options)

    def test_full_yaml_is_native_validated_and_unknown_keys_fail(self):
        Path("vllm.yaml").write_text("model: local-model\nmisspelled-option: 1\n")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.resolve()

    def test_nondefault_custom_selectors_and_plugins_in_yaml_are_rejected(self):
        cases = (
            "model-impl: transformers",
            "runner: pooling",
            "convert: embed",
            "trust-remote-code: true",
            "skip-tokenizer-init: true",
            'model-class-overrides: {SomeModel: "custom.Class"}',
            "reasoning-parser-plugin: custom.py",
            "tool-parser-plugin: custom.py",
        )
        for entry in cases:
            Path("vllm.yaml").write_text("model: local-model\n" + entry + "\n")
            with (
                self.subTest(entry=entry),
                self.assertRaisesRegex(ValueError, "not support|not covered"),
            ):
                self.resolve()

    def test_native_whole_and_dotted_json_rules_are_not_reimplemented(self):
        Path("vllm.yaml").write_text(
            "model: local-model\nstructured-outputs-config:\n  backend: xgrammar\n"
            "  disable_any_whitespace: true\nlimit-mm-per-prompt:\n  image: 2\n"
        )
        overrides = [
            "--structured-outputs-config.reasoning_parser",
            "qwen3",
            "--limit-mm-per-prompt.image",
            "3",
            "--default-chat-template-kwargs",
            '{"enable_thinking":false}',
        ]
        request = self.resolve(*overrides)
        actual = self.native(request)
        expected = cli._native_parser().parse_args(
            ["--config", str(Path("vllm.yaml").resolve()), *overrides]
        )
        self.assertEqual(
            actual.structured_outputs_config, expected.structured_outputs_config
        )
        self.assertEqual(actual.limit_mm_per_prompt, expected.limit_mm_per_prompt)
        self.assertEqual(
            actual.default_chat_template_kwargs, expected.default_chat_template_kwargs
        )

    def test_conditional_mm_transfer_options_are_in_the_native_subset(self):
        request = self.resolve(
            "--model",
            "local-model",
            "--kv-transfer-config",
            '{"kv_role":"kv_consumer"}',
            "--mm-tensor-ipc",
            "torch_shm",
            "--mm-processor-device",
            "cpu",
        )
        resolved = self.native(request)
        self.assertEqual(resolved.kv_transfer_config.kv_role, "kv_consumer")
        self.assertEqual(resolved.mm_tensor_ipc, "torch_shm")
        self.assertEqual(resolved.mm_processor_device, "cpu")

    def test_runtime_ti_debug_in_full_yaml_is_not_an_artifact_override(self):
        """The debug selection stays outside the builder's override subset."""
        Path("vllm.yaml").write_text(
            "model: local-model\ntokenizer-obfuscation-debug-ti-validation: true\n"
        )
        if obfuscation_config_block_supported():
            # The dedicated flag was removed from the native surface; the
            # YAML key is rejected exactly like any other unknown option.
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.resolve()
        else:
            request = self.resolve()
            actual = self.native(request)
            self.assertTrue(actual.tokenizer_obfuscation_debug_ti_validation)
            self.assertIn(
                "tokenizer-obfuscation-debug-ti-validation",
                request.metadata["native_only_config_keys"],
            )
        self.assertNotIn(
            "tokenizer_obfuscation_debug_ti_validation",
            cli.ARTIFACT_OVERRIDE_DESTINATIONS,
        )

    def test_dotenv_is_literal_and_unknown_values_are_never_executed_or_logged(self):
        target = self.root / "must-not-exist"
        env = self.root / "literal.env"
        env.write_text(
            f"UNRELATED=$(touch {target})\n"
            "export VLLM_MODEL_REDIRECT_PATH='$HOME/not-expanded.json'\n"
            "XGRAMMAR_MAX_RECURSION_DEPTH=2048 # comment\n"
        )
        metadata = cli.load_environment_file(env)
        self.assertFalse(target.exists())
        self.assertEqual(
            os.environ["VLLM_MODEL_REDIRECT_PATH"], "$HOME/not-expanded.json"
        )
        self.assertEqual(os.environ["XGRAMMAR_MAX_RECURSION_DEPTH"], "2048")
        self.assertEqual(metadata["ignored_environment_keys"], ["UNRELATED"])
        self.assertNotIn(str(target), json.dumps(metadata))

    def test_invalid_dotenv_and_unsupported_rust_startup_fail(self):
        for text in (
            "not an assignment",
            "VLLM_XGRAMMAR_CACHE_MB=1\nVLLM_XGRAMMAR_CACHE_MB=2",
            "VLLM_XGRAMMAR_CACHE_MB='unterminated",
            "VLLM_USE_RUST_FRONTEND=1",
        ):
            env = self.root / "invalid.env"
            env.write_text(text)
            with self.subTest(text=text), self.assertRaises(ValueError):
                cli.load_environment_file(env)

    def test_environment_is_applied_before_native_parser_import_boundary(self):
        Path(".env").write_text("VLLM_XGRAMMAR_CACHE_MB=91\n")
        original = cli._native_parser

        def create_parser():
            self.assertEqual(os.environ["VLLM_XGRAMMAR_CACHE_MB"], "91")
            return original()

        with patch.object(cli, "_native_parser", side_effect=create_parser):
            self.resolve("--model", "local-model")

    def test_dotenv_rust_disable_overrides_enabled_process_for_native_reader(self):
        from vllm import envs

        env = self.root / "disable-rust.env"
        for spelling in ("0", "false", "False", ""):
            with self.subTest(spelling=spelling):
                os.environ["VLLM_USE_RUST_FRONTEND"] = "1"
                env.write_text("VLLM_USE_RUST_FRONTEND=" + spelling + "\n")
                metadata = cli.load_environment_file(env)
                self.assertEqual(os.environ["VLLM_USE_RUST_FRONTEND"], "0")
                self.assertFalse(envs.environment_variables["VLLM_USE_RUST_FRONTEND"]())
                self.assertEqual(
                    metadata["loaded_environment_keys"], ["VLLM_USE_RUST_FRONTEND"]
                )
                self.assertEqual(metadata["normalized_environment_keys"], [])

    def test_inherited_rust_false_spellings_are_normalized_without_enabling_it(self):
        from vllm import envs

        for spelling in ("0", "false", "False", ""):
            with self.subTest(spelling=spelling):
                os.environ["VLLM_USE_RUST_FRONTEND"] = spelling
                metadata = cli.load_environment_file(None)
                self.assertEqual(os.environ["VLLM_USE_RUST_FRONTEND"], "0")
                self.assertFalse(envs.environment_variables["VLLM_USE_RUST_FRONTEND"]())
                self.assertEqual(metadata["loaded_environment_keys"], [])
                self.assertEqual(
                    metadata["normalized_environment_keys"],
                    [] if spelling == "0" else ["VLLM_USE_RUST_FRONTEND"],
                )
        os.environ["VLLM_USE_RUST_FRONTEND"] = "1"
        with self.assertRaisesRegex(ValueError, "Python vLLM startup"):
            cli.load_environment_file(None)

    def test_module_import_does_not_import_vllm_or_xgrammar(self):
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; import mixed_tokenizer.scheme31_startup_cli; assert 'vllm' not in sys.modules; assert 'xgrammar' not in sys.modules",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    def test_help_lists_paths_native_defaults_and_only_artifact_overrides(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertIsNone(cli.resolve_preparation_request(["--help"]))
        text = output.getvalue()
        for item in (
            "vllm.yaml",
            ".env",
            "--dtype",
            "default: auto",
            "--max-model-len",
            "VLLM_XGRAMMAR_CACHE_MB='512'",
        ):
            self.assertIn(item, text)
        self.assertNotIn("--port", text)
        self.assertNotIn("--max-num-seqs", text)
        self.assertNotIn("--tokenizer-obfuscation-debug-ti-validation", text)

    def test_main_passes_only_original_native_inputs_and_prints_source_names(self):
        output = io.StringIO()
        with (
            patch(
                "mixed_tokenizer.scheme31_startup_catalog.prepare_model_startup",
                return_value=self.root / "models/m/startup.json",
            ) as prepare,
            contextlib.redirect_stdout(output),
        ):
            cli.main([*self.base, "--model", "local-model"])
        self.assertEqual(prepare.call_args.args[-1], ("--model", "local-model"))
        result = json.loads(output.getvalue())
        self.assertEqual(result["status"], "READY")
        self.assertIn("configuration_sources", result)


if __name__ == "__main__":
    unittest.main()

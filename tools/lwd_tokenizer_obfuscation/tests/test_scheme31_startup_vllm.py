"""Native startup routing: plain servers need no optional mixed package.

These tests exercise the CLI boundary and hook eligibility without model loading.
Artifact validation and actual inference are covered by the deployment suite.

The vllm-data-comm release/main lines carry the bridge as
``vllm.tokenizers.lwd_tokenizer_obfuscation`` with deployment options in the
``tokenizer_obfuscation`` block of ``--additional-config``; the legacy LWD main
line keeps ``vllm.utils.tokenizer_obfuscation`` with dedicated tri-state CLI
flags. The module resolution and the capability expectations below follow the
installed vllm line.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser

try:
    from vllm.tokenizers.lwd_tokenizer_obfuscation import (
        needs_obfuscation_hook,
        run_obfuscation_hook,
    )

    BRIDGE = "vllm.tokenizers.lwd_tokenizer_obfuscation"
    # The additional-config block only exists where the CLI flags were removed.
    BLOCK_SUPPORTED = True
except ImportError:
    from vllm.utils.tokenizer_obfuscation import (
        needs_obfuscation_hook,
        run_obfuscation_hook,
    )

    BRIDGE = "vllm.utils.tokenizer_obfuscation"
    BLOCK_SUPPORTED = False


class NativeStartupRoutingTests(unittest.TestCase):
    def test_trusted_preparation_rejects_custom_plugins_before_import(self):
        """A plugin overriding a native name cannot be certified as that name."""
        from mixed_tokenizer.scheme31_prepare_startup import parse_native_service_args

        cases = (
            ["--reasoning-parser-plugin", "/untrusted/reasoning.py"],
            ["--tool-parser-plugin", "/untrusted/tool.py"],
            [
                "--structured-outputs-config",
                '{"reasoning_parser_plugin":"/untrusted/structured.py"}',
            ],
        )
        for option in cases:
            with (
                self.subTest(option=option),
                patch(
                    "vllm.reasoning.ReasoningParserManager.import_reasoning_parser"
                ) as reasoning_import,
                patch(
                    "vllm.tool_parsers.ToolParserManager.import_tool_parser"
                ) as tool_import,
            ):
                with self.assertRaisesRegex(ValueError, "custom native parser plugins"):
                    parse_native_service_args(["--model", ".", *option], Path("."))
                reasoning_import.assert_not_called()
                tool_import.assert_not_called()

    def test_artifacts_bind_before_frontend_plugin_imports(self):
        """Invalid deployment configuration must stop before loading plugins."""
        from vllm.entrypoints.launchers.launcher import setup_server

        with (
            patch(
                f"{BRIDGE}.run_obfuscation_hook",
                side_effect=ValueError("unbound startup artifact"),
            ),
            patch(
                "vllm.entrypoints.launchers.launcher.ToolParserManager."
                "import_tool_parser"
            ) as plugin_import,
        ):
            with self.assertRaisesRegex(ValueError, "unbound startup artifact"):
                setup_server(argparse.Namespace(), reuse_port=False)
            plugin_import.assert_not_called()

    def test_artifacts_bind_before_forkserver_environment_snapshot(self):
        """Spawned workers must inherit the selected artifact paths."""
        from vllm.entrypoints.launchers.api_server.entry import (
            build_async_engine_client,
        )

        async def create_client():
            async with build_async_engine_client(argparse.Namespace()):
                self.fail("unbound client must not start")

        with (
            patch(
                f"{BRIDGE}.run_obfuscation_hook",
                side_effect=ValueError("unbound startup artifact"),
            ),
            patch(
                "vllm.entrypoints.launchers.api_server.entry.forkserver.ensure_running"
            ) as forkserver_start,
            patch.dict("os.environ", {"VLLM_WORKER_MULTIPROC_METHOD": "forkserver"}),
        ):
            with self.assertRaisesRegex(ValueError, "unbound startup artifact"):
                asyncio.run(create_client())
            forkserver_start.assert_not_called()

    def test_native_default_and_explicit_false_do_not_import_optional_package(self):
        """Native auto is only capability availability, not feature activation."""
        for enabled in (None, False):
            args = SimpleNamespace(
                enable_tokenizer_obfuscation=enabled,
                tokenizer_mode="auto",
                structured_outputs_config={"backend": "auto"},
            )
            with (
                self.subTest(enabled=enabled),
                patch(f"{BRIDGE}.import_module") as importer,
            ):
                run_obfuscation_hook("configure_engine_args", args)
                importer.assert_not_called()

    def test_capability_flags_are_valid_native_configurations(self):
        """Reasoning, tool and grammar options stay native without obfuscation markers.

        The release line gates the bridge on explicit deployment markers only;
        the legacy line still delegated capability flags to the optional
        package even with an explicit false switch.
        """
        capabilities = (
            {"reasoning_parser": "qwen3"},
            {"tool_call_parser": "qwen3_xml"},
            {"enable_auto_tool_choice": True},
            {"tool_strict_level": "parameter"},
            {"structured_outputs_config": {"backend": "xgrammar"}},
            {"structured_outputs_config": {"enable_in_reasoning": True}},
            {"structured_outputs_config": {"reasoning_parser": "qwen3"}},
            {"reasoning_config": {"reasoning_parser": "qwen3"}},
            {"reasoning_config": {"reasoning_start_str": " Müd"}},
            {"reasoning_config": {"reasoning_end_str": " Answer:"}},
        )
        for values in capabilities:
            args = SimpleNamespace(enable_tokenizer_obfuscation=False, **values)
            with self.subTest(values=values):
                if BLOCK_SUPPORTED:
                    self.assertFalse(needs_obfuscation_hook(args))
                else:
                    self.assertTrue(needs_obfuscation_hook(args))
        # Explicit deployment markers delegate even with a false switch.
        for values in (
            {"tokenizer_obfuscation_artifacts": "/manual/cloud/manifest.json"},
            {"tokenizer_mode": "mixed_bytes"},
        ):
            args = SimpleNamespace(enable_tokenizer_obfuscation=False, **values)
            with self.subTest(values=values):
                self.assertTrue(needs_obfuscation_hook(args))

    def test_trusted_resolution_marker_does_not_escape_as_cli_option(self):
        """Only the trusted preparation caller can request native resolution."""
        args = argparse.Namespace(
            model=".",
            enable_tokenizer_obfuscation=True,
            _tokenizer_obfuscation_preparing=True,
        )
        with patch(f"{BRIDGE}.import_module") as importer:
            engine = EngineArgs.from_cli_args(args)
            self.assertTrue(engine._tokenizer_obfuscation_preparing)
            run_obfuscation_hook("configure_engine_args", engine)
            importer.assert_not_called()

    def test_frontend_hook_changes_are_preserved_in_engine_args(self):
        """Deployment-marker enablement must survive the Namespace copy."""
        args = argparse.Namespace(model=".", tokenizer_mode="mixed_bytes")
        module = Mock()

        def configure(namespace):
            namespace.enable_tokenizer_obfuscation = True
            namespace.tokenizer_obfuscation_artifacts = "/cloud/bundle.json"
            namespace._tokenizer_obfuscation_native_options = {"tool_parser": "native"}

        module.configure_server_args.side_effect = configure
        with patch(f"{BRIDGE}.import_module", return_value=module):
            engine = EngineArgs.from_cli_args(args)
        self.assertTrue(engine.enable_tokenizer_obfuscation)
        self.assertEqual(engine.tokenizer_obfuscation_artifacts, "/cloud/bundle.json")
        self.assertEqual(
            engine._tokenizer_obfuscation_native_options, {"tool_parser": "native"}
        )

    def test_cli_surface_exposes_obfuscation_deployment_options(self):
        parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
        if BLOCK_SUPPORTED:
            args = parser.parse_args(
                [
                    "--additional-config",
                    json.dumps(
                        {"tokenizer_obfuscation": {"artifacts": "/cloud/manifest.json"}}
                    ),
                ]
            )
            self.assertIsNone(getattr(args, "enable_tokenizer_obfuscation", None))
            with patch(f"{BRIDGE}.import_module") as importer:
                engine = EngineArgs.from_cli_args(args)
            self.assertTrue(engine.enable_tokenizer_obfuscation)
            self.assertEqual(
                engine.tokenizer_obfuscation_artifacts, "/cloud/manifest.json"
            )
            disabled = parser.parse_args(
                [
                    "--additional-config",
                    '{"tokenizer_obfuscation": {"enabled": false}}',
                ]
            )
            with patch(f"{BRIDGE}.import_module") as importer:
                engine = EngineArgs.from_cli_args(disabled)
            importer.assert_not_called()
            self.assertFalse(engine.enable_tokenizer_obfuscation)
        else:
            self.assertIsNone(parser.parse_args([]).enable_tokenizer_obfuscation)
            enabled = parser.parse_args(
                [
                    "--enable-tokenizer-obfuscation",
                    "--tokenizer-obfuscation-artifacts",
                    "/cloud/manifest.json",
                ]
            )
            self.assertTrue(enabled.enable_tokenizer_obfuscation)
            self.assertEqual(
                enabled.tokenizer_obfuscation_artifacts, "/cloud/manifest.json"
            )
            self.assertFalse(
                parser.parse_args(
                    ["--no-enable-tokenizer-obfuscation"]
                ).enable_tokenizer_obfuscation
            )

    def test_debug_ti_selection_is_runtime_only_and_never_enables_obfuscation(self):
        """A diagnostic selection alone must not activate mixed deployment."""
        parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
        defaults = parser.parse_args([])
        self.assertFalse(needs_obfuscation_hook(defaults))
        if BLOCK_SUPPORTED:
            # The dedicated CLI flag was removed; selection lives in the
            # process environment and stays outside the parser surface.
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parser.parse_args(["--tokenizer-obfuscation-debug-ti-validation"])
        else:
            args = parser.parse_args(
                [
                    "--model",
                    ".",
                    "--tokenizer-obfuscation-debug-ti-validation",
                ]
            )
            with patch(f"{BRIDGE}.import_module") as importer:
                engine = EngineArgs.from_cli_args(args)
                run_obfuscation_hook("configure_engine_args", engine)
            importer.assert_not_called()
            self.assertTrue(engine.tokenizer_obfuscation_debug_ti_validation)
            self.assertFalse(needs_obfuscation_hook(engine))
            disabled = parser.parse_args(
                ["--no-tokenizer-obfuscation-debug-ti-validation"]
            )
            self.assertFalse(disabled.tokenizer_obfuscation_debug_ti_validation)

    def test_enabled_obfuscation_imports_the_optional_package(self):
        parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
        if BLOCK_SUPPORTED:
            args = parser.parse_args(
                [
                    "--additional-config",
                    json.dumps(
                        {"tokenizer_obfuscation": {"artifacts": "/cloud/manifest.json"}}
                    ),
                ]
            )
        else:
            args = parser.parse_args(
                [
                    "--model",
                    ".",
                    "--enable-tokenizer-obfuscation",
                    "--tokenizer-obfuscation-debug-ti-validation",
                ]
            )
        with patch(f"{BRIDGE}.import_module") as importer:
            EngineArgs.from_cli_args(args)
        importer.assert_called_once()


if __name__ == "__main__":
    unittest.main()

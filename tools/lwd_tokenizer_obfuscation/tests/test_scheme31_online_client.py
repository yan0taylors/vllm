"""Trusted startup client assembly and CLI selection without network or weights.

The portable tokenizer, private index, map, and startup-manifest checks are real.
Only fixed-source TrustedFrontend and native compiler/reference construction are
replaced at their boundaries; real full-vocabulary HTTP is a separate suite.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_scheme31_trusted_loader as loader_fixtures

from mixed_tokenizer import client as client_module
from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.deployment import file_digest
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_rewriter import TrustedConstraintRewriter


class StartupClientAssemblyTests(unittest.TestCase):
    def setUp(self):
        self.fixture = loader_fixtures.TrustedLoaderTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.register()
        self.source = self.fixture.root / "original-source"
        self.source.mkdir()

    def load_client(self, **kwargs):
        return TrustedInferenceClient.from_startup(
            self.source,
            self.fixture.manifest,
            self.fixture.private,
            "http://localhost:8127/",
            **kwargs,
        )

    def add_grammar_assets(self, *, portable=False):
        root = self.fixture.bundle
        config = root / "grammar" / "config.json"
        config.parent.mkdir()
        handler = TrustedConstraintRewriter(
            self.fixture.runtime, self.fixture.pi, policy="jf_cjk"
        )
        handler.write_dynamic_config(
            config, Path("/obsolete/producer/admission.sqlite3")
        )
        store = None
        if portable:
            # This is the actual portable producer shape: an unused relative
            # placeholder, without a store file or admission_store asset.
            document = load_json(config)
            document["admission_store"] = "admission.sqlite3"
            config.write_bytes(canonical_json(document))
        else:
            store = root / "state" / "live.sqlite3"
            store.parent.mkdir()
            store.write_bytes(b"STORE_FIXTURE_NO_COMPILER")
        manifest = load_json(self.fixture.manifest)
        manifest["capabilities"]["structured_outputs"] = True
        manifest["assets"]["admission_config"] = "grammar/config.json"
        if store is not None:
            manifest["assets"]["admission_store"] = "state/live.sqlite3"
        manifest["files_sha256"]["grammar/config.json"] = file_digest(config)
        self.fixture.manifest.write_bytes(canonical_json(manifest))
        return config, store

    def test_plain_startup_uses_actual_bound_mapping_and_no_constraint_setup(self):
        with (
            patch("mixed_tokenizer.client.TrustedFrontend") as frontend,
            patch(
                "mixed_tokenizer.scheme31_rewriter.load_constraint_handler"
            ) as registrar,
            patch("mixed_tokenizer.client.urllib.request.urlopen") as network,
        ):
            client = self.load_client()
        registrar.assert_not_called()
        network.assert_not_called()
        self.assertEqual(
            client.runtime.artifact_digest, self.fixture.runtime.artifact_digest
        )
        self.assertEqual(client.mapping.table, self.fixture.pi.table)
        self.assertIs(frontend.call_args.args[1], client.mapping)
        self.assertEqual(
            frontend.call_args.kwargs["profile_id"], client.runtime.profile_id
        )
        self.assertEqual(
            frontend.call_args.kwargs["artifact_digest"], client.runtime.artifact_digest
        )
        self.assertEqual(client.base_url, "http://localhost:8127")
        self.assertIsNone(client.constraint_registrar)

    def test_constraint_startup_routes_manifest_assets_to_default_rewriter(self):
        config, store = self.add_grammar_assets()
        registrar = SimpleNamespace(
            runtime=self.fixture.runtime, permutation=self.fixture.pi
        )
        with (
            patch("mixed_tokenizer.client.TrustedFrontend"),
            patch(
                "transformers.AutoTokenizer.from_pretrained",
                side_effect=AssertionError(
                    "default must not load reference HF tokenizer"
                ),
            ),
            patch(
                "xgrammar.TokenizerInfo.from_huggingface",
                side_effect=AssertionError("default must not build reference TI"),
            ),
            patch(
                "mixed_tokenizer.scheme31_rewriter.load_constraint_handler",
                return_value=registrar,
            ) as factory,
        ):
            client = self.load_client(enable_constraints=True)
        self.assertIs(client.constraint_registrar, registrar)
        self.assertIs(factory.call_args.args[0], client.runtime)
        self.assertIs(factory.call_args.args[1], client.mapping)
        self.assertEqual(factory.call_args.args[2], config)
        self.assertEqual(
            factory.call_args.kwargs,
            {
                "admission_store": store,
                "source_dir": self.source,
                "debug_ab_validation": False,
            },
        )

    def test_real_portable_manifest_with_relative_unused_store_loads_without_db(self):
        config, store = self.add_grammar_assets(portable=True)
        self.assertIsNone(store)
        original = config.read_bytes()
        with (
            patch("mixed_tokenizer.client.TrustedFrontend"),
            # The fixture uses a synthetic fixed-source hash. Everything else
            # loads real files, verifies the portable manifest/map, and runs
            # the production handler factory and semantic rewriter unchanged.
            patch(
                "mixed_tokenizer.scheme31_rewriter.validate_source_tokenizer"
            ) as source_check,
            patch(
                "mixed_tokenizer.scheme31_store.AdmissionStore.__init__",
                side_effect=AssertionError("unused DB must not be opened"),
            ),
            patch(
                "mixed_tokenizer.scheme31_verified.ValidatedTokenizer",
                side_effect=AssertionError("default must not snapshot TI"),
            ),
        ):
            client = self.load_client(enable_constraints=True)
            rewritten = client.constraint_registrar.register("regex", "g")
        self.assertIsInstance(client.constraint_registrar, TrustedConstraintRewriter)
        self.assertEqual(rewritten.mixed_request, {"regex": r"\x68"})
        source_check.assert_called_once_with(client.runtime, self.source)
        self.assertEqual(config.read_bytes(), original)
        self.assertEqual(list(self.fixture.bundle.rglob("*.sqlite3")), [])

    def test_plain_request_on_grammar_capable_bundle_keeps_registrar_disabled(self):
        self.add_grammar_assets()
        with (
            patch("mixed_tokenizer.client.TrustedFrontend"),
            patch(
                "mixed_tokenizer.scheme31_rewriter.load_constraint_handler"
            ) as factory,
        ):
            client = self.load_client()
        factory.assert_not_called()
        self.assertIsNone(client.constraint_registrar)

    def test_legacy_explicit_wrong_map_is_rejected_before_frontend(self):
        value = load_json(self.fixture.mapping)
        value["profile_id"] = "22222222-2222-4222-8222-222222222222"
        self.fixture.mapping.write_bytes(canonical_json(value))
        with (
            patch("mixed_tokenizer.client.TrustedFrontend") as frontend,
            self.assertRaisesRegex(ValueError, "binding"),
        ):
            TrustedInferenceClient(
                self.source,
                self.fixture.bundle / "tokenizer/mixed_tokenizer.json",
                self.fixture.mapping,
            )
        frontend.assert_not_called()

    def test_manually_supplied_registrar_profile_and_map_are_checked(self):
        runtime, _, _ = self.fixture.make_bundle(
            self.fixture.root / "foreign-bundle",
            "22222222-2222-4222-8222-222222222222",
            self.fixture.pi,
            self.fixture.private / "foreign.json",
        )
        for registrar, expected in (
            (
                SimpleNamespace(runtime=runtime, permutation=self.fixture.pi),
                "profile differ",
            ),
            (
                SimpleNamespace(
                    runtime=self.fixture.runtime,
                    permutation=BytePermutation(bytes(range(256))),
                ),
                "does not match",
            ),
        ):
            with (
                self.subTest(expected=expected),
                patch("mixed_tokenizer.client.TrustedFrontend"),
                self.assertRaisesRegex(ValueError, expected),
            ):
                TrustedInferenceClient(
                    self.source,
                    self.fixture.bundle / "tokenizer/mixed_tokenizer.json",
                    self.fixture.mapping,
                    constraint_registrar=registrar,
                )


class OnlineClientCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.source = self.root / "source"
        self.manifest = self.root / "startup.json"
        self.private = self.root / "private"
        self.automatic = [
            "--source-dir",
            str(self.source),
            "--startup-manifest",
            str(self.manifest),
            "--trusted-root",
            str(self.private),
        ]

    def run_cli(self, args, *, reject=False):
        instance = Mock()
        instance.generate.return_value = ["ok"]
        instance.chat.return_value = []
        with (
            patch.object(sys, "argv", ["trusted-client", *args]),
            patch("mixed_tokenizer.client.TrustedInferenceClient") as factory,
            patch("mixed_tokenizer.client.urllib.request.urlopen") as network,
            patch("sys.stdout", new_callable=io.StringIO),
            patch("sys.stderr", new_callable=io.StringIO) as errors,
        ):
            factory.return_value = instance
            factory.from_startup.return_value = instance
            if reject:
                with self.assertRaises(SystemExit) as raised:
                    client_module.main()
                self.assertEqual(raised.exception.code, 2)
                factory.assert_not_called()
                factory.from_startup.assert_not_called()
            else:
                client_module.main()
            network.assert_not_called()
            return factory, instance, errors.getvalue()

    def body_file(self, **extra):
        path = self.root / "request.json"
        path.write_text(
            json.dumps(
                {
                    "model": "test",
                    "messages": [{"role": "user", "content": "hello"}],
                    **extra,
                }
            )
        )
        return path

    def tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ]

    def test_automatic_manifest_and_private_root_are_required_together(self):
        for extra in (
            ["--startup-manifest", str(self.manifest)],
            ["--trusted-root", str(self.private)],
        ):
            with self.subTest(extra=extra):
                _, _, error = self.run_cli(
                    ["--source-dir", str(self.source), *extra, "--text", "hello"],
                    reject=True,
                )
                self.assertIn("must be supplied together", error)

    def test_automatic_and_legacy_input_flags_are_mutually_exclusive(self):
        for flag in ("--artifact", "--trusted-map", "--scheme31-config"):
            with self.subTest(flag=flag):
                _, _, error = self.run_cli(
                    [*self.automatic, flag, "unused", "--text", "hello"], reject=True
                )
                self.assertIn("cannot be combined", error)

    def test_legacy_still_requires_both_artifact_and_private_map(self):
        for extra in ([], ["--artifact", "one"], ["--trusted-map", "one"]):
            with self.subTest(extra=extra):
                self.run_cli(
                    ["--source-dir", str(self.source), *extra, "--text", "hello"],
                    reject=True,
                )

    def test_plain_automatic_cli_never_enables_constraint_setup(self):
        factory, instance, _ = self.run_cli([*self.automatic, "--text", "hello"])
        factory.assert_not_called()
        self.assertEqual(
            factory.from_startup.call_args.kwargs,
            {"enable_constraints": False, "debug_ab_validation": False},
        )
        self.assertEqual(
            factory.from_startup.call_args.args[:3],
            (self.source, self.manifest, self.private),
        )
        self.assertEqual(instance.generate.call_args.kwargs["text"], "hello")
        self.assertIsNone(instance.generate.call_args.kwargs["structured_outputs"])

    def test_legacy_plain_cli_remains_available(self):
        artifact, mapping = self.root / "artifact.json", self.root / "map.json"
        factory, _, _ = self.run_cli(
            [
                "--source-dir",
                str(self.source),
                "--artifact",
                str(artifact),
                "--trusted-map",
                str(mapping),
                "--text",
                "hello",
            ]
        )
        factory.from_startup.assert_not_called()
        self.assertEqual(factory.call_args.args[:3], (self.source, artifact, mapping))

    def test_explicit_constraint_file_enables_auto_registrar(self):
        constraint = self.root / "constraint.json"
        constraint.write_text('{"regex":"[gh]+"}')
        factory, instance, _ = self.run_cli(
            [*self.automatic, "--text", "hello", "--constraint-file", str(constraint)]
        )
        self.assertEqual(
            factory.from_startup.call_args.kwargs,
            {"enable_constraints": True, "debug_ab_validation": False},
        )
        self.assertEqual(
            instance.generate.call_args.kwargs["structured_outputs"], {"regex": "[gh]+"}
        )

    def test_plain_chat_and_text_response_format_do_not_enable_constraints(self):
        for extra in ({}, {"response_format": {"type": "text"}}, {"tools": []}):
            with self.subTest(extra=extra):
                request = self.body_file(**extra)
                factory, _, _ = self.run_cli(
                    [*self.automatic, "--request-file", str(request)]
                )
                self.assertEqual(
                    factory.from_startup.call_args.kwargs,
                    {"enable_constraints": False, "debug_ab_validation": False},
                )

    def test_tools_disabled_by_none_do_not_enable_constraints(self):
        for extra in (
            {"tools": self.tools(), "tool_choice": "none"},
            {
                "tools": self.tools(),
                "tool_choice": "none",
                "response_format": {"type": "text"},
            },
        ):
            with self.subTest(extra=extra):
                request = self.body_file(**extra)
                factory, _, _ = self.run_cli(
                    [*self.automatic, "--request-file", str(request)]
                )
                self.assertEqual(
                    factory.from_startup.call_args.kwargs,
                    {"enable_constraints": False, "debug_ab_validation": False},
                )

    def test_effective_tools_and_native_constraint_fields_enable_constraints(self):
        for extra in (
            {"tools": self.tools()},
            {"tools": self.tools(), "tool_choice": "auto"},
            {
                "tools": self.tools(),
                "tool_choice": {"type": "function", "function": {"name": "read_file"}},
            },
            {"response_format": {"type": "json_object"}},
            {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "x", "schema": {"type": "object"}},
                }
            },
            {"structured_outputs": {"regex": "[gh]+"}},
            {
                "tools": self.tools(),
                "tool_choice": "none",
                "response_format": {"type": "json_object"},
            },
        ):
            with self.subTest(extra=extra):
                request = self.body_file(**extra)
                factory, _, _ = self.run_cli(
                    [*self.automatic, "--request-file", str(request)]
                )
                self.assertEqual(
                    factory.from_startup.call_args.kwargs,
                    {"enable_constraints": True, "debug_ab_validation": False},
                )

    def test_debug_cli_flag_only_selects_the_trusted_process_mode(self):
        constraint = self.root / "constraint.json"
        constraint.write_text('{"regex":"[gh]+"}')
        before = constraint.read_bytes()
        factory, instance, _ = self.run_cli(
            [
                *self.automatic,
                "--text",
                "hello",
                "--constraint-file",
                str(constraint),
                "--debug-ab-validation",
            ]
        )
        self.assertEqual(
            factory.from_startup.call_args.kwargs,
            {
                "enable_constraints": True,
                "debug_ab_validation": True,
            },
        )
        self.assertNotIn("debug_ab_validation", instance.generate.call_args.kwargs)
        self.assertEqual(constraint.read_bytes(), before)

    def test_request_file_cannot_be_mixed_with_separate_constraint(self):
        request = self.body_file()
        self.run_cli(
            [
                *self.automatic,
                "--request-file",
                str(request),
                "--constraint-file",
                "unused",
            ],
            reject=True,
        )


if __name__ == "__main__":
    unittest.main()

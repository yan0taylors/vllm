"""Backend identity, lightweight trusted rewriting and local debug contracts.

Small real byte artifacts catch assembly errors without model inference. The
separate Guidance runtime/coverage suites compare native full-vocabulary masks.
"""

from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_scheme31_prepare_startup as fixtures

from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_guidance import (
    GuidanceRegistry,
    TrustedGuidanceRewriter,
    prepare_guidance_config,
)
from mixed_tokenizer.scheme31_startup_identity import software_identity


class GuidanceStartupTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.StartupPreparationTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.runtime = MixedTokenizer(self.fixture.artifact)
        self.mapping = BytePermutation(bytes(range(256)))
        self.options = SimpleNamespace(
            backend="guidance",
            disable_any_whitespace=False,
            disable_additional_properties=False,
        )
        self.document = prepare_guidance_config(self.runtime, self.options)

    def test_unproved_uri_and_unicode_constraints_reach_rewriting_without_proof_gate(
        self,
    ):
        handler = TrustedGuidanceRewriter(self.runtime, self.mapping, self.document)
        for kind, spec in (
            ("json", {"type": "string", "format": "uri"}),
            ("regex", r"\p{Letter}+"),
            ("json", {"allOf": [{"type": "integer"}, {"multipleOf": 8}]}),
        ):
            with self.subTest(kind=kind, spec=spec):
                result = handler.register(kind, spec)
                GuidanceRegistry(self.document).validate_http_request(
                    {"structured_outputs": result.mixed_request}
                )
                self.assertIsNone(result.registry_entry)

    def test_choice_retains_native_list_and_does_not_create_xgrammar_ebnf(self):
        with patch("xgrammar.GrammarCompiler", side_effect=AssertionError):
            handler = TrustedGuidanceRewriter(self.runtime, self.mapping, self.document)
            self.assertEqual(
                handler.register("choice", ["fix", "review"]).mixed_request,
                {"choice": ["fix", "review"]},
            )
            self.assertEqual(
                handler.register("json_object", True).mixed_request,
                {"json_object": True},
            )

    def test_map_profile_vocab_and_generation_stop_mismatch_fail_session_assembly(self):
        for key, value in (
            ("profile_id", "22222222-2222-4222-8222-222222222222"),
            ("artifact_digest", "a" * 64),
            ("permutation_commitment", "a" * 64),
            ("model_vocab_size", 258),
            ("native_stop_token_ids", [255]),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "binding"):
                TrustedGuidanceRewriter(
                    self.runtime, self.mapping, self.document | {key: value}
                )
        table = bytearray(range(256))
        table[ord("g")], table[ord("i")] = ord("i"), ord("g")
        table[ord("G")], table[ord("I")] = ord("I"), ord("G")
        with self.assertRaisesRegex(ValueError, "binding"):
            TrustedGuidanceRewriter(
                self.runtime, BytePermutation(bytes(table)), self.document
            )

    def test_debug_is_local_optional_and_cannot_change_artifact_or_wire(self):
        before = copy.deepcopy(self.document)
        observed = []
        plain = TrustedGuidanceRewriter(self.runtime, self.mapping, self.document)
        debug = TrustedGuidanceRewriter(
            self.runtime,
            self.mapping,
            self.document,
            debug_checker=lambda *args: observed.append(args),
        )
        self.assertEqual(
            plain.register("regex", "[gi]+").mixed_request,
            debug.register("regex", "[gi]+").mixed_request,
        )
        self.assertEqual(len(observed), 1)
        self.assertEqual(before, self.document)
        self.assertNotIn("verification_options", self.document)

    def test_guidance_identity_excludes_xgrammar_settings_and_debug_code(self):
        with (
            patch(
                "mixed_tokenizer.scheme31_startup_identity._source_identity",
                return_value={"sha256": "x", "files": 1, "bytes": 1},
            ),
            patch(
                "mixed_tokenizer.scheme31_startup_identity.metadata.version",
                return_value="1",
            ),
        ):
            result = software_identity(
                {"structured_outputs": True, "backend": "guidance"}
            )
        self.assertIn("llguidance", result["dependencies"])
        self.assertNotIn("xgrammar", result["dependencies"])
        self.assertIn("llguidance", result["python_sources"])

    def test_small_binding_rejects_stale_backend_version_before_compilation(self):
        with self.assertRaisesRegex(ValueError, "pinned"):
            GuidanceRegistry(self.document | {"llguidance_version": "1.7.0"})
        for key in ("disable_any_whitespace", "disable_additional_properties"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                GuidanceRegistry(self.document | {key: "false"})


if __name__ == "__main__":
    unittest.main()

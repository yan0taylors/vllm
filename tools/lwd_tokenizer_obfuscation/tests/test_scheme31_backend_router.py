"""Trusted route selection, failure atomicity and wire contracts.

Use the real vLLM native selector with a complete byte tokenizer and actual
rewriters. Replace only selected failure boundaries/concurrent observations;
this does not claim model or arbitrary-schema correctness.
"""

from __future__ import annotations

import copy
import io
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_scheme31_native_session as native_fixtures
import test_scheme31_prepare_startup as fixtures
import test_scheme31_requests as chat_fixtures
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams

from mixed_tokenizer.bytelevel import BYTE_TO_CARRIER
from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.codec import canonical_json, digest_json
from mixed_tokenizer.deployment import file_digest
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_backend_artifacts import backend_options
from mixed_tokenizer.scheme31_backend_router import (
    TrustedBackendRouter,
    merge_backend_route,
)
from mixed_tokenizer.scheme31_guidance import prepare_guidance_config
from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY
from mixed_tokenizer.scheme31_rewriter import TrustedConstraintRewriter
from mixed_tokenizer.scheme31_startup_identity import backend_software_identity
from mixed_tokenizer.transport import bytes_to_carrier


class BackendRouterTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.StartupPreparationTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        self.source = self.fixture.source
        backend = Tokenizer(
            models.BPE({char: index for index, char in enumerate(BYTE_TO_CARRIER)}, [])
        )
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, eos_token="<eos>"
        )
        self.tokenizer.save_pretrained(self.source)
        payload = copy.deepcopy(self.fixture.artifact["payload"])
        payload["source"]["files_sha256"]["tokenizer.json"] = file_digest(
            self.source / "tokenizer.json"
        )
        self.runtime = MixedTokenizer(
            {"payload": payload, "sha256": digest_json(payload)}
        )
        self.permutation = BytePermutation(bytes(range(256)))
        self.portable = self.root / "route-bundle"
        self.portable.mkdir()
        TrustedConstraintRewriter(
            self.runtime, self.permutation, policy=EXTENDED_POLICY
        ).write_dynamic_config(
            self.portable / "xgrammar.json", self.portable / "unused.sqlite3"
        )
        (self.portable / "guidance.json").write_bytes(
            canonical_json(
                prepare_guidance_config(
                    self.runtime,
                    SimpleNamespace(
                        disable_any_whitespace=False,
                        disable_additional_properties=False,
                    ),
                )
            )
        )
        self.manifest = {
            "constraint_backends": {
                "mode": "auto",
                "selection_config": {
                    "backend": "auto",
                    "disable_any_whitespace": False,
                    "disable_additional_properties": False,
                    "enable_in_reasoning": False,
                },
                "model_is_diffusion": False,
                "native_tokenizer_options": {
                    "tokenizer_mode": "auto",
                    "trust_remote_code": False,
                    "revision": None,
                },
                "backends": {
                    name: {
                        "config": f"{name}.json",
                        "sha256": file_digest(self.portable / f"{name}.json"),
                        "options": backend_options(
                            SimpleNamespace(
                                disable_any_whitespace=False,
                                disable_additional_properties=False,
                            ),
                            name,
                        ),
                        "software": backend_software_identity(name),
                    }
                    for name in ("xgrammar", "guidance")
                },
            }
        }
        # The production exporter obtains these options from the actual
        # service configuration. This fixture's explicit XG config uses its
        # own compiler defaults, independent of the test host's cache env.
        self.manifest["constraint_backends"]["backends"]["xgrammar"]["options"][
            "compiler_options"
        ] = json.loads((self.portable / "xgrammar.json").read_text())[
            "compiler_options"
        ]

    def router(self, mode="auto", **options):
        manifest = copy.deepcopy(self.manifest)
        routes = manifest["constraint_backends"]
        routes["mode"] = routes["selection_config"]["backend"] = mode
        if mode != "auto":
            routes["backends"] = {mode: routes["backends"][mode]}
        return TrustedBackendRouter(
            self.runtime,
            self.permutation,
            manifest=manifest,
            manifest_path=self.portable / "startup.json",
            source_dir=self.source,
            native_tokenizer=self.tokenizer,
            **options,
        )

    def test_construction_does_not_create_a_backend_or_request_grammar(self):
        with (
            patch(
                "mixed_tokenizer.scheme31_rewriter.load_constraint_handler",
                side_effect=AssertionError,
            ),
            patch.object(
                SamplingParams,
                "_validate_structured_outputs",
                side_effect=AssertionError,
            ),
        ):
            router = self.router()
            self.assertIsNone(router.selected_backend)
            self.assertEqual(router._handlers, {})

    def test_first_original_schema_selects_native_guidance_then_keeps_it(self):
        router = self.router()
        original = {"type": "integer", "multipleOf": 8}
        before = copy.deepcopy(original)
        selected = router.register("json", original)
        self.assertEqual(original, before)
        self.assertEqual(selected.route["scheme31_backend"], "guidance")
        self.assertEqual(router.selected_backend, "guidance")
        self.assertEqual(router.register("regex", "[gi]+").route, selected.route)
        self.assertEqual(set(router._handlers), {"guidance"})
        self.assertEqual(
            selected.route["scheme31_artifact_digest"], self.runtime.artifact_digest
        )

    def test_first_xgrammar_is_not_reselected_for_later_guidance_only_schema(self):
        router = self.router()
        first = router.register("choice", ["fix", "review"])
        self.assertEqual(first.route["scheme31_backend"], "xgrammar")
        with self.assertRaises(VLLMValidationError):
            router.register("json", {"type": "integer", "multipleOf": 8})
        self.assertEqual(router.selected_backend, "xgrammar")
        self.assertEqual(set(router._handlers), {"xgrammar"})

    def test_native_validation_failure_does_not_lock_first_selection(self):
        router = self.router()
        with self.assertRaises(VLLMValidationError):
            router.register("regex", "[")
        self.assertIsNone(router.selected_backend)
        self.assertEqual(router._handlers, {})
        self.assertEqual(
            router.register("json", {"type": "integer", "multipleOf": 4}).route[
                "scheme31_backend"
            ],
            "guidance",
        )

    def test_rewrite_or_debug_failure_does_not_lock_first_selection(self):
        router = self.router()
        failure = SimpleNamespace(
            register=Mock(side_effect=ValueError("diagnostic mismatch"))
        )
        with patch.object(router, "_handler", return_value=failure):
            with self.assertRaisesRegex(ValueError, "diagnostic mismatch"):
                router.register("regex", "[gi]+")
        self.assertIsNone(router.selected_backend)
        self.assertEqual(
            router.register("json", {"type": "integer", "multipleOf": 4}).route[
                "scheme31_backend"
            ],
            "guidance",
        )

    def test_native_outlines_decision_is_not_silently_changed(self):
        router = self.router()

        def selected_outlines(params, *args):
            params.structured_outputs._backend = "outlines"

        with (
            patch.object(
                SamplingParams, "_validate_structured_outputs", new=selected_outlines
            ),
            patch.object(router, "_handler", side_effect=AssertionError),
        ):
            with self.assertRaisesRegex(ValueError, "outlines"):
                router.register("json", {"type": "object"})
        self.assertIsNone(router.selected_backend)

    def test_concurrent_requests_run_auto_once_then_native_fixed_backend(self):
        router = self.router()
        modes = []
        original = SamplingParams._validate_structured_outputs

        def observe(params, model_config, config, tokenizer):
            modes.append(config.backend)
            return original(params, model_config, config, tokenizer)

        with (
            patch.object(SamplingParams, "_validate_structured_outputs", new=observe),
            ThreadPoolExecutor(max_workers=4) as pool,
        ):
            rows = list(pool.map(lambda _: router.register("regex", "[gi]+"), range(8)))
        self.assertEqual(modes, ["auto"] + ["xgrammar"] * 7)
        self.assertEqual({r.route["scheme31_backend"] for r in rows}, {"xgrammar"})
        self.assertEqual(set(router._handlers), {"xgrammar"})

    def test_explicit_mode_uses_native_backend_without_auto_probe(self):
        router = self.router("guidance")
        original = SamplingParams._validate_structured_outputs
        modes = []

        def observe(params, model_config, config, tokenizer):
            modes.append((config.backend, config.enable_in_reasoning))
            return original(params, model_config, config, tokenizer)

        with patch.object(SamplingParams, "_validate_structured_outputs", new=observe):
            router.register("regex", "[gi]+")
        self.assertEqual(modes, [("guidance", False)])

    def test_selected_config_checksum_is_lazy_and_failure_does_not_lock(self):
        (self.portable / "guidance.json").write_text("{}")
        router = self.router()
        self.assertIsNone(router.selected_backend)
        with self.assertRaisesRegex(ValueError, "checksum"):
            router.register("json", {"type": "integer", "multipleOf": 8})
        self.assertIsNone(router.selected_backend)
        self.assertEqual(router._handlers, {})
        self.assertEqual(
            router.register("regex", "[gi]+").route["scheme31_backend"], "xgrammar"
        )

    def test_model_metadata_mismatch_fails_assembly(self):
        with self.assertRaisesRegex(ValueError, "model"):
            self.router(model_config=SimpleNamespace(is_diffusion=True))

    def test_software_mismatch_rejects_before_rewrite_without_locking(self):
        entry = self.manifest["constraint_backends"]["backends"]["guidance"]
        entry["software"]["python_sources"]["mixed_tokenizer"]["sha256"] = "0" * 64
        router = self.router()
        with patch(
            "mixed_tokenizer.scheme31_rewriter.load_constraint_handler",
            side_effect=AssertionError,
        ):
            with self.assertRaisesRegex(ValueError, "software binding"):
                router.register("json", {"type": "integer", "multipleOf": 8})
        self.assertIsNone(router.selected_backend)
        self.assertEqual(router._handlers, {})
        # The invalid unselected attachment does not prevent XG selection.
        self.assertEqual(
            router.register("regex", "[gi]+").route["scheme31_backend"], "xgrammar"
        )

    def test_option_descriptor_mismatch_rejects_without_locking(self):
        entry = self.manifest["constraint_backends"]["backends"]["guidance"]
        entry["options"]["disable_any_whitespace"] = True
        router = self.router()
        with self.assertRaisesRegex(ValueError, "options binding"):
            router.register("json", {"type": "integer", "multipleOf": 8})
        self.assertIsNone(router.selected_backend)

    def test_document_flags_must_match_native_selection_options(self):
        path = self.portable / "guidance.json"
        document = json.loads(path.read_text())
        document["disable_additional_properties"] = True
        path.write_bytes(canonical_json(document))
        self.manifest["constraint_backends"]["backends"]["guidance"]["sha256"] = (
            file_digest(path)
        )
        router = self.router()
        with self.assertRaisesRegex(ValueError, "options binding"):
            router.register("json", {"type": "integer", "multipleOf": 8})
        self.assertIsNone(router.selected_backend)

    def test_selected_bindings_are_checked_once_not_per_schema(self):
        router = self.router()
        with (
            patch(
                "mixed_tokenizer.scheme31_startup_identity.backend_software_identity",
                wraps=backend_software_identity,
            ) as software,
            patch(
                "mixed_tokenizer.scheme31_backend_artifacts.backend_options",
                wraps=backend_options,
            ) as options,
        ):
            router.register("json", {"type": "integer", "multipleOf": 8})
            router.register("regex", "[gi]+")
        software.assert_called_once_with("guidance")
        self.assertEqual(options.call_count, 1)

    def test_trusted_cache_environment_does_not_override_artifact_compiler_options(
        self,
    ):
        router = self.router()
        expected = copy.deepcopy(
            self.manifest["constraint_backends"]["backends"]["xgrammar"]["options"][
                "compiler_options"
            ]
        )
        with patch.dict(os.environ, {"VLLM_XGRAMMAR_CACHE_MB": "17"}):
            router.register("regex", "[gi]+")
        self.assertEqual(router._handlers["xgrammar"].compiler_options, expected)

    def test_xgrammar_native_serialization_binding_is_checked(self):
        self.manifest["constraint_backends"]["backends"]["xgrammar"]["options"][
            "serialization_version"
        ] = "mismatched"
        router = self.router()
        with self.assertRaisesRegex(ValueError, "options binding"):
            router.register("regex", "[gi]+")
        self.assertIsNone(router.selected_backend)

    def test_lazy_native_tokenizer_load_retains_bound_native_mode(self):
        self.manifest["constraint_backends"]["native_tokenizer_options"] = {
            "tokenizer_mode": "hf",
            "trust_remote_code": False,
            "revision": "pinned-tokenizer-revision",
        }
        router = self.router()
        router._native_tokenizer = None
        with patch(
            "vllm.tokenizers.get_tokenizer", return_value=self.tokenizer
        ) as load:
            router.register("regex", "[gi]+")
            router.register("regex", "[ik]+")
        load.assert_called_once_with(
            str(self.source),
            tokenizer_mode="hf",
            trust_remote_code=False,
            revision="pinned-tokenizer-revision",
            local_files_only=True,
        )

    def test_route_merge_keeps_other_fields_and_rejects_conflicts(self):
        router = self.router()
        with self.assertRaisesRegex(ValueError, "original constraint"):
            router.current_route()
        route = router.register("regex", "[gi]+").route
        original = {"other": 17}
        self.assertEqual(merge_backend_route(original, route), original | route)
        self.assertEqual(original, {"other": 17})
        with self.assertRaisesRegex(ValueError, "conflicting"):
            merge_backend_route({"scheme31_backend": "guidance"}, route)

    def test_completion_wire_contains_only_bound_flat_route_and_mixed_schema(self):
        router = self.router()
        client = TrustedInferenceClient.__new__(TrustedInferenceClient)
        client.base_url = "http://unused"
        client.mapping = self.permutation
        client.frontend = SimpleNamespace(prepare_text=lambda _: {})
        client.constraint_registrar = router
        response = io.BytesIO(
            json.dumps({"choices": [{"text": bytes_to_carrier(b"ok")}]}).encode()
        )
        with (
            patch(
                "mixed_tokenizer.client.serialize_envelope", return_value="mixed-input"
            ),
            patch(
                "mixed_tokenizer.client.urllib.request.urlopen", return_value=response
            ) as send,
        ):
            self.assertEqual(
                list(
                    client.generate(
                        text="private", structured_outputs={"regex": "[gi]+"}
                    )
                ),
                ["ok"],
            )
        body = json.loads(send.call_args.args[0].data)
        self.assertEqual(body["vllm_xargs"], router.current_route())
        self.assertIsInstance(body["vllm_xargs"]["scheme31_backend"], str)
        self.assertNotIn("private", send.call_args.args[0].data.decode())


class NativeRouteWireTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        native_fixtures.NativeSessionTests.setUpClass()
        chat_fixtures.RequestBodyTests.setUpClass()

    def route(self, runtime):
        return {
            "scheme31_backend": "guidance",
            "scheme31_profile_id": runtime.profile_id,
            "scheme31_artifact_digest": runtime.artifact_digest,
            "scheme31_permutation_commitment": runtime.permutation_commitment,
        }

    async def test_native_session_retains_route_in_sampling_extra_args(self):
        fixture = native_fixtures.NativeSessionTests()
        fixture.setUp()
        session = fixture.make_session()
        route = self.route(fixture.runtime)
        fixture.registrar.register = Mock(
            return_value=SimpleNamespace(mixed_request={"regex": "mixed"}, route=route)
        )
        prepared = await session.prepare_chat(
            fixture.body | {"structured_outputs": {"regex": "original"}}
        )
        self.assertEqual(prepared.sampling_params.extra_args, route)
        self.assertEqual(prepared.sampling_params.structured_outputs.regex, "mixed")

    async def test_chat_completion_wire_receives_same_flat_route(self):
        fixture = chat_fixtures.RequestBodyTests()
        fixture.setUp()
        route = self.route(fixture.runtime)
        fixture.registrar.register.return_value = SimpleNamespace(
            mixed_request={"regex": "mixed"}, route=route
        )
        prepared = fixture.client.prepare_chat_request(
            fixture.body(structured_outputs={"regex": "original"})
        )
        self.assertEqual(prepared.wire_body["vllm_xargs"], route)
        self.assertEqual(prepared.wire_body["structured_outputs"], {"regex": "mixed"})


if __name__ == "__main__":
    unittest.main()

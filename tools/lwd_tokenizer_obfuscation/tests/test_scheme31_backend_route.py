"""Cloud binding around intact native validation and single-backend lifetime.

The portable byte fixture constructs real XGrammar/Guidance registries and
native managers. Only model loading and the socket transport are simulated;
the request validator, backend compiler, request preprocessing and error
boundary run unchanged. These tests do not claim Guidance forcing equivalence.
"""

from __future__ import annotations

import copy
import os
import queue
import threading
import unittest
from contextlib import nullcontext
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import test_scheme31_backend_artifacts as fixtures
from vllm.config.structured_outputs import StructuredOutputsConfig
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from mixed_tokenizer import scheme31_backend_route as route
from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.deployment import file_digest
from mixed_tokenizer.frontend import serialize_envelope
from mixed_tokenizer.scheme31_backend_router import RoutedConstraint
from mixed_tokenizer.scheme31_startup import load_startup_manifest
from mixed_tokenizer.service_guard import validate_completion_request
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


class BackendRouteTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.BackendArtifactTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.path = self.fixture.prepare("auto")
        self.manifest = load_startup_manifest(self.path)
        self.environ = patch.dict(os.environ, {}, clear=False)
        self.environ.start()
        self.addCleanup(self.environ.stop)
        for name in (route.BINDING_ENV, route.REGISTRY_ENV):
            os.environ.pop(name, None)
        route.reset_backend_route()
        self.addCleanup(route.reset_backend_route)
        os.environ[route.BINDING_ENV] = str(self.path)
        self.tokenizer = MixedVllmTokenizer(
            self.path.parent / self.manifest["assets"]["tokenizer"]
        )
        self.config = StructuredOutputsConfig(backend="auto")
        self.model = SimpleNamespace(is_diffusion=False)

    def metadata(self, backend="guidance"):
        binding = self.manifest["binding"]
        return {
            "scheme31_backend": backend,
            "scheme31_profile_id": binding["profile_id"],
            "scheme31_artifact_digest": binding["artifact_sha256"],
            "scheme31_permutation_commitment": binding["permutation_commitment"],
        }

    def params(self, backend="guidance", **constraint):
        return SamplingParams(
            structured_outputs=StructuredOutputsParams(
                **(constraint or {"regex": "g"})
            ),
            extra_args=self.metadata(backend),
        )

    def validate(self, params):
        params._validate_structured_outputs(self.model, self.config, self.tokenizer)
        return params

    def request(self, params, request_id="route"):
        return Request(
            request_id=request_id,
            prompt_token_ids=[103],
            sampling_params=params,
            pooling_params=None,
        )

    def manager(self):
        config = SimpleNamespace(
            model_config=SimpleNamespace(
                skip_tokenizer_init=True,
                get_vocab_size=lambda: 257,
                hf_config=SimpleNamespace(model_type="toy"),
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=4),
            parallel_config=SimpleNamespace(
                distributed_executor_backend="external_launcher"
            ),
            structured_outputs_config=self.config,
            speculative_config=None,
        )
        manager = StructuredOutputManager(config)
        manager.tokenizer = self.tokenizer
        return manager

    def write_manifest(self, manifest):
        value = copy.deepcopy(manifest)
        value.pop("_manifest_path", None)
        self.path.write_bytes(canonical_json(value))
        route.reset_backend_route()

    def test_plain_requests_and_auto_startup_never_read_backend_files(self):
        for entry in self.manifest["constraint_backends"]["backends"].values():
            (self.path.parent / entry["config"]).unlink()
        route.initialize_backend_route(self.manifest)
        with patch.object(route, "activate_backend", side_effect=AssertionError):
            self.validate(SamplingParams())
            self.assertFalse(route.validate_http_backend_route({"prompt": "ordinary"}))
        self.assertIsNone(route._STATE.selected)
        self.assertIsNone(route._STATE.registry)
        self.assertNotIn(route.REGISTRY_ENV, os.environ)
        self.assertNotIn(route.TOKENIZATION_ENV, os.environ)

    def test_actual_native_validation_pins_and_reuses_selected_attachment(self):
        for backend in ("xgrammar", "guidance"):
            with self.subTest(backend=backend):
                route.reset_backend_route()
                first = self.validate(self.params(backend))
                self.assertEqual(first.structured_outputs._backend, backend)
                self.assertEqual(route._STATE.selected, backend)
                self.assertEqual(
                    route.TOKENIZATION_ENV in os.environ, backend == "guidance"
                )
                registry = route._STATE.registry
                self.assertEqual(
                    registry.permutation_commitment,
                    self.manifest["binding"]["permutation_commitment"],
                )
                with patch.object(route, "file_digest", side_effect=AssertionError):
                    self.validate(self.params(backend, choice=["yes", "no"]))
                self.assertIs(route._STATE.registry, registry)
                self.assertEqual(self.config.backend, "auto")

    def test_native_validation_failure_does_not_pin_or_keep_registry_environment(self):
        with self.assertRaises(VLLMValidationError):
            self.validate(self.params("guidance", regex="["))
        self.assertIsNone(route._STATE.selected)
        self.assertNotIn(route.REGISTRY_ENV, os.environ)
        self.assertNotIn(route.TOKENIZATION_ENV, os.environ)
        self.validate(self.params("xgrammar"))
        self.assertEqual(route._STATE.selected, "xgrammar")
        self.assertNotIn(route.TOKENIZATION_ENV, os.environ)

    def test_route_requires_all_flat_bindings_and_rejects_backend_conflicts(self):
        for key in route.ROUTE_KEYS:
            params = self.params()
            del params.extra_args[key]
            with (
                self.subTest(missing=key),
                self.assertRaisesRegex(ValueError, "routing metadata"),
            ):
                self.validate(params)
        for key in route.ROUTE_KEYS - {"scheme31_backend"}:
            params = self.params()
            params.extra_args[key] = "mismatch"
            with (
                self.subTest(wrong=key),
                self.assertRaisesRegex(ValueError, "tokenizer binding"),
            ):
                self.validate(params)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            self.validate(self.params("outlines"))
        self.validate(self.params("guidance"))
        with self.assertRaisesRegex(ValueError, "active native backend"):
            self.validate(self.params("xgrammar"))

    def test_explicit_mode_does_not_initialize_native_backend_early(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["constraint_backends"]["mode"] = "guidance"
        self.write_manifest(manifest)
        manifest["_manifest_path"] = str(self.path)
        route.initialize_backend_route(manifest)
        with patch(
            "vllm.v1.structured_output.GuidanceBackend", side_effect=AssertionError
        ):
            route.activate_backend(manifest, "guidance")
        self.assertEqual(route._STATE.selected, "guidance")
        with self.assertRaisesRegex(ValueError, "active native backend"):
            self.validate(self.params("xgrammar"))

    def test_original_tokenizer_keeps_native_auto_in_a_cloud_bound_process(self):
        from tokenizers import Tokenizer, models
        from transformers import TokenizersBackend

        original = TokenizersBackend(
            tokenizer_object=Tokenizer(models.WordLevel({"g": 0}))
        )
        params = SamplingParams(structured_outputs=StructuredOutputsParams(regex="g"))
        with patch.object(route, "activate_backend", side_effect=AssertionError):
            params._validate_structured_outputs(self.model, self.config, original)
        self.assertEqual(params.structured_outputs._backend, "xgrammar")
        self.assertIsNone(route._STATE)

    def test_http_guard_checks_binding_without_attachment_load_or_schema_gate(self):
        payload = serialize_envelope(
            {
                "format": "mixed-input-v1",
                "profile_id": self.tokenizer.mixed.profile_id,
                "artifact_sha256": self.tokenizer.mixed.artifact_digest,
                "segments": [],
            }
        )
        body = {
            "prompt": payload,
            "structured_outputs": {
                "json": {"allOf": [{"type": "integer"}, {"multipleOf": 3}]}
            },
            "vllm_xargs": self.metadata(),
            "max_tokens": 50,
        }
        with patch.object(route, "activate_backend", side_effect=AssertionError):
            validate_completion_request(body)
        self.assertIsNone(route._STATE.selected)
        self.assertIsNone(route._STATE.registry)
        body["vllm_xargs"].pop("scheme31_backend")
        with self.assertRaisesRegex(ValueError, "routing metadata"):
            validate_completion_request(body)

    def test_attachment_diagnostics_name_backend_file_key_and_rebuild_command(self):
        entry = self.manifest["constraint_backends"]["backends"]["guidance"]
        path = self.path.parent / entry["config"]
        original = path.read_bytes()
        for kind in ("checksum", "missing", "software", "options", "profile"):
            with self.subTest(kind=kind):
                path.write_bytes(original)
                manifest = copy.deepcopy(self.manifest)
                if kind == "checksum":
                    path.write_text("{}")
                elif kind == "missing":
                    path.unlink()
                elif kind == "software":
                    manifest["constraint_backends"]["backends"]["guidance"][
                        "software"
                    ] = {}
                else:
                    document = load_json(path)
                    if kind == "options":
                        document["disable_any_whitespace"] = True
                    else:
                        document["profile_id"] = "00000000-0000-4000-8000-000000000000"
                    path.write_bytes(canonical_json(document))
                    manifest["constraint_backends"]["backends"]["guidance"][
                        "sha256"
                    ] = file_digest(path)
                route.reset_backend_route()
                with (
                    self.assertLogs("vllm.mixed_tokenizer", level="ERROR"),
                    self.assertRaises(ValueError) as caught,
                ):
                    route.activate_backend(manifest, "guidance")
                message = str(caught.exception)
                self.assertIn(entry["config"], message)
                self.assertIn("guidance", message)
                self.assertIn("scripts/prepare_scheme31_startup.py", message)
                self.assertIn("effective_config.grammar", message)
                self.assertIsNone(route._STATE.selected)
                self.assertNotIn(route.REGISTRY_ENV, os.environ)

    def test_runtime_option_mismatch_has_actionable_diagnostics(self):
        self.config.disable_any_whitespace = True
        with (
            self.assertLogs("vllm.mixed_tokenizer", level="ERROR"),
            self.assertRaises(ValueError) as caught,
        ):
            self.validate(self.params())
        self.assertIn("disable_any_whitespace", str(caught.exception))
        self.assertIn(
            "--structured-outputs-config.disable_any_whitespace", str(caught.exception)
        )
        self.assertIn("重制", str(caught.exception))
        self.assertIsNone(route._STATE.selected)

    def test_engine_native_manager_preserves_single_backend_and_fresh_matchers(self):
        params = self.validate(self.params())
        route.reset_backend_route()  # Simulate independent EngineCore process state.
        manager = self.manager()
        first = self.request(params, "first")
        manager.grammar_init(first)
        native = manager.backend
        self.assertEqual(route._STATE.selected, "guidance")
        second = self.request(self.params(), "second")
        second.sampling_params.structured_outputs._backend = "guidance"
        manager.grammar_init(second)
        self.assertIs(manager.backend, native)
        self.assertIsNot(
            first.structured_output_request.grammar,
            second.structured_output_request.grammar,
        )
        conflicting = self.request(self.params("xgrammar"), "conflict")
        conflicting.sampling_params.structured_outputs._backend = "xgrammar"
        with self.assertRaisesRegex(ValueError, "active native backend"):
            manager.grammar_init(conflicting)
        self.assertIs(manager.backend, native)
        self.assertTrue(manager.accept_tokens(second, [103]))

    def test_native_constructor_failure_does_not_pin_and_compile_failure_does(self):
        manager = self.manager()
        params = self.params()
        params.structured_outputs._backend = "guidance"
        with patch(
            "vllm.v1.structured_output.GuidanceBackend",
            side_effect=RuntimeError("constructor"),
        ):
            with self.assertRaisesRegex(RuntimeError, "constructor"):
                manager.grammar_init(self.request(params))
        self.assertIsNone(route._STATE.selected)
        self.assertIsNone(manager.backend)
        bad = self.params(grammar="not a grammar")
        bad.structured_outputs._backend = "guidance"
        request = self.request(bad)
        manager.grammar_init(request)
        self.assertIsInstance(request.structured_output_request.grammar, ValueError)
        self.assertEqual(route._STATE.selected, "guidance")
        self.assertIsNotNone(manager.backend)

    def test_native_input_socket_rejects_conflict_only_then_accepts_next_request(self):
        from vllm.v1.engine import EngineCoreRequest, EngineCoreRequestType
        from vllm.v1.engine.core import EngineCore, EngineCoreProc
        from vllm.v1.serial_utils import MsgpackEncoder

        manager = self.manager()
        first = self.params()
        first.structured_outputs._backend = "guidance"
        manager.grammar_init(self.request(first))
        requests = []
        for name, backend in (("conflict", "xgrammar"), ("next", "guidance")):
            params = self.params(backend)
            params.structured_outputs._backend = backend
            requests.append(
                EngineCoreRequest(
                    request_id=name,
                    prompt_token_ids=[103],
                    mm_features=None,
                    sampling_params=params,
                    pooling_params=None,
                    arrival_time=0,
                    lora_request=None,
                    cache_salt=None,
                    data_parallel_rank=None,
                )
            )
        socket = Mock()
        socket.recv_multipart.side_effect = [
            [
                SimpleNamespace(buffer=EngineCoreRequestType.ADD.value),
                *MsgpackEncoder().encode(req),
            ]
            for req in requests
        ]
        poller = Mock()
        poller.poll.side_effect = [[(socket, 1)], [(socket, 1)], StopIteration]
        proc = SimpleNamespace(
            tensor_ipc_receiver=None,
            mm_receiver_cache=None,
            request_block_hasher=None,
            structured_output_manager=manager,
            _make_ready_response=lambda: {},
            input_queue=queue.Queue(),
            _send_error_outputs_to_client=Mock(),
        )
        proc.preprocess_add_request = MethodType(
            EngineCore.preprocess_add_request, proc
        )
        proc._handle_request_preproc_error = MethodType(
            EngineCoreProc._handle_request_preproc_error, proc
        )
        native = manager.backend
        with (
            patch(
                "vllm.v1.engine.core.make_zmq_socket", return_value=nullcontext(socket)
            ),
            patch("vllm.v1.engine.core.zmq.Context", return_value=nullcontext(Mock())),
            patch("vllm.v1.engine.core.zmq.Poller", return_value=poller),
            self.assertRaises(StopIteration),
        ):
            EngineCoreProc.process_input_sockets(
                proc, ["in-memory"], None, b"id", threading.Event()
            )
        proc._send_error_outputs_to_client.assert_called_once_with(["conflict"], 0)
        self.assertEqual(proc.input_queue.qsize(), 1)
        kind, (request, _wave) = proc.input_queue.get_nowait()
        self.assertEqual(kind, EngineCoreRequestType.ADD)
        self.assertEqual(request.request_id, "next")
        self.assertIs(manager.backend, native)
        self.assertTrue(manager.accept_tokens(request, [103]))

    def edge_params(self, stop_token_ids=None, **constraint):
        sampling = {} if stop_token_ids is None else {"stop_token_ids": stop_token_ids}
        return SamplingParams(
            structured_outputs=StructuredOutputsParams(
                **(constraint or {"regex": "g"})
            ),
            **sampling,
        )

    def test_edge_rewrite_replaces_constraint_and_attaches_route_keys(self):
        router = Mock()
        router.register.return_value = RoutedConstraint(
            original_request={"regex": "g"},
            mixed_request={"regex": "h"},
            route=self.metadata("xgrammar"),
        )
        params = self.edge_params(stop_token_ids=[7])
        with patch.object(route, "_edge_router", return_value=router):
            self.validate(params)
        router.register.assert_called_once_with(
            "regex", "g", stop_token_ids=[7]
        )
        self.assertEqual(params.structured_outputs.regex, "h")
        for field in route.CONSTRAINT_FIELDS:
            if field != "regex":
                self.assertIsNone(getattr(params.structured_outputs, field))
        self.assertEqual(params.structured_outputs._backend, "xgrammar")
        self.assertEqual(params.extra_args, self.metadata("xgrammar"))
        self.assertEqual(route._STATE.selected, "xgrammar")

    def test_edge_rewrite_preserves_non_route_extra_args(self):
        router = Mock()
        router.register.return_value = RoutedConstraint(
            original_request={"regex": "g"},
            mixed_request={"regex": "h"},
            route=self.metadata("xgrammar"),
        )
        params = self.edge_params()
        params.extra_args = {"custom_option": 1}
        with patch.object(route, "_edge_router", return_value=router):
            self.validate(params)
        self.assertEqual(
            params.extra_args,
            {"custom_option": 1, **self.metadata("xgrammar")},
        )

    def test_plaintext_constraint_without_edge_artifacts_keeps_route_error(self):
        # The LWD line validates the constraint kind at construction, and
        # _edge_router is invoked unconditionally: missing the trusted
        # environment triple must fall through to the route-key error.
        for name in (route.TRUSTED_ROOT_ENV, route.SOURCE_DIR_ENV):
            os.environ.pop(name, None)
        with self.assertRaises(ValueError) as raised:
            self.validate(self.edge_params())
        self.assertIn(
            "mixed constraints require trusted backend/profile routing metadata",
            str(raised.exception),
        )


if __name__ == "__main__":
    unittest.main()

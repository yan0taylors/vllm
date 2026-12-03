"""Trusted single-backend routing before Scheme 3.1 schema obfuscation.

The first successful constrained request is selected with the pinned vLLM
validator on its ORIGINAL schema. The selected native backend is then retained
for this trusted service session. Later requests use that backend's native
validation and rewriting, without retrying auto on an obfuscated schema.

This is a lifecycle rule, not a proved-schema admission list. Invalid native
syntax, unavailable backends and failed rewriting/debug diagnostics do not
select a previously unselected session. No compiled-grammar cache is added.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

SUPPORTED_BACKENDS = frozenset({"xgrammar", "guidance"})
ROUTE_KEYS = frozenset(
    {
        "scheme31_backend",
        "scheme31_profile_id",
        "scheme31_artifact_digest",
        "scheme31_permutation_commitment",
    }
)


@dataclass(frozen=True)
class RoutedConstraint:
    """Rewritten request plus a public, bound backend selector; never a proof."""

    original_request: dict
    mixed_request: dict
    route: dict
    registry_entry: object = field(default=None, repr=False)
    reference_compiled: object = field(default=None, repr=False)
    mixed_compiled: object = field(default=None, repr=False)


def merge_backend_route(extra_args, route):
    """Attach flat native-protocol fields without discarding other options."""
    merged = dict(extra_args or {})
    if route is None:
        return merged
    if not isinstance(route, dict) or set(route) != ROUTE_KEYS:
        raise ValueError("incomplete Scheme 3.1 backend route")
    for key, value in route.items():
        if key in merged and merged[key] != value:
            raise ValueError("request contains a conflicting Scheme 3.1 backend route")
        merged[key] = value
    return merged


class TrustedBackendRouter:
    """Lazily select and reuse one bound backend for a trusted session.

    The lock covers selection, native validation and the first rewrite/debug
    result. Therefore concurrent first requests cannot publish different routes.
    Selection commits when ``register`` succeeds, before HTTP submission; a
    subsequent transport or EngineCore failure does not cause silent reselection.
    ``model_is_diffusion`` is the only model field read by the pinned native
    structured-output validator. A native session can supply the complete model
    configuration and its already validated original tokenizer instead.
    """

    def __init__(
        self,
        runtime,
        permutation,
        *,
        manifest,
        manifest_path,
        source_dir,
        debug_ab_validation=False,
        native_tokenizer=None,
        model_config=None,
    ):
        from vllm.config import StructuredOutputsConfig

        from .scheme31_rewriter import validate_source_tokenizer
        from .scheme31_startup import _artifact_path
        from .scheme31_trusted_loader import validate_runtime_mapping

        validate_runtime_mapping(runtime, permutation)
        validate_source_tokenizer(runtime, Path(source_dir))
        if type(debug_ab_validation) is not bool:
            raise ValueError("debug_ab_validation must be a boolean")
        routes = copy.deepcopy(manifest.get("constraint_backends"))
        if not isinstance(routes, dict):
            raise ValueError("startup manifest has no constraint backend routes")  # noqa: TRY004 - artifact validation contract
        mode = routes.get("mode")
        if mode not in SUPPORTED_BACKENDS | {"auto"}:
            raise ValueError("unsupported Scheme 3.1 backend selection mode")
        configurations = routes.get("backends")
        required = SUPPORTED_BACKENDS if mode == "auto" else {mode}
        if not isinstance(configurations, dict) or set(configurations) != required:
            raise ValueError(
                "startup backend configurations do not match selection mode"
            )
        selection = copy.deepcopy(routes.get("selection_config"))
        if not isinstance(selection, dict) or selection.get("backend") != mode:
            raise ValueError("native selection options do not match the startup mode")
        self._native_config = StructuredOutputsConfig(**selection)
        tokenizer_options = routes.get("native_tokenizer_options")
        if (
            not isinstance(tokenizer_options, dict)
            or set(tokenizer_options)
            != {"tokenizer_mode", "trust_remote_code", "revision"}
            or not isinstance(tokenizer_options["tokenizer_mode"], str)
            or type(tokenizer_options["trust_remote_code"]) is not bool
            or tokenizer_options["revision"] is not None
            and not isinstance(tokenizer_options["revision"], str)
        ):
            raise ValueError(
                "startup selection requires native tokenizer loading options"
            )
        self._native_tokenizer_options = tokenizer_options
        diffusion = routes.get("model_is_diffusion")
        if type(diffusion) is not bool:
            raise ValueError(
                "startup backend selection requires model diffusion metadata"
            )
        if model_config is not None and model_config.is_diffusion != diffusion:
            raise ValueError("native model differs from backend selection metadata")
        self._model_config = model_config or SimpleNamespace(is_diffusion=diffusion)
        root = Path(manifest_path).resolve().parent
        self._artifact_root = root
        self._config_paths = {}
        self._config_digests = {}
        self._config_entries = configurations
        for backend, descriptor in configurations.items():
            if not isinstance(descriptor, dict):
                raise ValueError("invalid backend configuration descriptor")  # noqa: TRY004 - artifact validation contract
            path = _artifact_path(root, descriptor.get("config"))
            expected = descriptor.get("sha256")
            if not isinstance(expected, str) or len(expected) != 64:
                raise ValueError("backend configuration requires a SHA-256 checksum")
            self._config_paths[backend] = path
            self._config_digests[backend] = expected
        self.runtime, self.permutation = runtime, permutation
        self._source_dir = Path(source_dir)
        self._debug_ab_validation = debug_ab_validation
        self._native_tokenizer = native_tokenizer
        self._handlers = {}
        self._selected_backend = None
        self._lock = threading.RLock()

    @classmethod
    def from_context(cls, context, source_dir, **options):
        """Use the already verified trusted runtime/π and portable descriptors."""
        return cls(
            context.runtime,
            context.permutation,
            manifest=context.manifest,
            manifest_path=context.startup_manifest,
            source_dir=source_dir,
            **options,
        )

    @property
    def selected_backend(self):
        with self._lock:
            return self._selected_backend

    @property
    def debug_checker(self):
        """Expose the selected handler's diagnostic without loading any backend."""
        with self._lock:
            handler = self._handlers.get(self._selected_backend)
            return getattr(handler, "debug_checker", None)

    def current_route(self):
        """Return public routing fields only after successful trusted selection."""
        with self._lock:
            if self._selected_backend is None:
                raise ValueError("select a backend using an original constraint first")
            return self._route(self._selected_backend)

    def _route(self, backend):
        return {
            "scheme31_backend": backend,
            "scheme31_profile_id": self.runtime.profile_id,
            "scheme31_artifact_digest": self.runtime.artifact_digest,
            "scheme31_permutation_commitment": self.runtime.permutation_commitment,
        }

    def _tokenizer(self):
        if self._native_tokenizer is None:
            if self.runtime.bpe_options["rank_kind"] == "token_rank":
                from .scheme31_tiktoken_source import load_bound_native_tokenizer

                self._native_tokenizer = load_bound_native_tokenizer(
                    self._source_dir, self.runtime.source_files_sha256
                )
                return self._native_tokenizer
            from vllm.tokenizers import get_tokenizer

            # Actual native loading is lazy and reused for this router. It must
            # not use the cloud PUA facade or approximate token-support checks.
            self._native_tokenizer = get_tokenizer(
                str(self._source_dir),
                local_files_only=True,
                **self._native_tokenizer_options,
            )
        return self._native_tokenizer

    def _handler(self, backend):
        if self._config_entries[backend].get("native_supported", True) is False:
            raise ValueError("native Guidance does not support this tokenizer")
        if backend not in self._handlers:
            from .scheme31_rewriter import load_constraint_handler

            # Reading a candidate configuration is deferred until native
            # selection actually requires it. Check at use, rather than at
            # session construction, so unused auto candidates stay unloaded.
            path = self._config_paths[backend]
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != self._config_digests[backend]:
                raise ValueError(
                    f"{backend} backend configuration differs from startup checksum"
                )
            self._validate_attachment(backend, json.loads(raw))
            from .scheme31_backend_artifacts import tokenization_attachment_path

            tokenization = (
                tokenization_attachment_path(
                    self._artifact_root, self._config_entries[backend]
                )
                if self._debug_ab_validation and backend == "guidance"
                else None
            )
            self._handlers[backend] = load_constraint_handler(
                self.runtime,
                self.permutation,
                path,
                source_dir=self._source_dir,
                debug_ab_validation=self._debug_ab_validation,
                guidance_tokenization_path=tokenization,
            )
        return self._handlers[backend]

    def _validate_attachment(self, backend, document):
        """Bind the selected trusted implementation once, before rewriting.

        A cloud-side software check cannot detect an independently upgraded
        trusted rewriter. Validate this process too, without reading candidates
        that native selection did not choose. Handler reuse skips these checks.
        """
        from .scheme31_backend_artifacts import backend_options
        from .scheme31_startup_identity import backend_software_identity

        entry = self._config_entries[backend]
        if entry.get("software") != backend_software_identity(backend):
            raise ValueError(f"{backend} trusted backend software binding mismatch")
        selected = copy.copy(self._native_config)
        selected.backend = backend
        expected = backend_options(selected, backend)
        if backend == "xgrammar":
            # The trusted handler/debug compiler uses the artifact's explicit
            # compiler options, not this process's cloud-cache environment.
            # Still bind those options to the descriptor and validate their
            # native shape below through the existing registry loader.
            expected["compiler_options"] = document.get("compiler_options")
            document_keys = ("disable_any_whitespace", "compiler_options")
        else:
            document_keys = tuple(expected)
        if entry.get("options") != expected or any(
            document.get(key) != expected[key] for key in document_keys
        ):
            raise ValueError(f"{backend} trusted backend options binding mismatch")

    def register(self, request_type, specification, *, stop_token_ids=()):
        """Run native validation on original data, rewrite, then commit selection."""
        from vllm.sampling_params import SamplingParams, StructuredOutputsParams

        # HTTP/native structural tags are JSON strings. Normalize only their
        # representation, never the original schema's operator semantics.
        native_value = (
            json.dumps(specification, ensure_ascii=False)
            if request_type == "structural_tag" and isinstance(specification, dict)
            else copy.deepcopy(specification)
        )
        with self._lock:
            native_config = copy.deepcopy(self._native_config)
            if self._selected_backend is not None:
                native_config.backend = self._selected_backend
            params = SamplingParams(
                structured_outputs=StructuredOutputsParams(
                    **{request_type: native_value}
                )
            )
            params._validate_structured_outputs(
                self._model_config, native_config, self._tokenizer()
            )
            backend = params.structured_outputs._backend
            if backend not in SUPPORTED_BACKENDS:
                # Preserve native auto's decision. Do not silently retry a
                # different supported backend when it selected Outlines.
                raise ValueError(
                    f"native structured-output selection chose {backend!r}; Scheme 3.1 has no adapter for that backend"
                )
            admitted = self._handler(backend).register(
                request_type, specification, stop_token_ids=stop_token_ids
            )
            self._selected_backend = backend
            return RoutedConstraint(
                original_request=admitted.original_request,
                mixed_request=admitted.mixed_request,
                route=self._route(backend),
                registry_entry=getattr(admitted, "registry_entry", None),
                reference_compiled=getattr(admitted, "reference_compiled", None),
                mixed_compiled=getattr(admitted, "mixed_compiled", None),
            )

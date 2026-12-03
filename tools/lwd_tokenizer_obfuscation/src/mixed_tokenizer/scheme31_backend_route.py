"""Bind trusted backend selection to one native cloud backend per lifecycle.

The trusted side chooses using the original constraint. The cloud checks only
that decision's backend/profile binding, then runs the unchanged native syntax
validator and compiler. It must not apply native ``auto`` to rewritten syntax.
Backend attachments are loaded on explicit startup or the first constraint;
ordinary requests do not read an attachment or initialize a grammar backend.

Two deployment roles share this entry:

* Cloud semantics — the request arrives already rewritten with the backend
  route keys in ``SamplingParams.extra_args`` (CPU-demo trusted client, or an
  LWD cloud process receiving the wire form). Validation stays native.
* Edge semantics (LWD) — the request arrives as the plaintext original. A
  process configured with the trusted artifacts rewrites it in place, attaches
  the route keys and only then runs the same native validation. The rewrite
  happens once at the HTTP validation boundary; the wire carries the
  obfuscated constraint onward.
"""

from __future__ import annotations

import copy
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

from .codec import load_json
from .deployment import file_digest

BINDING_ENV = "MIXED_TOKENIZER_STARTUP_MANIFEST"
REGISTRY_ENV = "MIXED_SCHEME31_REGISTRY"
TOKENIZATION_ENV = "MIXED_GUIDANCE_TOKENIZATION_CONFIG"
TRUSTED_ROOT_ENV = "MIXED_TOKENIZER_TRUSTED_ROOT"
SOURCE_DIR_ENV = "MIXED_TOKENIZER_SOURCE_DIR"
BACKENDS = frozenset({"xgrammar", "guidance"})
ROUTE_KEYS = {
    "scheme31_backend",
    "scheme31_profile_id",
    "scheme31_artifact_digest",
    "scheme31_permutation_commitment",
}
CONSTRAINT_FIELDS = (
    "json",
    "regex",
    "choice",
    "grammar",
    "json_object",
    "structural_tag",
)
_LOCK = threading.RLock()
logger = logging.getLogger("vllm.mixed_tokenizer")


@dataclass
class _RouteState:
    manifest: dict
    process_id: int
    selected: str | None = None
    loaded: str | None = None
    registry: object = None
    registry_path: str | None = None
    tokenization_path: str | None = None


@dataclass
class _EdgeRouterState:
    """Trusted in-process rewriter, built once per edge frontend process."""

    process_id: int
    manifest_path: str
    router: object


_STATE: _RouteState | None = None
_EDGE_ROUTER: _EdgeRouterState | None = None


def reset_backend_route():
    """Reset only when starting a new service lifecycle, never per request."""
    global _STATE, _EDGE_ROUTER
    with _LOCK:
        if _STATE is not None and os.environ.get(REGISTRY_ENV) == _STATE.registry_path:
            os.environ.pop(REGISTRY_ENV, None)
        os.environ.pop(TOKENIZATION_ENV, None)
        _STATE = None
        _EDGE_ROUTER = None


def initialize_backend_route(manifest):
    """Read the manifest index only; do not open backend configuration files."""
    global _STATE
    with _LOCK:
        index = manifest.get("constraint_backends")
        if index is None:
            return None
        mode = index.get("mode")
        if mode not in BACKENDS | {"auto"}:
            raise ValueError("mixed deployment has an unsupported backend mode")
        entries = index.get("backends")
        if not isinstance(entries, dict) or set(entries) - BACKENDS:
            raise ValueError("mixed deployment has unsupported backend attachments")
        if mode != "auto" and mode not in entries:
            raise ValueError("explicit backend attachment is missing")
        if not manifest.get("_manifest_path"):
            raise ValueError("backend routing requires a located startup manifest")
        if (
            _STATE is not None
            and _STATE.process_id == os.getpid()
            and _STATE.manifest == manifest
        ):
            return _STATE
        _STATE = _RouteState(
            copy.deepcopy(manifest),
            os.getpid(),
            selected=None if mode == "auto" else mode,
        )
        os.environ.pop(TOKENIZATION_ENV, None)
        return _STATE


def _state_from_environment():
    """Spawned API/EngineCore processes recover their own uncompiled state."""
    path = os.environ.get(BINDING_ENV)
    if not path:
        return None
    with _LOCK:
        if (
            _STATE is not None
            and _STATE.process_id == os.getpid()
            and _STATE.manifest["_manifest_path"] == path
        ):
            return _STATE
        manifest = load_json(Path(path))
        if "constraint_backends" not in manifest:
            return None
        manifest["_manifest_path"] = path
        return initialize_backend_route(manifest)


def _attachment_path(state, entry):
    relative = entry.get("config")
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("backend attachment must have a relative configuration path")
    root = Path(state.manifest["_manifest_path"]).parent.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("backend attachment path escapes its startup bundle")
    return path


def _reject_attachment(state, backend, expected, actual, reason):
    """Keep the existing actionable trusted rebuild diagnostics on lazy loads."""
    from .scheme31_startup_diagnostics import reject_configuration_mismatch

    manifest = copy.deepcopy(state.manifest)
    entry = manifest["constraint_backends"]["backends"][backend]
    manifest.setdefault("assets", {})["admission_config"] = entry["config"]
    reject_configuration_mismatch(
        manifest,
        expected,
        actual,
        logger=logger,
        section="effective_config.grammar",
        reason=f"Selected backend {backend}; attachment {entry['config']}: {reason}",
        during_request=state.manifest["constraint_backends"]["mode"] == "auto",
    )


def activate_backend(manifest, backend):
    """Load one verified attachment, retaining the native one-backend design.

    In auto mode this prepares the registry but does not bind a successful
    request yet. The native validation wrapper commits that decision only after
    validation succeeds. No native compiler or matcher is created here.
    """
    with _LOCK:
        state = initialize_backend_route(manifest)
        if state is None:
            return None
        if backend not in BACKENDS:
            raise ValueError("mixed backend attachment is unavailable")
        if state.selected is not None and backend != state.selected:
            raise ValueError(
                "request rewrite backend conflicts with the active native backend"
            )
        if state.loaded == backend:
            os.environ[REGISTRY_ENV] = state.registry_path
            _install_tokenization(state.tokenization_path)
            return state.registry
        entry = state.manifest["constraint_backends"]["backends"].get(backend)
        if entry is None:
            raise ValueError("requested mixed backend attachment was not prepared")
        if entry.get("native_supported", True) is False:
            raise ValueError("native Guidance does not support this tokenizer")
        path = _attachment_path(state, entry)
        try:
            actual_digest = file_digest(path)
        except FileNotFoundError:
            _reject_attachment(
                state,
                backend,
                {"file_present": True},
                {"file_present": False},
                "missing attachment; manually transfer the complete prepared bundle or rebuild it",
            )
        if actual_digest != entry.get("sha256"):
            _reject_attachment(
                state,
                backend,
                {"sha256": entry.get("sha256")},
                {"sha256": actual_digest},
                "attachment checksum mismatch",
            )
        from .scheme31_startup_identity import backend_software_identity

        actual_software = backend_software_identity(backend)
        if actual_software != entry.get("software"):
            _reject_attachment(
                state,
                backend,
                {"software": entry.get("software")},
                {"software": actual_software},
                "backend software binding mismatch",
            )
        from .scheme31_runtime import Scheme31Registry

        document = load_json(path)
        actual_backend = (
            "guidance"
            if document.get("format") == "scheme31-guidance-v1"
            else "xgrammar"
        )
        binding = state.manifest["binding"]
        expected_binding = {
            "backend": backend,
            "profile_id": binding["profile_id"],
            "artifact_digest": binding["artifact_sha256"],
            "permutation_commitment": binding["permutation_commitment"],
            "model_vocab_size": binding["model_vocab_size"],
        }
        actual_binding = {key: document.get(key) for key in expected_binding}
        actual_binding["backend"] = actual_backend
        if actual_binding != expected_binding:
            _reject_attachment(
                state,
                backend,
                expected_binding,
                actual_binding,
                "attachment differs from the common tokenizer binding",
            )
        expected_options = {
            key: value for key, value in entry["options"].items() if key in document
        }
        actual_options = {key: document[key] for key in expected_options}
        if actual_options != expected_options:
            _reject_attachment(
                state,
                backend,
                expected_options,
                actual_options,
                "backend attachment option mismatch",
            )
        registry = Scheme31Registry.from_file(path, service_mode=True)
        from .scheme31_backend_artifacts import tokenization_attachment_path

        try:
            if backend == "guidance" and "tokenization" not in entry:
                raise ValueError("missing required Guidance tokenization attachment")
            tokenization = tokenization_attachment_path(
                Path(state.manifest["_manifest_path"]).parent,
                entry,
                binding=binding,
            )
        except (ValueError, FileNotFoundError) as error:
            _reject_attachment(
                state,
                backend,
                {"tokenization": entry.get("tokenization")},
                {"error": str(error)},
                f"forcing tokenization attachment {entry.get('tokenization', {}).get('config', '<missing>')} mismatch",
            )
        state.tokenization_path = str(tokenization) if tokenization else None
        state.loaded, state.registry, state.registry_path = backend, registry, str(path)
        os.environ[REGISTRY_ENV] = str(path)
        _install_tokenization(state.tokenization_path)
        return registry


def _install_tokenization(path):
    """Do not leak a preceding Guidance lifecycle's callback into another one."""
    if path:
        os.environ[TOKENIZATION_ENV] = path
    else:
        os.environ.pop(TOKENIZATION_ENV, None)


def _request_backend(state, extra_args):
    if not isinstance(extra_args, dict) or not ROUTE_KEYS.issubset(extra_args):
        raise ValueError(
            "mixed constraints require trusted backend/profile routing metadata"
        )
    if any(not isinstance(extra_args[key], str) for key in ROUTE_KEYS):
        raise ValueError("mixed backend routing fields must be strings")
    binding = state.manifest["binding"]
    expected = {
        "scheme31_profile_id": binding["profile_id"],
        "scheme31_artifact_digest": binding["artifact_sha256"],
        "scheme31_permutation_commitment": binding["permutation_commitment"],
    }
    if any(extra_args[key] != value for key, value in expected.items()):
        raise ValueError(
            "request backend route differs from the service tokenizer binding"
        )
    backend = extra_args["scheme31_backend"]
    if (
        backend not in BACKENDS
        or backend not in state.manifest["constraint_backends"]["backends"]
    ):
        raise ValueError("request selected an unsupported or unprepared mixed backend")
    if state.selected is not None and backend != state.selected:
        raise ValueError(
            "request rewrite backend conflicts with the active native backend"
        )
    return backend


def validate_http_backend_route(body):
    """Check wire binding without loading attachments or pinning a backend."""
    if not isinstance(body, dict) or body.get("structured_outputs") is None:
        return False
    with _LOCK:
        state = _state_from_environment()
        if state is None:
            return False
        _request_backend(state, body.get("vllm_xargs"))
        return True


def _cloud_state(tokenizer):
    # Trusted selection uses the original tokenizer in the same process. It
    # must retain native auto even when a cloud manifest environment is present.
    if getattr(tokenizer, "mixed", None) is None:
        return None
    return _state_from_environment()


def _selected_config(state, config, backend):
    from .scheme31_backend_artifacts import backend_options

    selected = copy.copy(config)
    if selected.backend not in ("auto", backend):
        raise ValueError(
            "request rewrite backend conflicts with explicit service configuration"
        )
    selected.backend = backend
    expected = state.manifest["constraint_backends"]["backends"][backend]["options"]
    actual = backend_options(selected, backend)
    if actual != expected:
        _reject_attachment(
            state,
            backend,
            expected,
            actual,
            "selected backend options differ from its prepared attachment",
        )
    return selected


def _has_route_keys(params) -> bool:
    """True when the request was already rewritten by a trusted frontend."""
    extra = getattr(params, "extra_args", None)
    return isinstance(extra, dict) and ROUTE_KEYS.issubset(extra)


def _edge_router(model_config):
    """Build the trusted in-process rewriter once per edge frontend process.

    Returns None when this process was not deployed with the private mapping
    and the original tokenizer source, so a cloud-only deployment keeps the
    route-key error for plaintext constraints instead of rewriting twice.
    """
    global _EDGE_ROUTER
    manifest = os.environ.get(BINDING_ENV)
    trusted_root = os.environ.get(TRUSTED_ROOT_ENV)
    source_dir = os.environ.get(SOURCE_DIR_ENV)
    if not (manifest and trusted_root and source_dir):
        return None
    if (
        _EDGE_ROUTER is not None
        and _EDGE_ROUTER.process_id == os.getpid()
        and _EDGE_ROUTER.manifest_path == manifest
    ):
        return _EDGE_ROUTER.router
    from .scheme31_backend_router import TrustedBackendRouter
    from .scheme31_trusted_loader import load_trusted_runtime

    context = load_trusted_runtime(manifest, trusted_root)
    router = TrustedBackendRouter.from_context(
        context, Path(source_dir), model_config=model_config
    )
    _EDGE_ROUTER = _EdgeRouterState(os.getpid(), manifest, router)
    return router


def _effective_constraint(constraint):
    """The one native constraint field; native __post_init__ enforces exactly one."""
    effective = {
        field: getattr(constraint, field)
        for field in CONSTRAINT_FIELDS
        if getattr(constraint, field) is not None
    }
    if len(effective) != 1:
        raise ValueError(
            "mixed structured outputs require exactly one native constraint"
        )
    return next(iter(effective.items()))


def _apply_rewritten_request(params, admitted, backend):
    """Replace the plaintext constraint in place with its obfuscated rewrite."""
    from .scheme31_backend_router import merge_backend_route

    ((kind, mixed),) = admitted.mixed_request.items()
    constraint = params.structured_outputs
    for field in CONSTRAINT_FIELDS:
        setattr(constraint, field, None)
    setattr(constraint, kind, mixed)
    constraint._backend = backend
    params.extra_args = merge_backend_route(
        getattr(params, "extra_args", None), admitted.route
    )


def _rewrite_edge_request(
    params, model_config, structured_config, tokenizer, validate, state, router
):
    """Rewrite the plaintext original in place, then validate it natively.

    The router runs the trusted native selection on the original schema with
    the original tokenizer first, so invalid originals fail with the native
    error. The in-place update then makes the same request shape a cloud
    process receives from a trusted client, including the route keys that
    survive the LWD wire (``LwdRequestNotify.extra_args``).
    """
    kind, original = _effective_constraint(params.structured_outputs)
    admitted = router.register(
        kind, original, stop_token_ids=list(params.stop_token_ids or ())
    )
    backend = admitted.route["scheme31_backend"]
    _apply_rewritten_request(params, admitted, backend)
    selected = _selected_config(state, structured_config, backend)
    previous = os.environ.get(REGISTRY_ENV)
    previous_tokenization = os.environ.get(TOKENIZATION_ENV)
    try:
        activate_backend(state.manifest, backend)
        result = validate(model_config, selected, tokenizer)
    except BaseException:
        if previous is None:
            os.environ.pop(REGISTRY_ENV, None)
        else:
            os.environ[REGISTRY_ENV] = previous
        _install_tokenization(previous_tokenization)
        raise
    state.selected = backend
    return result


def validate_native_request(
    params, model_config, structured_config, tokenizer, validate
):
    """Run native validation unchanged; rewrite a plaintext edge original."""
    with _LOCK:
        state = _cloud_state(tokenizer)
        if state is None:
            return validate(model_config, structured_config, tokenizer)
        if not _has_route_keys(params):
            router = _edge_router(model_config)
            if router is not None:
                return _rewrite_edge_request(
                    params,
                    model_config,
                    structured_config,
                    tokenizer,
                    validate,
                    state,
                    router,
                )
        backend = _request_backend(state, params.extra_args)
        selected = _selected_config(state, structured_config, backend)
        previous = os.environ.get(REGISTRY_ENV)
        previous_tokenization = os.environ.get(TOKENIZATION_ENV)
        try:
            activate_backend(state.manifest, backend)
            result = validate(model_config, selected, tokenizer)
        except BaseException:
            if previous is None:
                os.environ.pop(REGISTRY_ENV, None)
            else:
                os.environ[REGISTRY_ENV] = previous
            _install_tokenization(previous_tokenization)
            raise
        state.selected = backend
        return result


def prepare_engine_backend(params, structured_config, tokenizer, native_backend):
    """Recheck the serialized route in EngineCore, including spawned processes."""
    with _LOCK:
        state = _cloud_state(tokenizer)
        if state is None or params is None or params.structured_outputs is None:
            return None
        backend = _request_backend(state, params.extra_args)
        _selected_config(state, structured_config, backend)
        if params.structured_outputs._backend != backend:
            raise ValueError("request rewritten and native-validated backends disagree")
        if (
            native_backend is not None
            and type(native_backend).__name__.lower() != backend + "backend"
        ):
            raise ValueError(
                "request rewrite backend conflicts with EngineCore's native backend"
            )
        activate_backend(state.manifest, backend)
        return backend


def confirm_engine_backend(backend, native_backend):
    """Pin after native backend construction; compile failures retain it natively."""
    if backend is None:
        return
    with _LOCK:
        state = _state_from_environment()
        if (
            state is None
            or type(native_backend).__name__.lower() != backend + "backend"
        ):
            raise ValueError(
                "EngineCore constructed a backend different from the trusted route"
            )
        state.selected = backend

"""Immutable backend attachments to a shared tokenizer deployment.

Preparation writes both attachments for auto mode. Cloud startup reads their
index only; a selected backend verifies its own dependency and option binding.
Neither attachment contains a private byte permutation or request schema.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

from .codec import canonical_json
from .deployment import file_digest

BACKENDS = ("xgrammar", "guidance")


def tokenization_attachment_path(root, entry, *, binding=None):
    """Verify only the selected backend's immutable forcing attachment."""
    from .scheme31_startup import _artifact_path

    attachment = entry.get("tokenization")
    if attachment is None:
        return None  # Historical standalone experiments retain their old bridge.
    path = _artifact_path(Path(root).resolve(), attachment["config"])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != attachment["sha256"]:
        raise ValueError("Guidance tokenization attachment checksum mismatch")
    if binding is not None:
        import json

        # Validate only the small identity fields, without constructing the
        # normalizer, predicates, LLTokenizer or any request grammar here.
        document = json.loads(raw)
        expected = {
            "format": "scheme31-guidance-tokenization-v1",
            "profile_id": binding["profile_id"],
            "artifact_digest": binding["artifact_sha256"],
            "permutation_commitment": binding["permutation_commitment"],
        }
        for key, value in expected.items():
            if document.get(key) != value:
                raise ValueError(f"Guidance tokenization binding mismatch: {key}")
    return path


def native_tokenizer_options(model_config):
    """Bind native tokenizer selection used by trusted auto routing."""
    return {
        "tokenizer_mode": getattr(model_config, "tokenizer_mode", "auto"),
        "trust_remote_code": bool(getattr(model_config, "trust_remote_code", False)),
        "revision": getattr(model_config, "tokenizer_revision", None),
    }


def verify_backend_files(root, manifest):
    """Check every attachment for offline reuse; cloud loading stays deferred."""
    from .scheme31_startup import _artifact_path

    for entry in manifest.get("constraint_backends", {}).get("backends", {}).values():
        path = _artifact_path(Path(root).resolve(), entry["config"])
        if file_digest(path) != entry["sha256"]:
            raise ValueError("existing backend attachment checksum mismatch")
        if "tokenization" in entry:
            attachment = entry["tokenization"]
            path = _artifact_path(Path(root).resolve(), attachment["config"])
            if file_digest(path) != attachment["sha256"]:
                raise ValueError("existing Guidance tokenization checksum mismatch")


def backend_inputs_identity(prepared):
    """Keep request-free build identities without duplicating config payloads."""
    result = copy.deepcopy(prepared)
    for entry in result["backends"].values():
        entry["document_sha256"] = hashlib.sha256(
            canonical_json(entry.pop("document"))
        ).hexdigest()
    return result


def selection_options(config):
    """Preserve native options used by selection, compilation and thinking gates."""
    return {
        name: getattr(config, name, default)
        for name, default in (
            ("backend", "auto"),
            ("disable_any_whitespace", False),
            ("disable_additional_properties", False),
            ("enable_in_reasoning", False),
        )
    }


def backend_options(config, backend):
    """Resolve one backend's compile-affecting options, only when requested."""
    if backend == "guidance":
        from .scheme31_guidance import guidance_options

        return guidance_options(config)
    if backend != "xgrammar":
        raise ValueError(f"mixed backend attachment is unavailable: {backend}")
    from vllm import envs
    from xgrammar import get_max_recursion_depth, get_serialization_version

    return {
        "backend": backend,
        "disable_any_whitespace": bool(config.disable_any_whitespace),
        "compiler_options": {
            "max_threads": 8,
            "cache_enabled": True,
            "cache_limit_bytes": envs.VLLM_XGRAMMAR_CACHE_MB * 1024 * 1024,
        },
        "max_recursion_depth": get_max_recursion_depth(),
        "serialization_version": get_serialization_version(),
    }


def prepare_backend_inputs(demo, config):
    """Capture immutable inputs before choosing the content-addressed variant."""
    from .scheme31_prepare_startup import preparation_inputs
    from .scheme31_startup_identity import backend_software_identity

    mode = config.structured_outputs_config.backend
    if mode not in (*BACKENDS, "auto"):
        raise ValueError(f"mixed backend attachment is unavailable: {mode}")
    entries = {}
    for backend in BACKENDS if mode == "auto" else (mode,):
        selected = copy.copy(config)
        selected.structured_outputs_config = copy.copy(config.structured_outputs_config)
        selected.structured_outputs_config.backend = backend
        entries[backend] = {
            "document": preparation_inputs(
                demo, selected, {"structured_outputs": True}
            )["grammar"],
            "options": backend_options(selected.structured_outputs_config, backend),
            "software": backend_software_identity(backend),
        }
    return {
        "mode": mode,
        "selection_config": selection_options(config.structured_outputs_config),
        "model_is_diffusion": bool(getattr(config.model_config, "is_diffusion", False)),
        "native_tokenizer_options": native_tokenizer_options(config.model_config),
        "backends": entries,
    }


def native_guidance_available(source_tokenizer, runtime):
    """Retain native type eligibility; do not create a new backend bridge."""
    # A fast tokenizer snapshot may also bind an unused auxiliary rank file.
    # The exported algorithm, not a filename, selects the native source path.
    if runtime.bpe_options["rank_kind"] != "token_rank":
        return True
    from vllm.v1.structured_output.backend_guidance import GuidanceBackend

    from .scheme31_tiktoken_source import load_bound_native_tokenizer

    native = load_bound_native_tokenizer(source_tokenizer, runtime.source_files_sha256)
    return GuidanceBackend.is_tokenizer_supported(native)


def export_backend_inputs(
    output, prepared, *, source_tokenizer=None, runtime=None, permutation=None
):
    """Write small per-backend files, leaving common assets backend-independent."""
    result = {
        key: copy.deepcopy(value)
        for key, value in prepared.items()
        if key != "backends"
    }
    result["backends"] = {}
    directory = Path(output) / "grammar"
    directory.mkdir(exist_ok=True)
    for backend, entry in prepared["backends"].items():
        document = dict(entry["document"])
        if backend == "xgrammar":
            # Retained only for compatibility with the existing config parser;
            # normal request execution never opens or publishes this store.
            document["admission_store"] = "unused-admission.sqlite3"
        path = directory / f"{backend}.json"
        path.write_bytes(canonical_json(document))
        result["backends"][backend] = {
            "config": str(path.relative_to(output)),
            "sha256": file_digest(path),
            "options": entry["options"],
            "software": entry["software"],
        }
        if backend == "guidance" and source_tokenizer is not None:
            if not native_guidance_available(source_tokenizer, runtime):
                if prepared["mode"] != "auto":
                    raise ValueError("native Guidance does not support this tokenizer")
                # auto must remain usable for XGrammar. This marker records an
                # existing native type rejection, not a schema proof gate or
                # an added fallback implementation. Native selection still runs.
                result["backends"][backend]["native_supported"] = False
                continue
            from .scheme31_guidance_tokenization import build_guidance_tokenization

            # Export only once on a preparation-cache miss. The shared tokenizer
            # stays byte-for-byte identical across backend choices; Guidance's
            # forcing callback has its own lazily loaded, immutable attachment.
            tokenization = build_guidance_tokenization(
                source_tokenizer, runtime, permutation
            )
            tokenization_path = directory / "guidance-tokenization.json"
            tokenization_path.write_bytes(canonical_json(tokenization))
            result["backends"][backend]["tokenization"] = {
                "config": str(tokenization_path.relative_to(output)),
                "sha256": file_digest(tokenization_path),
            }
    return result

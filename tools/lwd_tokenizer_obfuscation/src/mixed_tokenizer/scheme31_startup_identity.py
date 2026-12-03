"""Portable software identity for startup artifact reuse and binding.

Only producers/interpreters of the selected artifacts participate. A scheduler,
model forward, launcher, or catalog edit must not invalidate unchanged tokenizer
artifacts. Sources use relative names and contents, never deployment directories
or platform binaries. Call this at preparation/startup, not per request. There
is no process cache; code upgrades still require restarting imported modules.
"""

from __future__ import annotations

import hashlib
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path

from .codec import canonical_json

IDENTITY_FORMAT = "scheme31-artifact-software-v2"
_MIXED_COMMON = (
    "bpe.py",
    "bytelevel.py",
    "codec.py",
    "runtime.py",
    "deployment.py",
    "transport.py",
    "vllm_tokenizer.py",
    "vllm_renderer.py",
    "scheme31_detokenizer.py",
)
_VLLM_COMMON = ("tokenizers", "v1/engine/detokenizer.py")
_MIXED_GRAMMAR = (
    "permutation.py",
    "scheme31_certificate.py",
    "scheme31_config.py",
    "scheme31_extended_grammar.py",
    "scheme31_extended_json.py",
    "scheme31_frontend.py",
    "scheme31_product_compare.py",
    "scheme31_profiles.py",
    "scheme31_registration.py",
    "scheme31_requests.py",
    "scheme31_rewriter.py",
    "scheme31_runtime.py",
    "scheme31_schema.py",
    "scheme31_store.py",
    "scheme31_tokenizer_info.py",
    "scheme31_verified.py",
)
_VLLM_GRAMMAR = (
    "config/structured_outputs.py",
    "v1/structured_output/backend_xgrammar.py",
    "v1/structured_output/backend_types.py",
    "v1/structured_output/utils.py",
)
_MIXED_REASONING = (
    "scheme31_native_reasoning.py",
    "scheme31_text_reasoning.py",
    "scheme31_protocol_regex.py",
    "scheme31_reasoning_publisher.py",
    "scheme31_control_queries.py",
)
_VLLM_REASONING = (
    "reasoning",
    "parser",
    "config/reasoning.py",
    "utils/mistral.py",
)
_MIXED_MULTIMODAL = (
    "scheme31_mm_processor.py",
    "scheme31_multimodal.py",
    "scheme31_control_queries.py",
    "scheme31_startup_inputs.py",
)
_VLLM_MULTIMODAL = (
    "multimodal",
    "v1/serial_utils.py",
    "inputs",
    "transformers_utils/processor.py",
)


def _source_identity(root: Path, selections=(".",)) -> dict:
    """Hash selected source files/directories using a portable logical tree."""
    root = Path(root).resolve()
    sources = set()
    for relative in selections:
        candidate = root / relative
        if candidate.is_dir():
            sources.update(candidate.rglob("*.py"))
        elif candidate.is_file():
            # Explicit immutable rule tables are executable semantic inputs
            # too. Directory discovery remains limited to Python sources.
            sources.add(candidate)
        else:
            raise ValueError("required artifact interpreter source is missing")
    entries = {}
    total_bytes = 0
    for source in sorted(sources):
        relative = source.relative_to(root)
        if "__pycache__" in relative.parts:
            continue
        raw = source.read_bytes()
        entries[relative.as_posix()] = hashlib.sha256(raw).hexdigest()
        total_bytes += len(raw)
    if not entries:
        raise ValueError("startup software identity requires Python package sources")
    return {
        "sha256": hashlib.sha256(canonical_json(entries)).hexdigest(),
        "files": len(entries),
        "bytes": total_bytes,
    }


def software_identity(capabilities=None) -> dict:
    """Identify selected artifact interpreters, excluding unrelated service code.

    None selects ordinary tokenizer/text artifacts. Optional grammar, reasoning
    and multimodal dependencies are read only when those artifacts are present.
    vLLM uses its public version plus selected Python source hashes, so a CPU/NPU
    build suffix alone does not invalidate artifacts. Other relevant dependency
    versions remain exact. Selected model-processor identity is separately bound
    by its exported manifest; all-model forward code is deliberately excluded.
    """
    import vllm

    capabilities = capabilities or {}
    mixed = list(_MIXED_COMMON)
    native = list(_VLLM_COMMON)
    dependencies = {"tokenizers", "transformers"}
    if capabilities.get("backend_lifecycle"):
        mixed.extend(
            (
                "scheme31_backend_artifacts.py",
                "scheme31_backend_route.py",
                "scheme31_backend_router.py",
            )
        )
        # The obfuscation bridge moved beside the native tokenizers on the
        # vllm-data-comm release line; older lines keep the legacy utils
        # location. Identity binds whichever interpreter this deployment
        # actually imports, so check the tree instead of hard-coding one path.
        vllm_root = Path(vllm.__file__).parent
        bridge = "tokenizers/lwd_tokenizer_obfuscation.py"
        if not (vllm_root / bridge).is_file():
            bridge = "utils/tokenizer_obfuscation.py"
        native.extend(
            (
                "sampling_params.py",
                "config/structured_outputs.py",
                "v1/structured_output/__init__.py",
                bridge,
            )
        )
    grammar = bool(capabilities.get("structured_outputs"))
    backend = capabilities.get("backend", "xgrammar")
    if grammar:
        if backend == "guidance":
            mixed.extend(
                (
                    "permutation.py",
                    "scheme31_guidance.py",
                    "scheme31_guidance_frontend.py",
                    "scheme31_guidance_formats.py",
                    "scheme31_guidance_unicode.py",
                    "data/guidance_unicode_0_8_5.json.gz",
                    "scheme31_guidance_runtime.py",
                    "scheme31_guidance_tokenization.py",
                    "scheme31_profiles.py",
                    "scheme31_rewriter.py",
                    "scheme31_schema.py",
                    "scheme31_frontend.py",
                    "scheme31_extended_grammar.py",
                )
            )
            native.extend(
                (
                    "config/structured_outputs.py",
                    "v1/structured_output/backend_guidance.py",
                    "v1/structured_output/backend_types.py",
                    "v1/structured_output/utils.py",
                )
            )
            dependencies.add("llguidance")
            dependencies.add("numpy")
        else:
            mixed.extend(_MIXED_GRAMMAR)
            native.extend(_VLLM_GRAMMAR)
            dependencies.update(("xgrammar", "msgspec"))
    if capabilities.get("reasoning"):
        mixed.extend(_MIXED_REASONING)
        native.extend(_VLLM_REASONING)
        dependencies.add("regex")
    if capabilities.get("multimodal"):
        mixed.extend(_MIXED_MULTIMODAL)
        native.extend(_VLLM_MULTIMODAL)
        dependencies.update(("torch", "numpy", "msgspec", "Pillow"))
    elif capabilities.get("control_queries"):
        mixed.append("scheme31_control_queries.py")
    versions = {name: metadata.version(name) for name in sorted(dependencies)}
    versions["vllm"] = metadata.version("vllm").partition("+")[0]
    sources = {
        "vllm": _source_identity(Path(vllm.__file__).parent, native),
        "mixed_tokenizer": _source_identity(Path(__file__).parent, mixed),
    }
    if grammar:
        # Discover the Python API path without importing its native extension.
        api = "llguidance" if backend == "guidance" else "xgrammar"
        spec = find_spec(api)
        if spec is None or spec.origin is None:
            raise ValueError(f"{api} artifact API sources are unavailable")
        sources[api] = _source_identity(Path(spec.origin).parent)
    return {
        "format": IDENTITY_FORMAT,
        "dependencies": versions,
        "python_sources": sources,
    }


def backend_software_identity(backend):
    """Bind the selected backend without making it a common startup dependency.

    The attachment is checked once when selected. Common tokenizer files remain
    shared even though this small identity also binds their interpretation.
    """
    if backend not in {"xgrammar", "guidance"}:
        raise ValueError(f"unsupported mixed backend: {backend}")
    return software_identity(
        {"structured_outputs": True, "backend": backend, "backend_lifecycle": True}
    )

"""Trusted-only lookup of private byte maps by immutable runtime identity.

The portable startup manifest contains no private path. A trusted deployment
keeps a small local index beside its existing map; online callers supply only
that index root and the selected portable manifest. Lookup never guesses,
scans other profiles, regenerates a map, or compiles a request grammar.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .build import load_trusted_mapping
from .codec import canonical_json, load_json, parse_json, require_keys
from .permutation import BytePermutation
from .runtime import MixedTokenizer

_INDEX_FORMAT = "scheme31-trusted-map-index-v1"
_BINDING_DOMAIN = b"scheme31-trusted-map-binding-v1\0"


def runtime_binding(runtime: MixedTokenizer) -> dict:
    """Describe a validated tokenizer without exposing any map or vocabulary."""
    if not isinstance(runtime, MixedTokenizer):
        raise ValueError("trusted binding requires a validated mixed tokenizer")
    return {
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "permutation_commitment": runtime.permutation_commitment,
        "model_vocab_size": runtime.model_vocab_size,
    }


def validate_runtime_mapping(runtime: MixedTokenizer, permutation: BytePermutation) -> None:
    """Reject a manually assembled tokenizer/map pair before serving requests.

    The map constructor already checks the 256-byte bijection. This additional
    comparison binds the actual table, not merely its copied profile label, to
    the loaded tokenizer. It runs during construction, never per token.
    """
    runtime_binding(runtime)
    if not isinstance(permutation, BytePermutation):
        raise ValueError("trusted binding requires a validated byte permutation")
    if not hmac.compare_digest(
        permutation.commitment(runtime.profile_id), runtime.permutation_commitment
    ):
        raise ValueError("trusted mapping does not match the mixed tokenizer")


def _index_name(binding: dict) -> str:
    return hashlib.sha256(_BINDING_DOMAIN + canonical_json(binding)).hexdigest() + ".json"


def _contained_path(root: Path, path: Path, *, must_exist: bool) -> Path:
    """Resolve symlinks before allowing access to the trusted root's files."""
    candidate = path if path.is_absolute() else root / path
    resolved = candidate.resolve(strict=must_exist)
    if not resolved.is_relative_to(root) or resolved == root:
        raise ValueError("trusted mapping path escapes its private root")
    return resolved


def _read_index(root: Path, path: Path, binding: dict) -> tuple[dict, Path]:
    path = _contained_path(root, path, must_exist=True)
    record = require_keys(
        load_json(path), {"format", "binding", "mapping_path"}, "trusted map index"
    )
    if record["format"] != _INDEX_FORMAT or record["binding"] != binding:
        raise ValueError("trusted map index binding does not match the startup artifact")
    relative = record["mapping_path"]
    if (
        not isinstance(relative, str)
        or not relative
        or Path(relative).is_absolute()
        or ".." in Path(relative).parts
    ):
        raise ValueError("trusted map index must use a contained relative path")
    mapping = _contained_path(root, Path(relative), must_exist=True)
    if not mapping.is_file():
        raise ValueError("trusted map index does not reference a file")
    return record, mapping


def _load_bound_mapping(path: Path, runtime: MixedTokenizer) -> BytePermutation:
    return load_trusted_mapping(
        path,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )


def register_trusted_mapping(
    root: Path | str, runtime: MixedTokenizer, mapping_path: Path | str
) -> Path:
    """Publish an idempotent private index without copying the existing map.

    Relative ``mapping_path`` values are interpreted relative to ``root``.
    The index key includes the complete tokenizer/map binding, so two service
    variants sharing one tokenizer reuse the same index and the same map file.
    A conflicting existing index is rejected instead of silently overwritten.
    """
    binding = runtime_binding(runtime)
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("trusted mapping root must be a directory")
    mapping = _contained_path(root, Path(mapping_path), must_exist=True)
    _load_bound_mapping(mapping, runtime)
    relative = str(mapping.relative_to(root))
    record = {"format": _INDEX_FORMAT, "binding": binding, "mapping_path": relative}
    directory = _contained_path(root, root / "bindings", must_exist=False)
    directory.mkdir(mode=0o700, exist_ok=True)
    directory.chmod(0o700)
    index = directory / _index_name(binding)
    if index.exists() or index.is_symlink():
        existing, selected = _read_index(root, index, binding)
        if existing != record or selected != mapping:
            raise ValueError("trusted map index already selects a different mapping path")
        index.chmod(0o600)
        return index

    # Publish a complete 0600 file without replacing another process's index.
    # A concurrent publisher must agree on both the binding and selected path.
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(canonical_json(record))
        handle.flush()
        os.fsync(handle.fileno())
    try:
        try:
            os.link(temporary, index)
        except FileExistsError:
            existing, selected = _read_index(root, index, binding)
            if existing != record or selected != mapping:
                raise ValueError("concurrent trusted map index differs") from None
    finally:
        temporary.unlink(missing_ok=True)
    return index


@dataclass(frozen=True)
class TrustedRuntimeContext:
    """Validated startup-time objects; no mutable manifest is shared with callers."""

    runtime: MixedTokenizer = field(repr=False)
    permutation: BytePermutation = field(repr=False)
    startup_manifest: Path
    mapping_path: Path
    _manifest_json: bytes = field(repr=False)

    @property
    def binding(self) -> dict:
        return runtime_binding(self.runtime)

    @property
    def manifest(self) -> dict:
        """Return a copy so a caller cannot retarget subsequent asset lookups."""
        return parse_json(self._manifest_json)

    def asset_path(self, name: str) -> Path:
        """Resolve an already checked startup asset, never a private-map path."""
        from .scheme31_startup import _artifact_path

        assets = self.manifest["assets"]
        if name == "default_context_id" or name not in assets:
            raise ValueError("startup manifest has no such path asset")
        return _artifact_path(self.startup_manifest.parent, assets[name])


def load_trusted_runtime(
    startup_manifest: Path | str, trusted_root: Path | str
) -> TrustedRuntimeContext:
    """Load the exact private map selected by a verified portable startup bundle.

    This is a trusted-side API. It only verifies existing artifacts, instantiates
    the mixed tokenizer, and loads its private mapping. No constraint registrar,
    compiler, or original tokenizer is created for ordinary requests.
    """
    from .scheme31_startup import load_startup_manifest

    manifest = load_startup_manifest(startup_manifest)
    manifest_path = Path(manifest["_manifest_path"])
    root = Path(trusted_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("trusted mapping root must be a directory")
    if root.is_relative_to(manifest_path.parent) or manifest_path.parent.is_relative_to(root):
        raise ValueError("private mapping root must remain outside the portable bundle; roots must be disjoint")
    tokenizer_directory = manifest_path.parent / manifest["assets"]["tokenizer"]
    runtime = MixedTokenizer.from_file(
        tokenizer_directory / "mixed_tokenizer.json",
        expected_digest=manifest["binding"]["artifact_sha256"],
    )
    binding = runtime_binding(runtime)
    if manifest["binding"] != binding:
        raise ValueError("startup artifact has an inconsistent runtime binding")
    index = root / "bindings" / _index_name(binding)
    try:
        _, mapping_path = _read_index(root, index, binding)
    except FileNotFoundError:
        raise ValueError(
            "trusted mapping index or file is missing for this startup binding; "
            "rerun trusted preparation using the matching base demo"
        ) from None
    permutation = _load_bound_mapping(mapping_path, runtime)
    validate_runtime_mapping(runtime, permutation)
    return TrustedRuntimeContext(
        runtime, permutation, manifest_path, mapping_path, canonical_json(manifest)
    )

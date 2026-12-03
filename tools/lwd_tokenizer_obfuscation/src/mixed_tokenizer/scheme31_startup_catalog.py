"""Model-scoped artifact storage with immutable, content-addressed components.

Each configuration gets a small startup manifest in the model directory. Large
tokenizers and processor dummies are stored once and referenced by many such
manifests. Copy the whole model directory when manually deploying to a host.
Mutable admission/context stores are intentionally separate from immutable
component checksums, so request-time publication does not invalidate a release.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import re
import shutil
import tempfile
from pathlib import Path

from .codec import canonical_json, load_json
from .deployment import file_digest, verify_deployment
from .runtime import MixedTokenizer
from .scheme31_prepare_startup import (
    _verify_source_tokenizer,
    parse_native_service_args,
    preparation_inputs,
    prepare_startup,
    register_online_mapping,
)
from .scheme31_startup import (
    PRODUCER_FORMAT,
    _hf_digest,
    _write_atomic,
    effective_config_snapshot,
    load_startup_manifest,
    requested_capabilities,
)


@contextlib.contextmanager
def _catalog_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".catalog.lock").open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _copy_immutable(source: Path, destination: Path):
    if destination.exists():
        if file_digest(source) != file_digest(destination):
            raise ValueError("existing shared component checksum mismatch")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Under the model lock, replacement publishes a complete file. No symlinks
    # or hardlinks make cross-host copying depend on the original filesystem.
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _publish_bundle(source_manifest, model_directory, manifest_path):
    source = load_json(source_manifest)
    source_root = source_manifest.parent
    assets, checksums = {}, {}

    def immutable_file(key, category):
        old = source_root / source["assets"][key]
        relative = f"{category}/{file_digest(old)}.json"
        _copy_immutable(old, model_directory / relative)
        assets[key] = relative
        checksums[relative] = file_digest(old)

    def immutable_directory(old_directory, category):
        contents = {
            str(file.relative_to(old_directory)): file_digest(file)
            for file in sorted(old_directory.rglob("*"))
            if file.is_file()
        }
        key = hashlib.sha256(canonical_json(contents)).hexdigest()
        relative = f"{category}/{key}"
        for name, digest in contents.items():
            _copy_immutable(old_directory / name, model_directory / relative / name)
            checksums[f"{relative}/{name}"] = digest
        return relative

    assets["tokenizer"] = immutable_directory(
        source_root / source["assets"]["tokenizer"], "tokenizers"
    )
    for key, category in (
        ("text_config", "text"),
        ("reasoning_ids", "reasoning/ids"),
        ("admission_config", "grammar/configs"),
    ):
        if key in source["assets"]:
            immutable_file(key, category)
    if "mm_manifest" in source["assets"]:
        old = source_root / source["assets"]["mm_manifest"]
        directory = immutable_directory(old.parent, "processors")
        assets["mm_manifest"] = directory + "/" + old.name
    if "reasoning_contexts" in source["assets"]:
        context_id = source["assets"]["default_context_id"]
        relative = f"reasoning/contexts/{context_id}.json"
        old = (
            source_root / source["assets"]["reasoning_contexts"] / f"{context_id}.json"
        )
        _copy_immutable(old, model_directory / relative)
        checksums[relative] = file_digest(old)
        assets.update(
            reasoning_contexts="reasoning/contexts", default_context_id=context_id
        )
    for key, relative in (
        (
            "admission_store",
            "state/admission/"
            + Path(assets.get("admission_config", "unused")).stem
            + ".sqlite3",
        ),
        (
            "control_queries",
            "state/controls/" + source["binding"]["artifact_sha256"] + ".json",
        ),
    ):
        if key not in source["assets"]:
            continue
        destination = model_directory / relative
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_root / source["assets"][key], destination)
        # Preserve live publications when another configuration shares the same
        # bound store. Never overwrite an existing DB with a new empty export.
        assets[key] = relative
    source["assets"], source["files_sha256"] = assets, checksums
    # Backend attachments are separately addressed and verified only when
    # selected. Their index moves with the model; common files stay shared.
    for entry in source.get("constraint_backends", {}).get("backends", {}).values():
        old = source_root / entry["config"]
        relative = f"grammar/configs/{file_digest(old)}.json"
        _copy_immutable(old, model_directory / relative)
        entry["config"] = relative
        if "tokenization" in entry:
            attachment = entry["tokenization"]
            old = source_root / attachment["config"]
            relative = f"grammar/tokenization/{file_digest(old)}.json"
            _copy_immutable(old, model_directory / relative)
            attachment["config"] = relative
    _write_atomic(manifest_path, source)
    load_startup_manifest(manifest_path)


def _write_producer(
    manifest_path: Path,
    demo: Path,
    source_tokenizer: Path,
    output: Path,
    service_argv,
    service_config,
    env_file,
) -> None:
    """Record the trusted inputs needed for a later startup rebuild.

    The record stays on the trusted side. Cloud copies contain only the model
    directory's portable artifacts; without this file startup refuses to
    regenerate anything.
    """
    argv = list(service_argv)
    if argv[:1] == ["--config"]:
        argv = argv[2:]
    _write_atomic(
        manifest_path.parent / "producer.json",
        {
            "format": PRODUCER_FORMAT,
            "demo": str(Path(demo).resolve()),
            "source_tokenizer": str(Path(source_tokenizer).resolve()),
            "output_root": str(Path(output).resolve()),
            "service_config": (
                str(Path(service_config).resolve()) if service_config else None
            ),
            "env_file": str(Path(env_file).resolve()) if env_file else None,
            "argv": argv,
        },
    )


def prepare_model_startup(
    demo,
    source_tokenizer,
    output,
    service_argv,
    *,
    service_config=None,
    env_file=None,
) -> Path:
    """Prepare a reusable model/configuration variant in a shared output root.

    The lookup key contains effective configuration, runtime/profile identity,
    and pinned software identity. A hit verifies existing files and does not
    regenerate the mixed tokenizer, reasoner contexts or processor dummies.
    """
    demo, source_tokenizer, output = map(Path, (demo, source_tokenizer, output))
    verify_deployment(demo / "service/tokenizer")
    artifact = load_json(demo / "service/tokenizer/mixed_tokenizer.json")
    _verify_source_tokenizer(artifact, source_tokenizer)
    namespace, config = parse_native_service_args(service_argv, source_tokenizer)
    effective = effective_config_snapshot(namespace, config)
    capabilities = requested_capabilities(namespace, config)
    if getattr(namespace, "_scheme31_backend_catalog", False):
        from .scheme31_backend_artifacts import (
            backend_inputs_identity,
            prepare_backend_inputs,
        )

        prepared_inputs = {
            "constraint_backends": backend_inputs_identity(
                prepare_backend_inputs(demo, config)
            )
        }
    else:
        prepared_inputs = preparation_inputs(demo, config, capabilities)
    payload = artifact["payload"]
    binding = {
        "profile_id": payload["profile_id"],
        "artifact_sha256": artifact["sha256"],
        "permutation_commitment": payload["permutation_commitment"],
        "model_vocab_size": payload["model_vocab_size"],
    }
    label = payload["source"].get("model_id", "model").split("/")[-1]
    label = re.sub(r"[^a-zA-Z0-9_.-]", "_", label)[:64] or "model"
    # Model paths may change across hosts; semantic config plus the source
    # model label identifies this catalog rather than its absolute path.
    model_key = _hf_digest(config.model_config.hf_config)
    model_directory = output / "models" / f"{label}-{model_key[:16]}"
    variant = hashlib.sha256(
        canonical_json(
            {
                "binding": binding,
                "effective_config": effective,
                "capabilities": capabilities,
                "preparation_inputs": prepared_inputs,
            }
        )
    ).hexdigest()
    manifest = model_directory / f"startup-{variant}.json"
    with _catalog_lock(model_directory):
        if manifest.exists():
            record = load_startup_manifest(manifest)
            if "constraint_backends" in record:
                from .scheme31_backend_artifacts import verify_backend_files

                verify_backend_files(manifest.parent, record)
            if any(
                record[key] != value
                for key, value in (
                    ("binding", binding),
                    ("effective_config", effective),
                    ("capabilities", capabilities),
                    ("preparation_inputs", prepared_inputs),
                )
            ):
                raise ValueError("catalog variant identity mismatch")
            # The cloud bundle may predate the trusted online index. Register
            # its existing private table even on a complete catalog hit.
            register_online_mapping(demo, MixedTokenizer(artifact), output)
            _write_producer(
                manifest,
                demo,
                source_tokenizer,
                output,
                service_argv,
                service_config,
                env_file,
            )
            return manifest
        with tempfile.TemporaryDirectory(
            prefix=".scheme31-build-", dir=output
        ) as temporary:
            source_manifest = prepare_startup(
                demo, source_tokenizer, Path(temporary) / "bundle", service_argv
            )
            built = load_json(source_manifest)
            expected = {
                "binding": binding,
                "effective_config": effective,
                "capabilities": capabilities,
                "preparation_inputs": prepared_inputs,
            }
            if any(built.get(key) != value for key, value in expected.items()):
                raise ValueError("preparation inputs changed during catalog build")
            _publish_bundle(source_manifest, model_directory, manifest)
            _write_producer(
                manifest,
                demo,
                source_tokenizer,
                output,
                service_argv,
                service_config,
                env_file,
            )
    return manifest

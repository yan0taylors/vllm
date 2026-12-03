"""Trusted, standalone preparation of a portable Scheme 3.1 startup bundle.

The native argument parser and EngineArgs resolve the deployment configuration
before any optional artifact is selected. Only the generated bundle crosses the
machine boundary; original tokenizer assets and the byte permutation stay here.
No schema is compiled by this program. Dynamic admissions and reasoner modes
remain request-time trusted operations.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path

from .build import load_trusted_mapping
from .codec import canonical_json, load_json
from .deployment import DEPLOYMENT_FILES, file_digest, verify_deployment
from .runtime import MixedTokenizer

STARTUP_FORMAT = "scheme31-startup-v1"


def parse_native_service_args(service_argv, source_tokenizer: Path):
    """Resolve native defaults without running a server or invoking cloud binding.

    The private marker is assigned by this function, never accepted as a CLI
    option. The trusted process uses the bound original tokenizer to export
    control queries; the cloud later replaces only that tokenizer selection.
    """
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.launchers.cli_args import (
        make_arg_parser,
        validate_parsed_serve_args,
    )
    try:
        from vllm.entrypoints.launchers.cli_args import (
            propagate_flash_late_interaction,
        )
    except ImportError:
        # Pre-v0.32 vLLM has no flash late-interaction propagation to mirror.
        def propagate_flash_late_interaction(namespace, engine_args):
            return None
    from vllm.usage.usage_lib import UsageContext
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    from .scheme31_startup import requested_capabilities

    parser = make_arg_parser(FlexibleArgumentParser())
    namespace = parser.parse_args(list(service_argv))
    if (
        namespace.reasoning_parser_plugin
        or namespace.structured_outputs_config.reasoning_parser_plugin
        or namespace.tool_parser_plugin
    ):
        # Sparse control replay binds the pinned native parser registry. A
        # plugin can replace even a built-in parser name with different logic;
        # exporting the built-in implementation would then prove the wrong one.
        raise ValueError(
            "custom native parser plugins are not supported by startup preparation"
        )
    namespace._tokenizer_obfuscation_preparing = True
    namespace._scheme31_backend_catalog = True
    if namespace.model_tag is not None:
        namespace.model = namespace.model_tag
    if namespace.tokenizer_mode == "mixed_bytes":
        raise ValueError("trusted preparation requires the original tokenizer mode")
    # Machine-specific original-tokenizer paths are not deployment semantics.
    # Source checksums below bind this path to the supplied mixed artifact.
    namespace.tokenizer = str(Path(source_tokenizer).resolve())
    if requested_capabilities(namespace)["structured_outputs"]:
        structured = namespace.structured_outputs_config
        if structured.backend not in {"auto", "xgrammar", "guidance"}:
            raise ValueError("Scheme 3.1 startup requires XGrammar or Guidance")
        # Keep auto unresolved: the trusted online request sees the original
        # schema and selects its native backend before any byte rewriting.
    validate_parsed_serve_args(namespace)
    engine_args = AsyncEngineArgs.from_cli_args(namespace)
    engine_args._tokenizer_obfuscation_preparing = True
    propagate_flash_late_interaction(namespace, engine_args)
    config = engine_args.create_engine_config(UsageContext.OPENAI_API_SERVER)
    return namespace, config


def _verify_source_tokenizer(artifact, source: Path) -> None:
    """Reject control exports made with a different original ID assignment."""
    files = {
        name: digest
        for name, digest in artifact["payload"]["source"]["files_sha256"].items()
        if name.startswith("tokenizer")
    }
    if not files:
        raise ValueError("bound tokenizer source checksums required")
    for name, expected in files.items():
        if Path(name).name != name:
            raise ValueError("invalid bound tokenizer source filename")
        if file_digest(source / name) != expected:
            raise ValueError("original tokenizer differs from the bound artifact")


def _runtime_binding(runtime) -> dict:
    return {
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "permutation_commitment": runtime.permutation_commitment,
        "model_vocab_size": runtime.model_vocab_size,
    }


def _reuse_bundle(path, binding, effective, capabilities, prepared_inputs) -> bool:
    """Reuse only a complete, byte-verified bundle for the same effective config.

    Runtime admission rows, additive protocol queries and new reasoner contexts
    are mutable handoff state. Their initial files are deliberately excluded
    from the immutable manifest's checksums.
    """
    if not path.exists():
        return False
    manifest = load_json(path / "startup.json")
    if (
        manifest.get("format") != STARTUP_FORMAT
        or manifest.get("binding") != binding
        or manifest.get("effective_config") != effective
        or manifest.get("capabilities") != capabilities
        or manifest.get("preparation_inputs", {}) != prepared_inputs
    ):
        raise ValueError(
            "existing startup bundle has different effective configuration"
        )
    checksums = manifest.get("files_sha256")
    if not isinstance(checksums, dict) or not checksums:
        raise ValueError("existing startup bundle has no immutable file checksums")
    for relative, expected in checksums.items():
        candidate = Path(relative)
        if (
            candidate.is_absolute()
            or ".." in candidate.parts
            or not (path / candidate).resolve().is_relative_to(path.resolve())
        ):
            raise ValueError("invalid startup artifact path")
        if file_digest(path / candidate) != expected:
            raise ValueError("existing startup artifact checksum mismatch")
    verify_deployment(path / "tokenizer")
    if "constraint_backends" in manifest:
        from .scheme31_backend_artifacts import verify_backend_files

        verify_backend_files(path, manifest)
    return True


def preparation_inputs(demo: Path, config, capabilities: dict) -> dict:
    """Freeze source admission settings, excluding paths and online evidence.

    Debug switches do not affect artifact identity. Production export never
    builds a TI snapshot or an evidence database, even when the same service
    later enables local diagnostics. Ordinary preparation skips this module.
    """
    if not capabilities["structured_outputs"]:
        return {}
    if getattr(config.structured_outputs_config, "backend", "xgrammar") == "guidance":
        from .scheme31_guidance import prepare_guidance_config

        runtime = MixedTokenizer.from_file(
            Path(demo) / "service/tokenizer/mixed_tokenizer.json"
        )
        return {
            "grammar": prepare_guidance_config(
                runtime, config.structured_outputs_config
            )
        }
    from vllm import envs

    from .scheme31_config import compiler_options
    from .scheme31_runtime import Scheme31DynamicRegistry

    registry = Scheme31DynamicRegistry.from_file(
        Path(demo) / "service/scheme31-config.json", service_mode=True
    )
    grammar = {k: v for k, v in registry.binding.items() if k != "verification_options"}
    runtime = MixedTokenizer.from_file(
        Path(demo) / "service/tokenizer/mixed_tokenizer.json"
    )
    grammar.update(
        format="scheme31-dynamic-v3",
        permutation_commitment=runtime.permutation_commitment,
        admission_store_capacity=registry.store_capacity,
        disable_any_whitespace=bool(
            config.structured_outputs_config.disable_any_whitespace
        ),
        # Match native backend_xgrammar, including its actual environment value.
        compiler_options=compiler_options(
            {
                "max_threads": 8,
                "cache_enabled": True,
                "cache_limit_bytes": envs.VLLM_XGRAMMAR_CACHE_MB * 1024 * 1024,
            }
        ),
    )
    # Retain optional legacy digest slots without producing a diagnostic
    # baseline. Cloud TI debug checks the imported artifact itself locally.
    grammar["tokenizer_info_digest"] = None
    grammar["reference_tokenizer_info_digest"] = None
    return {"grammar": grammar}


def _prepare_grammar(demo, output, runtime, config, *, prepared_inputs=None) -> dict:
    """Export immutable compilation settings, without any online evidence store.

    Passing the frozen settings avoids rereading source configuration after
    computing identity. A/B diagnostics remain trusted-process local state.
    """

    if prepared_inputs is None:
        prepared_inputs = preparation_inputs(demo, config, {"structured_outputs": True})
    document = dict(prepared_inputs["grammar"])
    binding = {
        key: value
        for key, value in document.items()
        if key not in {"format", "admission_store_capacity"}
    }
    if (
        binding["profile_id"] != runtime.profile_id
        or binding["artifact_digest"] != runtime.artifact_digest
        or binding["model_vocab_size"] != runtime.model_vocab_size
    ):
        raise ValueError("grammar admission configuration differs from the tokenizer")
    directory = output / "grammar"
    directory.mkdir()
    assets = {"admission_config": "grammar/config.json"}
    if document.get("backend") != "guidance":
        document["admission_store"] = "admission.sqlite3"
    (directory / "config.json").write_bytes(canonical_json(document))
    return assets


def _prepare_reasoner(runtime, original, permutation, namespace, output) -> dict:
    """Publish the default mode; additional request modes use the existing LRU."""
    from .scheme31_native_reasoning import (
        TEXT_GATE_NAMES,
        build_native_reasoning_context,
        publish_native_reasoning_context,
    )
    from .scheme31_startup import _parser_name

    parser_name = _parser_name(namespace)
    if not parser_name:
        return {}
    kwargs = {"chat_template_kwargs": namespace.default_chat_template_kwargs or {}}
    if parser_name in TEXT_GATE_NAMES:
        from .scheme31_text_reasoning import build_text_reasoning_context

        context = build_text_reasoning_context(
            runtime, original, parser_name, permutation, parser_kwargs=kwargs
        )
    else:
        context = build_native_reasoning_context(
            runtime, original, parser_name, parser_kwargs=kwargs
        )
    contexts = output / "reasoning/contexts"
    context_id = publish_native_reasoning_context(context, contexts)
    return {
        "reasoning_contexts": "reasoning/contexts",
        "default_context_id": context_id,
    }


def _prepare_reasoning_ids(runtime, config, output) -> dict:
    """Freeze native startup control IDs without exporting their plain strings."""
    reasoning = config.reasoning_config
    document = {
        "format": "scheme31-reasoning-ids-v1",
        "binding": _runtime_binding(runtime),
        "present": reasoning is not None,
        "enabled": bool(reasoning is not None and reasoning.enabled),
    }
    for field, attribute in (
        ("start_ids", "reasoning_start_token_ids"),
        ("end_ids", "reasoning_end_token_ids"),
        ("natural_end_ids", "natural_reasoning_end_token_ids"),
    ):
        ids = getattr(reasoning, attribute, None)
        if ids is not None:
            ids = list(ids)
            for token_id in ids:
                runtime.token_bytes(token_id)
        document[field] = ids
    (output / "reasoning-ids.json").write_bytes(canonical_json(document))
    return {"reasoning_ids": "reasoning-ids.json"}


def _prepare_multimodal(runtime, config, output) -> dict:
    """Export native budget/dummy inputs at the resolved deployment settings."""
    import inspect

    from vllm.renderers import renderer_from_config

    from .scheme31_mm_processor import export_processor_manifest, model_config_digest
    from .scheme31_multimodal import ProcessedInputBinding

    renderer = renderer_from_config(config)
    processor = renderer.get_mm_processor()
    processor_class = type(processor)
    source_file = inspect.getsourcefile(processor_class)
    if source_file is None:
        raise ValueError("native processor source identity is unavailable")
    processor_digest = hashlib.sha256(
        canonical_json(
            {
                "class": (
                    processor_class.__module__ + "." + processor_class.__qualname__
                ),
                "source_sha256": file_digest(Path(source_file)),
                "effective_model": model_config_digest(config.model_config.hf_config),
            }
        )
    ).hexdigest()
    binding = ProcessedInputBinding(
        runtime.profile_id,
        runtime.artifact_digest,
        model_config_digest(config.model_config.hf_config),
        processor_digest,
        runtime.model_vocab_size,
        config.model_config.max_model_len,
    )
    export_processor_manifest(processor, binding, output / "processor")
    return {"mm_manifest": "processor/manifest.json"}


def register_online_mapping(demo: Path, runtime, output: Path) -> Path:
    """Publish only a private index; never put its path/table in cloud assets.

    Every cloud configuration for this base tokenizer resolves to the same
    existing trusted file. Calling this on reuse also repairs a missing index,
    but a missing or mismatched table always rejects preparation.
    """
    from .scheme31_trusted_loader import register_trusted_mapping

    trusted_root = (Path(demo) / "tokenizer-build/trusted").resolve()
    cloud_root = Path(output).resolve()
    if trusted_root.is_relative_to(cloud_root) or cloud_root.is_relative_to(
        trusted_root
    ):
        raise ValueError(
            "trusted mapping directory and portable output must be separate"
        )
    return register_trusted_mapping(
        trusted_root, runtime, trusted_root / "byte_permutation.json"
    )


def prepare_startup(
    demo: Path,
    source_tokenizer: Path,
    output: Path,
    service_argv,
) -> Path:
    """Generate or reuse only artifacts required by native effective settings.

    Args:
        demo: Existing T01/T02/T05 mixed deployment and trusted mapping directory.
        source_tokenizer: Bound original tokenizer, accessible only here.
        output: Portable cloud bundle directory; an existing match is reused.
        service_argv: Arguments following ``vllm serve`` (or API server module).

    Returns:
        The portable startup manifest to supply to the cloud service.
    """
    from .scheme31_detokenizer import build_text_config
    from .scheme31_startup import effective_config_snapshot, requested_capabilities

    demo, source_tokenizer, output = map(Path, (demo, source_tokenizer, output))
    deployment = demo / "service/tokenizer"
    verify_deployment(deployment)
    artifact = load_json(deployment / "mixed_tokenizer.json")
    _verify_source_tokenizer(artifact, source_tokenizer)
    runtime = MixedTokenizer(artifact)
    register_online_mapping(demo, runtime, output)
    namespace, config = parse_native_service_args(service_argv, source_tokenizer)
    effective = effective_config_snapshot(namespace, config)
    capabilities = requested_capabilities(namespace, config)
    backend_catalog = bool(getattr(namespace, "_scheme31_backend_catalog", False))
    if backend_catalog:
        from .scheme31_backend_artifacts import (
            backend_inputs_identity,
            prepare_backend_inputs,
        )

        backend_inputs = prepare_backend_inputs(demo, config)
        prepared_inputs = {
            "constraint_backends": backend_inputs_identity(backend_inputs)
        }
    else:
        prepared_inputs = preparation_inputs(demo, config, capabilities)
    binding = _runtime_binding(runtime)
    if _reuse_bundle(output, binding, effective, capabilities, prepared_inputs):
        return output / "startup.json"
    permutation = load_trusted_mapping(
        demo / "tokenizer-build/trusted/byte_permutation.json",
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=".scheme31-prepare-", dir=output.parent))
    try:
        # Copy only the deployment contract, not incidental files someone may
        # have placed beside it (for example an original vocabulary or a map).
        (staged / "tokenizer").mkdir()
        for filename in (*DEPLOYMENT_FILES, "deployment.json"):
            shutil.copyfile(deployment / filename, staged / "tokenizer" / filename)
        assets = {"tokenizer": "tokenizer"}
        if capabilities["native_text"]:
            (staged / "text-config.json").write_bytes(
                canonical_json(
                    build_text_config(runtime, permutation, source_dir=source_tokenizer)
                )
            )
            assets["text_config"] = "text-config.json"
        constraint_backends = None
        if backend_catalog:
            from .scheme31_backend_artifacts import export_backend_inputs

            constraint_backends = export_backend_inputs(
                staged,
                backend_inputs,
                source_tokenizer=source_tokenizer,
                runtime=runtime,
                permutation=permutation,
            )
        elif capabilities["structured_outputs"]:
            assets.update(
                _prepare_grammar(
                    demo, staged, runtime, config, prepared_inputs=prepared_inputs
                )
            )
        if capabilities["reasoning"] or capabilities["control_queries"]:
            from vllm.tokenizers import cached_tokenizer_from_config

            original = cached_tokenizer_from_config(config.model_config)
            if capabilities["reasoning"]:
                assets.update(_prepare_reasoning_ids(runtime, config, staged))
                assets.update(
                    _prepare_reasoner(runtime, original, permutation, namespace, staged)
                )
            if capabilities["control_queries"]:
                from .scheme31_control_queries import build_control_query_config

                # Actual timestamp queries are additive request-time exports.
                # An empty bound store prevents cloud workers from inventing IDs.
                (staged / "control-queries.json").write_bytes(
                    canonical_json(build_control_query_config(runtime, original))
                )
                assets["control_queries"] = "control-queries.json"
        if capabilities["multimodal"]:
            assets.update(_prepare_multimodal(runtime, config, staged))
        mutable = {"grammar/admission.sqlite3", "control-queries.json"}
        # Backend attachments have their own checksums. Auto startup must not
        # read/load them or require the unselected backend's runtime version.
        deferred = {
            entry["config"]
            for entry in (constraint_backends or {}).get("backends", {}).values()
        }
        deferred.update(
            entry["tokenization"]["config"]
            for entry in (constraint_backends or {}).get("backends", {}).values()
            if "tokenization" in entry
        )
        checksums = {
            str(path.relative_to(staged)): file_digest(path)
            for path in sorted(staged.rglob("*"))
            if path.is_file()
            and str(path.relative_to(staged)) not in mutable | deferred
        }
        manifest = {
            "format": STARTUP_FORMAT,
            "binding": binding,
            "effective_config": effective,
            "capabilities": capabilities,
            "preparation_inputs": prepared_inputs,
            "assets": assets,
            "files_sha256": checksums,
        }
        if constraint_backends is not None:
            manifest["constraint_backends"] = constraint_backends
        (staged / "startup.json").write_bytes(canonical_json(manifest))
        staged.rename(output)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    return output / "startup.json"


def main() -> None:
    from .scheme31_startup_cli import main as startup_cli_main

    startup_cli_main()


if __name__ == "__main__":
    main()

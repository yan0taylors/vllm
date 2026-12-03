"""Bind portable trusted artifacts during native vLLM service startup.

The trusted builder resolves the *same native arguments* before exporting this
bundle. This module loads only mixed assets: it never constructs the original
tokenizer, loads the private permutation, or compiles a request grammar. The
remaining vLLM changes are three optional lifecycle hooks.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, is_dataclass
from pathlib import Path

from .codec import canonical_json, load_json

STARTUP_FORMAT = "scheme31-startup-v1"
PRODUCER_FORMAT = "scheme31-producer-v1"
BINDING_ENV = "MIXED_TOKENIZER_STARTUP_MANIFEST"
_REBUILD_TIMEOUT_SECONDS = 30 * 60
_REBUILT_IN_PROCESS = False
_ENV_ASSETS = {
    "text_config": "MIXED_TOKENIZER_TEXT_CONFIG",
    "mm_manifest": "MIXED_TOKENIZER_MM_MANIFEST",
    "control_queries": "MIXED_TOKENIZER_CONTROL_CONFIG",
}
_NATIVE_OPTIONS = (
    "reasoning_parser",
    "reasoning_parser_plugin",
    "reasoning_config",
    "structured_outputs_config",
    "tokenizer_mode",
    "trust_remote_code",
    "tokenizer_revision",
    "chat_template",
    "default_chat_template_kwargs",
    "tool_call_parser",
    "enable_auto_tool_choice",
    "tool_strict_level",
    "exclude_tools_when_tool_choice_none",
)
logger = logging.getLogger("vllm.mixed_tokenizer.startup")


def _plain(value):
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items() if not k.startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _option(args, name, default=None):
    return getattr(args, "_tokenizer_obfuscation_native_options", {}).get(
        name, getattr(args, name, default)
    )


def _structured(args):
    value = _plain(_option(args, "structured_outputs_config", {})) or {}
    return value if isinstance(value, dict) else {}


def _parser_name(args):
    return (
        _option(args, "reasoning_parser", "")
        or _structured(args).get("reasoning_parser", "")
        or (_plain(_option(args, "reasoning_config", {})) or {}).get(
            "reasoning_parser", ""
        )
    )


def requested_capabilities(args, config=None) -> dict:
    """Default backend=auto is availability, not explicit feature enablement."""
    structured = _structured(args)
    grammar = (
        structured.get("backend", "auto") != "auto"
        or _option(args, "tool_strict_level", "auto") not in (None, "auto")
        or any(
            bool(_option(args, name, False))
            for name in ("tool_call_parser", "enable_auto_tool_choice")
        )
        or any(
            structured.get(name, False)
            for name in (
                "disable_any_whitespace",
                "disable_additional_properties",
                "enable_in_reasoning",
            )
        )
    )
    model = config.model_config if config is not None else None
    multimodal = bool(model and model.is_multimodal_model) and not bool(
        getattr(model, "language_model_only", False)
    )
    reasoning = _plain(_option(args, "reasoning_config", {})) or {}
    return {
        "structured_outputs": bool(grammar),
        "native_text": True,
        "reasoning": bool(
            _parser_name(args)
            or reasoning.get("reasoning_start_str")
            or reasoning.get("reasoning_end_str")
        ),
        "multimodal": multimodal,
        "control_queries": multimodal,
    }


def _hf_digest(config):
    def stable(value):
        if isinstance(value, dict):
            return {k: stable(v) for k, v in value.items() if k != "_name_or_path"}
        if isinstance(value, (list, tuple)):
            return [stable(v) for v in value]
        return value

    return hashlib.sha256(canonical_json(stable(config.to_dict()))).hexdigest()


def effective_config_snapshot(args, config) -> dict:
    """Fingerprint artifact dependencies, never the complete service config.

    Plain tokenization depends on the bound tokenizer, not sequence scheduling,
    model width/dtype or deployment topology. Only the multimodal processor
    export needs model semantics, dtype, sequence length and MM input options.
    Reasoning controls keep the native entry point and input strings' digests;
    cloud startup cannot recompute those IDs with a plaintext tokenizer.
    """
    from .scheme31_startup_identity import software_identity

    capabilities = requested_capabilities(args, config)
    backend_catalog = bool(getattr(args, "_scheme31_backend_catalog", False)) or (
        "constraint_backends"
        in (getattr(args, "_tokenizer_obfuscation_manifest", None) or {})
    )
    software_capabilities = capabilities | {
        "backend": getattr(config.structured_outputs_config, "backend", "xgrammar")
    }
    if backend_catalog:
        # Backend versions/sources belong to deferred attachments. The common
        # deployment must be loadable before auto has selected any backend.
        software_capabilities.update(structured_outputs=False, backend_lifecycle=True)
    result = {
        "dependency_format": "scheme31-artifact-dependencies-v1",
        "vocab_size": config.model_config.get_vocab_size(),
        "software": software_identity(software_capabilities),
        "grammar": None,
        "reasoning": None,
        "multimodal": None,
    }
    if backend_catalog:
        from .scheme31_backend_artifacts import selection_options

        result["grammar"] = selection_options(config.structured_outputs_config)
        result["model_is_diffusion"] = bool(
            getattr(config.model_config, "is_diffusion", False)
        )
        result["native_tokenizer_options"] = {
            "tokenizer_mode": _option(args, "tokenizer_mode", "auto"),
            "trust_remote_code": bool(_option(args, "trust_remote_code", False)),
            "revision": _option(args, "tokenizer_revision", None),
        }
    elif capabilities["structured_outputs"]:
        if (
            getattr(config.structured_outputs_config, "backend", "xgrammar")
            == "guidance"
        ):
            from .scheme31_guidance import guidance_options

            result["grammar"] = guidance_options(config.structured_outputs_config)
        else:
            from vllm import envs
            from xgrammar import get_max_recursion_depth, get_serialization_version

            result["grammar"] = {
                "backend": "xgrammar",
                "disable_any_whitespace": bool(
                    config.structured_outputs_config.disable_any_whitespace
                ),
                "compiler_options": {
                    "max_threads": 8,
                    "cache_enabled": True,
                    "cache_limit_bytes": envs.VLLM_XGRAMMAR_CACHE_MB * 1024 * 1024,
                },
                "max_recursion_depth": get_max_recursion_depth(),
                "serialization_version": get_serialization_version(),
            }
    if capabilities["reasoning"]:
        reasoning = _plain(_option(args, "reasoning_config")) or {}
        # Preserve which native subsystem requested a parser. Configuring only
        # the structured-output gate must not create a thinking-budget object.
        result["reasoning"] = {
            "parser": _parser_name(args),
            "parser_entry": {
                "structured": bool(config.structured_outputs_config.reasoning_parser),
                "budget": bool(
                    config.reasoning_config is not None
                    and config.reasoning_config.reasoning_parser
                ),
            },
            "native_tokenizer_mode": _option(args, "tokenizer_mode", "auto"),
            "budget_config_present": config.reasoning_config is not None,
            "custom_control_sha256": {
                key: hashlib.sha256(reasoning.get(key, "").encode()).hexdigest()
                for key in ("reasoning_start_str", "reasoning_end_str")
            },
            "default_parser_kwargs": _plain(
                _option(args, "default_chat_template_kwargs", {}) or {}
            ),
        }
    if capabilities["multimodal"]:
        from .scheme31_startup_inputs import semantic_mm_options

        model = config.model_config
        result["multimodal"] = {
            "model_config_sha256": _hf_digest(model.hf_config),
            "dtype": str(model.dtype),
            "max_model_len": model.max_model_len,
            "processor_options": semantic_mm_options(model.multimodal_config),
            "native_tokenizer_mode": _option(args, "tokenizer_mode", "auto"),
        }
    return result


def _artifact_path(root: Path, value) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError("startup asset must use a relative bundle path")
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError("startup asset escapes its bundle")
    return path


def load_startup_manifest(path: Path | str) -> dict:
    """Verify immutable files once, allowing additive request-context stores."""
    path = Path(path).resolve()
    if path.is_dir():
        path /= "startup.json"
    document = load_json(path)
    if not isinstance(document, dict) or document.get("format") != STARTUP_FORMAT:
        raise ValueError("unsupported tokenizer-obfuscation startup artifact")
    for key in (
        "binding",
        "effective_config",
        "assets",
        "capabilities",
        "files_sha256",
    ):
        if not isinstance(document.get(key), dict):
            raise ValueError(  # noqa: TRY004 - malformed persisted JSON is a value error.
                "incomplete tokenizer-obfuscation startup artifact"
            )
    for relative, expected in document["files_sha256"].items():
        file = _artifact_path(path.parent, relative)
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError("tokenizer-obfuscation startup file checksum mismatch")
    # Validate references even when a component is not requested by this service.
    for name, relative in document["assets"].items():
        if name != "default_context_id":
            _artifact_path(path.parent, relative)
    assets = document["assets"]
    capabilities = document["capabilities"]
    catalog = document.get("constraint_backends")
    if catalog is not None:
        if not isinstance(catalog, dict) or catalog.get("mode") not in {
            "auto",
            "xgrammar",
            "guidance",
        }:
            raise ValueError("invalid constraint backend catalog")
        candidates = catalog.get("backends")
        required_backends = (
            {"xgrammar", "guidance"} if catalog["mode"] == "auto" else {catalog["mode"]}
        )
        if not isinstance(candidates, dict) or set(candidates) != required_backends:
            raise ValueError(
                "constraint backend catalog has missing or unexpected attachments"
            )
        selection = catalog.get("selection_config")
        if (
            not isinstance(selection, dict)
            or selection != document["effective_config"].get("grammar")
            or selection.get("backend") != catalog["mode"]
        ):
            raise ValueError("constraint backend selection binding mismatch")
        if catalog.get("model_is_diffusion") != document["effective_config"].get(
            "model_is_diffusion"
        ):
            raise ValueError("constraint backend model binding mismatch")
        if catalog.get("native_tokenizer_options") != document["effective_config"].get(
            "native_tokenizer_options"
        ):
            raise ValueError("constraint backend native tokenizer options mismatch")
        for backend, entry in candidates.items():
            if not isinstance(entry, dict) or set(entry) - {
                "tokenization",
                "native_supported",
            } != {
                "config",
                "sha256",
                "options",
                "software",
            }:
                raise ValueError("invalid constraint backend attachment index")
            unavailable = entry.get("native_supported", True) is False
            if "native_supported" in entry and (
                entry["native_supported"] is not False
                or backend != "guidance"
                or catalog["mode"] != "auto"
                or "tokenization" in entry
            ):
                raise ValueError("invalid native unsupported backend descriptor")
            if (
                backend == "guidance"
                and not unavailable
                and "tokenization" not in entry
            ):
                raise ValueError(
                    "Guidance catalog requires its tokenization attachment"
                )
            if "tokenization" in entry:
                attachment = entry["tokenization"]
                if (
                    backend != "guidance"
                    or not isinstance(attachment, dict)
                    or set(attachment) != {"config", "sha256"}
                    or not isinstance(attachment["sha256"], str)
                    or len(attachment["sha256"]) != 64
                    or any(c not in "0123456789abcdef" for c in attachment["sha256"])
                ):
                    raise ValueError("invalid Guidance tokenization attachment")
                _artifact_path(path.parent, attachment["config"])
            _artifact_path(path.parent, entry["config"])
            if (
                not isinstance(entry["sha256"], str)
                or len(entry["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in entry["sha256"])
            ):
                raise ValueError("invalid constraint backend attachment checksum")
            if (
                not isinstance(entry["options"], dict)
                or entry["options"].get("backend") != backend
                or not isinstance(entry["software"], dict)
            ):
                raise ValueError("invalid constraint backend attachment binding")
    for feature, required in (
        ("native_text", ("text_config",)),
        ("structured_outputs", ("admission_config",)),
        ("reasoning", ("reasoning_ids",)),
        ("multimodal", ("mm_manifest",)),
        ("control_queries", ("control_queries",)),
    ):
        if type(capabilities.get(feature)) is not bool:
            raise ValueError("invalid startup capability declaration")
        if feature == "structured_outputs" and catalog is not None:
            continue
        if capabilities[feature] and any(name not in assets for name in required):
            raise ValueError("startup capability is missing required artifacts")
    for name in ("text_config", "admission_config", "reasoning_ids", "mm_manifest"):
        if name in assets and assets[name] not in document["files_sha256"]:
            raise ValueError("startup asset has no immutable checksum")
    from .deployment import verify_deployment

    tokenizer = _artifact_path(path.parent, document["assets"]["tokenizer"])
    deployment = verify_deployment(tokenizer)
    binding = document["binding"]
    if any(deployment[k] != binding[k] for k in ("profile_id", "artifact_sha256")):
        raise ValueError("startup tokenizer differs from its profile binding")
    artifact = load_json(tokenizer / "mixed_tokenizer.json")
    for name in ("profile_id", "permutation_commitment", "model_vocab_size"):
        if artifact["payload"][name] != binding[name]:
            raise ValueError("startup tokenizer metadata binding mismatch")
    if "text_config" in assets:
        text = load_json(_artifact_path(path.parent, assets["text_config"]))
        if any(
            text[name] != binding[name]
            for name in ("profile_id", "artifact_sha256", "permutation_commitment")
        ):
            raise ValueError("startup text configuration binding mismatch")
    if "admission_config" in assets:
        admission = load_json(_artifact_path(path.parent, assets["admission_config"]))
        if (
            admission["profile_id"] != binding["profile_id"]
            or admission["artifact_digest"] != binding["artifact_sha256"]
            or admission["model_vocab_size"] != binding["model_vocab_size"]
            or admission.get(
                "permutation_commitment", binding["permutation_commitment"]
            )
            != binding["permutation_commitment"]
        ):
            raise ValueError("startup grammar configuration binding mismatch")
    result = copy.deepcopy(document)
    result["_manifest_path"] = str(path)
    return result


def _write_atomic(path: Path, document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary.write(canonical_json(document))
        name = temporary.name
    os.replace(name, path)


def _activate_assets(manifest):
    """Rebase only deployment metadata; never rewrite signed/hashed inputs."""
    # A new legacy/non-catalog lifecycle must not inherit a previously selected
    # Guidance callback. Catalog activation below installs its own bound path.
    os.environ.pop("MIXED_GUIDANCE_TOKENIZATION_CONFIG", None)
    root = Path(manifest["_manifest_path"]).parent
    assets = manifest["assets"]
    digest = hashlib.sha256(canonical_json(manifest["effective_config"])).hexdigest()
    # Writable local derived metadata is separate from portable immutable files.
    cache = Path(os.environ.get("VLLM_CACHE_ROOT", Path.home() / ".cache/vllm"))
    identity = hashlib.sha256(str(root).encode()).hexdigest()[:16]
    derived = cache / "scheme31-startup" / identity / digest
    for key, env in _ENV_ASSETS.items():
        if key in assets:
            os.environ[env] = str(_artifact_path(root, assets[key]))
        else:
            os.environ.pop(env, None)
    admission_env = "MIXED_SCHEME31_REGISTRY"
    if "admission_config" in assets:
        admission = load_json(_artifact_path(root, assets["admission_config"]))
        # This legacy locator is unused service metadata. Neither default nor
        # local-debug service modes create/open a cross-domain evidence DB.
        if admission.get("backend") != "guidance":
            admission["admission_store"] = str(
                _artifact_path(root, assets["admission_store"])
                if "admission_store" in assets
                else derived / "unused-admission.sqlite3"
            )
        _write_atomic(derived / "admission.json", admission)
        os.environ[admission_env] = str(derived / "admission.json")
    else:
        os.environ.pop(admission_env, None)
    reasoning_env = "MIXED_TOKENIZER_NATIVE_REASONING_CONFIG"
    if "reasoning_contexts" in assets:
        from .scheme31_native_reasoning import STORE_FORMAT

        _write_atomic(
            derived / "reasoning.json",
            {
                "format": STORE_FORMAT,
                "contexts_dir": str(_artifact_path(root, assets["reasoning_contexts"])),
                "default_context_id": assets["default_context_id"],
            },
        )
        os.environ[reasoning_env] = str(derived / "reasoning.json")
    else:
        os.environ.pop(reasoning_env, None)
    os.environ.pop("MIXED_TOKENIZER_REASONING_PROFILE", None)  # legacy Qwen-only gate
    os.environ["MIXED_TOKENIZER_ALLOW_SPECULATIVE"] = "0"
    os.environ[BINDING_ENV] = manifest["_manifest_path"]
    if "constraint_backends" in manifest:
        from .scheme31_backend_route import activate_backend, initialize_backend_route

        initialize_backend_route(manifest)
        mode = manifest["constraint_backends"]["mode"]
        if mode != "auto":
            activate_backend(manifest, mode)


def obfuscation_config_block_supported() -> bool:
    """Whether vllm parses the ``tokenizer_obfuscation`` additional-config block.

    The vllm-data-comm release line carries the deployment options there; the
    legacy LWD main line exposed dedicated tri-state CLI flags instead.
    """
    try:
        from vllm.config.lwd.tokenizer_obfuscation import OBFUSCATION_CONFIG_KEY  # noqa: F401
    except ImportError:
        return False
    return True


def obfuscation_service_arguments(
    manifest: str | Path | None = None, *, enabled: bool | None = None
) -> list[str]:
    """Serve-argv fragments that enable the obfuscated deployment.

    Emit whichever form this installation parses so callers stay
    line-agnostic. The release block rejects ``enabled=false`` together with
    ``artifacts`` by design; only the legacy flags supported that
    contradictory forcing combination.
    """
    if not obfuscation_config_block_supported():
        options: list[str] = []
        if enabled is not None:
            options.append(
                "--enable-tokenizer-obfuscation"
                if enabled
                else "--no-enable-tokenizer-obfuscation"
            )
        if manifest is not None:
            options += ["--tokenizer-obfuscation-artifacts", str(manifest)]
        return options
    block: dict[str, object] = {}
    if manifest is not None:
        block["artifacts"] = str(manifest)
    if enabled is not None:
        block["enabled"] = enabled
    from vllm.config.lwd.tokenizer_obfuscation import OBFUSCATION_CONFIG_KEY

    return [
        "--additional-config",
        json.dumps({OBFUSCATION_CONFIG_KEY: block}),
    ]


def _manifest_software_capabilities(manifest: dict) -> dict:
    """Reproduce the capability selection used to fingerprint the manifest."""
    capabilities = dict(manifest.get("capabilities") or {})
    grammar = (manifest.get("effective_config") or {}).get("grammar") or {}
    capabilities["backend"] = grammar.get("backend", "xgrammar")
    if "constraint_backends" in manifest:
        # Deferred backend attachments bind their own versions later.
        capabilities.update(structured_outputs=False, backend_lifecycle=True)
    return capabilities


def _current_software_identity(manifest: dict) -> dict:
    from .scheme31_startup_identity import software_identity

    return software_identity(_manifest_software_capabilities(manifest))


def software_identity_matches(manifest: dict) -> bool:
    """Whether this interpreter still matches the manifest's projection."""
    expected = (manifest.get("effective_config") or {}).get("software")
    if not isinstance(expected, dict):
        # Older manifests carry no projection; the exact configuration check
        # after native defaults resolve remains authoritative.
        return True
    return _current_software_identity(manifest) == expected


def _select_manifest_path(args, path: Path) -> Path:
    """Choose among auto-detected manifests by current software identity."""
    candidates = [
        Path(item)
        for item in (getattr(args, "_tokenizer_obfuscation_candidates", None) or [])
    ]
    if len(candidates) <= 1:
        return candidates[0] if candidates else path
    matching = []
    for candidate in candidates:
        try:
            manifest = load_startup_manifest(candidate)
        except ValueError:
            continue
        if software_identity_matches(manifest):
            matching.append(candidate)
    if len(matching) > 1:
        logger.warning(
            "[LWD] multiple tokenizer_obfuscation manifests match this "
            "software identity: %s; using %s",
            [str(item) for item in matching],
            matching[0],
        )
    if matching:
        return matching[0]
    return candidates[0]


@contextlib.contextmanager
def _startup_lock(directory: Path):
    """Serialize rebuilds on the same catalog root, matching the builder lock."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".catalog.lock").open("a+b") as handle:
        try:
            import fcntl
        except ImportError:  # pragma: no cover - Windows development only
            yield
            return
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _read_producer(path: Path) -> dict:
    document = load_json(path)
    if not isinstance(document, dict) or document.get("format") != PRODUCER_FORMAT:
        raise ValueError("unsupported trusted producer record")
    for name in ("demo", "source_tokenizer", "output_root"):
        if not isinstance(document.get(name), str) or not document[name]:
            raise ValueError(f"trusted producer record is missing {name}")
    argv = document.get("argv", [])
    if not isinstance(argv, list) or any(not isinstance(item, str) for item in argv):
        raise ValueError("trusted producer record has invalid argv")
    return document


def _producer_command(producer: dict) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "mixed_tokenizer.scheme31_prepare_startup",
        "--demo",
        producer["demo"],
        "--source-tokenizer",
        producer["source_tokenizer"],
        "--output",
        producer["output_root"],
    ]
    for flag, key in (
        ("--service-config", "service_config"),
        ("--env-file", "env_file"),
    ):
        if producer.get(key):
            command.extend((flag, producer[key]))
    argv = producer.get("argv") or []
    if argv:
        command.extend(("--", *argv))
    return command


def _find_matching_manifest(model_directory: Path, binding, excluded: Path):
    for candidate in sorted(model_directory.glob("startup-*.json")):
        if candidate.resolve() == excluded:
            continue
        try:
            record = load_startup_manifest(candidate)
        except ValueError:
            continue
        if record.get("binding") != binding:
            continue
        if software_identity_matches(record):
            return candidate.resolve()
    return None


def _rebuild_startup_artifacts(args, manifest_path: Path, manifest: dict):
    """Regenerate the startup manifest on the trusted side, at most once.

    Returns the new manifest path, or ``None`` when no trusted producer record
    or no automatic rebuild policy is available.
    """
    global _REBUILT_IN_PROCESS
    mode = getattr(args, "tokenizer_obfuscation_rebuild", None) or "auto"
    if mode == "never" or _REBUILT_IN_PROCESS:
        return None
    producer_path = manifest_path.parent / "producer.json"
    if not producer_path.is_file():
        return None
    producer = _read_producer(producer_path)
    binding = manifest.get("binding")
    with _startup_lock(Path(producer["output_root"])):
        reused = _find_matching_manifest(
            manifest_path.parent, binding, manifest_path.resolve()
        )
        if reused is not None:
            _REBUILT_IN_PROCESS = True
            logger.info(
                "[LWD] tokenizer_obfuscation rebuilt by another process: "
                "old=%s new=%s",
                manifest_path.name,
                reused.name,
            )
            return reused
        try:
            completed = subprocess.run(
                _producer_command(producer),
                capture_output=True,
                text=True,
                timeout=_REBUILD_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            _REBUILT_IN_PROCESS = True
            raise ValueError(
                "tokenizer-obfuscation startup rebuild timed out after "
                f"{_REBUILD_TIMEOUT_SECONDS}s: {manifest_path}"
            ) from error
        _REBUILT_IN_PROCESS = True
        if completed.returncode != 0:
            tail = "\n".join(
                (completed.stdout + completed.stderr).splitlines()[-20:]
            )
            raise ValueError(
                "tokenizer-obfuscation startup rebuild failed "
                f"(exit {completed.returncode}):\n{tail}"
            )
    rebuilt = _find_matching_manifest(
        manifest_path.parent, binding, manifest_path.resolve()
    )
    if rebuilt is None:
        raise ValueError(
            "tokenizer-obfuscation startup rebuild produced no manifest "
            f"matching the current software identity under {manifest_path.parent}"
        )
    from importlib import metadata

    try:
        version = metadata.version("vllm").partition("+")[0]
    except metadata.PackageNotFoundError:
        version = "unknown"
    logger.info(
        "[LWD] tokenizer_obfuscation rebuilt: old=%s new=%s vllm=%s",
        manifest_path.name,
        rebuilt.name,
        version,
    )
    return rebuilt


def _resolve_startup_manifest(args, path: Path) -> dict:
    """Load the selected manifest, rebuilding it when only versions differ."""
    path = _select_manifest_path(args, Path(path))
    manifest = load_startup_manifest(path)
    if software_identity_matches(manifest):
        return manifest
    rebuilt = _rebuild_startup_artifacts(args, Path(path), manifest)
    if rebuilt is not None:
        args.tokenizer_obfuscation_artifacts = str(rebuilt)
        return load_startup_manifest(rebuilt)
    expected = (manifest.get("effective_config") or {}).get("software", {})
    _reject_configuration(
        manifest,
        {"software": expected},
        {"software": _current_software_identity(manifest)},
        section="effective_config",
        reason=(
            "解释器版本或源码与启动清单不一致，且没有可用的 producer.json 或 "
            "rebuild=auto 条件；请回到可信侧重新生成启动清单"
        ),
    )
    raise AssertionError("configuration rejection always raises")


def _configure(args):
    # Diagnostics are local process policy, never an artifact dependency. This
    # hook runs only for enabled obfuscation; native decoders remain untouched.
    # The dedicated CLI flag no longer exists on the vllm-data-comm release
    # line; when this process carries no resolved value the inherited
    # environment keeps control of the debug selection.
    debug = getattr(args, "tokenizer_obfuscation_debug_ti_validation", None)
    if debug is not None:
        os.environ["MIXED_TOKENIZER_DEBUG_TI_VALIDATION"] = "1" if debug else "0"
    if getattr(args, "_tokenizer_obfuscation_manifest", None):
        args._scheme31_backend_catalog = (
            "constraint_backends" in args._tokenizer_obfuscation_manifest
        )
        return args._tokenizer_obfuscation_manifest
    path = getattr(args, "tokenizer_obfuscation_artifacts", None)
    # Existing reviewed launch scripts keep their explicit legacy binding.
    # New native launch requires a portable manifest, with no partial fallback.
    if (
        not path
        and getattr(args, "tokenizer_mode", "auto") == "mixed_bytes"
        and (getattr(args, "enable_tokenizer_obfuscation", None) is None)
    ):
        logger.warning(
            "Legacy mixed_bytes deployment: use a startup artifact "
            "for automatic binding"
        )
        return None
    if not getattr(args, "enable_tokenizer_obfuscation", False):
        logger.warning(
            "Explicit structured-output/reasoner/tool/artifact configuration requires "
            "tokenizer obfuscation; forcing enable_tokenizer_obfuscation=True"
        )
    args.enable_tokenizer_obfuscation = True
    if getattr(args, "skip_tokenizer_init", False):
        raise ValueError(
            "enabled tokenizer obfuscation requires tokenizer initialization"
        )
    if (
        getattr(args, "reasoning_parser_plugin", None)
        or _structured(args).get("reasoning_parser_plugin")
        or getattr(args, "tool_parser_plugin", None)
    ):
        raise ValueError(
            "custom native parser plugins require a separately validated export"
        )
    if not path:
        raise ValueError(
            "enabled tokenizer obfuscation requires the artifacts path in the "
            "tokenizer_obfuscation block of --additional-config"
        )
    manifest = _resolve_startup_manifest(args, Path(path))
    args.tokenizer_obfuscation_artifacts = manifest["_manifest_path"]
    backend_catalog = "constraint_backends" in manifest
    args._scheme31_backend_catalog = backend_catalog
    structured = getattr(args, "structured_outputs_config", None)
    if requested_capabilities(args)["structured_outputs"]:
        backend = _structured(args).get("backend", "auto")
        if backend not in ("auto", "xgrammar", "guidance"):
            _reject_configuration(
                manifest,
                {
                    "backend": (manifest["effective_config"].get("grammar") or {}).get(
                        "backend"
                    )
                },
                {"backend": backend},
                section="effective_config.grammar",
                reason="Scheme 3.1 startup requires XGrammar or Guidance",
            )
        expected_backend = (manifest["effective_config"].get("grammar") or {}).get(
            "backend"
        )
        if backend == "guidance" and expected_backend != "guidance":
            _reject_configuration(
                manifest,
                {"backend": expected_backend},
                {"backend": backend},
                section="effective_config.grammar",
                reason="Guidance requires artifacts prepared for the Guidance backend",
            )
        if backend_catalog:
            # Native auto is resolved against the original schema by trusted
            # ingress. The cloud receives that bound route with the mixed one.
            pass
        elif isinstance(structured, dict):
            structured["backend"] = "xgrammar" if backend == "auto" else backend
        elif structured is not None:
            structured.backend = "xgrammar" if backend == "auto" else backend
    args._tokenizer_obfuscation_native_options = {
        name: copy.deepcopy(getattr(args, name, None))
        for name in _NATIVE_OPTIONS
        if hasattr(args, name)
    }
    args._tokenizer_obfuscation_manifest = manifest
    args._tokenizer_obfuscation_manifest_path = manifest["_manifest_path"]
    _activate_assets(manifest)
    from .vllm_plugin import register

    register()
    # Spawned workers also need registration; merge with selected user plugins.
    plugins = os.environ.get("VLLM_PLUGINS")
    if plugins is not None and "mixed_bytes" not in plugins.split(","):
        os.environ["VLLM_PLUGINS"] = ",".join(filter(None, [plugins, "mixed_bytes"]))
    args.tokenizer = str(
        _artifact_path(
            Path(manifest["_manifest_path"]).parent, manifest["assets"]["tokenizer"]
        )
    )
    args.tokenizer_mode = "mixed_bytes"
    if "reasoning_ids" in manifest["assets"]:
        from vllm.config.reasoning import ReasoningConfig

        record = load_json(
            _artifact_path(
                Path(manifest["_manifest_path"]).parent,
                manifest["assets"]["reasoning_ids"],
            )
        )
        if (
            record.get("format") != "scheme31-reasoning-ids-v1"
            or record.get("binding") != manifest["binding"]
        ):
            raise ValueError("reasoning control IDs differ from startup binding")
        reasoning = getattr(args, "reasoning_config", None)
        if isinstance(reasoning, dict):
            reasoning = ReasoningConfig(**reasoning)
        if reasoning is None and record.get("present", True):
            reasoning = ReasoningConfig()
        if record["enabled"]:
            for source, destination in (
                ("start_ids", "_reasoning_start_token_ids"),
                ("end_ids", "_reasoning_end_token_ids"),
                ("natural_end_ids", "_natural_reasoning_end_token_ids"),
            ):
                ids = record[source]
                if (
                    not isinstance(ids, list)
                    or not ids
                    or any(
                        type(tid) is not int
                        or not 0 <= tid < manifest["binding"]["model_vocab_size"]
                        for tid in ids
                    )
                ):
                    raise ValueError("invalid exported reasoning control IDs")
                setattr(reasoning, destination, list(ids))
        # These strings are not used after the native early-return on bound IDs.
        if reasoning is not None:
            reasoning.reasoning_start_str = reasoning.reasoning_end_str = ""
        args.reasoning_config = reasoning
    if _parser_name(args):
        if not manifest["capabilities"]["reasoning"]:
            _reject_configuration(
                manifest,
                {"reasoning": False},
                {"reasoning": True},
                section="capabilities",
                reason="startup artifact has no requested reasoning context",
            )
        from . import scheme31_native_reasoning as native

        plugin = str(Path(native.__file__).resolve())
        # Preserve the native configuration entry point. A parser configured
        # only in StructuredOutputsConfig does not implicitly enable the
        # separate thinking-budget ReasoningConfig in vLLM.
        if _option(args, "reasoning_parser", ""):
            args.reasoning_parser = native.NATIVE_REASONING_PARSER_NAME
            args.reasoning_parser_plugin = plugin
        structured = getattr(args, "structured_outputs_config", None)
        if _structured(args).get("reasoning_parser"):
            if isinstance(structured, dict):
                structured["reasoning_parser"] = native.NATIVE_REASONING_PARSER_NAME
                structured["reasoning_parser_plugin"] = plugin
            else:
                structured.reasoning_parser = native.NATIVE_REASONING_PARSER_NAME
                structured.reasoning_parser_plugin = plugin
        reasoning = getattr(args, "reasoning_config", None)
        if reasoning is not None and reasoning.reasoning_parser:
            reasoning.reasoning_parser = native.NATIVE_REASONING_PARSER_NAME
        # Importing the module above registers the class before ReasoningConfig
        # initializes token IDs, including programmatic EngineArgs startup.
    return manifest


def configure_server_args(args) -> None:
    """Select assets before AsyncEngineArgs is copied and the API is built."""
    manifest = _configure(args)
    if manifest is None:
        return
    middleware = list(getattr(args, "middleware", None) or [])
    guard = "mixed_tokenizer.service_guard.MixedRequestGuard"
    if guard not in middleware:
        middleware.append(guard)
    args.middleware = middleware
    # Tool/chat parsing occurs in the trusted ingress. The cloud endpoint only
    # accepts mixed completion envelopes; native tool parsers cannot read them.
    args.enable_auto_tool_choice = False
    args.tool_call_parser = None


def configure_engine_args(args) -> None:
    """Select the mixed tokenizer before native ModelConfig/ReasoningConfig."""
    _configure(args)


def _reject_configuration(manifest, expected, actual, **kwargs) -> None:
    """Expand leaf diagnostics only on failure; successful startup stays cheap."""
    from .scheme31_startup_diagnostics import reject_configuration_mismatch

    reject_configuration_mismatch(manifest, expected, actual, logger=logger, **kwargs)


def validate_engine_config(args, config) -> None:
    """Fail startup on semantic differences after all native defaults resolve."""
    manifest = getattr(args, "_tokenizer_obfuscation_manifest", None)
    if manifest is None:
        try:
            from vllm.tokenizers.lwd_tokenizer_obfuscation import (
                needs_obfuscation_hook,
            )
        except ImportError:
            # Legacy LWD main line keeps the bridge under vllm.utils.
            from vllm.utils.tokenizer_obfuscation import needs_obfuscation_hook

        if (
            needs_obfuscation_hook(args)
            and getattr(args, "tokenizer_mode", "") != "mixed_bytes"
        ):
            args.enable_tokenizer_obfuscation = True
            logger.warning(
                "Resolved native model defaults require tokenizer obfuscation; "
                "forcing enablement but startup artifacts must be prepared first"
            )
            raise ValueError(
                "native model defaults enabled a reasoning/structured feature; "
                "prepare startup artifacts and explicitly enable tokenizer obfuscation"
            )
        return
    os.environ["MIXED_TOKENIZER_ALLOW_SPECULATIVE"] = (
        "1" if getattr(config, "speculative_config", None) is not None else "0"
    )
    actual = effective_config_snapshot(args, config)
    expected = manifest["effective_config"]
    if actual != expected:
        _reject_configuration(manifest, expected, actual)
    capabilities = requested_capabilities(args, config)
    if capabilities != manifest["capabilities"]:
        _reject_configuration(
            manifest,
            manifest["capabilities"],
            capabilities,
            section="capabilities",
            reason="tokenizer-obfuscation capability selection mismatch",
        )
    binding = manifest["binding"]
    if binding["model_vocab_size"] != config.model_config.get_vocab_size():
        _reject_configuration(
            manifest,
            {"model_vocab_size": binding["model_vocab_size"]},
            {"model_vocab_size": config.model_config.get_vocab_size()},
            section="binding",
            reason="tokenizer-obfuscation model vocabulary mismatch",
        )
    if "reasoning_ids" in manifest["assets"]:
        record = load_json(
            _artifact_path(
                Path(manifest["_manifest_path"]).parent,
                manifest["assets"]["reasoning_ids"],
            )
        )
        reasoning = config.reasoning_config
        expected_ids = {
            "present": record.get("present", True),
            "enabled": record["enabled"],
        }
        actual_ids = {
            "present": reasoning is not None,
            "enabled": bool(reasoning is not None and reasoning.enabled),
        }
        for field, attribute in (
            ("start_ids", "reasoning_start_token_ids"),
            ("end_ids", "reasoning_end_token_ids"),
            ("natural_end_ids", "natural_reasoning_end_token_ids"),
        ):
            expected_ids[field] = record[field]
            actual_ids[field] = getattr(reasoning, attribute, None)
        if actual_ids != expected_ids:
            _reject_configuration(
                manifest,
                expected_ids,
                actual_ids,
                section="reasoning_ids",
                reason="native reasoning-budget configuration or control IDs changed",
            )
    logger.info(
        "Tokenizer obfuscation artifacts loaded and effective configuration validated"
    )

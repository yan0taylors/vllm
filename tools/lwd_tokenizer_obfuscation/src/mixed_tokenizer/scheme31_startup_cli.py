"""Trusted startup CLI: native defaults, service YAML and artifact-only overrides.

The service file is parsed intact by vLLM, so its native cross-field defaults
are preserved. Only explicit overrides are restricted. Neither file paths nor
the complete service configuration become artifact identity: the existing
effective_config_snapshot still selects the actual component dependencies.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SERVICE_CONFIG = Path("vllm.yaml")
DEFAULT_ENV_FILE = Path(".env")

# This is deliberately a strict subset of native serve arguments. Some options
# matter only for MM/reasoning or when they enable an additional component; the
# resolved component snapshot, rather than their raw CLI spelling, decides reuse.
ARTIFACT_OVERRIDE_DESTINATIONS = frozenset(
    {
        "model",
        "model_tag",
        "hf_config_path",
        "revision",
        "code_revision",
        "tokenizer_revision",
        "config_format",
        "hf_overrides",
        "tokenizer_mode",
        "dtype",
        "max_model_len",
        "disable_sliding_window",
        "language_model_only",
        "limit_mm_per_prompt",
        "enable_mm_embeds",
        "interleave_mm_strings",
        "mm_processor_kwargs",
        "mm_processor_device",
        "media_io_kwargs",
        "mm_device_do_normalize",
        "mm_hasher_algorithm",
        "video_pruning_rate",
        "video_pruning_method",
        "structured_outputs_config",
        "reasoning_parser",
        "reasoning_config",
        "default_chat_template_kwargs",
        "tool_call_parser",
        "enable_auto_tool_choice",
        "tool_strict_level",
        "ec_transfer_config",
        "kv_transfer_config",
        "mm_tensor_ipc",
    }
)

# Defaults below document the pinned native version; vLLM/XGrammar still resolve
# them themselves. Paths/selection variables affect asset discovery, not a new
# path-based fingerprint. No other dotenv value is copied into this process.
ARTIFACT_ENVIRONMENT_DEFAULTS = {
    "VLLM_XGRAMMAR_CACHE_MB": "512",
    "XGRAMMAR_MAX_RECURSION_DEPTH": "10000",
    "VLLM_USE_MODELSCOPE": "0",
    "VLLM_USE_FASTOKENS": "0",
    "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "0",
    "VLLM_MODEL_REDIRECT_PATH": None,
}
_UNSUPPORTED_SELECTORS = {
    "model_impl": "auto",
    "model_class_overrides": {},
    "trust_remote_code": False,
    "runner": "auto",
    "convert": "auto",
}


@dataclass(frozen=True)
class PreparationRequest:
    demo: Path
    source_tokenizer: Path
    output: Path
    service_argv: tuple[str, ...]
    metadata: dict


def _add_builder_arguments(parser):
    group = parser.add_argument_group("Trusted build inputs")
    group.add_argument("--demo", type=Path, help="existing trusted mixed demo")
    group.add_argument(
        "--source-tokenizer", type=Path, help="bound original tokenizer directory"
    )
    group.add_argument("--output", type=Path, help="model artifact catalog root")
    group.add_argument(
        "--service-config",
        type=Path,
        default=DEFAULT_SERVICE_CONFIG,
        help="native vLLM YAML; absent default is optional, explicit path must exist",
    )
    group.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_FILE,
        help="dotenv data; absent default is optional, explicit path must exist",
    )


def _selected_file(path, *, explicit, label):
    if path.is_file():
        return path.resolve()
    if explicit or path.exists():
        raise ValueError(f"{label} must name an existing regular file: {path}")
    return None


def load_environment_file(path: Path | None) -> dict:
    """Apply allowlisted dotenv assignments without shell evaluation/expansion.

    Existing process values are retained unless this file sets that exact key.
    Accepted false spellings for the unsupported Rust frontend are normalized
    to native integer spelling ``0``, including inherited process values.
    Unknown keys are ignored and reported by name only, never by value. Quoted
    literal values are supported; multiline values and duplicate keys are not.
    Call before importing native configuration modules in the standalone CLI.
    """
    selected, ignored, seen = {}, [], set()
    if path is not None:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].lstrip()
            key, separator, raw = line.partition("=")
            key = key.strip()
            if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                raise ValueError(f"invalid environment assignment at line {number}")
            if key in seen:
                raise ValueError(f"duplicate environment key at line {number}: {key}")
            seen.add(key)
            if (
                key not in ARTIFACT_ENVIRONMENT_DEFAULTS
                and key != "VLLM_USE_RUST_FRONTEND"
            ):
                ignored.append(key)
                continue
            try:
                words = shlex.split(raw, comments=True, posix=True)
            except ValueError:
                raise ValueError(
                    f"invalid environment quoting at line {number}"
                ) from None
            if len(words) > 1:
                raise ValueError(
                    f"quote environment values containing spaces at line {number}"
                )
            selected[key] = words[0] if words else ""
    rust = selected.get(
        "VLLM_USE_RUST_FRONTEND", os.environ.get("VLLM_USE_RUST_FRONTEND", "0")
    )
    if rust not in {"", "0", "false", "False"}:
        raise ValueError(
            "this trusted CLI supports Python vLLM startup, not VLLM_USE_RUST_FRONTEND"
        )
    normalized = []
    if "VLLM_USE_RUST_FRONTEND" in selected:
        # The file takes precedence over an inherited enabled value. Do not
        # discard the explicit disable after validating it: native env readers
        # must observe the same disabled state that we accepted here.
        selected["VLLM_USE_RUST_FRONTEND"] = "0"
    elif "VLLM_USE_RUST_FRONTEND" in os.environ and rust != "0":
        os.environ["VLLM_USE_RUST_FRONTEND"] = "0"
        normalized.append("VLLM_USE_RUST_FRONTEND")
    os.environ.update(selected)
    return {
        "loaded_environment_keys": sorted(selected),
        "ignored_environment_keys": sorted(ignored),
        "normalized_environment_keys": normalized,
    }


def _native_parser():
    # Loading this module is cheap and does not import native libraries before
    # dotenv selection. Preserve this ordering for import-time native defaults.
    from vllm.entrypoints.launchers.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    return make_arg_parser(FlexibleArgumentParser(allow_abbrev=False))


def _override_parser(native, *, include_builder=False):
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Precedence: native defaults < service YAML < CLI overrides; native "
            "environment defaults < process environment < allowed dotenv values. "
            "MM/reasoning-only inputs affect identity only when their component "
            "is selected. dotenv defaults in the pinned version: "
            + ", ".join(
                f"{key}={value!r}"
                for key, value in ARTIFACT_ENVIRONMENT_DEFAULTS.items()
            )
            + ". VLLM_USE_RUST_FRONTEND may only be disabled (0); false/False/"
            "empty values are normalized to 0."
        ),
    )
    if include_builder:
        _add_builder_arguments(parser)
    group = parser.add_argument_group("Native artifact-affecting overrides")
    for action in native._actions:
        if action.dest in ARTIFACT_OVERRIDE_DESTINATIONS:
            cloned = copy.copy(action)
            cloned.help = action.help or "native artifact-dependent selection"
            group._add_action(cloned)
    return parser


def resolve_preparation_request(argv=None) -> PreparationRequest | None:
    """Resolve files and validate the strict native override subset.

    The original YAML/argv combination is passed on unchanged, retaining the
    native rules for dotted JSON, lists, booleans and positional model priority.
    Native cross-field validation remains in prepare_model_startup.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    bootstrap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    _add_builder_arguments(bootstrap)
    build, overrides = bootstrap.parse_known_args(argv)
    if overrides[:1] == ["--"]:
        overrides = overrides[1:]
    explicit = {item.split("=", 1)[0] for item in argv if item.startswith("--")}
    service = _selected_file(
        build.service_config,
        explicit="--service-config" in explicit,
        label="--service-config",
    )
    env_file = _selected_file(
        build.env_file, explicit="--env-file" in explicit, label="--env-file"
    )
    environment_metadata = load_environment_file(env_file)
    native = _native_parser()
    if any(item in {"--help", "--help=all", "-h"} for item in overrides):
        # Native FlexibleArgumentParser normally prints only group names. This
        # small subset always shows fields and defaults in one complete help.
        help_parser = _override_parser(native, include_builder=True)
        print(argparse.ArgumentParser.format_help(help_parser), end="")
        return None
    for name in ("demo", "source_tokenizer", "output"):
        if getattr(build, name) is None:
            raise ValueError(f"--{name.replace('_', '-')} is required")
    # The restricted parser rejects --config, source-tokenizer aliases, service
    # resource flags and selector plugins before the full YAML is interpreted.
    restricted = _override_parser(native)
    if any(item.split("=", 1)[0] == "--config" for item in overrides):
        # FlexibleArgumentParser expands --config before checking registered
        # actions, so reject it before that implicit file-reading operation.
        restricted.error("use --service-config; --config is not a CLI override")
    restricted.parse_args(overrides)
    service_argv = (
        ["--config", str(service)] if service is not None else []
    ) + overrides
    resolved = native.parse_args(service_argv)
    if getattr(resolved, "skip_tokenizer_init", False):
        # The trusted native-resolution marker bypasses cloud startup hooks;
        # retain their tokenizer requirement here instead of exporting a bundle
        # that enabled cloud obfuscation can never load.
        raise ValueError(
            "trusted CLI does not support --skip-tokenizer-init; "
            "enabled tokenizer obfuscation requires tokenizer initialization"
        )
    for field, supported in _UNSUPPORTED_SELECTORS.items():
        if getattr(resolved, field, supported) != supported:
            raise ValueError(
                f"trusted CLI does not support non-default --{field.replace('_', '-')}; "
                "custom implementation selection is not covered by artifact identity"
            )
    # Do not bypass the existing trusted export's parser-plugin rejection, even
    # if the plugin arrived in YAML rather than as a forbidden direct override.
    if (
        getattr(resolved, "reasoning_parser_plugin", None)
        or getattr(resolved, "tool_parser_plugin", None)
        or getattr(resolved.structured_outputs_config, "reasoning_parser_plugin", "")
    ):
        raise ValueError(
            "custom native parser plugins are not supported by trusted CLI"
        )
    native_only = []
    if service is not None:
        # Only key names are emitted. Full values (including service secrets)
        # never become a manifest, a log entry, or a cache identity.
        import yaml

        contents = yaml.safe_load(service.read_text()) or {}
        for key in contents:
            root = "--" + key.split(".", 1)[0].replace("_", "-")
            action = native._option_string_actions.get(root)
            if action is not None and action.dest not in ARTIFACT_OVERRIDE_DESTINATIONS:
                native_only.append(key)
    return PreparationRequest(
        demo=build.demo,
        source_tokenizer=build.source_tokenizer,
        output=build.output,
        service_argv=tuple(service_argv),
        metadata={
            "service_config": str(service) if service else None,
            "env_file": str(env_file) if env_file else None,
            "native_only_config_keys": sorted(native_only),
            "tokenizer_source": "--source-tokenizer overrides any YAML tokenizer path",
            **environment_metadata,
        },
    )


def main(argv=None) -> None:
    request = resolve_preparation_request(argv)
    if request is None:
        return
    from .scheme31_startup_catalog import prepare_model_startup

    path = prepare_model_startup(
        request.demo,
        request.source_tokenizer,
        request.output,
        request.service_argv,
        service_config=request.metadata.get("service_config"),
        env_file=request.metadata.get("env_file"),
    )
    print(
        json.dumps(
            {
                "status": "READY",
                "startup_manifest": str(path.resolve()),
                "model_directory": str(path.parent.resolve()),
                "trusted_online_root": str(
                    (request.demo / "tokenizer-build/trusted").resolve()
                ),
                "transfer": "manually copy the complete model directory",
                "configuration_sources": request.metadata,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`tokenizer_obfuscation` block of the native `--additional-config` argument.

Central parse point for the LWD scheme-3.1 tokenizer-obfuscation deployment
options, next to `resolve_lwd_config` for the `lwd_config` block. The block
travels as inline JSON or through a YAML file via `--config`:

    {"tokenizer_obfuscation": {"enabled": true,
                               "artifacts": "/path/to/startup.json",
                               "rebuild": "auto"}}

When the block is absent, a local model directory that carries the exported
deployment markers enables obfuscation automatically. Detection only reads
files next to the model; it never imports the optional `mixed_tokenizer`
package.
"""

import json
from pathlib import Path
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

OBFUSCATION_CONFIG_KEY = "tokenizer_obfuscation"
"""`--additional-config` block carrying the obfuscation deployment options."""

OBFUSCATION_REBUILD_MODES = frozenset({"auto", "never"})
"""Accepted values of `tokenizer_obfuscation.rebuild`."""

_OBFUSCATION_CONFIG_FIELDS = frozenset({"enabled", "artifacts", "rebuild"})
_DEPLOYMENT_FORMAT = "mixed-vllm-deployment-v1"
_MIXED_TOKENIZER_CLASS = "MixedVllmTokenizer"
_MIXED_INPUT_CONTRACT = "mixed-input-v1"


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _is_mixed_deployment(directory: Path) -> bool:
    """Recognize an exported obfuscated tokenizer from files on disk."""
    deployment = _read_json(directory / "deployment.json")
    if isinstance(deployment, dict) and deployment.get("format") == _DEPLOYMENT_FORMAT:
        return True
    tokenizer_config = _read_json(directory / "tokenizer_config.json")
    if isinstance(tokenizer_config, dict) and (
        tokenizer_config.get("tokenizer_class") == _MIXED_TOKENIZER_CLASS
        or tokenizer_config.get("input_contract") == _MIXED_INPUT_CONTRACT
    ):
        return True
    return any(directory.glob("startup-*.json"))


def _detect_obfuscation_directory(args: Any) -> Path | None:
    """Return the local model/tokenizer directory carrying mixed markers."""
    for raw in (getattr(args, "tokenizer", None), getattr(args, "model", None)):
        if not raw:
            continue
        root = Path(raw)
        if not root.is_dir():
            # A remote model id has no local files to inspect.
            continue
        for candidate in (root, root / "tokenizer"):
            if candidate.is_dir() and _is_mixed_deployment(candidate):
                return candidate
    return None


def _startup_manifests(detected: Path, args: Any) -> list[Path]:
    roots = [detected, detected.parent]
    for raw in (getattr(args, "tokenizer", None), getattr(args, "model", None)):
        if raw:
            candidate = Path(raw)
            if candidate.is_dir():
                roots.append(candidate)
    manifests: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        for manifest in sorted(root.glob("startup-*.json")):
            resolved = manifest.resolve()
            if resolved not in seen:
                seen.add(resolved)
                manifests.append(resolved)
    return manifests


def _missing_manifest_message(detected: Path) -> str:
    return (
        f"检测到混淆 tokenizer 目录：{detected}\n"
        "但没有找到 startup-*.json 启动清单。\n"
        "请先在可信侧执行：\n"
        "  python -m mixed_tokenizer.scheme31_prepare_startup \\\n"
        "    --demo <TRUSTED_DEMO> \\\n"
        "    --source-tokenizer <SOURCE_TOKENIZER> \\\n"
        "    --output <MODEL_ARTIFACT_ROOT> \\\n"
        "    --service-config <VLLM_CONFIG.yaml>\n"
        "然后把生成的模型目录完整复制到当前机器。\n"
        "如果当前机器就是可信侧，请确认 --output 指向的目录是否已经包含 "
        "startup-*.json。"
    )


def apply_obfuscation_additional_config(args: Any) -> None:
    """Lift the `tokenizer_obfuscation` block onto args.

    `enabled` defaults to the presence of `artifacts`. Fields set explicitly
    by a programmatic `EngineArgs` construction win over the block. Without a
    block, exported model directories are recognized from their files.
    """
    if getattr(args, "_tokenizer_obfuscation_preparing", False):
        # The trusted builder resolves the unmodified native configuration.
        return
    additional = getattr(args, "additional_config", None)
    block = (
        additional.get(OBFUSCATION_CONFIG_KEY) if isinstance(additional, dict) else None
    )
    if isinstance(additional, dict) and OBFUSCATION_CONFIG_KEY in additional:
        if not isinstance(block, dict):
            raise ValueError(
                f"additional-config '{OBFUSCATION_CONFIG_KEY}' must be a mapping"
            )
        _apply_explicit_block(args, block)
        return
    if getattr(args, "tokenizer_mode", None) == "mixed_bytes":
        # Legacy explicit deployments keep their warning path in the bridge.
        return
    if getattr(args, "tokenizer_obfuscation_artifacts", None):
        return
    detected = _detect_obfuscation_directory(args)
    if detected is None:
        return
    manifests = _startup_manifests(detected, args)
    if not manifests:
        raise ValueError(_missing_manifest_message(detected))
    args.enable_tokenizer_obfuscation = True
    args.tokenizer_obfuscation_rebuild = "auto"
    args.tokenizer_obfuscation_artifacts = str(manifests[0])
    if len(manifests) > 1:
        # The package-side startup hook selects by software identity or
        # rebuilds the manifest; native parsing stays import-free.
        args._tokenizer_obfuscation_candidates = [str(item) for item in manifests]
    logger.info(
        "[LWD] tokenizer_obfuscation auto-detected: model=%s manifests=%d",
        detected,
        len(manifests),
    )


def _apply_explicit_block(args: Any, block: dict[str, Any]) -> None:
    unknown = set(block) - _OBFUSCATION_CONFIG_FIELDS
    if unknown:
        raise ValueError(
            f"additional-config '{OBFUSCATION_CONFIG_KEY}' has unknown keys "
            f"{sorted(unknown)}; expected {sorted(_OBFUSCATION_CONFIG_FIELDS)}"
        )
    enabled = block.get("enabled")
    artifacts = block.get("artifacts")
    rebuild = block.get("rebuild")
    if enabled is not None and not isinstance(enabled, bool):
        raise ValueError(
            "additional-config 'tokenizer_obfuscation.enabled' must be a boolean"
        )
    if artifacts is not None and not isinstance(artifacts, str):
        raise ValueError(
            "additional-config 'tokenizer_obfuscation.artifacts' must be a "
            "manifest path"
        )
    if rebuild is not None and rebuild not in OBFUSCATION_REBUILD_MODES:
        raise ValueError(
            "additional-config 'tokenizer_obfuscation.rebuild' must be one of "
            f"{sorted(OBFUSCATION_REBUILD_MODES)}"
        )
    if enabled is False and artifacts:
        raise ValueError(
            "additional-config 'tokenizer_obfuscation.artifacts' cannot be set "
            "while obfuscation is disabled"
        )
    if enabled is True and not artifacts:
        raise ValueError(
            "additional-config 'tokenizer_obfuscation' requires 'artifacts' "
            "when enabled"
        )
    if getattr(args, "enable_tokenizer_obfuscation", None) is None:
        args.enable_tokenizer_obfuscation = (
            enabled if enabled is not None else artifacts is not None
        )
    if getattr(args, "tokenizer_obfuscation_artifacts", None) is None:
        args.tokenizer_obfuscation_artifacts = artifacts
    if getattr(args, "tokenizer_obfuscation_rebuild", None) is None:
        args.tokenizer_obfuscation_rebuild = rebuild or "auto"

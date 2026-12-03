"""Failure-only diagnostics for artifact-dependent startup configuration.

The normal startup path compares its existing small dependency projection.
Only a failed comparison imports this module and expands the differing leaves.
No original tokenizer, private mapping, schema, or full server configuration is
read to produce an explanation or a trusted-side reconstruction command.
"""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path

_MISSING = object()
_CAPABILITY_ASSETS = {
    "native_text": ("text_config",),
    "structured_outputs": ("admission_config",),
    "reasoning": ("reasoning_ids", "reasoning_contexts"),
    "multimodal": ("mm_manifest",),
    "control_queries": ("control_queries",),
}


def _different_leaves(expected, actual, path):
    """Yield deterministic leaf differences, retaining absent versus null."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual)):
            yield from _different_leaves(
                expected.get(key, _MISSING),
                actual.get(key, _MISSING),
                f"{path}.{key}",
            )
    elif expected != actual:
        # A newly enabled component is expanded into its actual leaf options,
        # rather than reporting only `reasoning: null -> {...}`.
        if isinstance(expected, dict) or isinstance(actual, dict):
            left = expected if isinstance(expected, dict) else {}
            right = actual if isinstance(actual, dict) else {}
            for key in sorted(set(left) | set(right)):
                yield from _different_leaves(
                    left.get(key, _MISSING),
                    right.get(key, _MISSING),
                    f"{path}.{key}",
                )
            if left or right:
                return
        yield path, expected, actual


def _safe_value(value, field):
    if isinstance(value, dict):
        return {key: _safe_value(item, f"{field}.{key}") for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [
            _safe_value(item, f"{field}[{index}]") for index, item in enumerate(value)
        ]
    if isinstance(value, str):
        # Default parser kwargs can contain caller-defined free text. Preserve
        # useful enum/version/checksum values, but never echo arbitrary text.
        visible = (
            (
                field
                in {
                    "effective_config.reasoning.parser",
                    "effective_config.grammar.backend",
                    "effective_config.multimodal.dtype",
                    "effective_config.reasoning.native_tokenizer_mode",
                    "effective_config.multimodal.native_tokenizer_mode",
                }
                or field.endswith("sha256")
                or ".custom_control_sha256." in field
                or ".software.dependencies." in field
                or field.endswith(".format")
            )
            and ".default_parser_kwargs." not in field
            and ".processor_options." not in field
        )
        if not visible:
            digest = hashlib.sha256(value.encode()).hexdigest()
            return f"<string sha256={digest}, chars={len(value)}>"
    return value


def _visible_value(value, field):
    if value is _MISSING:
        return "<absent>"
    return json.dumps(_safe_value(value, field), ensure_ascii=False, sort_keys=True)


def _asset_names(field, manifest):
    parts = field.split(".")
    section = parts[1] if len(parts) > 1 else ""
    if parts[0] == "capabilities":
        return _CAPABILITY_ASSETS.get(section, ())
    if parts[0] == "reasoning_ids":
        return ("reasoning_ids",)
    if section == "grammar":
        return ("admission_config",)
    if section == "reasoning":
        if ".custom_control_sha256." in field:
            return ("reasoning_ids",)
        if ".default_parser_kwargs" in field:
            return ("reasoning_contexts",)
        if ".parser_entry." in field or field.endswith(".budget_config_present"):
            return ("reasoning_ids",)
        return ("reasoning_ids", "reasoning_contexts")
    if section == "multimodal":
        if field.endswith(".native_tokenizer_mode"):
            return ("mm_manifest", "control_queries")
        return ("mm_manifest",)
    if section == "vocab_size" or field == "binding.model_vocab_size":
        return ("tokenizer",)
    if section == "software":
        # The selected interpreters can affect every artifact in this manifest.
        return tuple(
            sorted(
                k
                for k in manifest.get("assets", {})
                if k
                not in {
                    "default_context_id",
                    "admission_store",
                }
            )
        )
    return ()


def _asset_description(field, manifest):
    manifest_path = Path(manifest.get("_manifest_path", "<STARTUP_MANIFEST>"))
    root = manifest_path.parent
    assets = manifest.get("assets", {})
    descriptions = []
    for name in _asset_names(field, manifest):
        relative = assets.get(name)
        if relative is None:
            descriptions.append(f"{name}=<not generated>")
        else:
            descriptions.append(
                f"{name}={json.dumps(str(root / relative), ensure_ascii=False)}"
            )
    if not descriptions:
        descriptions.append(
            f"startup_manifest={json.dumps(str(manifest_path), ensure_ascii=False)}"
        )
    return "; ".join(descriptions)


def _source_option(field):
    """Translate common projection names back to deployment input names."""
    exact = {
        "effective_config.grammar.disable_any_whitespace": "--structured-outputs-config.disable_any_whitespace",
        "effective_config.grammar.compiler_options.cache_limit_bytes": "VLLM_XGRAMMAR_CACHE_MB (env-file; MiB)",
        "effective_config.grammar.max_recursion_depth": "XGRAMMAR_MAX_RECURSION_DEPTH (env-file)",
        "effective_config.grammar.serialization_version": "pinned XGrammar version/serialization format",
        "effective_config.multimodal.dtype": "--dtype",
        "effective_config.multimodal.max_model_len": "--max-model-len",
        "effective_config.multimodal.model_config_sha256": "--model / --revision / --hf-config-path / --hf-overrides",
        "effective_config.reasoning.parser": "--reasoning-parser / --reasoning-config / --structured-outputs-config",
        "effective_config.reasoning.native_tokenizer_mode": "--tokenizer-mode",
        "effective_config.multimodal.native_tokenizer_mode": "--tokenizer-mode",
        "effective_config.vocab_size": "model/tokenizer vocabulary assets",
    }
    if field in exact:
        return exact[field]
    prefix = "effective_config.multimodal.processor_options."
    if field.startswith(prefix):
        key = field[len(prefix) :].split(".")[0]
        # These names are checked against the pinned vLLM CLI. Derived fields
        # must identify their native inputs, not invent a snake-case flag.
        native = {
            "language_model_only": "--language-model-only",
            "limit_per_prompt": "--limit-mm-per-prompt",
            "enable_mm_embeds": "--enable-mm-embeds (also EC/KV consumer role)",
            "interleave_mm_strings": "--interleave-mm-strings",
            "mm_processor_kwargs": "--mm-processor-kwargs / --mm-processor-device",
            "media_io_kwargs": "--media-io-kwargs",
            "mm_device_do_normalize": "--mm-device-do-normalize",
            "mm_hasher_algorithm": "--mm-hasher-algorithm",
            "video_pruning": "--video-pruning-method / --video-pruning-rate",
            "allow_missing_mm_embeddings": "--ec-transfer-config / --kv-transfer-config (consumer role)",
        }
        return native.get(key, "resolved native multimodal configuration")
    prefix = "effective_config.reasoning.default_parser_kwargs"
    if field.startswith(prefix):
        return "--default-chat-template-kwargs"
    prefix = "effective_config.reasoning.custom_control_sha256."
    if field.startswith(prefix):
        return "--reasoning-config." + field[len(prefix) :] + " (SHA-256 only)"
    if field.startswith("reasoning_ids."):
        return "--reasoning-config / --reasoning-parser"
    if field.startswith("effective_config.software."):
        return "trusted/cloud artifact producer and interpreter versions"
    return "effective native configuration"


def trusted_rebuild_command(differences=()):
    """Return a shell-quoted template; cloud paths are not trusted-side paths.

    A cloud manifest deliberately does not contain source tokenizer or private
    mapping locations. Placeholders are therefore explicit. The operator must
    materialize the effective cloud artifact settings in the two trusted files;
    safe, directly reversible differing options are appended for convenience.
    """
    argv = [
        "python",
        "-m",
        "mixed_tokenizer.scheme31_prepare_startup",
        "--demo",
        "<TRUSTED_DEMO>",
        "--source-tokenizer",
        "<SOURCE_TOKENIZER>",
        "--output",
        "<MODEL_ARTIFACT_ROOT>",
        "--service-config",
        "<CURRENT_VLLM_CONFIG.yaml>",
        "--env-file",
        "<CURRENT_ENV_FILE>",
    ]
    for field, _expected, actual in differences:
        if field == "effective_config.multimodal.max_model_len" and type(actual) is int:
            argv.extend(("--max-model-len", str(actual)))
        elif (
            field == "effective_config.multimodal.dtype"
            and isinstance(actual, str)
            and actual in {"torch.float16", "torch.bfloat16", "torch.float32"}
        ):
            argv.extend(("--dtype", actual.removeprefix("torch.")))
    return shlex.join(argv)


def reject_configuration_mismatch(
    manifest,
    expected,
    actual,
    *,
    logger,
    section="effective_config",
    reason=None,
    during_request=False,
):
    """Log an actionable artifact/leaf mismatch and terminate startup.

    Only the already-computed artifact projection is traversed. Paths are
    reported for diagnosis; neither private input paths nor arbitrary service
    environment values are fetched or embedded in the rebuild command.
    """
    differences = list(_different_leaves(expected, actual, section))
    if not differences:
        raise ValueError("configuration rejection requires a differing field")
    message = [
        "SCHEME31_STARTUP_CONFIGURATION_MISMATCH: "
        "tokenizer-obfuscation effective configuration mismatch; "
        + (
            "请求所选后端与混淆制品不一致，本次制品加载已拒绝。"
            if during_request
            else "启动配置与混淆制品不一致，服务启动已终止。"
        ),
        "清单: "
        + json.dumps(
            manifest.get("_manifest_path", "<STARTUP_MANIFEST>"), ensure_ascii=False
        ),
    ]
    if reason:
        message.append(reason)
    if differences and all(
        field.startswith("effective_config.software")
        for field, _production, _current in differences
    ):
        message.append(
            "差异类型: 解释器版本或源码变化（非服务参数）。可信侧存在 "
            "producer.json 且 rebuild=auto 时会自动重制启动清单；云侧/边侧"
            "不写文件，只能回到可信侧重制。"
        )
    for field, production, current in differences:
        message.append(
            f"- 配置: {field} ({_source_option(field)}); "
            f"制品: {_asset_description(field, manifest)}; "
            f"生产值: {_visible_value(production, field)}; "
            f"当前启动值: {_visible_value(current, field)}"
        )
    message.extend(
        (
            "处理: 回到边侧可信域，按当前云侧实际生效配置重制混淆制品；"
            "手工复制完整模型制品目录，并将 tokenizer_obfuscation 块"
            "（--additional-config，旧线旗标 --tokenizer-obfuscation-artifacts）"
            "替换为新生成清单后重启。",
            "重制命令模板（先替换全部 <...> 路径；将云侧 CLI 覆盖项合入可信侧配置文件，"
            "将影响制品的环境变量同步到环境文件；模型/原 tokenizer 路径改为可信侧路径；"
            "不要在云侧执行）:",
            trusted_rebuild_command(differences),
        )
    )
    text = "\n".join(message)
    logger.error("%s", text)
    raise ValueError(text)

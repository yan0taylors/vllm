# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gate tests for the tokenizer-obfuscation startup bridge.

Regression scope: capability flags (reasoning/tool parsers, structured
output options) must stay on the native path so hosts without the optional
mixed_tokenizer package can start a native service with --reasoning-parser.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm.config.lwd.tokenizer_obfuscation import (
    apply_obfuscation_additional_config,
)
from vllm.tokenizers.lwd_tokenizer_obfuscation import (
    needs_obfuscation_hook,
    run_obfuscation_hook,
)

BRIDGE_IMPORT = "vllm.tokenizers.lwd_tokenizer_obfuscation.import_module"


@pytest.mark.parametrize(
    "field,value",
    [
        ("reasoning_parser", "deepseek_r1"),
        ("reasoning_parser_plugin", "/plugin/reasoning.py"),
        ("enable_auto_tool_choice", True),
        ("tool_call_parser", "hermes"),
        ("tool_parser_plugin", "/plugin/tools.py"),
        ("tool_strict_level", "strict"),
        ("structured_outputs_config", {"backend": "xgrammar"}),
        ("structured_outputs_config", {"reasoning_parser": "deepseek_r1"}),
        ("structured_outputs_config", {"reasoning_parser_plugin": "/p.py"}),
        ("structured_outputs_config", {"enable_in_reasoning": True}),
        ("structured_outputs_config", {"disable_any_whitespace": True}),
        ("structured_outputs_config", {"disable_additional_properties": True}),
        ("reasoning_config", {"reasoning_parser": "deepseek_r1"}),
        ("reasoning_config", {"reasoning_start_str": "<think>"}),
        ("reasoning_config", {"reasoning_end_str": "</think>"}),
    ],
)
def test_capability_flags_stay_native(field: str, value) -> None:
    args = SimpleNamespace(**{field: value})
    assert needs_obfuscation_hook(args) is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("enable_tokenizer_obfuscation", True),
        ("tokenizer_obfuscation_artifacts", "/artifacts/startup.json"),
        ("tokenizer_mode", "mixed_bytes"),
    ],
)
def test_explicit_markers_load_bridge(field: str, value) -> None:
    args = SimpleNamespace(**{field: value})
    assert needs_obfuscation_hook(args) is True


def test_marker_wins_over_capability_flags() -> None:
    args = SimpleNamespace(
        reasoning_parser="deepseek_r1",
        tokenizer_obfuscation_artifacts="/artifacts/startup.json",
    )
    assert needs_obfuscation_hook(args) is True


def test_preparing_marker_suppresses_bridge() -> None:
    args = SimpleNamespace(
        _tokenizer_obfuscation_preparing=True,
        enable_tokenizer_obfuscation=True,
        tokenizer_obfuscation_artifacts="/artifacts/startup.json",
        tokenizer_mode="mixed_bytes",
    )
    assert needs_obfuscation_hook(args) is False


def test_capability_flags_do_not_import_bridge() -> None:
    args = SimpleNamespace(reasoning_parser="deepseek_r1")
    with patch(BRIDGE_IMPORT) as import_module:
        run_obfuscation_hook("configure_server_args", args)
    import_module.assert_not_called()


def test_marker_routes_into_bridge_package() -> None:
    args = SimpleNamespace(tokenizer_mode="mixed_bytes")
    with patch(BRIDGE_IMPORT) as import_module:
        run_obfuscation_hook("configure_server_args", args)
    import_module.assert_called_once_with("mixed_tokenizer.scheme31_startup")


def _config_args(**overrides) -> SimpleNamespace:
    values = {
        "additional_config": None,
        "enable_tokenizer_obfuscation": None,
        "tokenizer_obfuscation_artifacts": None,
        "tokenizer_obfuscation_rebuild": None,
        "tokenizer_mode": "auto",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _mixed_model(tmp_path: Path, manifests: int = 1) -> tuple[Path, list[Path]]:
    model = tmp_path / "model"
    model.mkdir()
    (model / "deployment.json").write_text(
        json.dumps({"format": "mixed-vllm-deployment-v1"})
    )
    paths = []
    for index in range(manifests):
        path = model / f"startup-{index}.json"
        path.write_text(
            json.dumps(
                {"effective_config": {"software": {"dependencies": {"vllm": "0.30.0"}}}}
            )
        )
        paths.append(path.resolve())
    return model, paths


def test_native_model_directory_stays_native(tmp_path: Path) -> None:
    model = tmp_path / "native"
    model.mkdir()
    (model / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "Qwen2Tokenizer"})
    )
    args = _config_args(model=str(model))
    apply_obfuscation_additional_config(args)
    assert args.enable_tokenizer_obfuscation is None
    assert args.tokenizer_obfuscation_artifacts is None


def test_exported_model_directory_enables_obfuscation(tmp_path: Path) -> None:
    model, manifests = _mixed_model(tmp_path)
    args = _config_args(model=str(model))
    apply_obfuscation_additional_config(args)
    assert args.enable_tokenizer_obfuscation is True
    assert args.tokenizer_obfuscation_rebuild == "auto"
    assert args.tokenizer_obfuscation_artifacts == str(manifests[0])


def test_multiple_startup_manifests_are_deferred_to_identity_selection(
    tmp_path: Path,
) -> None:
    model, manifests = _mixed_model(tmp_path, manifests=2)
    args = _config_args(model=str(model))
    apply_obfuscation_additional_config(args)
    assert args.enable_tokenizer_obfuscation is True
    assert args._tokenizer_obfuscation_candidates == [str(item) for item in manifests]


def test_missing_startup_manifest_names_the_builder_command(tmp_path: Path) -> None:
    model, _ = _mixed_model(tmp_path, manifests=0)
    args = _config_args(model=str(model))
    with pytest.raises(ValueError, match="scheme31_prepare_startup"):
        apply_obfuscation_additional_config(args)


def test_explicit_disable_wins_over_directory_markers(tmp_path: Path) -> None:
    model, _ = _mixed_model(tmp_path)
    args = _config_args(
        model=str(model),
        additional_config={"tokenizer_obfuscation": {"enabled": False}},
    )
    apply_obfuscation_additional_config(args)
    assert args.enable_tokenizer_obfuscation is False
    assert args.tokenizer_obfuscation_artifacts is None


def test_remote_model_id_is_not_probed() -> None:
    args = _config_args(model="Qwen/Qwen3.6-27B")
    apply_obfuscation_additional_config(args)
    assert args.enable_tokenizer_obfuscation is None


def test_trusted_preparation_skips_detection(tmp_path: Path) -> None:
    model, _ = _mixed_model(tmp_path)
    args = _config_args(model=str(model), _tokenizer_obfuscation_preparing=True)
    apply_obfuscation_additional_config(args)
    assert args.enable_tokenizer_obfuscation is None


def test_rebuild_policy_is_parsed_and_validated() -> None:
    args = _config_args(
        additional_config={
            "tokenizer_obfuscation": {
                "artifacts": "/models/startup-a.json",
                "rebuild": "never",
            }
        }
    )
    apply_obfuscation_additional_config(args)
    assert args.enable_tokenizer_obfuscation is True
    assert args.tokenizer_obfuscation_rebuild == "never"

    invalid = _config_args(
        additional_config={
            "tokenizer_obfuscation": {
                "artifacts": "/models/startup-a.json",
                "rebuild": "sometimes",
            }
        }
    )
    with pytest.raises(ValueError, match="rebuild"):
        apply_obfuscation_additional_config(invalid)

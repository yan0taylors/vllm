"""Validate trusted preparation and native cloud binding without model forward.

Each scenario manually copies its bundle to a different root. The cloud model
directory contains config metadata only, so binding cannot accidentally read the
trusted tokenizer or media processor. This is configuration integration evidence,
not a model, throughput, or cross-machine transport benchmark.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import traceback
from contextlib import contextmanager
from pathlib import Path

from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.scheme31_prepare_startup import (
    parse_native_service_args,
    prepare_startup,
)


@contextmanager
def clean_deployment_environment():
    """Run each deployment with a fresh set of process-wide binding variables."""
    saved = {
        key: value for key, value in os.environ.items() if key.startswith("MIXED_")
    }
    for key in saved:
        os.environ.pop(key)
    try:
        yield
    finally:
        for key in list(os.environ):
            if key.startswith("MIXED_"):
                os.environ.pop(key)
        os.environ.update(saved)


def reasoning_state(config):
    value = config.reasoning_config
    return {
        "present": value is not None,
        "enabled": bool(value is not None and value.enabled),
        "start_ids": None if value is None else value.reasoning_start_token_ids,
        "end_ids": None if value is None else value.reasoning_end_token_ids,
        "natural_end_ids": (
            None if value is None else value.natural_reasoning_end_token_ids
        ),
    }


def cloud_config(argv, manifest, *, enable=None):
    """Use the real vLLM parser and lifecycle hooks, without trusted bypass."""
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.launchers.cli_args import make_arg_parser
    from vllm.usage.usage_lib import UsageContext
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    from mixed_tokenizer.scheme31_startup import (
        obfuscation_config_block_supported,
        obfuscation_service_arguments,
    )

    # The release block form has no tri-state switch; explicit-false together
    # with a bound manifest only existed on the legacy CLI flags, which forced
    # enablement back on. The equivalent release deployment drops the switch.
    if enable is False and obfuscation_config_block_supported():
        enable = None
    options = [*argv, *obfuscation_service_arguments(manifest, enabled=enable)]
    namespace = make_arg_parser(FlexibleArgumentParser()).parse_args(options)
    engine_args = AsyncEngineArgs.from_cli_args(namespace)
    config = engine_args.create_engine_config(UsageContext.OPENAI_API_SERVER)
    return namespace, engine_args, config


def copy_model_metadata(source, destination):
    destination.mkdir(parents=True)
    for name in ("config.json", "generation_config.json"):
        if (source / name).exists():
            shutil.copy2(source / name, destination / name)


def _replace(argv, key, value):
    result = list(argv)
    result[result.index(key) + 1] = str(value)
    return result


def validate(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    common = [
        "--dtype",
        "float32",
        "--max-model-len",
        "512",
        "--max-num-batched-tokens",
        "512",
        "--enforce-eager",
        "--distributed-executor-backend",
        "uni",
        "--no-async-scheduling",
    ]
    text = [
        "--model",
        str(args.text_model),
        "--max-num-seqs",
        "4",
        "--language-model-only",
        *common,
    ]
    mm = [
        "--model",
        str(args.mm_model),
        "--max-num-seqs",
        "2",
        *common,
        "--enable-mm-embeds",
        "--limit-mm-per-prompt",
        '{"image":1,"video":1}',
        "--mm-processor-cache-gb",
        "0",
        "--mamba-cache-mode",
        "none",
        "--no-enable-prefix-caching",
        "--reasoning-parser",
        "qwen3",
        "--structured-outputs-config",
        '{"backend":"xgrammar"}',
    ]
    scenarios = {
        "plain": (text, True),
        "reasoner": (
            [
                *text,
                "--reasoning-parser",
                "qwen3",
                "--default-chat-template-kwargs",
                '{"enable_thinking":false}',
                "--structured-outputs-config",
                '{"backend":"xgrammar"}',
            ],
            None,
        ),
        "structured_reasoner_only": (
            [
                *text,
                "--structured-outputs-config",
                '{"backend":"xgrammar","reasoning_parser":"qwen3"}',
            ],
            None,
        ),
        "reasoning_control_strings_only": (
            [
                *text,
                "--reasoning-config",
                '{"reasoning_start_str":"<think>","reasoning_end_str":"</think>Answer:"}',
            ],
            False,
        ),
        "reasoner_custom_forced_end": (
            [
                *text,
                "--reasoning-parser",
                "qwen3",
                "--reasoning-config",
                '{"reasoning_end_str":"</think>Answer:"}',
            ],
            None,
        ),
        "incomplete_reasoning_control_stays_disabled": (
            [*text, "--reasoning-config", '{"reasoning_start_str":"<think>"}'],
            None,
        ),
        "tools_auto_backend": (
            [
                *text,
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "hermes",
            ],
            False,
        ),
        "multimodal": (mm, None),
    }
    records = []
    prepared = {}
    for name, (argv, enable) in scenarios.items():
        record = {"name": name, "status": "FAIL", "native_argv": argv}
        try:
            with clean_deployment_environment():
                trusted = output / name / "trusted-bundle"
                manifest = prepare_startup(
                    args.demo, args.source_tokenizer, trusted, argv
                )
                _, native = parse_native_service_args(argv, args.source_tokenizer)
                cloud = output / name / "cloud-bundle"
                shutil.copytree(trusted, cloud)
                model_source = Path(argv[argv.index("--model") + 1])
                cloud_model = output / name / "cloud-model"
                copy_model_metadata(model_source, cloud_model)
                cloud_argv = _replace(argv, "--model", cloud_model)
                ns, engine, mixed = cloud_config(
                    cloud_argv, cloud / manifest.name, enable=enable
                )
                assert engine.enable_tokenizer_obfuscation is True
                assert mixed.model_config.tokenizer_mode == "mixed_bytes"
                assert Path(mixed.model_config.tokenizer).is_relative_to(cloud)
                native_reasoning = reasoning_state(native)
                mixed_reasoning = reasoning_state(mixed)
                assert native_reasoning == mixed_reasoning, (
                    native_reasoning,
                    mixed_reasoning,
                )
                record.update(
                    native_reasoning=native_reasoning,
                    cloud_reasoning=mixed_reasoning,
                    cloud_backend=mixed.structured_outputs_config.backend,
                    cloud_auto_tools=ns.enable_auto_tool_choice,
                    cloud_tool_parser=ns.tool_call_parser,
                )
                if name == "plain":
                    assert "MIXED_SCHEME31_REGISTRY" not in os.environ
                    assert "admission_config" not in load_json(manifest)["assets"]
                    record["grammar_assets_loaded"] = False
                if name == "tools_auto_backend":
                    assert mixed.structured_outputs_config.backend == "xgrammar"
                    assert (
                        not ns.enable_auto_tool_choice and ns.tool_call_parser is None
                    )
                if name == "multimodal":
                    from vllm.multimodal import MULTIMODAL_REGISTRY
                    from vllm.tokenizers import cached_tokenizer_from_config

                    tokenizer = cached_tokenizer_from_config(mixed.model_config)
                    processor = MULTIMODAL_REGISTRY.create_processor(
                        mixed.model_config, tokenizer=tokenizer
                    )
                    assert type(processor).__name__ == "_ProcessedProcessor"
                    dummy = processor.get_dummy_mm_inputs({"image": 1})
                    assert len(dummy["mm_placeholders"]["image"]) == 1
                    record["mm_processor_class"] = type(processor).__name__
                    record["image_dummy_prompt_tokens"] = len(dummy["prompt_token_ids"])
                prepared[name] = (cloud_argv, cloud / manifest.name)
                record["status"] = "PASS"
        except Exception as error:  # noqa: BLE001 - record every integration failure
            record["error"] = f"{type(error).__name__}: {error}"
            record["traceback"] = traceback.format_exc()
        records.append(record)
        (output / "results.json").write_bytes(canonical_json({"records": records}))

    negatives = (
        ("reject_changed_mm_maxlen", "multimodal", "--max-model-len", "256"),
        (
            "reject_changed_mm_limit",
            "multimodal",
            "--limit-mm-per-prompt",
            '{"image":2,"video":1}',
        ),
        (
            "reject_changed_whitespace",
            "reasoner",
            "--structured-outputs-config",
            '{"backend":"xgrammar","disable_any_whitespace":true}',
        ),
    )
    # Ordinary tokenizer/text artifacts have no sequence-budget, scheduler or
    # sampling dependency. These changes must reuse the exact same copied
    # manifest, rather than merely succeeding after rebuilding another bundle.
    reuses = (
        ("reuse_plain_changed_maxlen", "--max-model-len", "256"),
        ("reuse_plain_changed_max_num_seqs", "--max-num-seqs", "2"),
        ("reuse_plain_changed_batch_budget", "--max-num-batched-tokens", "256"),
        ("reuse_plain_changed_async_scheduling", "async", None),
        (
            "reuse_plain_changed_generation_sampling",
            "--override-generation-config",
            '{"temperature":0.3,"max_new_tokens":73}',
        ),
    )
    for name, option, value in reuses:
        record = {"name": name, "status": "FAIL"}
        if "plain" not in prepared:
            record["error"] = "plain deployment did not bind"
        else:
            argv, manifest = prepared["plain"]
            changed = list(argv)
            if option == "async":
                changed.remove("--no-async-scheduling")
                changed.append("--async-scheduling")
            elif option in changed:
                changed = _replace(changed, option, value)
            else:
                changed.extend((option, value))
            try:
                with clean_deployment_environment():
                    _, engine, _ = cloud_config(changed, manifest, enable=True)
                    assert Path(engine._tokenizer_obfuscation_manifest_path) == manifest
                    assert "MIXED_SCHEME31_REGISTRY" not in os.environ
                record.update(status="PASS", reused_manifest=str(manifest))
            except Exception as error:  # noqa: BLE001 - record every integration failure
                record["error"] = f"{type(error).__name__}: {error}"
                record["traceback"] = traceback.format_exc()
        records.append(record)
    for name, base, option, value in negatives:
        record = {"name": name, "status": "FAIL"}
        if base not in prepared:
            record["error"] = "positive deployment did not bind"
        else:
            argv, manifest = prepared[base]
            try:
                with clean_deployment_environment():
                    cloud_config(_replace(argv, option, value), manifest, enable=True)
            except ValueError as error:
                if "mismatch" in str(error) or "differs" in str(error):
                    record.update(status="PASS", rejection=str(error))
                else:
                    record["error"] = str(error)
            except Exception as error:  # noqa: BLE001 - record every integration failure
                record["error"] = f"{type(error).__name__}: {error}"
            else:
                record["error"] = "changed deployment unexpectedly accepted"
        records.append(record)
    result = {
        "scope": "native configuration binding; no model weights or forward pass",
        "records": records,
        "passed": sum(item["status"] == "PASS" for item in records),
        "total": len(records),
    }
    (output / "results.json").write_bytes(canonical_json(result))
    print(
        json.dumps(
            {
                "output": str(output),
                "passed": result["passed"],
                "total": result["total"],
            },
            indent=2,
        )
    )
    return result["passed"] == result["total"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("demo", "source-tokenizer", "text-model", "mm-model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if validate(args) else 1)


if __name__ == "__main__":
    main()

"""Exercise the trusted CLI and real native startup configuration boundary.

This runs real artifact generation and native configuration construction in
separate processes, so environment defaults cannot leak between scenarios. It
does not load model weights, run a sampler, or measure deployment performance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.scheme31_startup import obfuscation_service_arguments

REPO = Path(__file__).resolve().parents[1]
PROBE = r'''
import json, sys
from pathlib import Path
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.launchers.cli_args import make_arg_parser
from vllm.usage.usage_lib import UsageContext
from vllm.utils.argparse_utils import FlexibleArgumentParser
request = json.loads(sys.argv[1])
try:
    ns = make_arg_parser(FlexibleArgumentParser()).parse_args(request["argv"])
    args = AsyncEngineArgs.from_cli_args(ns)
    config = args.create_engine_config(UsageContext.OPENAI_API_SERVER)
    result = {"status": "READY", "tokenizer_mode": config.model_config.tokenizer_mode}
except ValueError as error:
    result = {"status": "REJECTED", "message": str(error)}
Path(request["result"]).write_text(json.dumps(result, ensure_ascii=False, indent=2))
'''


def ready_output(log: str) -> dict:
    """Native logs may precede the builder's final standalone JSON object."""
    for position, character in enumerate(log):
        if character == "{":
            try:
                value = json.loads(log[position:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and value.get("status") == "READY":
                return value
    raise AssertionError("trusted CLI did not produce a READY record")


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config_file, environment_file = output / "vllm.yaml", output / ".env"
    config = {
        "model": str(args.native_model.resolve()),
        "dtype": "float32",
        "max-model-len": 512,
        "max-num-batched-tokens": 512,
        "max-num-seqs": 4,
        "language-model-only": True,
        "enforce-eager": True,
        "distributed-executor-backend": "uni",
        "async-scheduling": False,
    }
    config_file.write_text(yaml.safe_dump(config, sort_keys=False))
    environment_file.write_text(
        "VLLM_XGRAMMAR_CACHE_MB=96\nUNRELATED_SECRET=TEST_SENTINEL_DO_NOT_LOG\n"
    )
    command = [
        sys.executable, "-B", str(REPO / "scripts/prepare_scheme31_startup.py"),
        "--demo", str(args.demo.resolve()),
        "--source-tokenizer", str(args.source_dir.resolve()),
        "--output", str(output / "catalog"),
    ]
    records = []

    def record(name, **details):
        records.append({"name": name, "status": "PASS", **details})
        (output / "results.json").write_bytes(canonical_json({"records": records}))

    def prepare(name, overrides=(), *, defaults=False):
        argv = command + ([] if defaults else [
            "--service-config", str(config_file), "--env-file", str(environment_file)
        ]) + list(overrides)
        # A conflicting inherited value verifies dotenv override precedence.
        env = dict(os.environ, VLLM_XGRAMMAR_CACHE_MB="32")
        completed = subprocess.run(
            argv, cwd=output, env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120,
        )
        (output / f"{name}.log").write_text(completed.stdout)
        assert completed.returncode == 0, f"{name}: see recorded CLI log"
        assert "TEST_SENTINEL_DO_NOT_LOG" not in completed.stdout
        result = ready_output(completed.stdout)
        return Path(result["startup_manifest"]), result

    def cloud(name, manifest, cache_mb, *, rejection=False):
        request = {
            "argv": [
                "--config", str(config_file),
                "--structured-outputs-config", '{"backend":"xgrammar"}',
                *obfuscation_service_arguments(manifest),
            ],
            "result": str(output / f"{name}.json"),
        }
        completed = subprocess.run(
            [sys.executable, "-B", "-c", PROBE, json.dumps(request)],
            cwd=output, env=dict(os.environ, VLLM_XGRAMMAR_CACHE_MB=str(cache_mb)),
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120,
        )
        (output / f"{name}.log").write_text(completed.stdout)
        assert completed.returncode == 0, f"{name}: see recorded cloud log"
        result = load_json(Path(request["result"]))
        if rejection:
            assert result["status"] == "REJECTED", result
            text = result["message"]
            for expected in (
                "SCHEME31_STARTUP_CONFIGURATION_MISMATCH",
                "grammar.compiler_options.cache_limit_bytes",
                "VLLM_XGRAMMAR_CACHE_MB", "admission_config=",
                "prepare_scheme31_startup.py", "--service-config", "--env-file",
                "边侧可信域", "重制", "生产值", "当前启动值",
            ):
                assert expected in text, expected
            record(name, diagnostic_file=Path(request["result"]).name)
        else:
            assert result == {"status": "READY", "tokenizer_mode": "mixed_bytes"}
            record(name)

    plain, result = prepare("plain_explicit_files")
    assert result["configuration_sources"]["loaded_environment_keys"] == [
        "VLLM_XGRAMMAR_CACHE_MB"
    ]
    assert result["configuration_sources"]["ignored_environment_keys"] == [
        "UNRELATED_SECRET"
    ]
    assert "admission_config" not in load_json(plain)["assets"]
    record("plain_explicit_files", grammar_assets=False)
    default, _ = prepare("default_files_reuse", defaults=True)
    assert default == plain
    record("default_files_reuse")
    changed, _ = prepare("plain_context_override_reuse", ["--max-model-len", "256"])
    assert changed == plain
    record("plain_context_override_reuse")
    config["port"] = 9123
    config_file.write_text(yaml.safe_dump(config, sort_keys=False))
    changed, _ = prepare("yaml_native_resource_reuse")
    assert changed == plain
    record("yaml_native_resource_reuse")
    rejected = subprocess.run(
        command + ["--port", "9001"], cwd=output,
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60,
    )
    (output / "reject_unrelated_cli.log").write_text(rejected.stdout)
    assert rejected.returncode != 0 and "unrecognized arguments" in rejected.stdout
    record("reject_unrelated_cli")
    grammar_options = ["--structured-outputs-config", '{"backend":"xgrammar"}']
    first, _ = prepare("grammar_env96", grammar_options)
    assert first != plain
    settings = load_json(first)["effective_config"]["grammar"]["compiler_options"]
    assert settings["cache_limit_bytes"] == 96 * 1024 * 1024
    record("grammar_env96", environment_precedence_verified=True)
    cloud("cloud_original_config_ready", first, 96)
    cloud("cloud_changed_cache_rejected", first, 192, rejection=True)
    environment_file.write_text("VLLM_XGRAMMAR_CACHE_MB=192\n")
    rebuilt, _ = prepare("rebuild_env192", grammar_options)
    assert rebuilt != first
    assert load_json(first)["assets"]["tokenizer"] == load_json(rebuilt)["assets"]["tokenizer"]
    record("rebuild_env192", shared_tokenizer=True)
    cloud("cloud_rebuilt_config_ready", rebuilt, 192)
    assert len(list((output / "catalog").glob("models/*/tokenizers/*/mixed_tokenizer.json"))) == 1
    report = {
        "status": "PASS", "records": records,
        "real_native_config": True, "real_artifact_build": True,
        "real_model_forward": False, "automatic_cross_host_transfer": False,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (output / "results.json").write_bytes(canonical_json(report))
    print(json.dumps({"status": "PASS", "cases": len(records), "output": str(output)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--native-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

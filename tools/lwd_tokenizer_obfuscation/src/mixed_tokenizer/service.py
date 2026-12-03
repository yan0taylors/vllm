"""Offline startup bundle and native vLLM service launcher for T02."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from .codec import canonical_json, load_json, require_keys
from .deployment import build_tokenizer_deployment, file_digest, verify_deployment
from .scheme31_runtime import REGISTRY_ENV, Scheme31Registry
from .tiny_model import verify_tiny_model


def build_service_bundle(model: Path, artifact: Path, output: Path) -> Path:
    """Package only runtime assets; original tokenizer stays in trusted storage.

    The model checkpoint is copied byte-for-byte, never regenerated between the
    baseline and mixed runs. The service directory has no original tokenizer,
    chat template or permutation table, so startup cannot silently fall back.
    """
    model, output = Path(model), Path(output)
    verify_tiny_model(model)
    output.mkdir(parents=True, exist_ok=False)
    model_out = output / "model"
    model_out.mkdir()
    for name in ("config.json", "generation_config.json", "model.safetensors"):
        shutil.copyfile(model / name, model_out / name)
    build_tokenizer_deployment(artifact, output / "tokenizer")
    launch = {
        "format": "mixed-vllm-service-v1",
        "model": "model",
        "tokenizer": "tokenizer",
        "tokenizer_mode": "mixed_bytes",
        "served_model_name": "mixed-tiny",
        "max_model_len": 512,
        "dtype": "float32",
        "max_num_seqs": 4,
        "model_files_sha256": {
            name: file_digest(model_out / name)
            for name in ("config.json", "generation_config.json", "model.safetensors")
        },
    }
    (output / "launch.json").write_bytes(canonical_json(launch))
    return output


def service_command(
    directory: Path,
    port: int,
    *,
    scheme31_registry: Path | None = None,
    scheme31_config: Path | None = None,
) -> list[str]:
    """Resolve offline paths and verify all files before native server startup."""
    scheme31_registry = _admission_path(scheme31_config, scheme31_registry)
    directory = Path(directory).resolve()
    launch = require_keys(
        load_json(directory / "launch.json"),
        {
            "format",
            "model",
            "tokenizer",
            "tokenizer_mode",
            "served_model_name",
            "max_model_len",
            "dtype",
            "max_num_seqs",
            "model_files_sha256",
        },
        "launch configuration",
    )
    if (
        launch["format"] != "mixed-vllm-service-v1"
        or launch["tokenizer_mode"] != "mixed_bytes"
    ):
        raise ValueError("unsupported launch configuration")
    if launch["model"] != "model" or launch["tokenizer"] != "tokenizer":
        raise ValueError("unexpected deployment paths")
    if (
        launch["dtype"] != "float32"
        or launch["max_model_len"] != 512
        or launch["max_num_seqs"] != 4
        or launch["served_model_name"] != "mixed-tiny"
    ):
        raise ValueError("launch configuration differs from the T02 reference")
    hashes = require_keys(
        launch["model_files_sha256"],
        {
            "config.json",
            "generation_config.json",
            "model.safetensors",
        },
        "model file hashes",
    )
    for name, digest in hashes.items():
        if file_digest(directory / "model" / name) != digest:
            raise ValueError("model file checksum mismatch")
    verify_deployment(directory / "tokenizer")
    if type(port) is not int or not 0 < port < 65536:
        raise ValueError("invalid service port")
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(directory / "model"),
        "--tokenizer",
        str(directory / "tokenizer"),
        "--tokenizer-mode",
        "mixed_bytes",
        "--middleware",
        "mixed_tokenizer.service_guard.MixedRequestGuard",
        "--served-model-name",
        launch["served_model_name"],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        launch["dtype"],
        "--max-model-len",
        str(launch["max_model_len"]),
        "--max-num-seqs",
        str(launch["max_num_seqs"]),
        "--max-num-batched-tokens",
        "512",
        "--enforce-eager",
    ]
    if scheme31_registry is not None:
        registry = Scheme31Registry.from_file(scheme31_registry, service_mode=True)
        # Backend selection must never fall back to another constraint compiler.
        # The runtime hook independently checks the actual tokenizer/ctx binding.
        command.extend(
            [
                "--structured-outputs-config",
                json.dumps(
                    {
                        "backend": "xgrammar",
                        "disable_any_whitespace": registry.disable_any_whitespace,
                    }
                ),
            ]
        )
    return command


def _admission_path(config: Path | None, registry: Path | None) -> Path | None:
    """Accept one dynamic configuration or a legacy static snapshot, never both."""
    if config is not None and registry is not None:
        raise ValueError("choose one scheme 3.1 admission configuration")
    return config if config is not None else registry


def service_environment(
    *,
    scheme31_registry: Path | None = None,
    scheme31_config: Path | None = None,
) -> dict[str, str]:
    scheme31_registry = _admission_path(scheme31_config, scheme31_registry)
    env = dict(os.environ)
    env.update(
        VLLM_PLUGINS="mixed_bytes",
        VLLM_CPU_KVCACHE_SPACE="1",
        VLLM_CPU_OMP_THREADS_BIND="nobind",
        OMP_NUM_THREADS="2",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    if scheme31_registry is not None:
        path = Path(scheme31_registry).resolve()
        Scheme31Registry.from_file(path, service_mode=True)
        env[REGISTRY_ENV] = str(path)
    else:
        # T02 launches must stay unconstrained even in a shell used for 3.1.
        env.pop(REGISTRY_ENV, None)
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--model", required=True, type=Path)
    build.add_argument("--artifact", required=True, type=Path)
    build.add_argument("--output", required=True, type=Path)
    serve = sub.add_parser("serve")
    serve.add_argument("--deployment", required=True, type=Path)
    serve.add_argument("--port", type=int, default=8127)
    admission = serve.add_mutually_exclusive_group()
    admission.add_argument("--scheme31-config", type=Path)
    admission.add_argument("--scheme31-registry", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build_service_bundle(args.model, args.artifact, args.output)
        print(json.dumps({"deployment": str(args.output), "status": "BUILT"}))
    else:
        cmd = service_command(
            args.deployment,
            args.port,
            scheme31_registry=args.scheme31_registry,
            scheme31_config=args.scheme31_config,
        )
        os.execve(
            cmd[0],
            cmd,
            service_environment(
                scheme31_registry=args.scheme31_registry,
                scheme31_config=args.scheme31_config,
            ),
        )


if __name__ == "__main__":
    main()

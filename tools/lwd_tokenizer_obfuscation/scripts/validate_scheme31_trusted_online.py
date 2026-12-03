"""Verify automatic trusted-map lookup through real CLI, rendering and HTTP.

Uses a full bound tokenizer and the existing random-weight CPU model. Native
and mixed servers perform actual forward/sampling; no model weights or private
maps are written into result reports. Cross-machine transport is not tested.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import run_scheme31_startup_e2e as startup
import yaml
from validate_scheme31_startup_cli import ready_output

from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.frontend import serialize_envelope
from mixed_tokenizer.scheme31_prepare_startup import parse_native_service_args
from mixed_tokenizer.scheme31_startup import obfuscation_service_arguments
from mixed_tokenizer.scheme31_trusted_loader import load_trusted_runtime

REPO = Path(__file__).resolve().parents[1]


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "probe").mkdir()
    (output / "probe/sitecustomize.py").write_text(startup.PROBE)
    config = {
        "model": str(args.native_model.resolve()),
        "dtype": "float32",
        "max-model-len": 512,
        "max-num-seqs": 4,
        "max-num-batched-tokens": 512,
        "enforce-eager": True,
    }
    records, manifests = [], {}
    env_file = output / ".env"
    env_file.write_text(
        "VLLM_XGRAMMAR_CACHE_MB=512\nXGRAMMAR_MAX_RECURSION_DEPTH=10000\n"
    )
    trusted_root = args.demo.resolve() / "tokenizer-build/trusted"
    original_map = (trusted_root / "byte_permutation.json").read_bytes()
    for kind in ("plain", "grammar"):
        current = dict(config)
        if kind == "grammar":
            current["structured-outputs-config"] = {"backend": "xgrammar"}
        service_file = output / f"{kind}.yaml"
        service_file.write_text(yaml.safe_dump(current))
        command = [
            sys.executable,
            "-B",
            str(REPO / "scripts/prepare_scheme31_startup.py"),
            "--demo",
            str(args.demo.resolve()),
            "--source-tokenizer",
            str(args.source_dir.resolve()),
            "--output",
            str(output / "catalog"),
            "--service-config",
            str(service_file),
            "--env-file",
            str(env_file),
        ]
        completed = subprocess.run(command, text=True, capture_output=True, check=True)
        (output / f"prepare-{kind}.log").write_text(completed.stdout + completed.stderr)
        ready = ready_output(completed.stdout)
        assert Path(ready["trusted_online_root"]) == trusted_root
        manifests[kind] = Path(ready["startup_manifest"])
        records.append({"name": f"independent_cli_{kind}", "status": "PASS"})
    assert original_map == (trusted_root / "byte_permutation.json").read_bytes()
    contexts = {
        name: load_trusted_runtime(path, trusted_root)
        for name, path in manifests.items()
    }
    assert contexts["plain"].mapping_path == contexts["grammar"].mapping_path
    assert contexts["plain"].binding == contexts["grammar"].binding
    assert len(list((trusted_root / "bindings").glob("*.json"))) >= 1
    records.append(
        {"name": "same_profile_variants_reuse_existing_map", "status": "PASS"}
    )
    copied = output / "portable-copy"
    shutil.copytree(manifests["plain"].parent, copied)
    for name, manifest in manifests.items():
        relocated = load_trusted_runtime(copied / manifest.name, trusted_root)
        assert relocated.binding == contexts[name].binding
    for path in copied.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert b"trusted-byte-permutation-v1" not in data
            assert b"scheme31-trusted-map-index-v1" not in data
            assert b"table_base64" not in data
    records.append(
        {"name": "portable_relocation_without_private_map_or_index", "status": "PASS"}
    )

    # Exercise the actual factory all the way through native request rendering.
    # No compiler is needed for this ordinary session.
    from vllm.renderers import renderer_from_config
    from vllm.renderers.online_renderer import OnlineRenderer

    from mixed_tokenizer.scheme31_multimodal import (
        ProcessedInputBinding,
        ProcessedInputCodec,
    )
    from mixed_tokenizer.scheme31_native_session import TrustedNativeSession

    _, cfg = parse_native_service_args(
        startup.service_args(args.native_model, args.source_dir), args.source_dir
    )
    renderer = renderer_from_config(cfg)
    online = OnlineRenderer(
        cfg.model_config,
        renderer,
        request_logger=None,
        chat_template=None,
        chat_template_content_format="auto",
    )
    runtime = contexts["plain"].runtime
    codec = ProcessedInputCodec(
        ProcessedInputBinding(
            runtime.profile_id,
            runtime.artifact_digest,
            hashlib.sha256(
                canonical_json(cfg.model_config.hf_config.to_dict())
            ).hexdigest(),
            hashlib.sha256(b"text-only-no-media-processor").hexdigest(),
            runtime.model_vocab_size,
            512,
        )
    )
    session = TrustedNativeSession.from_startup(
        online,
        codec,
        startup_manifest=manifests["plain"],
        trusted_root=trusted_root,
        source_tokenizer=args.source_dir,
    )
    prepared = asyncio.run(
        session.prepare_chat(
            {
                "model": "mixed-tiny",
                "messages": [{"role": "user", "content": "Explain the parser fix."}],
                "max_tokens": 8,
            }
        )
    )
    assert codec.decode(prepared.processed_input)["prompt_token_ids"]
    assert session.registrar is None
    records.append(
        {"name": "native_session_from_startup_real_renderer", "status": "PASS"}
    )

    prompt = "Explain the parser fix. 中文说明"
    constraints = [{"choice": ["bug", "fix"]}, {"regex": "[gh]{2,4}"}]
    native = {}
    port = startup.http.free_port()
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
    ] + startup.service_args(args.native_model, args.source_dir, port)
    with startup.http.server(
        command, startup.environment(output, "native"), output / "native.log"
    ) as (base, _):
        native["plain"] = startup.http.completion(
            base, prompt, max_tokens=16, ignore_eos=False
        )
        for constraint in constraints:
            kind = next(iter(constraint))
            native[kind] = startup.http.completion(
                base,
                prompt,
                max_tokens=16,
                ignore_eos=False,
                structured_outputs=constraint,
            )

    for mode in ("plain", "grammar"):
        port = startup.http.free_port()
        command = (
            [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
            + startup.service_args(
                args.demo / "service/model",
                output / "original-tokenizer-absent",
                port,
            )
            + obfuscation_service_arguments(manifests[mode])
        )
        if mode == "grammar":
            command += ["--structured-outputs-config", '{"backend":"xgrammar"}']
        with startup.http.server(
            command, startup.environment(output, mode), output / f"{mode}.log"
        ) as (base, _):
            client = TrustedInferenceClient.from_startup(
                args.source_dir, manifests[mode], trusted_root, base
            )
            for stream in (False, True):
                result = "".join(
                    client.generate(text=prompt, max_tokens=16, stream=stream)
                )
                assert result == native["plain"]["text"]
                records.append(
                    {"name": f"{mode}_ordinary_stream_{stream}", "status": "PASS"}
                )
            assert startup.audit(output, mode).get("init_xgrammar_backend", 0) == 0
            cli_base = [
                sys.executable,
                "-B",
                "-m",
                "mixed_tokenizer.client",
                "--source-dir",
                str(args.source_dir),
                "--startup-manifest",
                str(manifests[mode]),
                "--trusted-root",
                str(trusted_root),
                "--base-url",
                base,
                "--text",
                prompt,
            ]
            completed = subprocess.run(
                cli_base, capture_output=True, text=True, check=True
            )
            assert completed.stdout == native["plain"]["text"] + "\n"
            records.append(
                {"name": f"{mode}_actual_online_cli_plain", "status": "PASS"}
            )
            if mode == "grammar":
                constrained = TrustedInferenceClient.from_startup(
                    args.source_dir,
                    manifests[mode],
                    trusted_root,
                    base,
                    enable_constraints=True,
                )
                for constraint in constraints:
                    kind, spec = next(iter(constraint.items()))
                    admitted = constrained.constraint_registrar.register(kind, spec)
                    actual = startup.http.completion(
                        base,
                        serialize_envelope(constrained.frontend.prepare_text(prompt)),
                        max_tokens=16,
                        ignore_eos=False,
                        structured_outputs=admitted.mixed_request,
                    )
                    result = startup.compare(
                        kind, native[kind], actual, constrained.mapping
                    )
                    records.append(
                        {
                            "name": f"{kind}_actual_token_ids_and_text",
                            "status": result["status"],
                        }
                    )
                    constraint_file = output / f"{kind}.json"
                    constraint_file.write_bytes(canonical_json(constraint))
                    completed = subprocess.run(
                        cli_base + ["--constraint-file", str(constraint_file)],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    (output / f"client-{kind}.log").write_text(completed.stderr)
                    assert completed.stdout == native[kind]["text"] + "\n"
                    records.append(
                        {
                            "name": f"{kind}_actual_online_cli_constraint",
                            "status": "PASS",
                        }
                    )
    report = {
        "status": "PASS",
        "records": records,
        "model": "random-weight CPU tiny model with full Qwen vocabulary",
        "real_model_forward": True,
        "cross_machine_runtime": False,
        "startup_only_checks": True,
        "private_map_unchanged": True,
        "source_sha256": startup.http.source_hashes(),
    }
    (output / "results.json").write_bytes(canonical_json(report))
    print(json.dumps({"status": "PASS", "cases": len(records), "output": str(output)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("demo", "source-dir", "native-model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())

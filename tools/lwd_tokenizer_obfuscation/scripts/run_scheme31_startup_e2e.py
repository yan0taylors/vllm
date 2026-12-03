"""Run native HTTP and portable-artifact startup regressions on the CPU demo.

The model, sampler, HTTP handlers and BPE are real. A test-only sitecustomize
wrapper records adapter calls without changing their arguments or results.
Manual transfer is represented by copying prepared bundles to a different path;
there is no artifact-transfer service or remote machine in this experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter
from pathlib import Path

import run_task02_e2e as http

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.frontend import (
    TrustedFrontend,
    TrustedOutputDecoder,
    serialize_envelope,
)
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_startup import (
    obfuscation_config_block_supported,
    obfuscation_service_arguments,
)
from mixed_tokenizer.scheme31_startup_catalog import prepare_model_startup
from mixed_tokenizer.transport import bytes_to_carrier, carrier_to_bytes

PROBE = '''"""Test-only observation; all wrapped native calls are delegated."""
import json
import os

def record(name):
    raw = (json.dumps({"event": name, "pid": os.getpid()}) + "\\n").encode()
    fd = os.open(os.environ["SCHEME31_STARTUP_AUDIT"],
                 os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, raw)
    finally:
        os.close(fd)

from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

def observe(name):
    original = getattr(MixedVllmTokenizer, name)
    def wrapped(self, *args, **kwargs):
        record(name)
        return original(self, *args, **kwargs)
    setattr(MixedVllmTokenizer, name, wrapped)

for name in ("encode", "init_xgrammar_backend"):
    observe(name)

from mixed_tokenizer.scheme31_store import AdmissionStore
original_store_init = AdmissionStore.__init__
def observed_store_init(self, *args, **kwargs):
    record("admission_store_init")
    return original_store_init(self, *args, **kwargs)
AdmissionStore.__init__ = observed_store_init
'''


def service_args(model: Path, source: Path, port=8000) -> list[str]:
    return [
        "--model",
        str(model),
        "--tokenizer",
        str(source),
        "--served-model-name",
        "mixed-tiny",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "float32",
        "--max-model-len",
        "512",
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        "512",
        "--enforce-eager",
    ]


def environment(output: Path, label: str) -> dict:
    """Require new startup binding, never an inherited legacy MIXED_* setting."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("MIXED_TOKENIZER_", "MIXED_SCHEME31_"))
    }
    env.update(
        VLLM_PLUGINS="",
        VLLM_CACHE_ROOT=str(output / "cache" / label),
        VLLM_CPU_KVCACHE_SPACE="1",
        VLLM_CPU_OMP_THREADS_BIND="nobind",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        OMP_NUM_THREADS="2",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        SCHEME31_STARTUP_AUDIT=str(output / f"{label}-calls.jsonl"),
    )
    env["PYTHONPATH"] = str(output / "probe") + os.pathsep + env.get("PYTHONPATH", "")
    return env


def audit(output: Path, label: str) -> dict:
    path = output / f"{label}-calls.jsonl"
    records = (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )
    return dict(Counter(row["event"] for row in records))


def restore(result, mapping):
    result = dict(result)
    decoder = TrustedOutputDecoder(mapping)
    result["restored_text"] = (
        "".join(
            decoder.feed_bytes(carrier_to_bytes(frame)) for frame in result["frames"]
        )
        + decoder.finish()
    )
    return result


def compare(name, native, mixed, mapping):
    mixed = restore(mixed, mapping)
    for field in ("ids", "finish_reason"):
        if native[field] != mixed[field]:
            raise AssertionError(f"{name}: {field} differs")
    if native["text"] != mixed["restored_text"]:
        raise AssertionError(f"{name}: restored text differs")
    if native["prompt_ids"] != mixed["prompt_ids"]:
        raise AssertionError(f"{name}: prompt IDs differ")
    return {
        "name": name,
        "status": "PASS",
        "native": native,
        "mixed": mixed,
        "token_ids_equal": True,
        "restored_text_equal": True,
    }


def bind_trusted_registrar(args, manifest_path, runtime, mapping):
    """Publish to the trusted bundle before the explicit manual-copy step."""
    import xgrammar as xgr
    from transformers import AutoTokenizer

    from mixed_tokenizer.scheme31_registration import ConstraintRegistrar

    manifest = load_json(manifest_path)
    assets, root = manifest["assets"], manifest_path.parent
    document = load_json(root / assets["admission_config"])
    document["admission_store"] = str(root / assets["admission_store"])
    path = args.output / "trusted-admission.json"
    path.write_bytes(canonical_json(document))
    original = AutoTokenizer.from_pretrained(args.source_dir, local_files_only=True)
    return ConstraintRegistrar.from_dynamic_config(
        runtime,
        mapping,
        xgr.TokenizerInfo.from_huggingface(
            original, vocab_size=runtime.model_vocab_size
        ),
        path,
    )


def run(args):
    if args.output.exists():
        raise ValueError("use a fresh output directory for each E2E run")
    args.output.mkdir(parents=True)
    (args.output / "probe").mkdir()
    (args.output / "probe/sitecustomize.py").write_text(PROBE)
    runtime = MixedTokenizer.from_file(
        args.demo / "service/tokenizer/mixed_tokenizer.json"
    )
    mapping = load_trusted_mapping(
        args.demo / "tokenizer-build/trusted/byte_permutation.json",
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    frontend = TrustedFrontend(
        args.source_dir,
        mapping,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    base_args = service_args(args.native_model, args.source_dir)
    grammar_args = base_args + ["--structured-outputs-config", '{"backend":"xgrammar"}']
    manifests = {
        name: prepare_model_startup(
            args.demo, args.source_dir, args.output / "trusted", argv
        )
        for name, argv in (("plain", base_args), ("grammar", grammar_args))
    }
    assert manifests["plain"].parent == manifests["grammar"].parent
    trusted_model_directory = manifests["plain"].parent
    plain_record, grammar_record = (
        load_json(manifests[name]) for name in ("plain", "grammar")
    )
    shared_tokenizer = plain_record["assets"]["tokenizer"]
    assert shared_tokenizer == grammar_record["assets"]["tokenizer"]
    assert len(list((trusted_model_directory / "tokenizers").iterdir())) == 1
    # Repeating an identical effective service configuration reuses the same
    # manifest and components instead of creating another tokenizer directory.
    assert (
        prepare_model_startup(
            args.demo, args.source_dir, args.output / "trusted", base_args
        )
        == manifests["plain"]
    )
    reused_limit_changes = []
    for flag, value in (("--max-num-seqs", "2"), ("--max-model-len", "256")):
        changed = list(base_args)
        changed[changed.index(flag) + 1] = value
        assert (
            prepare_model_startup(
                args.demo, args.source_dir, args.output / "trusted", changed
            )
            == manifests["plain"]
        )
        reused_limit_changes.append({"option": flag, "value": int(value)})
    report = {
        "scope": (
            "real CPU HTTP startup; local directory copy simulates manual transfer"
        ),
        "model": "tiny random-weight CPU model with full Qwen vocabulary",
        "model_sha256": hashlib.sha256(
            (args.native_model / "model.safetensors").read_bytes()
        ).hexdigest(),
        "old_mixed_environment_used": False,
        "probe_changes_semantics": False,
        "results": [],
    }
    cloud_model = args.demo / "service/model"
    assert (
        hashlib.sha256((cloud_model / "model.safetensors").read_bytes()).hexdigest()
        == report["model_sha256"]
    )
    assert not (cloud_model / "tokenizer.json").exists()
    unavailable_source = args.output / "original-tokenizer-not-installed-on-cloud"
    assert not unavailable_source.exists()
    cases = [
        ("plain_completion", "Summarize the parser fix. 中文说明", False),
        ("plain_stream", "Explain <|im_start|> and Unicode parsing.", True),
    ]
    constraints = [
        ("choice", ["bug", "fix"]),
        ("regex", "[gh]{2,4}"),
    ]
    registrar = bind_trusted_registrar(args, manifests["grammar"], runtime, mapping)
    admitted = [registrar.register(kind, spec) for kind, spec in constraints]
    with sqlite3.connect(
        trusted_model_directory / grammar_record["assets"]["admission_store"]
    ) as db:
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    cloud_directory = args.output / "cloud" / trusted_model_directory.name
    shutil.copytree(trusted_model_directory, cloud_directory)
    cloud_manifests = {
        name: cloud_directory / path.name for name, path in manifests.items()
    }
    plain_manifest = load_json(cloud_manifests["plain"])
    assert not plain_manifest["capabilities"]["structured_outputs"]
    assert "admission_config" not in plain_manifest["assets"]
    # The shared model directory also contains the grammar variant's database.
    # Plain startup must neither reference it nor open it (audited below).
    assert "admission_store" not in plain_manifest["assets"]
    assert len(list((cloud_directory / "tokenizers").iterdir())) == 1
    report["shared_model_catalog"] = {
        "cloud_model_directory": str(cloud_directory),
        "manifests": {name: path.name for name, path in cloud_manifests.items()},
        "shared_tokenizer_relative_path": shared_tokenizer,
        "physical_tokenizer_directories": 1,
        "same_config_manifest_reused": True,
        "irrelevant_plain_limit_changes_reused": reused_limit_changes,
    }

    native = {}
    port = http.free_port()
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
    ] + service_args(args.native_model, args.source_dir, port)
    with http.server(
        command, environment(args.output, "native"), args.output / "native.log"
    ) as (base, _):
        for name, prompt, stream in cases:
            native[name] = http.completion(base, prompt, stream=stream)
        first = native["plain_completion"]["text"]
        if not first:
            raise AssertionError(
                "native reference emitted no visible text for stop test"
            )
        stop = first[: min(3, len(first))]
        native["plain_stop"] = http.completion(base, cases[0][1], stop=[stop])
        for kind, spec in constraints:
            native[kind] = http.completion(
                base,
                "Answer using the requested format.",
                max_tokens=32,
                ignore_eos=False,
                structured_outputs={kind: spec},
            )

    for name, extra in (
        ("plain", []),
        (
            "grammar",
            # The explicit-false forcing probe only exists on the legacy
            # tri-state CLI flags; the release block form rejects the
            # contradictory artifacts+disabled combination by design.
            (
                ["--no-enable-tokenizer-obfuscation"]
                if not obfuscation_config_block_supported()
                else []
            )
            + [
                "--structured-outputs-config",
                '{"backend":"xgrammar"}',
            ],
        ),
    ):
        port = http.free_port()
        cloud_args = service_args(cloud_model, unavailable_source, port)
        if name == "plain":
            # These limits change normal scheduling, not byte/token semantics.
            # Reuse the exact manifest prepared with length=512 and sequences=4.
            cloud_args[cloud_args.index("--max-num-seqs") + 1] = "2"
            cloud_args[cloud_args.index("--max-model-len") + 1] = "256"
        command = (
            [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
            + cloud_args
            + obfuscation_service_arguments(cloud_manifests[name])
            + extra
        )
        with http.server(
            command, environment(args.output, name), args.output / f"{name}.log"
        ) as (base, _):
            if name == "plain":
                for label, prompt, stream in cases:
                    mixed = http.completion(
                        base,
                        serialize_envelope(frontend.prepare_text(prompt)),
                        stream=stream,
                    )
                    report["results"].append(
                        compare(label, native[label], mixed, mapping)
                    )
                mixed = http.completion(
                    base,
                    serialize_envelope(frontend.prepare_text(cases[0][1])),
                    stop=[bytes_to_carrier(mapping.apply(stop.encode()))],
                )
                report["results"].append(
                    compare("plain_stop", native["plain_stop"], mixed, mapping)
                )
            else:
                # A service with grammar capability must still skip grammar
                # work until the individual request actually asks for it.
                mixed = http.completion(
                    base, serialize_envelope(frontend.prepare_text(cases[0][1]))
                )
                report["results"].append(
                    compare(
                        "grammar_service_ordinary_request",
                        native["plain_completion"],
                        mixed,
                        mapping,
                    )
                )
                report["grammar_service_before_constraint_calls"] = audit(
                    args.output, "grammar"
                )
                assert (
                    report["grammar_service_before_constraint_calls"].get(
                        "init_xgrammar_backend", 0
                    )
                    == 0
                )
                for (kind, _), item in zip(constraints, admitted, strict=True):
                    mixed = http.completion(
                        base,
                        serialize_envelope(
                            frontend.prepare_text("Answer using the requested format.")
                        ),
                        max_tokens=32,
                        ignore_eos=False,
                        structured_outputs=item.mixed_request,
                    )
                    report["results"].append(
                        compare(kind, native[kind], mixed, mapping)
                    )
    report["adapter_calls"] = {
        name: audit(args.output, name) for name in ("native", "plain", "grammar")
    }
    assert report["adapter_calls"]["native"] == {}
    assert report["adapter_calls"]["plain"].get("encode", 0) > 0
    assert report["adapter_calls"]["plain"].get("init_xgrammar_backend", 0) == 0
    assert report["adapter_calls"]["plain"].get("admission_store_init", 0) == 0
    assert report["adapter_calls"]["grammar"].get("init_xgrammar_backend", 0) > 0
    if not obfuscation_config_block_supported():
        assert (
            "forcing enable_tokenizer_obfuscation=True"
            in (args.output / "grammar.log").read_text()
        )
        report["forced_enable_warning_observed"] = True
    assert not list((args.output / "cache/plain").rglob("admission.json"))
    report["plain_no_admission_store_access"] = True
    report["cloud_artifact_roots_differ_from_trusted"] = True
    report["cloud_original_tokenizer_path_absent"] = True
    report["plain_runtime_limits"] = {"max_num_seqs": 2, "max_model_len": 256}
    report["status"] = "PASS"
    report["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["prototype_source_sha256"] = http.source_hashes()
    report["vllm_worktree_diff_sha256"] = hashlib.sha256(
        subprocess.check_output(["git", "diff", "HEAD"], cwd=args.vllm_checkout)
    ).hexdigest()
    (args.output / "results.json").write_bytes(canonical_json(report))
    print(
        json.dumps(
            {
                "status": "PASS",
                "cases": len(report["results"]),
                "output": str(args.output),
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--native-model", type=Path, required=True)
    parser.add_argument("--vllm-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for key, value in vars(args).items():
        setattr(args, key, value.resolve())
    run(args)


if __name__ == "__main__":
    main()

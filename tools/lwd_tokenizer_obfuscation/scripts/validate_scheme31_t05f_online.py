"""Run T05f lifecycle and local-debug checks against real CPU HTTP inference.

Four actual server lifecycles cover native inactive, mixed plain, mixed grammar,
and the SAME grammar manifest with process-local TI diagnostics. A/B diagnostics
run only in the trusted client and do not change/transport artifacts or evidence.
Observers delegate every real call; no model, sampler, compiler result or request
handler is mocked. Run only after the source pair is frozen. This is functional
evidence on the existing tiny random-weight CPU model, not a latency benchmark.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import run_scheme31_startup_e2e as startup

from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.frontend import serialize_envelope
from mixed_tokenizer.scheme31_runtime import DEBUG_TI_ENV
from mixed_tokenizer.scheme31_startup import (
    obfuscation_config_block_supported,
    obfuscation_service_arguments,
)
from mixed_tokenizer.scheme31_startup_catalog import prepare_model_startup

PROBE = r'''"""Test-only call observation; original arguments/results are preserved."""
import json
import os
import sqlite3
import time

def record(name):
    raw = (json.dumps({"event": name, "pid": os.getpid(), "time_ns": time.monotonic_ns()}) + "\n").encode()
    fd = os.open(os.environ["SCHEME31_STARTUP_AUDIT"], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, raw)
    finally:
        os.close(fd)

def observe(owner, attribute, event):
    original = getattr(owner, attribute)
    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        record(event)
        return result
    setattr(owner, attribute, wrapped)

from mixed_tokenizer import scheme31_certificate as proof
from mixed_tokenizer import scheme31_detokenizer as output
from mixed_tokenizer import scheme31_tokenizer_info as metadata
from mixed_tokenizer.scheme31_registration import ConstraintRegistrar
from mixed_tokenizer.scheme31_store import AdmissionStore
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

observe(MixedVllmTokenizer, "encode", "mixed_encode")
observe(MixedVllmTokenizer, "init_xgrammar_backend", "mixed_backend_init")
observe(output, "_load_context", "output_view_built")
observe(proof, "_tokenizer", "full_ti_snapshot")
observe(metadata, "validate_tokenizer_info_metadata", "small_ti_check")
observe(ConstraintRegistrar, "_compile_pair", "trusted_ab_pair")
observe(AdmissionStore, "__init__", "admission_store_open")
original_connect = sqlite3.connect
def observed_connect(database, *args, **kwargs):
    # Do not confuse unrelated native caches with the removed admission DB.
    if "admission" in str(database).lower():
        record("admission_sqlite_connect")
    return original_connect(database, *args, **kwargs)
sqlite3.connect = observed_connect
'''


def counts(output: Path, mode: str) -> dict:
    path = output / f"{mode}-calls.jsonl"
    if not path.exists():
        return {}
    return dict(
        Counter(json.loads(line)["event"] for line in path.read_text().splitlines())
    )


def assert_zero(values: dict, *events: str):
    for event in events:
        if values.get(event, 0):
            raise AssertionError(f"unexpected {event}: {values[event]}")


def assert_default_cloud(values: dict):
    assert_zero(
        values,
        "full_ti_snapshot",
        "trusted_ab_pair",
        "admission_store_open",
        "admission_sqlite_connect",
    )


@contextlib.contextmanager
def observe_trusted():
    """Count real trusted proof calls without replacing their native results."""
    from mixed_tokenizer import scheme31_certificate as proof
    from mixed_tokenizer.scheme31_registration import ConstraintRegistrar
    from mixed_tokenizer.scheme31_store import AdmissionStore

    observed = Counter()

    def wrap(owner, name, event):
        original = getattr(owner, name)

        def call(*args, **kwargs):
            observed[event] += 1
            return original(*args, **kwargs)

        return patch.object(owner, name, call)

    with (
        wrap(proof, "_tokenizer", "full_ti_snapshot"),
        wrap(ConstraintRegistrar, "_compile_pair", "trusted_ab_pair"),
        wrap(AdmissionStore, "__init__", "admission_store_open"),
    ):
        yield observed


def health_after_output_view(output: Path, mode: str, base: str, *, mixed: bool):
    """Inspect completed startup before the harness sends its first /health."""
    before = counts(output, mode)
    if mixed and before.get("output_view_built", 0) < 1:
        raise AssertionError("mixed output view was not prebuilt before first health")
    if not mixed:
        assert_zero(before, "output_view_built", "mixed_encode", "mixed_backend_init")
    assert_zero(before, "mixed_backend_init", "trusted_ab_pair", "admission_store_open")
    with urllib.request.urlopen(base + "/health", timeout=120) as response:
        if response.status != 200:
            raise AssertionError("health did not return HTTP 200")
    if counts(output, mode).get("output_view_built", 0) != before.get(
        "output_view_built", 0
    ):
        raise AssertionError("health unexpectedly initialized an output view")
    return before


def cloud_environment(output, mode, *, debug_ti=False):
    environment = startup.environment(output, mode)
    if debug_ti:
        environment[DEBUG_TI_ENV] = "1"
    return environment


def request_constraint(client, base, prompt, constraint):
    kind, specification = next(iter(constraint.items()))
    rewritten = client.constraint_registrar.register(kind, specification)
    return startup.http.completion(
        base,
        serialize_envelope(client.frontend.prepare_text(prompt)),
        max_tokens=16,
        ignore_eos=False,
        structured_outputs=rewritten.mixed_request,
    )


def run(args):
    if not __debug__:
        raise RuntimeError("functional evidence requires Python assertions enabled")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "probe").mkdir()
    (output / "probe/sitecustomize.py").write_text(PROBE)
    source_before = startup.http.source_hashes()
    base_args = startup.service_args(args.native_model, args.source_dir)
    manifests = {
        name: prepare_model_startup(
            args.demo, args.source_dir, output / "catalog", argv
        )
        for name, argv in (
            ("plain", base_args),
            (
                "grammar",
                base_args + ["--structured-outputs-config", '{"backend":"xgrammar"}'],
            ),
        )
    }
    trusted_root = args.demo.resolve() / "tokenizer-build/trusted"
    grammar_manifest = load_json(manifests["grammar"])
    grammar_config = (
        manifests["grammar"].parent / grammar_manifest["assets"]["admission_config"]
    )
    immutable_before = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (*manifests.values(), grammar_config)
    }
    exported = load_json(grammar_config)
    assert "verification_options" not in exported
    assert exported["tokenizer_info_digest"] is None
    assert exported["reference_tokenizer_info_digest"] is None
    assert "admission_store" not in grammar_manifest["assets"]
    records = [
        {
            "name": "portable_artifacts_have_no_debug_identity_or_certificate_store",
            "status": "PASS",
        }
    ]
    prompt = "Explain the parser fix. 中文说明"
    constraints = {
        "choice": {"choice": ["bug", "fix"]},
        "regex": {"regex": "[gi]{2,4}"},
        "json": {
            "json": {
                "type": "object",
                "properties": {"result": {"const": "gik"}},
                "required": ["result"],
                "additionalProperties": False,
            }
        },
    }
    native = {}
    port = startup.http.free_port()
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
    ] + startup.service_args(args.native_model, args.source_dir, port)
    with startup.http.server(
        command, cloud_environment(output, "native"), output / "native.log"
    ) as (base, _):
        before = health_after_output_view(output, "native", base, mixed=False)
        native["plain"] = startup.http.completion(
            base, prompt, max_tokens=16, ignore_eos=False
        )
        for name, constraint in constraints.items():
            native[name] = startup.http.completion(
                base,
                prompt,
                max_tokens=16,
                ignore_eos=False,
                structured_outputs=constraint,
            )
        native_calls = counts(output, "native")
        assert_zero(
            native_calls, "output_view_built", "mixed_encode", "mixed_backend_init"
        )
        assert_default_cloud(native_calls)
        records.append(
            {
                "name": "native_inactive_retains_native_tokenizer_decoder",
                "status": "PASS",
                "before_first_health": before,
            }
        )

    for mode in ("plain", "grammar", "grammar_debug_ti"):
        grammar = mode != "plain"
        manifest = manifests["grammar" if grammar else "plain"]
        port = startup.http.free_port()
        command = (
            [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
            + startup.service_args(
                args.demo / "service/model", output / "original-tokenizer-absent", port
            )
            + obfuscation_service_arguments(manifest)
        )
        if grammar:
            command += ["--structured-outputs-config", '{"backend":"xgrammar"}']
        if mode == "grammar_debug_ti":
            # The dedicated CLI switch only exists on the legacy tri-state
            # flags; the release line keeps debug selection under the
            # process environment, which cloud_environment already sets.
            if not obfuscation_config_block_supported():
                command += ["--tokenizer-obfuscation-debug-ti-validation"]
        environment = cloud_environment(
            output, mode, debug_ti=mode == "grammar_debug_ti"
        )
        with startup.http.server(command, environment, output / f"{mode}.log") as (
            base,
            _,
        ):
            before = health_after_output_view(output, mode, base, mixed=True)
            with observe_trusted() as trusted_default:
                plain_client = TrustedInferenceClient.from_startup(
                    args.source_dir, manifest, trusted_root, base
                )
                for stream in (False, True):
                    actual = startup.http.completion(
                        base,
                        serialize_envelope(plain_client.frontend.prepare_text(prompt)),
                        max_tokens=16,
                        ignore_eos=False,
                        stream=stream,
                    )
                    result = startup.compare(
                        f"{mode}_plain_{stream}",
                        native["plain"],
                        actual,
                        plain_client.mapping,
                    )
                    records.append(
                        {
                            "name": result["name"],
                            "status": "PASS",
                            "token_ids_equal": True,
                            "text_equal": True,
                        }
                    )
                after_plain = counts(output, mode)
                assert_zero(after_plain, "mixed_backend_init")
                assert after_plain.get("output_view_built", 0) == before.get(
                    "output_view_built", 0
                )
                if mode != "grammar_debug_ti":
                    assert_default_cloud(after_plain)
                records.append(
                    {
                        "name": f"{mode}_ordinary_requests_skip_grammar_and_reuse_output_view",
                        "status": "PASS",
                        "before_first_health": before,
                    }
                )
                if grammar:
                    client = TrustedInferenceClient.from_startup(
                        args.source_dir,
                        manifest,
                        trusted_root,
                        base,
                        enable_constraints=True,
                    )
                    for name, constraint in constraints.items():
                        for attempt in ("first", "cache_hit"):
                            actual = request_constraint(
                                client, base, prompt, constraint
                            )
                            startup.compare(
                                f"{mode}_{name}_{attempt}",
                                native[name],
                                actual,
                                client.mapping,
                            )
                            records.append(
                                {
                                    "name": f"{mode}_{name}_{attempt}",
                                    "status": "PASS",
                                    "token_ids_equal": True,
                                    "text_equal": True,
                                }
                            )
                assert_zero(
                    dict(trusted_default),
                    "trusted_ab_pair",
                    "full_ti_snapshot",
                    "admission_store_open",
                )
            after_default = counts(output, mode)
            if mode != "grammar_debug_ti":
                assert_default_cloud(after_default)
            else:
                assert after_default.get("full_ti_snapshot", 0) > 0
                assert_zero(
                    after_default,
                    "trusted_ab_pair",
                    "admission_store_open",
                    "admission_sqlite_connect",
                )
                with observe_trusted() as trusted_debug:
                    debug_client = TrustedInferenceClient.from_startup(
                        args.source_dir,
                        manifest,
                        trusted_root,
                        base,
                        enable_constraints=True,
                        debug_ab_validation=True,
                    )
                    # Same request and manifest as the default JSON case, with
                    # a real local A/B proof and its subsequent in-memory hit.
                    for attempt in ("first", "cache_hit"):
                        actual = request_constraint(
                            debug_client, base, prompt, constraints["json"]
                        )
                        startup.compare(
                            f"trusted_ab_debug_{attempt}",
                            native["json"],
                            actual,
                            debug_client.mapping,
                        )
                assert trusted_debug["trusted_ab_pair"] == 1
                assert trusted_debug["full_ti_snapshot"] >= 2
                assert trusted_debug["admission_store_open"] == 0
                assert debug_client.constraint_registrar._store is None
                records.append(
                    {
                        "name": "same_artifact_trusted_ab_and_cloud_ti_debug_keep_ids_text_without_db",
                        "status": "PASS",
                        "trusted_calls": dict(trusted_debug),
                    }
                )
            records.append(
                {
                    "name": f"{mode}_default_trusted_path_has_no_proof_work",
                    "status": "PASS",
                    "trusted_calls": dict(trusted_default),
                    "cloud_calls": counts(output, mode),
                }
            )

    for name, digest in immutable_before.items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
    assert startup.http.source_hashes() == source_before
    records.append(
        {"name": "source_and_artifacts_unchanged_across_debug_modes", "status": "PASS"}
    )
    report = {
        "status": "PASS",
        "records": records,
        "cases": len(records),
        "model": "existing random-weight CPU tiny model with full tokenizer vocabulary",
        "real_model_forward": True,
        "cross_machine_runtime": False,
        "performance_acceptance": False,
        "trained_27b_verified": False,
        "mtp_real_forward_verified": False,
        "source_sha256": source_before,
        "manifest_sha256": immutable_before,
    }
    (output / "results.json").write_bytes(canonical_json(report))
    print(json.dumps({"status": "PASS", "cases": len(records), "output": str(output)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("demo", "source-dir", "native-model", "output"):
        parser.add_argument("--" + argument, type=Path, required=True)
    run(parser.parse_args())

"""Compare native and mixed Guidance through two real CPU HTTP services.

This is finite functional evidence, including deliberately retained negative
cases. The native baseline disables only this project's activation hook so an
explicit backend does not require mixed artifacts; its native Guidance loader,
matcher, model forward and sampler remain intact. No proof-range gate is added.
Run after runtime sources are frozen; no deployment latency claim is made.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import run_scheme31_startup_e2e as startup

from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.frontend import serialize_envelope
from mixed_tokenizer.scheme31_backend_router import merge_backend_route
from mixed_tokenizer.scheme31_requests import mixed_stop_strings
from mixed_tokenizer.scheme31_startup import obfuscation_service_arguments
from mixed_tokenizer.scheme31_startup_catalog import prepare_model_startup

PROBE = """import json, os
def record(event):
    with open(os.environ["SCHEME31_STARTUP_AUDIT"], "a") as f:
        f.write(json.dumps({"event":event,"pid":os.getpid()})+"\\n")
if os.environ.get("SCHEME31_NATIVE_BASELINE") == "1":
    try:
        import vllm.tokenizers.lwd_tokenizer_obfuscation as hook
    except ImportError:
        import vllm.utils.tokenizer_obfuscation as hook
    hook.run_obfuscation_hook = lambda *args, **kwargs: None
    record("native_obfuscation_activation_hook_disabled")
else:
    from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
    for name in ("encode", "init_guidance_tokenizer", "init_xgrammar_backend"):
        original = getattr(MixedVllmTokenizer, name)
        def wrapped(self, *args, _call=original, _name=name, **kwargs):
            result = _call(self, *args, **kwargs)
            record(_name)
            return result
        setattr(MixedVllmTokenizer, name, wrapped)
"""


def cases():
    return [
        {"name": "plain", "options": {"max_tokens": 16}},
        {"name": "plain_sse", "options": {"max_tokens": 16, "stream": True}},
        {"name": "plain_max50", "options": {"max_tokens": 50, "ignore_eos": True}},
        {"name": "choice", "constraint": {"choice": ["bug", "fix"]}},
        {"name": "regex", "constraint": {"regex": "[gi]{2,4}"}},
        {
            "name": "json_object",
            "constraint": {
                "json": {
                    "type": "object",
                    "properties": {"result": {"const": "gik"}},
                    "required": ["result"],
                    "additionalProperties": False,
                }
            },
        },
        {
            "name": "numeric_allof",
            "constraint": {
                "json": {
                    "allOf": [{"type": "integer", "minimum": 2}, {"maximum": 5}],
                }
            },
        },
        {
            "name": "numeric_multipleof",
            "constraint": {
                "json": {
                    "type": "integer",
                    "minimum": 2,
                    "maximum": 20,
                    "multipleOf": 2,
                }
            },
        },
        {
            "name": "explicit_no_forcing",
            "constraint": {
                "grammar": '%llguidance {"no_forcing":true}\nstart: "  hello"'
            },
        },
        {"name": "default_forcing_spaces", "constraint": {"regex": "  hello"}},
        {"name": "default_forcing_indent", "constraint": {"regex": "    def fn"}},
        {"name": "unicode_han", "constraint": {"regex": r"\p{Han}{1,3}"}},
        {"name": "unicode_fold_kelvin", "constraint": {"regex": r"(?i:k)"}},
        {
            "name": "uri_ipvfuture",
            "constraint": {
                "json": {
                    "type": "string",
                    "format": "uri",
                    "pattern": r"^http://\[v1\.g\]$",
                }
            },
        },
        {
            "name": "stop_string",
            "constraint": {"regex": "gikstoprest"},
            "options": {"stop": ["stop"]},
        },
        {
            "name": "stop_string_sse",
            "constraint": {"regex": "gikstoprest"},
            "options": {"stop": ["stop"], "stream": True},
        },
        {"name": "regex_repeat_request", "constraint": {"regex": "[gi]{2,4}"}},
    ]


def execute(base, prompt, case, client=None):
    options = {"max_tokens": 50, "ignore_eos": False} | case.get("options", {})
    if client is not None:
        prompt = serialize_envelope(client.frontend.prepare_text(prompt))
        if "stop" in options:
            options["stop"] = mixed_stop_strings(options["stop"], client.mapping)
    if constraint := case.get("constraint"):
        if client is not None:
            kind, schema = next(iter(constraint.items()))
            admitted = client.constraint_registrar.register(kind, schema)
            constraint = admitted.mixed_request
            if route := getattr(admitted, "route", None):
                options["vllm_xargs"] = merge_backend_route(
                    options.get("vllm_xargs"), route
                )
        options["structured_outputs"] = constraint
    try:
        return {
            "status": "GENERATED",
            "result": startup.http.completion(base, prompt, **options),
        }
    except urllib.error.HTTPError as error:
        return {
            "status": "HTTP_ERROR",
            "http_status": error.code,
            "error": error.read().decode(),
        }


def events(path):
    if not path.exists():
        return {}
    return dict(
        Counter(json.loads(line)["event"] for line in path.read_text().splitlines())
    )


def source_hashes():
    """Freeze both runtime repositories, not only the prototype harness."""
    result = startup.http.source_hashes()
    vllm = Path(os.environ["SCHEME31_VLLM"])
    result.update(
        {
            "paired_vllm/" + str(path.relative_to(vllm)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sorted((vllm / "vllm").rglob("*.py"))
        }
    )
    return result


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "probe").mkdir()
    (output / "probe/sitecustomize.py").write_text(PROBE)
    source_before = source_hashes()
    base_args = startup.service_args(args.native_model, args.source_dir)
    guidance_args = ["--structured-outputs-config", '{"backend":"guidance"}']
    manifest = prepare_model_startup(
        args.demo, args.source_dir, output / "catalog", base_args + guidance_args
    )
    manifest_digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    record = load_json(manifest)
    artifact_hashes = {
        name: hashlib.sha256((manifest.parent / name).read_bytes()).hexdigest()
        for name in record["files_sha256"]
    }
    config_path = (
        record["constraint_backends"]["backends"]["guidance"]["config"]
        if "constraint_backends" in record
        else record["assets"]["admission_config"]
    )
    admission = load_json(manifest.parent / config_path)
    if admission.get("backend") != "guidance":
        raise AssertionError("prepared config did not select Guidance")
    source_model = args.native_model / "model.safetensors"
    mixed_model = args.demo / "service/model/model.safetensors"
    if (
        hashlib.sha256(source_model.read_bytes()).digest()
        != hashlib.sha256(mixed_model.read_bytes()).digest()
    ):
        raise AssertionError("native and mixed model weights differ")
    prompt = "Explain the parser fix. 中文说明"
    all_cases = cases()
    native, records = {}, []
    port = startup.http.free_port()
    command = (
        [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
        + startup.service_args(args.native_model, args.source_dir, port)
        + guidance_args
    )
    environment = startup.environment(output, "native")
    environment["SCHEME31_NATIVE_BASELINE"] = "1"
    with startup.http.server(command, environment, output / "native.log") as (base, _):
        for case in all_cases:
            native[case["name"]] = execute(base, prompt, case)
        (output / "native-results.json").write_bytes(canonical_json(native))

    port = startup.http.free_port()
    command = (
        [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
        + startup.service_args(
            args.demo / "service/model", output / "original-tokenizer-absent", port
        )
        + guidance_args
        + obfuscation_service_arguments(manifest)
    )
    with startup.http.server(
        command, startup.environment(output, "mixed"), output / "mixed.log"
    ) as (base, _):
        client = TrustedInferenceClient.from_startup(
            args.source_dir,
            manifest,
            args.demo / "tokenizer-build/trusted",
            base,
            enable_constraints=True,
        )
        for case in all_cases:
            mixed = execute(base, prompt, case, client)
            expected = native[case["name"]]
            row = {
                "name": case["name"],
                "request": case,
                "native": expected,
                "mixed": mixed,
            }
            if expected["status"] == mixed["status"] == "GENERATED":
                restored = startup.restore(mixed["result"], client.mapping)
                a = expected["result"]
                row["checks"] = {
                    "ids": a["ids"] == restored["ids"],
                    "prompt_ids": a["prompt_ids"] == restored["prompt_ids"],
                    "restored_text": a["text"] == restored["restored_text"],
                    "finish_reason": a["finish_reason"] == restored["finish_reason"],
                }
                row["mixed"]["result"] = restored
                row["length_truncated_native"] = a["finish_reason"] == "length"
                row["length_truncated_mixed"] = restored["finish_reason"] == "length"
                row["status"] = "PASS" if all(row["checks"].values()) else "MISMATCH"
            else:
                row["status"] = "ERROR_OBSERVED"
            if case["name"] == "plain_max50":
                row["cloud_calls_after_plain"] = events(output / "mixed-calls.jsonl")
                if row["cloud_calls_after_plain"].get("init_guidance_tokenizer", 0):
                    raise AssertionError("ordinary requests initialized grammar")
            records.append(row)
            (output / "partial-results.json").write_bytes(canonical_json(records))
        from mixed_tokenizer import scheme31_guidance_debug as debug_module

        debug_client = TrustedInferenceClient.from_startup(
            args.source_dir,
            manifest,
            args.demo / "tokenizer-build/trusted",
            base,
            enable_constraints=True,
            debug_ab_validation=True,
        )
        positive = next(case for case in all_cases if case["name"] == "regex")
        with patch.object(
            debug_module,
            "compare_guidance_masks",
            wraps=debug_module.compare_guidance_masks,
        ) as compare:
            for name in ("trusted_debug_first", "trusted_debug_cache_hit"):
                result = execute(base, prompt, positive, debug_client)
                checker = debug_client.constraint_registrar.debug_checker
                if checker is None:
                    raise AssertionError(
                        "debug request did not construct its selected checker"
                    )
                if result["status"] != "GENERATED":
                    raise AssertionError("debug positive request did not generate")
                startup.compare(
                    name,
                    native["regex"]["result"],
                    result["result"],
                    debug_client.mapping,
                )
                records.append(
                    {"name": name, "status": "PASS", "diagnostic": checker.last_result}
                )
            if compare.call_count != 1 or len(checker.cache) != 1:
                raise AssertionError("trusted debug did not reuse its local cache")
        # The previous space-forcing counterexample must now pass both the
        # optional trusted A/B diagnostic and actual HTTP generation.
        repaired = next(c for c in all_cases if c["name"] == "default_forcing_spaces")
        result = execute(base, prompt, repaired, debug_client)
        startup.compare(
            "trusted_debug_repaired_forcing",
            native[repaired["name"]]["result"],
            result["result"],
            debug_client.mapping,
        )
        records.append(
            {
                "name": "trusted_debug_repaired_forcing",
                "status": "PASS",
                "diagnostic": debug_client.constraint_registrar.debug_checker.last_result,
            }
        )
    stable = source_hashes() == source_before
    report = {
        "status": "COMPLETE_WITH_OBSERVED_RESULTS",
        "records": records,
        "cases": len(records),
        "counts": dict(Counter(row["status"] for row in records)),
        "cloud_calls": events(output / "mixed-calls.jsonl"),
        "native_calls": events(output / "native-calls.jsonl"),
        "source_unchanged": stable,
        "source_sha256": source_before,
        "manifest": str(manifest),
        "manifest_sha256": manifest_digest,
        "manifest_unchanged": hashlib.sha256(manifest.read_bytes()).hexdigest()
        == manifest_digest,
        "model": "same random-weight CPU tiny model; complete 248320 vocabulary",
        "real_model_forward": True,
        "service_lifetimes": 2,
        "native_baseline_adjustment": "Only project obfuscation activation hook disabled; native Guidance/LLTokenizer/model/sampler retained",
        "debug_ab_enabled": "last three trusted checks only; process-local",
        "immutable_assets_unchanged": all(
            hashlib.sha256((manifest.parent / name).read_bytes()).hexdigest() == digest
            for name, digest in artifact_hashes.items()
        ),
        "target_27b_910b_or_real_mtp_verified": False,
        "latency_or_throughput_acceptance": False,
    }
    (output / "results.json").write_bytes(canonical_json(report))
    print(
        json.dumps(
            {
                "counts": report["counts"],
                "source_unchanged": stable,
                "output": str(output),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("demo", "source-dir", "native-model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())

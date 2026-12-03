"""Validate native-auto/mixed-auto Kimi lifecycle without extending Guidance.

Reuse the frozen five-model tiny/demo fixture and product startup/client code.
The probe delegates every native call and only records the selected instance.
Run with the project environment after tokenizer-matrix preparation completes::

    python scripts/validate_scheme31_kimi_auto.py \
        --run /path/to/matrix/kimi-k3/run.json --output /new/results/directory

All asset paths come from the prepared run.json. Existing results are never
overwritten. This is finite functional evidence, not a latency benchmark.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import run_scheme31_startup_e2e as startup
from validate_scheme31_guidance_online import PROBE, events, source_hashes
from validate_scheme31_model_tokenizer import (
    backend_arguments,
    compare_results,
    file_digest,
    safe_execute,
    service_arguments,
    weight_audit,
)

from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.scheme31_startup import obfuscation_service_arguments
from mixed_tokenizer.scheme31_startup_catalog import prepare_model_startup

OBSERVE_MANAGER = """
from vllm.v1.structured_output import StructuredOutputManager
_grammar_init = StructuredOutputManager.grammar_init
def _observed_grammar_init(self, request):
    result = _grammar_init(self, request)
    backend = self.backend
    with open(os.environ["SCHEME31_STARTUP_AUDIT"], "a") as stream:
        stream.write(json.dumps({
            "event": "manager_grammar_init_return",
            "pid": os.getpid(),
            "constrained": request.structured_output_request is not None,
            "backend_type": type(backend).__name__ if backend is not None else None,
            "backend_object": id(backend) if backend is not None else None,
        }) + "\\n")
    return result
StructuredOutputManager.grammar_init = _observed_grammar_init
"""


def write_json(path, value):
    Path(path).write_bytes(canonical_json(value))


def manager_events(path):
    if not path.exists():
        return []
    return [
        row
        for line in path.read_text().splitlines()
        if (row := json.loads(line)).get("event") == "manager_grammar_init_return"
    ]


def run(args):
    runfile = args.run.resolve()
    fixture = load_json(runfile)
    if fixture["name"] != "kimi-k3" or fixture["selected_backends"] != ["xgrammar"]:
        raise ValueError("this smoke requires the original Kimi XGrammar-only fixture")
    source, native_model, demo = (
        Path(fixture[key]) for key in ("source_dir", "native_model", "demo")
    )
    text = load_json(demo / "service/text-config.json")
    if text.get("native_output", {}).get("kind") != "slow-bytelevel":
        raise ValueError("regenerate final fixture with native Slow output metadata")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "probe").mkdir()
    (output / "probe/sitecustomize.py").write_text(PROBE + OBSERVE_MANAGER)
    before = source_hashes()
    weights = weight_audit(
        native_model, demo / "service/model", fixture["model_vocab_size"]
    )
    manifest = prepare_model_startup(
        demo,
        source,
        output / "catalog",
        service_arguments(
            native_model,
            source,
            fixture["tokenizer_mode"],
            trust_remote_code=fixture["trust_remote_code"],
        )
        + backend_arguments("auto"),
    )
    document = load_json(manifest)
    candidates = document["constraint_backends"]
    if candidates["mode"] != "auto":
        raise AssertionError("auto startup was silently changed to explicit backend")
    if candidates["backends"]["guidance"].get("native_supported") is not False:
        raise AssertionError("auto catalog did not retain native Guidance rejection")
    if "tokenization" in candidates["backends"]["guidance"]:
        raise AssertionError("unsupported Guidance unexpectedly has an encoding bridge")
    prompt = "Review the parser fix. 请检查代码。"
    cases = [
        {"name": "ordinary", "prompt": prompt, "options": {"max_tokens": 8}},
        {
            "name": "first_constraint",
            "prompt": prompt,
            "constraint": {"regex": "[gi]{2,4}"},
        },
        {
            "name": "repeat_constraint",
            "prompt": prompt,
            "constraint": {"regex": "[gi]{2,4}"},
        },
        {
            "name": "new_schema",
            "prompt": prompt,
            "constraint": {"choice": ["bug", "fix"]},
        },
    ]
    records, baselines, lifetimes = [], {}, []
    for mixed in (False, True):
        label = "mixed-auto" if mixed else "native-auto"
        port = startup.http.free_port()
        command = [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
        command += service_arguments(
            demo / "service/model" if mixed else native_model,
            output / "original-tokenizer-absent" if mixed else source,
            fixture["tokenizer_mode"],
            port,
            trust_remote_code=fixture["trust_remote_code"],
        ) + backend_arguments("auto")
        env = startup.environment(output, label)
        if mixed:
            command += obfuscation_service_arguments(manifest)
        else:
            env["SCHEME31_NATIVE_BASELINE"] = "1"
        with startup.http.server(command, env, output / f"{label}.log") as (base, pid):
            client = (
                TrustedInferenceClient.from_startup(
                    source,
                    manifest,
                    demo / "tokenizer-build/trusted",
                    base,
                    enable_constraints=True,
                )
                if mixed
                else None
            )
            for case in cases:
                result = safe_execute(base, case, client)
                if mixed:
                    row = {
                        "name": case["name"],
                        "native": baselines[case["name"]],
                        "mixed": result,
                    }
                    row.update(
                        compare_results(baselines[case["name"]], result, client.mapping)
                    )
                    records.append(row)
                else:
                    baselines[case["name"]] = result
                trace = manager_events(output / f"{label}-calls.jsonl")
                if case["name"] == "ordinary":
                    correct = all(row["backend_type"] is None for row in trace)
                    if mixed:
                        correct &= client.constraint_registrar.selected_backend is None
                        counts = events(output / f"{label}-calls.jsonl")
                        correct &= not any(
                            counts.get(x, 0)
                            for x in (
                                "init_xgrammar_backend",
                                "init_guidance_tokenizer",
                            )
                        )
                    records.append(
                        {
                            "name": label + ":ordinary_no_grammar",
                            "status": "PASS" if correct else "MISMATCH",
                            "trace": trace,
                        }
                    )
                elif mixed:
                    records.append(
                        {
                            "name": label + ":trusted_route:" + case["name"],
                            "status": "PASS"
                            if client.constraint_registrar.selected_backend
                            == "xgrammar"
                            else "MISMATCH",
                            "selected_backend": client.constraint_registrar.selected_backend,
                        }
                    )
                write_json(output / "partial.json", records)
            trace = manager_events(output / f"{label}-calls.jsonl")
            constrained = [row for row in trace if row["constrained"]]
            correct = (
                len(constrained) == 3
                and {row["backend_type"] for row in constrained} == {"XgrammarBackend"}
                and len({(row["pid"], row["backend_object"]) for row in constrained})
                == 1
            )
            records.append(
                {
                    "name": label + ":same_xgrammar_instance",
                    "status": "PASS" if correct else "MISMATCH",
                    "trace": trace,
                }
            )
            lifetimes.append(
                {
                    "label": label,
                    "pid": pid,
                    "command": command,
                    "events": events(output / f"{label}-calls.jsonl"),
                }
            )
    after = source_hashes()
    counts = dict(Counter(row["status"] for row in records))
    report = {
        "format": "scheme31-kimi-auto-smoke-v1",
        "scope": "Finite full-vocabulary CPU tiny-model auto lifecycle; native Kimi Guidance remains unsupported; no performance or original-model claim.",
        "run_json_sha256": file_digest(runfile),
        "runner_sha256": file_digest(Path(__file__)),
        "manifest": str(manifest),
        "manifest_sha256": file_digest(manifest),
        "native_guidance_supported": False,
        "weights": weights,
        "source_before": before,
        "source_after": after,
        "source_unchanged": before == after,
        "status_counts": counts,
        "all_checks_passed": counts == {"PASS": len(records)} and before == after,
        "service_lifetimes": lifetimes,
        "rows": records,
    }
    write_json(output / "results.json", report)
    print(
        json.dumps({"status_counts": counts, "source_unchanged": before == after}),
        flush=True,
    )
    return report["all_checks_passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Kimi run.json produced by validate_scheme31_tokenizer_matrix.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New evidence directory; existing directories are rejected",
    )
    raise SystemExit(0 if run(parser.parse_args()) else 1)

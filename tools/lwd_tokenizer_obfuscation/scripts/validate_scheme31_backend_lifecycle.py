"""Exercise common artifacts and single-backend routing in real CPU services.

Two unchanged native backend baselines and four mixed lifetimes cover explicit
and auto selection. This is functional routing evidence, not new proof of
Guidance's known inconsistent constraint families or a latency benchmark.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
from pathlib import Path

import run_scheme31_startup_e2e as startup
from validate_scheme31_guidance_online import PROBE, events, source_hashes

from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.frontend import serialize_envelope
from mixed_tokenizer.scheme31_startup import obfuscation_service_arguments
from mixed_tokenizer.scheme31_startup_catalog import prepare_model_startup

FIRST = {
    "xgrammar": {"regex": "[gi]{2,4}"},
    "guidance": {
        "json": {"type": "integer", "minimum": 2, "maximum": 20, "multipleOf": 2}
    },
}
PROMPT = "Review this parser fix. 中文说明"


def call(base, constraint=None, client=None, **options):
    prompt = PROMPT
    if client is not None:
        prompt = serialize_envelope(client.frontend.prepare_text(prompt))
    if constraint is not None:
        if client is not None:
            kind, spec = next(iter(constraint.items()))
            rewritten = client.constraint_registrar.register(kind, spec)
            options["vllm_xargs"] = rewritten.route
            constraint = rewritten.mixed_request
        options["structured_outputs"] = constraint
    return startup.http.completion(
        base, prompt, max_tokens=24, ignore_eos=False, **options
    )


def negative(base, client, constraint, route):
    try:
        result = startup.http.completion(
            base,
            serialize_envelope(client.frontend.prepare_text(PROMPT)),
            structured_outputs=constraint,
            vllm_xargs=route,
            max_tokens=8,
        )
    except urllib.error.HTTPError as error:
        if error.code != 400:
            raise AssertionError(
                f"expected request rejection, received {error.code}"
            ) from error
        return {
            "status": "PASS",
            "http_status": error.code,
            "error": error.read().decode(),
        }
    raise AssertionError(f"inconsistent routing request was accepted: {result}")


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "probe").mkdir()
    (output / "probe/sitecustomize.py").write_text(PROBE)
    before = source_hashes()
    records, baselines, manifests = [], {}, {}
    for mode in ("xgrammar", "guidance", "auto"):
        manifests[mode] = prepare_model_startup(
            args.demo,
            args.source_dir,
            output / "catalog",
            startup.service_args(args.native_model, args.source_dir)
            + ["--structured-outputs-config", json.dumps({"backend": mode})],
        )
    documents = {mode: load_json(path) for mode, path in manifests.items()}
    for key in ("tokenizer", "text_config"):
        if len({d["assets"][key] for d in documents.values()}) != 1:
            raise AssertionError("common artifact was duplicated by backend")
    for backend in FIRST:
        expected = documents[backend]["constraint_backends"]["backends"][backend]
        if documents["auto"]["constraint_backends"]["backends"][backend] != expected:
            raise AssertionError("explicit and auto backend attachment differ")
        port = startup.http.free_port()
        command = (
            [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
            + startup.service_args(args.native_model, args.source_dir, port)
            + ["--structured-outputs-config", json.dumps({"backend": backend})]
        )
        env = startup.environment(output, "native-" + backend)
        env["SCHEME31_NATIVE_BASELINE"] = "1"
        with startup.http.server(command, env, output / f"native-{backend}.log") as (
            base,
            _,
        ):
            baselines[backend] = {
                "ordinary": call(base),
                "first": call(base, FIRST[backend]),
                "repeat": call(base, FIRST[backend]),
                "new_schema": call(base, {"choice": ["bug", "fix"]}),
            }
    for mode, backend in (
        ("xgrammar", "xgrammar"),
        ("guidance", "guidance"),
        ("auto", "xgrammar"),
        ("auto", "guidance"),
    ):
        label = f"{mode}-{backend}"
        manifest = manifests[mode]
        port = startup.http.free_port()
        command = (
            [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
            + startup.service_args(
                args.demo / "service/model", output / "original-tokenizer-absent", port
            )
            + [
                "--structured-outputs-config",
                json.dumps({"backend": mode}),
            ]
            + obfuscation_service_arguments(manifest)
        )
        with startup.http.server(
            command, startup.environment(output, label), output / f"{label}.log"
        ) as (base, _):
            client = TrustedInferenceClient.from_startup(
                args.source_dir,
                manifest,
                args.demo / "tokenizer-build/trusted",
                base,
                enable_constraints=True,
            )
            ordinary = call(base, client=client)
            counters = events(output / f"{label}-calls.jsonl")
            if counters.get("init_xgrammar_backend", 0) or counters.get(
                "init_guidance_tokenizer", 0
            ):
                raise AssertionError("ordinary request initialized a grammar backend")
            records.append(
                startup.compare(
                    label + ":ordinary",
                    baselines[backend]["ordinary"],
                    ordinary,
                    client.mapping,
                )
            )
            # Invalid first grammar must use native failure handling and must
            # not prevent the later valid first request selecting its backend.
            binding = documents[mode]["binding"]
            route = {
                "scheme31_backend": backend,
                "scheme31_profile_id": binding["profile_id"],
                "scheme31_artifact_digest": binding["artifact_sha256"],
                "scheme31_permutation_commitment": binding["permutation_commitment"],
            }
            records.append(
                {
                    "name": label + ":invalid_before_first",
                    **negative(base, client, {"regex": "["}, route),
                }
            )
            for name, constraint in (
                ("first", FIRST[backend]),
                ("repeat", FIRST[backend]),
                ("new_schema", {"choice": ["bug", "fix"]}),
            ):
                result = call(base, constraint, client)
                if client.constraint_registrar.selected_backend != backend:
                    raise AssertionError(
                        "trusted native selection chose the wrong backend"
                    )
                records.append(
                    startup.compare(
                        label + ":" + name,
                        baselines[backend][name],
                        result,
                        client.mapping,
                    )
                )
            for name, changed in (
                ("missing_route", {}),
                ("wrong_profile", route | {"scheme31_profile_id": "wrong"}),
                (
                    "backend_conflict",
                    route
                    | {
                        "scheme31_backend": "guidance"
                        if backend == "xgrammar"
                        else "xgrammar"
                    },
                ),
            ):
                records.append(
                    {
                        "name": label + ":" + name,
                        **negative(base, client, {"regex": "[gi]{2,4}"}, changed),
                    }
                )
            # A rejected request must not terminate the server or disturb the
            # already-created native backend/cache and per-request matcher.
            final = call(base, FIRST[backend], client)
            records.append(
                startup.compare(
                    label + ":after_rejection",
                    baselines[backend]["first"],
                    final,
                    client.mapping,
                )
            )
            counters = events(output / f"{label}-calls.jsonl")
            unused = (
                "init_guidance_tokenizer"
                if backend == "xgrammar"
                else "init_xgrammar_backend"
            )
            if counters.get(unused, 0):
                raise AssertionError("unselected backend was constructed")
            records.append(
                {
                    "name": label + ":backend_audit",
                    "status": "PASS",
                    "events": counters,
                    "backend": backend,
                }
            )
    stable = source_hashes() == before
    report = {
        "status": "PASS" if stable else "SOURCE_CHANGED_REQUIRES_RERUN",
        "records": records,
        "source_unchanged": stable,
        "source_sha256": before,
        "manifests": {key: str(value) for key, value in manifests.items()},
        "common_files_shared": True,
        "service_lifetimes": 6,
        "model": "CPU tiny random weights, complete 248320 vocabulary",
        "guidance_correctness_scope_expanded": False,
        "target_hardware_or_performance_acceptance": False,
    }
    (output / "results.json").write_bytes(canonical_json(report))
    print(
        json.dumps(
            {"status": report["status"], "checks": len(records), "output": str(output)}
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("demo", "source-dir", "native-model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())

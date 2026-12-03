"""Measure the implemented default constraint path against native vLLM.

No admission hook is detached and no implementation is bypassed. Instrumentation
only delegates original calls and records their durations/counts. The measured
boundary is trusted rewriting plus cloud request validation, native compiler and
Matcher construction. HTTP/IPC, scheduling, model execution and plain-request
processing are measured separately. Run with a prepared default startup bundle.
"""

# Select the current checkout before importing runtime modules.

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import inspect
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import measure_scheme31_compile_latency as baseline
import xgrammar as xgr
from transformers import AutoTokenizer
from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

from mixed_tokenizer import scheme31_certificate as proof
from mixed_tokenizer import scheme31_tokenizer_info as small_ti
from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.scheme31_product_compare import ProductPairContext
from mixed_tokenizer.scheme31_registration import ConstraintRegistrar
from mixed_tokenizer.scheme31_rewriter import TrustedConstraintRewriter
from mixed_tokenizer.scheme31_runtime import REGISTRY_ENV, Scheme31Registry
from mixed_tokenizer.scheme31_startup import _activate_assets, load_startup_manifest
from mixed_tokenizer.scheme31_store import AdmissionStore
from mixed_tokenizer.scheme31_verified import ValidatedPairContext
from mixed_tokenizer.service_guard import validate_completion_request
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


def elapsed(function, *args, **kwargs):
    start = time.perf_counter_ns()
    result = function(*args, **kwargs)
    return result, (time.perf_counter_ns() - start) / 1_000_000


def summary(values):
    return {"mean": statistics.mean(values), "min": min(values), "max": max(values)}


def git_head(path):
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


class Measurements:
    """Inclusive substage timers; never sum nested measurements as total time."""

    def __init__(self):
        self.current = defaultdict(float)
        self.calls = defaultdict(int)

    def wrap(self, name, function):
        def invoke(*args, **kwargs):
            self.calls[name] += 1
            started = time.perf_counter_ns()
            try:
                return function(*args, **kwargs)
            finally:
                self.current[name + "_ms"] += (time.perf_counter_ns() - started) / 1e6

        return invoke

    def reset(self):
        self.current.clear()


def run(args):
    measurement_started = time.perf_counter()
    if args.repetitions < 1 or args.lazy_repetitions < 1:
        raise ValueError("repetitions must be positive")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["VLLM_XGRAMMAR_CACHE_MB"] = "512"
    os.environ["XGRAMMAR_MAX_RECURSION_DEPTH"] = "10000"
    # All writes remain in the requested measurement workspace.
    os.environ["VLLM_CACHE_ROOT"] = str(args.output / "cloud-cache")
    manifest = load_startup_manifest(args.startup_manifest)
    _activate_assets(manifest)
    registry = Scheme31Registry.from_file(
        Path(os.environ[REGISTRY_ENV]), service_mode=True
    )
    if any(
        registry.verification_options[name]
        for name in (
            "debug_ab_validation",
            "debug_ti_validation",
            "debug_full_validation",
        )
    ):
        raise ValueError("benchmark requires all debug diagnostics disabled")
    if registry.store is not None:
        raise AssertionError("default runtime unexpectedly opened admission storage")

    timers = Measurements()
    report = {
        "status": "RUNNING",
        "hypothetical_path": False,
        "instrumentation": "Delegating timers only; no admission detach or bypass",
        "boundary": (
            "TrustedConstraintRewriter.register + cloud guard + native frontend + "
            "actual XgrammarBackend.compile_grammar/Matcher minus native frontend/backend. "
            "Backend lifecycle is excluded from warm-context cases and separately measured."
        ),
        "excluded": [
            "HTTP/IPC",
            "prompt tokenization",
            "scheduler wait",
            "model prefill/decode",
            "target hardware",
        ],
        "startup_manifest_sha256": hashlib.sha256(
            args.startup_manifest.read_bytes()
        ).hexdigest(),
        "verification_options": dict(registry.verification_options),
        "compiler_options": dict(registry.compiler_options),
        "source_sha256": baseline.source_hashes()
        | {
            "scripts/measure_scheme31_minimal_latency.py": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest()
        },
        "prototype_head": git_head(ROOT),
        "vllm_head": git_head(
            Path(inspect.getfile(XgrammarBackend)).resolve().parents[3]
        ),
        "environment": {"platform": platform.platform(), "cpu_count": os.cpu_count()},
        "repetitions": args.repetitions,
        "startup_ms": {},
        "samples": [],
    }
    output = args.output / "results.json"

    def save():
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    # Audit methods are timed/countable rather than disabled. A nonzero call
    # invalidates the default-path report after the actual implementation runs.
    audit = [
        (proof, "_tokenizer", "full_ti_snapshot"),
        (proof, "tokenizer_info_digest", "full_ti_digest"),
        (ConstraintRegistrar, "register", "ab_registration"),
        (ProductPairContext, "certify", "ab_product_proof"),
        (ValidatedPairContext, "certify", "ab_pair_proof"),
        (AdmissionStore, "__init__", "admission_store_open"),
        (AdmissionStore, "entry", "admission_store_lookup"),
        (AdmissionStore, "publish", "admission_store_publish"),
    ]
    with contextlib.ExitStack() as stack:
        for obj, attr, name in audit + [
            (proof, "build_raw_tokenizer_info", "mixed_raw_ti"),
            (small_ti, "validate_tokenizer_info_metadata", "four_ti_fields"),
            (xgr.GrammarCompiler, "__init__", "compiler_constructor"),
            (xgr.GrammarMatcher, "__init__", "matcher_constructor"),
        ]:
            stack.enter_context(
                patch.object(obj, attr, timers.wrap(name, getattr(obj, attr)))
            )
        hf_ti = xgr.TokenizerInfo.from_huggingface
        stack.enter_context(
            patch.object(
                xgr.TokenizerInfo,
                "from_huggingface",
                staticmethod(timers.wrap("native_hf_ti", hf_ti)),
            )
        )
        for name in (
            "compile_regex",
            "compile_json_schema",
            "compile_grammar",
            "compile_structural_tag",
        ):
            stack.enter_context(
                patch.object(
                    xgr.GrammarCompiler,
                    name,
                    timers.wrap("native_compile", getattr(xgr.GrammarCompiler, name)),
                )
            )
        startup = report["startup_ms"]
        client, startup["trusted_client_and_rewriter"] = elapsed(
            TrustedInferenceClient.from_startup,
            args.source_dir,
            args.startup_manifest,
            args.trusted_root,
            enable_constraints=True,
        )
        if type(client.constraint_registrar) is not TrustedConstraintRewriter:
            raise AssertionError("measurement selected a diagnostic registrar")
        root = Path(manifest["_manifest_path"]).parent
        mixed_hf, startup["mixed_tokenizer_and_prebuilt_output"] = elapsed(
            MixedVllmTokenizer, root / manifest["assets"]["tokenizer"]
        )
        native_hf, startup["native_tokenizer"] = elapsed(
            AutoTokenizer.from_pretrained,
            args.source_dir,
            local_files_only=True,
        )
        mixed = mixed_hf.mixed
        report["environment"].update(
            vocab_size=mixed.model_vocab_size, policy=registry.binding["policy"]
        )
        config = SimpleNamespace(
            structured_outputs_config=SimpleNamespace(
                disable_any_whitespace=registry.disable_any_whitespace
            ),
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="qwen3_5")
            ),
            speculative_config=None,
        )
        stops = set(registry.native_stop_token_ids)
        native, startup["native_backend"] = elapsed(
            XgrammarBackend, config, native_hf, mixed.model_vocab_size
        )
        engine, startup["mixed_backend"] = elapsed(
            XgrammarBackend, config, mixed_hf, mixed.model_vocab_size
        )
        if engine.tokenizer_backend_adapter is None:
            raise AssertionError("the actual production adapter must remain attached")
        cases = baseline.benchmark_cases(registry.binding["policy"], True) + [
            (f"opaque_identifier_{n}", "regex", "[a-zA-Z0-9_/]" * n) for n in (96, 128)
        ]

        def native_call(kind, schema, backend):
            timers.reset()
            key, frontend_ms = elapsed(baseline.native_frontend, {kind: schema})
            grammar, backend_ms = elapsed(
                backend.compile_grammar, *key, stop_token_ids=stops
            )
            return grammar, {
                "frontend_ms": frontend_ms,
                "backend_ms": backend_ms,
                "total_ms": frontend_ms + backend_ms,
                "substages": dict(timers.current),
            }

        def mixed_call(kind, schema, backend):
            timers.reset()
            rewritten, rewrite_ms = elapsed(
                client.constraint_registrar.register, kind, schema
            )
            _, guard_ms = elapsed(
                validate_completion_request,
                {
                    "prompt": "mixed-input-v1:{}",
                    "structured_outputs": rewritten.mixed_request,
                },
                registry=registry,
            )
            key, frontend_ms = elapsed(
                baseline.native_frontend, rewritten.mixed_request
            )
            grammar, backend_ms = elapsed(
                backend.compile_grammar, *key, stop_token_ids=stops
            )
            return grammar, {
                "rewrite_ms": rewrite_ms,
                "guard_ms": guard_ms,
                "frontend_ms": frontend_ms,
                "backend_ms": backend_ms,
                "total_ms": rewrite_ms + guard_ms + frontend_ms + backend_ms,
                "substages": dict(timers.current),
            }

        save()
        for index, (name, kind, schema) in enumerate(cases):
            for scenario in ("first_use", "cold", "hot"):
                for trial in range(1 if scenario == "first_use" else args.repetitions):
                    if scenario == "cold":
                        native.compiler.clear_cache()
                        engine.compiler.clear_cache()
                    order = (
                        ("native", "mixed")
                        if (index + trial) % 2 == 0
                        else ("mixed", "native")
                    )
                    results = {}
                    grammars = {}
                    for label in order:
                        function, backend = (
                            (native_call, native)
                            if label == "native"
                            else (mixed_call, engine)
                        )
                        grammars[label], results[label] = function(
                            kind, schema, backend
                        )
                    if (
                        grammars["native"].matcher.is_completed()
                        != grammars["mixed"].matcher.is_completed()
                    ):
                        raise AssertionError("initial grammar state differs")
                    report["samples"].append(
                        {
                            "case": name,
                            "scenario": scenario,
                            "trial": trial,
                            "order": list(order),
                            **results,
                            "added_ms": results["mixed"]["total_ms"]
                            - results["native"]["total_ms"],
                        }
                    )
            save()
            print(name + " completed", flush=True)

        lazy = []
        for trial in range(args.lazy_repetitions):
            row = {"trial": trial}
            order = ("native", "mixed") if trial % 2 == 0 else ("mixed", "native")
            row["order"] = list(order)
            for label in order:
                gc.collect()
                timers.reset()
                backend, init_ms = elapsed(
                    XgrammarBackend,
                    config,
                    native_hf if label == "native" else mixed_hf,
                    mixed.model_vocab_size,
                )
                init_stages = dict(timers.current)
                _, values = (native_call if label == "native" else mixed_call)(
                    "choice", ["high", "low"], backend
                )
                row[label] = values | {
                    "backend_init_ms": init_ms,
                    "init_substages": init_stages,
                    "whole_ms": init_ms + values["total_ms"],
                }
                del backend
            row["added_ms"] = row["mixed"]["whole_ms"] - row["native"]["whole_ms"]
            lazy.append(row)
        report["first_constraint_with_lazy_backend"] = lazy
        report["diagnostic_call_counts"] = {
            name: timers.calls[name] for _, _, name in audit
        }
        report["call_counts"] = dict(timers.calls)
        report["default_debug_calls_zero"] = all(
            timers.calls[name] == 0 for _, _, name in audit
        )
        if not report["default_debug_calls_zero"]:
            raise AssertionError("default route executed a disabled diagnostic")

    report["summary"] = []
    for name, _, _ in cases:
        for scenario in ("first_use", "cold", "hot"):
            rows = [
                row
                for row in report["samples"]
                if row["case"] == name and row["scenario"] == scenario
            ]
            report["summary"].append(
                {
                    "case": name,
                    "scenario": scenario,
                    "n": len(rows),
                    "native_ms": summary([row["native"]["total_ms"] for row in rows]),
                    "mixed_ms": summary([row["mixed"]["total_ms"] for row in rows]),
                    "added_ms": summary([row["added_ms"] for row in rows]),
                }
            )
    first_cold = [
        row["added_ms"] for row in report["samples"] if row["scenario"] != "hot"
    ]
    lazy_values = [
        row["added_ms"] for row in report["first_constraint_with_lazy_backend"]
    ]
    report["threshold"] = {
        "limit_ms": 300,
        "warm_context_new_schema_max_added_ms": max(first_cold),
        "first_constraint_including_backend_max_added_ms": max(lazy_values),
        "passed_in_measured_scope": max(first_cold + lazy_values) < 300,
        "scope": "Observed local CPU samples only, not a universal-schema or target-hardware bound",
    }
    current_hashes = baseline.source_hashes() | {
        "scripts/measure_scheme31_minimal_latency.py": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest()
    }
    report["source_unchanged"] = current_hashes == report["source_sha256"]
    if not report["source_unchanged"]:
        raise AssertionError("runtime source changed during timing")
    report["status"] = "PASS_MEASUREMENT"
    report["elapsed_seconds"] = time.perf_counter() - measurement_started
    save()
    print(json.dumps(report["threshold"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--startup-manifest", type=Path, required=True)
    parser.add_argument("--trusted-root", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=11)
    parser.add_argument("--lazy-repetitions", type=int, default=5)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

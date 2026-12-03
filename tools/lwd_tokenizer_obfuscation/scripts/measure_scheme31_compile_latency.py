"""Measure the historical explicit-A/B diagnostic path, without a model.

Use actual native validation, XgrammarBackend, admission and certificate code.
Wrappers only time calls; no compiler, certificate or Matcher is replaced by a
mock. The small configuration object supplies fields consumed by the backend,
without constructing/loading a model. HTTP/IPC, input tokenization, executor
queueing, scheduler observation, prefill and decoding are outside this benchmark.
This retains the earlier proof-path baseline; it does not represent the T05f
default rewrite-only trusted path with process-local diagnostics disabled.
"""

# The script must select this checkout before importing its runtime modules.

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import xgrammar as xgr
from prepare_scheme31_demo import EXAMPLES
from transformers import AutoTokenizer
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.structured_output.backend_xgrammar import (
    XgrammarBackend,
    validate_xgrammar_grammar,
)
from vllm.v1.structured_output.request import get_structured_output_key

from mixed_tokenizer import scheme31_certificate as certificate_module
from mixed_tokenizer import scheme31_product_compare as product_module
from mixed_tokenizer import scheme31_registration as registration_module
from mixed_tokenizer import scheme31_rewriter as rewriter_module
from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY
from mixed_tokenizer.scheme31_registration import ConstraintRegistrar
from mixed_tokenizer.scheme31_runtime import REGISTRY_ENV, Scheme31Registry
from mixed_tokenizer.scheme31_verified import ValidatedPairContext, ValidatedTokenizer
from mixed_tokenizer.service_guard import validate_completion_request
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

EXTENDED_EXAMPLES = [
    ("wide_classes_64", "regex", "[a-zA-Z0-9_/]" * 64),
    ("infinite_fsm_64", "regex", "[gh]*j" * 64 + "[gh]*"),
    ("literal_256", "regex", "compile_ready_" + "gh" * 128),
    ("chinese_literal_216_bytes", "regex", "读取文件并搜索代码" * 8),
]
PRODUCT_EXTENDED_EXAMPLES = [
    (
        "nested_agent_json",
        "json",
        {
            "type": "object",
            "properties": {
                "tool": {"enum": ["read_file", "run_tests"]},
                "arguments": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
            "required": ["tool", "arguments"],
            "additionalProperties": False,
        },
    ),
    (
        "chinese_pattern",
        "json",
        {"type": "string", "pattern": "^(新增|修复)(测试|文档)$"},
    ),
    ("json_pointer", "json", {"type": "string", "format": "json-pointer"}),
    ("casefold_macro", "grammar", 'root ::= "status:" Regex("pass|fail", flags="i")'),
]
SCENARIOS = ("first_use", "cold", "hot", "validation_miss", "engine_miss")


def load_demo_policy(demo):
    """Require the actual deployment policy instead of assuming the old path."""
    policies = []
    for path in (demo / "preparation.json", demo / "service/scheme31-config.json"):
        if path.is_file():
            document = json.loads(path.read_text())
            if "policy" in document:
                policies.append(document["policy"])
    if not policies or any(not isinstance(policy, str) for policy in policies):
        raise ValueError("demo policy is absent or invalid")
    if len(set(policies)) != 1:
        raise ValueError("demo preparation/config policies differ")
    return policies[0]


def benchmark_cases(policy, extended):
    cases = list(EXAMPLES)
    if extended:
        cases += EXTENDED_EXAMPLES
        if policy == EXTENDED_POLICY:
            cases += PRODUCT_EXTENDED_EXAMPLES
    return cases


def threshold_result(rows, max_added_ms):
    """Gate new requests using first-use as well as repeated cache-cold data."""
    cold = [row["added_business_ms"] for row in rows if row["scenario"] == "cold"]
    first = [row["added_business_ms"] for row in rows if row["scenario"] == "first_use"]
    if not cold or not first:
        raise ValueError("both first_use and cold measurements are required")
    maximum = max(cold + first)
    return {
        "max_added_ms": max_added_ms,
        "observed_cold_max_added_ms": max(cold),
        "observed_first_use_max_added_ms": max(first),
        "observed_first_use_and_cold_max_added_ms": maximum,
        "passed": maximum < max_added_ms,
        "boundary": (
            "trusted admission plus server grammar-ready processing minus native"
        ),
        "gate_scenarios": ["first_use", "cold"],
        "scope": "sampled supported schemas; no universal or target-hardware guarantee",
    }


class Timings:
    """Record inclusive stage timings; nested counters are diagnostics only."""

    def __init__(self):
        self.active = False
        self.phase = ""
        self.values = defaultdict(float)

    def call(self, key, function, *args, **kwargs):
        started = time.perf_counter_ns()
        try:
            return function(*args, **kwargs)
        finally:
            if self.active:
                self.values[key] += (time.perf_counter_ns() - started) / 1_000_000
                self.values[key + "_calls"] += 1


class TimedCompiler:
    """Delegate every native compiler operation; only add elapsed-time counters."""

    def __init__(self, compiler, timings, key):
        self.native = compiler
        self.timings = timings
        self.key = key

    def __getattr__(self, name):
        attribute = getattr(self.native, name)
        if not name.startswith("compile_"):
            return attribute

        def invoke(*args, **kwargs):
            return self.timings.call(self.key, attribute, *args, **kwargs)

        return invoke


def native_frontend(request):
    params = SamplingParams(
        temperature=0,
        structured_outputs=StructuredOutputsParams(**copy.deepcopy(request)),
    )
    validate_xgrammar_grammar(params)
    return get_structured_output_key(params.structured_outputs)


def source_hashes():
    files = [
        *sorted((ROOT / "src").rglob("*.py")),
        Path(__file__),
        ROOT / "scripts/prepare_scheme31_demo.py",
    ]
    hashes = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }
    import inspect

    backend_file = Path(inspect.getfile(XgrammarBackend))
    hashes["vllm/backend_xgrammar.py"] = hashlib.sha256(
        backend_file.read_bytes()
    ).hexdigest()
    return hashes


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    policy = load_demo_policy(args.demo)
    cases = benchmark_cases(policy, args.extended_cases)
    startup = {}

    def setup(key, function, *values, **kwargs):
        start = time.perf_counter_ns()
        result = function(*values, **kwargs)
        startup[key] = (time.perf_counter_ns() - start) / 1_000_000
        return result

    artifact = args.demo / "service/tokenizer/mixed_tokenizer.json"
    mixed = setup("mixed_artifact_load_ms", MixedTokenizer.from_file, artifact)
    mapping = setup(
        "mapping_load_ms",
        load_trusted_mapping,
        args.demo / "tokenizer-build/trusted/byte_permutation.json",
        profile_id=mixed.profile_id,
        artifact_digest=mixed.artifact_digest,
        permutation_commitment=mixed.permutation_commitment,
    )
    hf = setup(
        "native_hf_tokenizer_load_ms",
        AutoTokenizer.from_pretrained,
        args.source_dir,
        local_files_only=True,
        trust_remote_code=False,
    )
    original_info = setup(
        "trusted_reference_ti_ms",
        xgr.TokenizerInfo.from_huggingface,
        hf,
        vocab_size=mixed.model_vocab_size,
    )
    registrar = setup(
        "trusted_registrar_init_ms",
        ConstraintRegistrar,
        mixed,
        mapping,
        original_info,
        policy=policy,
        verification_options={
            "debug_full_validation": args.debug_full_validation,
            "verified_cache_capacity": 128,
        },
    )
    config = args.output / "dynamic.json"
    registrar.write_dynamic_config(config, args.output / "admission.sqlite3")
    mixed_hf = setup(
        "mixed_facade_load_ms",
        MixedVllmTokenizer,
        args.demo / "service/tokenizer",
    )
    backend_config = SimpleNamespace(
        structured_outputs_config=SimpleNamespace(disable_any_whitespace=False),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_5")),
        speculative_config=None,
    )
    native_backend = setup(
        "native_lazy_backend_init_ms",
        XgrammarBackend,
        backend_config,
        hf,
        mixed.model_vocab_size,
    )
    with patch.dict(os.environ, {REGISTRY_ENV: str(config.resolve())}):
        mixed_backend = setup(
            "mixed_lazy_backend_init_ms",
            XgrammarBackend,
            backend_config,
            mixed_hf,
            mixed.model_vocab_size,
        )
    registry = Scheme31Registry.from_file(config)
    runtime = mixed_backend.tokenizer_backend_adapter
    stops = set(registrar.native_stops)
    timings = Timings()
    native_backend.compiler = TimedCompiler(
        native_backend.compiler, timings, "native_compile_ms"
    )
    mixed_backend.compiler = TimedCompiler(
        mixed_backend.compiler, timings, "engine_compile_ms"
    )
    original_compile = registration_module.compile_native
    original_tokenizer = certificate_module._tokenizer
    original_compiled = certificate_module._compiled
    original_product_read = product_module._read_product

    def timed_compile(compiler, *values, **kwargs):
        key = (
            "trusted_reference_compile_ms"
            if compiler is registrar.reference_compiler
            else "trusted_mixed_compile_ms"
        )
        return timings.call(key, original_compile, compiler, *values, **kwargs)

    def timed_tokenizer(*values, **kwargs):
        return timings.call(
            timings.phase + "_ti_snapshot_ms", original_tokenizer, *values, **kwargs
        )

    def wrapper(key, function):
        def invoke(*values, **kwargs):
            return timings.call(key, function, *values, **kwargs)

        return invoke

    def native_request(kind, schema):
        timings.phase = "native"
        key = timings.call("native_frontend_ms", native_frontend, {kind: schema})
        return timings.call(
            "native_backend_ms",
            native_backend.compile_grammar,
            *key,
            stop_token_ids=stops,
        )

    def mixed_request(kind, schema):
        timings.phase = "trusted"
        admitted = timings.call(
            "trusted_admission_ms", registrar.register, kind, schema
        )
        timings.phase = "engine"
        timings.call(
            "http_admission_ms",
            validate_completion_request,
            {
                "prompt": "mixed-input-v1:{}",
                "structured_outputs": admitted.mixed_request,
            },
            registry=registry,
        )
        key = timings.call("mixed_frontend_ms", native_frontend, admitted.mixed_request)
        grammar = timings.call(
            "mixed_backend_ms",
            mixed_backend.compile_grammar,
            *key,
            stop_token_ids=stops,
        )
        return admitted, grammar

    rows = []
    inputs_hash = source_hashes()
    report = {
        "status": "RUNNING",
        "boundary": "sequential_uncontended_grammar_ready_processing",
        "repetitions": args.repetitions,
        "first_use_repetitions_per_case": 1,
        "first_use_definition": (
            "The first benchmark request for each schema is measured before any "
            "schema-specific warmup; process/profile initialization is recorded "
            "separately. Classes cached by earlier schemas or profile domain "
            "validation remain legitimate process-lifetime reuse."
        ),
        "startup_ms_single_observation": startup,
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "logical_cpus": os.cpu_count(),
            "python": sys.version,
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("xgrammar", "vllm", "torch", "transformers", "tokenizers")
            },
            "compiler_options": registrar.compiler_options,
            "mapping_policy": policy,
            "verification_options": registrar.verification_options,
            "runtime_validation_policy": (
                "debug_bc_check" if args.debug_full_validation else "ingress_only"
            ),
            "model_vocab_size": mixed.model_vocab_size,
        },
        "source_sha256": inputs_hash,
        "samples": rows,
        "excluded": [
            "model_weights",
            "HTTP/IPC",
            "prompt_tokenization",
            "executor_queue",
            "scheduler_poll",
            "first_sampling_bitmask",
            "prefill",
            "decode",
        ],
    }
    output = args.output / "results.json"
    try:
        with (
            patch.object(registration_module, "compile_native", timed_compile),
            patch.object(
                rewriter_module,
                "rewrite_constraint",
                wrapper("rewrite_ms", rewriter_module.rewrite_constraint),
            ),
            patch.object(
                ValidatedPairContext,
                "certify",
                wrapper("pair_certificate_ms", ValidatedPairContext.certify),
            ),
            patch.object(
                product_module.ProductPairContext,
                "certify",
                wrapper(
                    "pair_certificate_ms", product_module.ProductPairContext.certify
                ),
            ),
            patch.object(
                product_module,
                "verify_product_binding",
                wrapper("runtime_verify_ms", product_module.verify_product_binding),
            ),
            patch.object(
                product_module,
                "_read_product",
                lambda *values, **kwargs: timings.call(
                    timings.phase + "_compiled_snapshot_ms",
                    original_product_read,
                    *values,
                    **kwargs,
                ),
            ),
            patch.object(
                ValidatedTokenizer,
                "verify",
                wrapper("runtime_verify_ms", ValidatedTokenizer.verify),
            ),
            patch.object(certificate_module, "_tokenizer", timed_tokenizer),
            patch.object(
                certificate_module,
                "_compiled",
                lambda *values, **kwargs: timings.call(
                    timings.phase + "_compiled_snapshot_ms",
                    original_compiled,
                    *values,
                    **kwargs,
                ),
            ),
            patch.object(
                certificate_module,
                "_isomorphism",
                wrapper("graph_isomorphism_ms", certificate_module._isomorphism),
            ),
            patch.object(
                registrar._store,
                "publish",
                wrapper("sqlite_publish_ms", registrar._store.publish),
            ),
        ):
            for case_index, (name, kind, schema) in enumerate(cases):
                # No schema-specific untimed warmup: first-use class expansion,
                # first actual product comparison and first store publish count.
                for scenario in SCENARIOS:
                    trials = 1 if scenario == "first_use" else args.repetitions
                    for trial in range(trials):
                        if scenario == "cold":
                            registrar.clear_cache(
                                clear_native=True, clear_published=True
                            )
                            native_backend.compiler.clear_cache()
                            mixed_backend.compiler.clear_cache()
                            runtime.clear_compiled_cache()
                        elif scenario == "validation_miss":
                            registrar.clear_cache()
                        elif scenario == "engine_miss":
                            native_backend.compiler.clear_cache()
                            mixed_backend.compiler.clear_cache()
                            runtime.clear_compiled_cache()
                        timings.values.clear()
                        timings.active = True
                        mixed_first = (
                            case_index if scenario == "first_use" else trial
                        ) % 2
                        if mixed_first:
                            admitted, grammar = mixed_request(kind, schema)
                            native = native_request(kind, schema)
                        else:
                            native = native_request(kind, schema)
                            admitted, grammar = mixed_request(kind, schema)
                        timings.active = False
                        values = dict(timings.values)
                        expected_snapshots = (
                            2
                            if args.debug_full_validation
                            and scenario in {"first_use", "cold", "validation_miss"}
                            else 0
                        )
                        assert (
                            values.get("trusted_ti_snapshot_ms_calls", 0)
                            == expected_snapshots
                        )
                        assert values.get("engine_ti_snapshot_ms_calls", 0) == int(
                            args.debug_full_validation
                        )
                        if not args.debug_full_validation:
                            # Production admission trusts A/B. EngineCore must
                            # not serialize/inspect C or repeat the B/C proof.
                            assert values.get("runtime_verify_ms_calls", 0) == 0
                            assert (
                                values.get("engine_compiled_snapshot_ms_calls", 0) == 0
                            )
                        assert (
                            native.matcher.is_completed()
                            == grammar.matcher.is_completed()
                        )
                        native_total = (
                            values["native_frontend_ms"] + values["native_backend_ms"]
                        )
                        server_total = sum(
                            values[key]
                            for key in (
                                "http_admission_ms",
                                "mixed_frontend_ms",
                                "mixed_backend_ms",
                            )
                        )
                        demo_total = values["trusted_admission_ms"] + server_total
                        evidence = admitted.registry_entry["certificate"]
                        checks = evidence["checks"]
                        row = {
                            "case": name,
                            "scenario": scenario,
                            "trial": trial,
                            "execution_order": "mixed_then_native"
                            if mixed_first
                            else "native_then_mixed",
                            "evidence_format": evidence["format"],
                            "schema_utf8_bytes": len(
                                json.dumps(schema, ensure_ascii=False).encode()
                            ),
                            "states": checks.get("states"),
                            "rules": checks.get("rules"),
                            "native_total_ms": native_total,
                            "demo_total_ms": demo_total,
                            "demo_server_ms": server_total,
                            "added_business_ms": demo_total - native_total,
                            "added_server_ms": server_total - native_total,
                            "components": values,
                        }
                        rows.append(row)
                        output.write_text(
                            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
                        )
                        print(
                            f"{name} {scenario} {trial}: native={native_total:.3f}ms "
                            f"demo={demo_total:.3f}ms",
                            flush=True,
                        )
        assert inputs_hash == source_hashes(), "benchmark source changed during timing"
        report["summary"] = []
        for name, _, _ in cases:
            for scenario in SCENARIOS:
                group = [
                    row
                    for row in rows
                    if row["case"] == name and row["scenario"] == scenario
                ]
                summary = {"case": name, "scenario": scenario, "n": len(group)}
                for key in (
                    "native_total_ms",
                    "demo_total_ms",
                    "demo_server_ms",
                    "added_business_ms",
                    "added_server_ms",
                ):
                    data = [row[key] for row in group]
                    summary[key] = {
                        "mean": statistics.mean(data),
                        "median": statistics.median(data),
                        "min": min(data),
                        "max": max(data),
                    }
                keys = set().union(*(row["components"] for row in group))
                summary["component_mean_ms"] = {
                    key: statistics.mean(row["components"].get(key, 0) for row in group)
                    for key in sorted(keys)
                    if not key.endswith("_calls")
                }
                report["summary"].append(summary)
        report["threshold"] = threshold_result(rows, args.max_added_ms)
        report["admitted_compiled_cache"] = runtime.compiled_cache_info()
        report["measurement_status"] = "PASS"
        report["performance_status"] = (
            "PASS" if report["threshold"]["passed"] else "NOT_PASS"
        )
        report["status"] = (
            "PASS" if report["threshold"]["passed"] else "PERFORMANCE_NOT_MET"
        )
    except Exception as error:
        report.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--debug-full-validation", action="store_true")
    parser.add_argument("--extended-cases", action="store_true")
    parser.add_argument("--max-added-ms", type=float, default=300.0)
    arguments = parser.parse_args()
    if arguments.repetitions < 1:
        parser.error("repetitions must be positive")
    run(arguments)

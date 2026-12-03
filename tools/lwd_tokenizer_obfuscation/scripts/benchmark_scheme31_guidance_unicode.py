"""Isolated Unicode rewrite/compile timings; run only after source freeze.

Separates public-table cold loading, π-dependent class transformation cold/hot,
and complete rewrite+serialization+native matcher construction. Both sides use
the complete model vocabulary. This is not a TTFT or end-to-end throughput test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import llguidance
import llguidance.hf
from benchmark_scheme31_guidance_formats import source_snapshot, summary
from transformers import AutoTokenizer
from vllm.v1.structured_output.backend_guidance import serialize_guidance_grammar
from vllm.v1.structured_output.backend_types import StructuredOutputOptions

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_guidance_frontend import rewrite_guidance_constraint
from mixed_tokenizer.scheme31_guidance_runtime import build_guidance_tokenizer
from mixed_tokenizer.scheme31_guidance_unicode import (
    RULES_PATH,
    load_unicode_rules,
    mapped_ranges,
)


def cases():
    return {
        "unicode_word": ("regex", r"\w+"),
        "unicode_decimal": ("regex", r"\d{1,20}"),
        "unicode_whitespace": ("regex", r"\s+"),
        "unicode_letter": ("regex", r"\p{L}+"),
        "unicode_greek_difference": ("regex", r"[\p{Greek}--\p{Lu}]+"),
        "unicode_negated_letter": ("regex", r"[^\p{L}]{1,20}"),
        "casefold_kelvin": ("regex", r"(?i)k"),
        "casefold_latin_algebra": ("regex", r"(?i)[a-z&&[^ks]]+"),
        "casefold_scoped": ("regex", r"(?i:kelvin)(?-i:[a-z]+)"),
        "agent_identifier_pattern": (
            "json",
            {"type": "string", "pattern": r"^[\p{L}_][\p{L}\d_]{0,63}$"},
        ),
    }


def measured(call):
    start = time.perf_counter_ns()
    value = call()
    return value, (time.perf_counter_ns() - start) / 1e6


def timed_compile(tokenizer, kind, spec, options, permutation=None):
    start = time.perf_counter_ns()
    value = (
        rewrite_guidance_constraint(kind, spec, permutation) if permutation else spec
    )
    rewritten = time.perf_counter_ns()
    wire = json.dumps(value, ensure_ascii=True) if kind == "json" else value
    grammar = serialize_guidance_grammar(
        StructuredOutputOptions[kind.upper()], wire, **options
    )
    serialized = time.perf_counter_ns()
    matcher = llguidance.LLMatcher(tokenizer, grammar, log_level=0)
    end = time.perf_counter_ns()
    if matcher.get_error():
        raise ValueError(matcher.get_error())
    return {
        "rewrite_ms": (rewritten - start) / 1e6,
        "serialize_ms": (serialized - rewritten) / 1e6,
        "compile_ms": (end - serialized) / 1e6,
        "total_ms": (end - start) / 1e6,
        "wire_bytes": len(wire.encode()),
        "grammar_bytes": len(grammar.encode()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runtime", "mapping", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tokenization-artifact", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--iterations", type=int, default=9)
    parser.add_argument("--added-ms-limit", type=float, default=20.0)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")
    before = source_snapshot() | {
        str(Path(__file__).resolve()): hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        str(RULES_PATH): hashlib.sha256(RULES_PATH.read_bytes()).hexdigest(),
    }
    setup_start = time.perf_counter_ns()
    runtime = MixedTokenizer.from_file(args.runtime)
    pi = load_trusted_mapping(
        args.mapping,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    original = AutoTokenizer.from_pretrained(
        args.source, local_files_only=True, trust_remote_code=False
    )
    native = llguidance.hf.from_tokenizer(original, runtime.model_vocab_size)
    tokenization = (
        json.loads(args.tokenization_artifact.read_text())
        if args.tokenization_artifact
        else None
    )
    mixed = build_guidance_tokenizer(
        runtime, runtime.model_vocab_size, tokenization_document=tokenization
    )
    setup_ms = (time.perf_counter_ns() - setup_start) / 1e6
    document = json.loads(args.config.read_text()) if args.config else {}
    options = {
        key: bool(document.get(key, False))
        for key in ("disable_any_whitespace", "disable_additional_properties")
    }
    load_unicode_rules.cache_clear()
    rules, cold_load_ms = measured(load_unicode_rules)
    _, hot_load_ms = measured(load_unicode_rules)
    class_rows = []
    for name, ranges in [
        ("word", rules.perl("w")),
        ("letter", rules.property("L")),
        ("greek", rules.property("Greek")),
        ("kelvin_orbit", rules.fold(((ord("k"), ord("k")),))),
    ]:
        mapped_ranges.cache_clear()
        result, cold = measured(lambda: mapped_ranges(ranges, pi.table))
        warm = [
            measured(lambda: mapped_ranges(ranges, pi.table))[1]
            for _ in range(args.iterations)
        ]
        class_rows.append(
            {
                "case": name,
                "input_intervals": len(ranges),
                "output_intervals": len(result),
                "cold_ms": cold,
                "hot_ms": summary(warm),
            }
        )
    rows, errors = [], []
    for name, (kind, spec) in cases().items():
        for phase in ("class_cache_cold", "class_cache_warm"):
            for index in range(args.iterations):
                if phase == "class_cache_cold":
                    mapped_ranges.cache_clear()
                row = {"case": name, "phase": phase, "iteration": index}
                order = (
                    ("native", "adapted") if index % 2 == 0 else ("adapted", "native")
                )
                row["order"] = list(order)
                try:
                    for side in order:
                        row[side] = timed_compile(
                            native if side == "native" else mixed,
                            kind,
                            spec,
                            options,
                            None if side == "native" else pi,
                        )
                    row["added_ms"] = (
                        row["adapted"]["total_ms"] - row["native"]["total_ms"]
                    )
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    errors.append(row)
                rows.append(row)
    after = {
        name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in before
    }
    values = [row["added_ms"] for row in rows if "added_ms" in row]
    summaries = []
    for name in cases():
        for phase in ("class_cache_cold", "class_cache_warm"):
            group = [
                r
                for r in rows
                if r["case"] == name and r["phase"] == phase and "added_ms" in r
            ]
            if group:
                summaries.append(
                    {
                        "case": name,
                        "phase": phase,
                        "added_ms": summary([r["added_ms"] for r in group]),
                        "adapted_rewrite_ms": summary(
                            [r["adapted"]["rewrite_ms"] for r in group]
                        ),
                        "native_compile_ms": summary(
                            [r["native"]["compile_ms"] for r in group]
                        ),
                        "adapted_compile_ms": summary(
                            [r["adapted"]["compile_ms"] for r in group]
                        ),
                    }
                )
    result = {
        "format": "scheme31-guidance-unicode-latency-v1",
        "model_vocab_size": runtime.model_vocab_size,
        "profile_id": runtime.profile_id,
        "setup_excluded_ms": setup_ms,
        "public_rules_load": {
            "cold_ms": cold_load_ms,
            "hot_ms": hot_load_ms,
            "compressed_bytes": RULES_PATH.stat().st_size,
        },
        "class_translation": class_rows,
        "records": rows,
        "summaries": summaries,
        "errors": errors,
        "max_added_ms": max(values) if values else None,
        "threshold_added_ms": args.added_ms_limit,
        "threshold_passed": bool(values)
        and not errors
        and before == after
        and max(values) < args.added_ms_limit,
        "source_unchanged": before == after,
        "source_sha256": before,
        "scope": "component timing only; excludes routing/native prevalidation/tokenizer setup/masks/model/network; no compiled-matcher cache on either side",
        "canonical_artifact_supplied": tokenization is not None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("max_added_ms", "threshold_passed", "source_unchanged")
            }
        )
    )


if __name__ == "__main__":
    main()

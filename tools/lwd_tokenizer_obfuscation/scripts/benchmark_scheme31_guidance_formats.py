"""Isolated Guidance format rewrite/grammar-ready latency comparison.

Run only after source freeze and without concurrent validation jobs. This is a
component benchmark: tokenizer startup, native request validation, routing,
network, first mask generation and model execution are excluded. Guidance's
vLLM backend creates a new LLMatcher per call; repeated-schema rows do not claim
an XGrammar-like CompiledGrammar cache hit.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import statistics
import time
from pathlib import Path

import llguidance
import llguidance.hf
from transformers import AutoTokenizer
from vllm.v1.structured_output.backend_guidance import serialize_guidance_grammar
from vllm.v1.structured_output.backend_types import StructuredOutputOptions

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_guidance_frontend import rewrite_guidance_constraint
from mixed_tokenizer.scheme31_guidance_runtime import build_guidance_tokenizer

ROOT = Path(__file__).resolve().parents[1]


def source_snapshot():
    """Detect edits during timing; changing code invalidates the entire run."""
    paths = sorted((ROOT / "src/mixed_tokenizer").glob("*.py")) + [Path(__file__)]
    import vllm.v1.structured_output.backend_guidance as native_backend

    paths.append(Path(native_backend.__file__))
    return {
        str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def schemas():
    """Typical Agent URI operands plus invariant-format controls."""
    return {
        "uri_simple": {"type": "string", "format": "uri"},
        "uri_pattern_length": {
            "type": "string",
            "format": "uri",
            "pattern": "^https?:",
            "minLength": 8,
            "maxLength": 256,
        },
        "uri_existing_allof": {
            "type": "string",
            "format": "uri",
            "pattern": "^https?:",
            "allOf": [{"minLength": 8}, {"maxLength": 256}],
        },
        "uri_nullable": {"type": ["string", "null"], "format": "uri"},
        "agent_tool_arguments": {
            "type": "object",
            "properties": {
                "repository": {"type": "string", "format": "uri"},
                "callback": {"$ref": "#/$defs/endpoint"},
                "revision": {"type": "string", "maxLength": 40},
            },
            "required": ["repository", "callback"],
            "additionalProperties": False,
            "$defs": {"endpoint": {"type": "string", "format": "uri"}},
        },
        "email_length_control": {
            "type": "string",
            "format": "email",
            "maxLength": 128,
        },
        "uuid_control": {"type": "string", "format": "uuid"},
    }


def fresh_schema(schema, index):
    """A distinct, meaningful bound yields new schemas within one backend life."""
    result = copy.deepcopy(schema)
    if result.get("type") == "object":
        result["properties"]["revision"]["maxLength"] = 40 + index
    else:
        result["maxLength"] = 512 + index
    return result


def timed_compile(tokenizer, schema, options, *, permutation=None):
    started = time.perf_counter_ns()
    current = schema
    if permutation is not None:
        current = rewrite_guidance_constraint("json", schema, permutation)
    rewritten = time.perf_counter_ns()
    # Both sides pass the same wire type into the real vLLM serializer. Include
    # json.dumps on both sides; the adapted schema may be larger after expansion.
    wire = json.dumps(current, ensure_ascii=True, allow_nan=False)
    grammar = serialize_guidance_grammar(StructuredOutputOptions.JSON, wire, **options)
    serialized = time.perf_counter_ns()
    matcher = llguidance.LLMatcher(tokenizer, grammar, log_level=0)
    error = matcher.get_error()
    compiled = time.perf_counter_ns()
    if error:
        raise ValueError(error)
    return {
        "rewrite_ms": (rewritten - started) / 1e6,
        "serialize_ms": (serialized - rewritten) / 1e6,
        "compile_ms": (compiled - serialized) / 1e6,
        "total_ms": (compiled - started) / 1e6,
        "wire_bytes": len(wire.encode("utf-8")),
        "grammar_bytes": len(grammar.encode("utf-8")),
    }


def summary(values):
    ordered = sorted(values)
    return {
        "count": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "max": max(values),
        "p95_nearest_rank": ordered[max(0, (95 * len(values) + 99) // 100 - 1)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Original HF tokenizer path"
    )
    parser.add_argument(
        "--runtime", type=Path, required=True, help="Mixed tokenizer artifact"
    )
    parser.add_argument(
        "--mapping", type=Path, required=True, help="Trusted-only bound pi file"
    )
    parser.add_argument(
        "--config", type=Path, help="Guidance backend small configuration JSON"
    )
    parser.add_argument(
        "--tokenization-artifact", type=Path, help="Bound canonical forcing artifact"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=9)
    parser.add_argument("--added-ms-limit", type=float, default=20.0)
    parser.add_argument("--case", action="append", choices=sorted(schemas()))
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")
    before = source_snapshot()
    setup_start = time.perf_counter_ns()
    runtime = MixedTokenizer.from_file(args.runtime)
    permutation = load_trusted_mapping(
        args.mapping,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    original = AutoTokenizer.from_pretrained(
        args.source, local_files_only=True, trust_remote_code=False
    )
    native_tokenizer = llguidance.hf.from_tokenizer(original, runtime.model_vocab_size)
    tokenization = (
        json.loads(args.tokenization_artifact.read_text())
        if args.tokenization_artifact
        else None
    )
    mixed_tokenizer = build_guidance_tokenizer(
        runtime, runtime.model_vocab_size, tokenization_document=tokenization
    )
    setup_ms = (time.perf_counter_ns() - setup_start) / 1e6
    config = json.loads(args.config.read_text()) if args.config else {}
    options = {
        key: bool(config.get(key, False))
        for key in ("disable_any_whitespace", "disable_additional_properties")
    }
    records, aggregates, errors = [], [], []
    for name, base_schema in schemas().items():
        if args.case and name not in args.case:
            continue
        # first_use is one unprimed call in this process; fresh_schema varies an
        # effective bound; repeated_schema reuses exactly the original schema.
        for phase, count in (
            ("first_use", 1),
            ("fresh_schema", args.iterations),
            ("repeated_schema", args.iterations),
        ):
            stage_rows = []
            for index in range(count):
                schema = (
                    fresh_schema(base_schema, index)
                    if phase == "fresh_schema"
                    else base_schema
                )
                row = {"case": name, "phase": phase, "iteration": index}
                order = (
                    ("native", "adapted") if index % 2 == 0 else ("adapted", "native")
                )
                row["order"] = list(order)
                try:
                    for side in order:
                        row[side] = timed_compile(
                            native_tokenizer if side == "native" else mixed_tokenizer,
                            schema,
                            options,
                            permutation=permutation if side == "adapted" else None,
                        )
                    row["added_ms"] = (
                        row["adapted"]["total_ms"] - row["native"]["total_ms"]
                    )
                    stage_rows.append(row)
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    errors.append(row)
                records.append(row)
            if stage_rows:
                aggregates.append(
                    {
                        "case": name,
                        "phase": phase,
                        "native_total_ms": summary(
                            [r["native"]["total_ms"] for r in stage_rows]
                        ),
                        "adapted_total_ms": summary(
                            [r["adapted"]["total_ms"] for r in stage_rows]
                        ),
                        "added_ms": summary([r["added_ms"] for r in stage_rows]),
                        "adapted_rewrite_ms": summary(
                            [r["adapted"]["rewrite_ms"] for r in stage_rows]
                        ),
                    }
                )
    after = source_snapshot()
    valid = [r["added_ms"] for r in records if "added_ms" in r]
    output = {
        "format": "scheme31-guidance-format-latency-v1",
        "llguidance_version": importlib.metadata.version("llguidance"),
        "profile_id": runtime.profile_id,
        "model_vocab_size": runtime.model_vocab_size,
        "options": options,
        "setup_excluded_ms": setup_ms,
        "canonical_artifact_supplied": tokenization is not None,
        "scope": "rewrite + wire/grammar serialization + native LLMatcher construction; no mask, routing, request validation, network or model",
        "cache_note": "Guidance creates a fresh matcher on every call; repeated_schema means repeated input, not a compiled-object cache hit. Only the first recorded call is process-global cold; other first_use rows are per-case first use.",
        "source_unchanged": before == after,
        "source_sha256": before,
        "threshold_added_ms": args.added_ms_limit,
        "max_added_ms": max(valid) if valid else None,
        "threshold_passed": bool(valid)
        and not errors
        and before == after
        and max(valid) < args.added_ms_limit,
        "errors": errors,
        "summaries": aggregates,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: output[key]
                for key in ("source_unchanged", "max_added_ms", "threshold_passed")
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

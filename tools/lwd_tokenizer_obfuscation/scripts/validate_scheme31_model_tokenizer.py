"""Validate a full model tokenizer with shared random tiny-model weights.

This harness is deliberately independent of the model architecture being
studied: it exercises the official tokenizer's complete ID space with a tiny
surrogate, not the original model's quality, attention, MTP or multimodal path.
It reuses the project's real HTTP helpers and deployment preparation; it never
patches source identities, substitutes a chat template or reduces a vocabulary.

Run ``--phase prepare`` first when deployment preparation and HTTP execution
must be separated, then ``--phase verify --output <same directory>``. ``all``
does both. Original assets and the private permutation remain trusted inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import run_scheme31_startup_e2e as startup
from validate_scheme31_guidance_online import PROBE, events, execute, source_hashes

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_startup import obfuscation_service_arguments
from mixed_tokenizer.scheme31_startup_catalog import prepare_model_startup
from mixed_tokenizer.transport import encode_envelope

FORMAT = "scheme31-full-model-tokenizer-validation-v1"
BACKENDS = ("xgrammar", "guidance")


def selected_backends(values):
    """Validate an explicit native-capability subset without extending support."""
    values = tuple(values)
    if (
        not values
        or len(values) != len(set(values))
        or not set(values) <= set(BACKENDS)
    ):
        raise ValueError("backends must be a nonempty unique supported subset")
    return values


def file_digest(path: Path) -> str:
    """Hash large weight files without another full in-memory weight copy."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_bytes(canonical_json(value))


def service_arguments(model, source, mode, port=8000, *, trust_remote_code=False):
    """Keep the actual native tokenizer mode explicit in both preparation/runs."""
    arguments = startup.service_args(Path(model), Path(source), port) + [
        "--tokenizer-mode",
        mode,
    ]
    if trust_remote_code:
        arguments.append("--trust-remote-code")
    return arguments


def backend_arguments(backend):
    return ["--structured-outputs-config", json.dumps({"backend": backend})]


def vocabulary_audit(reference, runtime, permutation, native_vocab) -> dict:
    """Check every real ID and its mixed bytes, not just vocabulary widths.

    Empty/padded output slots are kept in model_vocab_size but are not invented
    as real source tokens. Both the tokenizer's ID set and the model width are
    recorded so a reduced or reindexed vocabulary cannot pass this audit.
    """
    original = dict(reference.vocab)
    original.update(
        (entry["id"], entry["content"].encode("utf-8"))
        for entry in reference.tokenizer["added_tokens"]
    )
    source_ids = set(original)
    native_ids = set(native_vocab.values())
    mixed_ids = set(runtime.vocab_bytes)
    if source_ids != native_ids or source_ids != mixed_ids:
        raise AssertionError(
            "complete tokenizer ID sets differ: "
            f"source={len(source_ids)}, native={len(native_ids)}, "
            f"mixed={len(mixed_ids)}; "
            f"missing_native={sorted(source_ids - native_ids)[:8]}, "
            f"missing_mixed={sorted(source_ids - mixed_ids)[:8]}"
        )
    if runtime.model_vocab_size != reference.vocab_size:
        raise AssertionError("mixed model width differs from original model vocabulary")
    if source_ids and max(source_ids) >= runtime.model_vocab_size:
        raise AssertionError("a source token ID is outside the complete model width")
    mismatches = [
        tid
        for tid, data in original.items()
        if runtime.vocab_bytes[tid] != permutation.apply(data)
    ]
    if mismatches:
        raise AssertionError(f"per-ID mixed bytes differ at IDs {mismatches[:8]}")
    return {
        "status": "PASS",
        "model_vocab_size": runtime.model_vocab_size,
        "real_token_count": len(source_ids),
        "padded_slots": runtime.model_vocab_size - len(source_ids),
        "all_real_ids_compared": len(source_ids),
        "all_real_token_bytes_compared": len(source_ids),
        "full_id_set_sha256": hashlib.sha256(
            canonical_json(sorted(source_ids))
        ).hexdigest(),
        "vocabulary_reduced": False,
    }


def weight_audit(native_model, mixed_model, expected_width):
    """Require byte-identical weights and a full-width embedding/output head."""
    from safetensors import safe_open

    native_model, mixed_model = Path(native_model), Path(mixed_model)
    a_files = sorted(path.name for path in native_model.glob("*.safetensors"))
    b_files = sorted(path.name for path in mixed_model.glob("*.safetensors"))
    if not a_files or a_files != b_files:
        raise AssertionError("native/mixed safetensors file sets differ or are empty")
    weights = {}
    shapes = {}
    for filename in a_files:
        checksum = file_digest(native_model / filename)
        if checksum != file_digest(mixed_model / filename):
            raise AssertionError(f"native/mixed weight bytes differ: {filename}")
        weights[filename] = checksum
        with safe_open(native_model / filename, framework="pt") as tensors:
            for name in tensors.keys():  # noqa: SIM118 - safe_open exposes keys(), not a mapping iterator
                if name.endswith(("embed_tokens.weight", "lm_head.weight")):
                    shapes[name] = list(tensors.get_slice(name).get_shape())
    config = load_json(native_model / "config.json")
    mixed_config = load_json(mixed_model / "config.json")
    if config != mixed_config:
        raise AssertionError("native/mixed tiny model configurations differ")
    text_config = config.get("text_config", config)
    if text_config.get("vocab_size") != expected_width:
        raise AssertionError(
            "tiny model config reduced or changed the vocabulary width"
        )
    if not any(name.endswith("embed_tokens.weight") for name in shapes):
        raise AssertionError("tiny model checkpoint has no identifiable embedding")
    if not text_config.get("tie_word_embeddings", False) and not any(
        name.endswith("lm_head.weight") for name in shapes
    ):
        raise AssertionError("untied tiny model checkpoint has no output head")
    if any(shape[0] != expected_width for shape in shapes.values()):
        raise AssertionError(
            "embedding/output head does not retain the full vocabulary"
        )
    return {
        "status": "PASS",
        "weights_sha256": weights,
        "vocabulary_tensor_shapes": shapes,
        "architecture": config.get("architectures"),
        "original_model_forward_tested": False,
    }


def prompt_cases(special_token=None):
    prompts = [
        ("english", "Review the parser fix and explain the result."),
        ("chinese", "请检查这段代码，说明错误和修复方案。"),
        ("indentation", "def fn(x):\n    return x + 1\n\n  # review\tresult"),
        ("unicode", "cafe\u0301 café K K k 😀 中文 日本語 한국어"),
        ("punctuation", 'JSON: {"path":"src/a.py","count":12}\n<tool>read</tool>'),
    ]
    if special_token:
        prompts.append(
            ("literal_model_special_token", "before" + special_token + "after")
        )
    return prompts


def request_cases(backend, special_token=None):
    """Use common agent inputs, plus native backend-specific constraint syntax."""
    prompt = "Return the requested coding-agent result. 中文说明"
    rows = [
        {"name": "plain_" + name, "prompt": text, "options": {"max_tokens": 8}}
        for name, text in prompt_cases(special_token)
    ]
    rows += [
        {
            "name": "plain_sse",
            "prompt": prompt,
            "options": {"max_tokens": 8, "stream": True},
        },
        {"name": "choice", "constraint": {"choice": ["bug", "fix"]}},
        {"name": "regex_identifier", "constraint": {"regex": "[gik]{2,4}"}},
        {"name": "regex_code_indent", "constraint": {"regex": "    def fn"}},
        {"name": "regex_chinese", "constraint": {"regex": "(修复|测试){1,2}"}},
        {
            "name": "agent_json",
            "constraint": {
                "json": {
                    "type": "object",
                    "properties": {
                        "action": {"enum": ["read", "edit"]},
                        "path": {"const": "src/fix.py"},
                    },
                    "required": ["action", "path"],
                    "additionalProperties": False,
                }
            },
        },
        {
            "name": "stop_string",
            "constraint": {"regex": "gikstoprest"},
            "options": {"stop": ["stop"]},
        },
        {"name": "constraint_cache_hit", "constraint": {"regex": "[gik]{2,4}"}},
    ]
    if backend == "guidance":
        rows += [
            {"name": "unicode_han", "constraint": {"regex": r"\p{Han}{1,2}"}},
            {"name": "unicode_casefold", "constraint": {"regex": "(?i:k)"}},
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
            {"name": "lark", "constraint": {"grammar": 'start: "  hello"'}},
        ]
    else:
        rows.append({"name": "ebnf", "constraint": {"grammar": 'root ::= "  hello"'}})
    return [{"prompt": prompt, **row} for row in rows]


def prepare(args):
    """Prepare immutable startup variants; do not launch an HTTP service."""
    output = args.output.resolve()
    backends = selected_backends(getattr(args, "backends", BACKENDS))
    output.mkdir(parents=True, exist_ok=False)
    source, demo = args.source_dir.resolve(), args.demo.resolve()
    runtime = MixedTokenizer.from_file(
        demo / "tokenizer-build/runtime/mixed_tokenizer.json"
    )
    mapping = load_trusted_mapping(
        demo / "tokenizer-build/trusted/byte_permutation.json",
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    reference = load_reference(source)
    # The reviewed tiktoken loader executes hash-bound local source only. A
    # generic HF fixture must not silently enable arbitrary remote code.
    trusted_source_code = reference.tokenizer["model"]["type"] == "Tiktoken"
    from vllm.tokenizers import get_tokenizer

    native = get_tokenizer(
        str(source),
        tokenizer_mode=args.tokenizer_mode,
        trust_remote_code=trusted_source_code,
    )
    audit = vocabulary_audit(reference, runtime, mapping, native.get_vocab())
    audit["weights"] = weight_audit(
        args.native_model, demo / "service/model", runtime.model_vocab_size
    )
    frontend = TrustedFrontend(
        source,
        mapping,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
        expected_source_files=runtime.source_files_sha256,
    )
    special = next(
        (
            row["content"]
            for row in reference.tokenizer["added_tokens"]
            if row.get("special")
        ),
        None,
    )
    audit["prompt_ids"] = []
    for name, prompt in prompt_cases(special):
        original = native.encode(prompt, add_special_tokens=False)
        transformed = encode_envelope(
            serialize_envelope(frontend.prepare_text(prompt)), runtime
        )
        audit["prompt_ids"].append(
            {
                "name": name,
                "native_ids": original,
                "mixed_ids": transformed,
                "status": "PASS" if original == transformed else "MISMATCH",
            }
        )
    if any(row["status"] != "PASS" for row in audit["prompt_ids"]):
        write_json(output / "asset-audit.json", audit)
        raise AssertionError(
            "native/mixed prompt IDs differ before HTTP; inspect asset-audit.json"
        )
    manifests = {}
    for backend in backends:
        manifest = prepare_model_startup(
            demo,
            source,
            output / "catalog",
            service_arguments(
                args.native_model,
                source,
                args.tokenizer_mode,
                trust_remote_code=trusted_source_code,
            )
            + backend_arguments(backend),
        )
        manifests[backend] = {
            "path": str(manifest.resolve()),
            "sha256": file_digest(manifest),
        }
    plan = {
        "format": FORMAT,
        "source_dir": str(source),
        "native_model": str(args.native_model.resolve()),
        "demo": str(demo),
        "tokenizer_mode": args.tokenizer_mode,
        "trust_remote_code": trusted_source_code,
        "backends": list(backends),
        "source_identity": load_json(
            demo / "tokenizer-build/runtime/mixed_tokenizer.json"
        )["payload"]["source"],
        "profile_id": runtime.profile_id,
        "artifact_digest": runtime.artifact_digest,
        "manifests": manifests,
        "cases": {backend: request_cases(backend, special) for backend in backends},
        "audit": audit,
    }
    write_json(output / "asset-audit.json", audit)
    write_json(output / "plan.json", plan)
    print(f"Prepared native backends {backends}: {output / 'plan.json'}", flush=True)


def compare_results(native, mixed, mapping):
    """Keep rejection evidence separate from successful generation equality."""
    if native["status"] == mixed["status"] == "GENERATED":
        restored = startup.restore(mixed["result"], mapping)
        original = native["result"]
        checks = {
            name: original[name] == restored[name]
            for name in ("ids", "prompt_ids", "finish_reason")
        }
        # Missing IDs on both sides are not positive ID-equality evidence.
        checks["id_fields_present"] = all(
            isinstance(result.get(name), list)
            for result in (original, restored)
            for name in ("ids", "prompt_ids")
        )
        checks["restored_text"] = original["text"] == restored["restored_text"]
        return {
            "status": "PASS" if all(checks.values()) else "MISMATCH",
            "checks": checks,
            "restored_text": restored["restored_text"],
        }
    if native["status"] == mixed["status"] == "HTTP_ERROR":
        return {
            "status": "BOTH_HTTP_REJECTED",
            "same_http_status": native["http_status"] == mixed["http_status"],
            "generation_equality_verified": False,
        }
    return {"status": "ERROR_OBSERVED", "generation_equality_verified": False}


def safe_execute(base, case, client=None):
    """Record trusted rewrite failures separately; do not call them HTTP rejects."""
    try:
        return execute(base, case["prompt"], case, client)
    except Exception as error:  # noqa: BLE001 - a case failure must remain reportable
        return {
            "status": "CLIENT_OR_PROTOCOL_ERROR",
            "error_type": type(error).__name__,
            "error": str(error),
        }


def verify(args):
    output = args.output.resolve()
    plan = load_json(output / "plan.json")
    backends = selected_backends(plan.get("backends", plan.get("manifests", {})))
    if plan.get("format") != FORMAT or set(plan["manifests"]) != set(backends):
        raise ValueError("plan must contain exactly the selected native deployments")
    if (output / "results.json").exists():
        raise ValueError(
            "results already exist; use a new output directory for a new run"
        )
    probe = output / "probe"
    probe.mkdir(exist_ok=True)
    (probe / "sitecustomize.py").write_text(PROBE)
    before = source_hashes()
    rows = []
    lifetimes = []
    source, demo, native_model = (
        Path(plan[key]) for key in ("source_dir", "demo", "native_model")
    )
    weight_audit(
        native_model, demo / "service/model", plan["audit"]["model_vocab_size"]
    )
    for backend in backends:
        entry = plan["manifests"][backend]
        manifest = Path(entry["path"])
        if file_digest(manifest) != entry["sha256"]:
            raise ValueError(f"prepared startup manifest changed: {backend}")
        baseline = {}
        for mixed in (False, True):
            label = backend + ("-mixed" if mixed else "-native")
            port = startup.http.free_port()
            service_model = demo / "service/model" if mixed else native_model
            tokenizer = output / "original-tokenizer-absent" if mixed else source
            command = (
                [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
                + service_arguments(
                    service_model,
                    tokenizer,
                    plan["tokenizer_mode"],
                    port,
                    trust_remote_code=plan.get("trust_remote_code", False),
                )
                + backend_arguments(backend)
            )
            environment = startup.environment(output, label)
            if mixed:
                command += obfuscation_service_arguments(manifest)
            else:
                environment["SCHEME31_NATIVE_BASELINE"] = "1"
            with startup.http.server(command, environment, output / f"{label}.log") as (
                base,
                pid,
            ):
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
                plain_checked = False
                for case in plan["cases"][backend]:
                    # Ordinary requests run first; inspect the last plain
                    # request before any constraint can initialize a backend.
                    if mixed and not plain_checked and case.get("constraint"):
                        counts = events(output / f"{label}-calls.jsonl")
                        initialized = sum(
                            counts.get(name, 0)
                            for name in (
                                "init_xgrammar_backend",
                                "init_guidance_tokenizer",
                            )
                        )
                        rows.append(
                            {
                                "backend": backend,
                                "name": "ordinary_requests_do_not_initialize_grammar",
                                "status": "PASS" if initialized == 0 else "MISMATCH",
                                "events": counts,
                            }
                        )
                        plain_checked = True
                    result = safe_execute(base, case, client)
                    if not mixed:
                        baseline[case["name"]] = result
                        continue
                    row = {
                        "backend": backend,
                        "name": case["name"],
                        "request": case,
                        "native": baseline[case["name"]],
                        "mixed": result,
                    }
                    row.update(
                        compare_results(baseline[case["name"]], result, client.mapping)
                    )
                    rows.append(row)
                    write_json(output / "partial-results.json", rows)
                    print(backend, case["name"], row["status"], flush=True)
                lifetimes.append(
                    {
                        "label": label,
                        "pid": pid,
                        "command": command,
                        "events": events(output / f"{label}-calls.jsonl"),
                    }
                )
            if not mixed:
                write_json(output / f"{backend}-native-results.json", baseline)
    after = source_hashes()
    if before != after:
        raise AssertionError(
            "runtime source changed during validation; evidence is invalid"
        )
    counts = dict(Counter(row["status"] for row in rows))
    report = {
        "format": FORMAT,
        "plan_sha256": file_digest(output / "plan.json"),
        "scope": "Real CPU completions with shared random tiny weights and the complete official tokenizer; finite functional evidence, not original model/MTP/multimodal or performance validation.",
        "chat_scope": "No synthetic Jinja template is substituted. Native model-specific chat rendering is outside this completion harness.",
        "native_baseline": "Only the project's forced obfuscation activation hook is disabled; native tokenizer, backend, model runner and sampler are unchanged.",
        "audit": plan["audit"],
        "source_identity": plan["source_identity"],
        "tokenizer_mode": plan["tokenizer_mode"],
        "trust_remote_code": plan.get("trust_remote_code", False),
        "backends": list(backends),
        "status_counts": counts,
        "all_checks_passed": bool(rows) and set(counts) == {"PASS"},
        "service_lifetimes": lifetimes,
        "rows": rows,
        "source_sha256": before,
    }
    write_json(output / "results.json", report)
    print(json.dumps(counts, ensure_ascii=False), flush=True)
    return report["all_checks_passed"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare", "verify", "all"), default="all")
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--native-model", type=Path)
    parser.add_argument("--demo", type=Path)
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=BACKENDS)
    parser.add_argument(
        "--tokenizer-mode",
        default="auto",
        help="Actual native vLLM mode, e.g. auto/hf/deepseek_v4; never inferred from a replacement template",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.phase != "verify":
        missing = [
            name
            for name in ("source_dir", "native_model", "demo")
            if getattr(args, name) is None
        ]
        if missing:
            parser.error(
                "prepare/all requires "
                + ", ".join("--" + name.replace("_", "-") for name in missing)
            )
    return args


def main():
    args = parse_args()
    if args.phase in ("prepare", "all"):
        prepare(args)
    if args.phase in ("verify", "all") and not verify(args):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Real native-tokenizer canonical and full-mask probes for a prepared matrix.

Run only against prepared run.json files. This script never builds a tokenizer
replacement, patches native support, changes forcing or adds a schema gate.
The Kimi Guidance cell records the native rejection without a fallback bridge.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROTOTYPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROTOTYPE / "scripts"))
import run_scheme31_product_coverage as xg_helpers
from verify_scheme31_guidance import extra_cases
from vllm.tokenizers import get_tokenizer
from vllm.v1.structured_output.backend_guidance import (
    GuidanceBackend,
    serialize_guidance_grammar,
)
from vllm.v1.structured_output.backend_types import StructuredOutputOptions
from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import load_json
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.reference import validate_source_file_binding
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_guidance_debug import compare_guidance_masks
from mixed_tokenizer.scheme31_guidance_frontend import rewrite_guidance_constraint
from mixed_tokenizer.scheme31_guidance_runtime import build_guidance_tokenizer
from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY
from mixed_tokenizer.scheme31_rewriter import rewrite_native_constraint
from mixed_tokenizer.scheme31_runtime import REGISTRY_ENV
from mixed_tokenizer.transport import encode_envelope
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, document):
    Path(path).write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")


def source_snapshot():
    from validate_scheme31_guidance_online import source_hashes

    return source_hashes()


def configuration():
    return SimpleNamespace(
        structured_outputs_config=SimpleNamespace(
            disable_any_whitespace=False, disable_additional_properties=False
        ),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="llama")),
        speculative_config=None,
    )


def load_context(run):
    demo, source = Path(run["demo"]), Path(run["source_dir"])
    runtime_path = demo / "tokenizer-build/runtime/mixed_tokenizer.json"
    mapping_path = demo / "tokenizer-build/trusted/byte_permutation.json"
    runtime = MixedTokenizer.from_file(runtime_path)
    validate_source_file_binding(source, runtime.source_files_sha256)
    pi = load_trusted_mapping(
        mapping_path,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    native = get_tokenizer(
        str(source),
        tokenizer_mode=run["tokenizer_mode"],
        trust_remote_code=bool(run.get("trust_remote_code", False)),
        local_files_only=True,
    )
    if runtime.model_vocab_size != run.get(
        "model_vocab_size", runtime.model_vocab_size
    ):
        raise ValueError("run metadata does not match the complete model width")
    inputs = [runtime_path, mapping_path, demo / "service/scheme31-config.json"]
    if "guidance" in run["selected_backends"]:
        inputs.append(demo / "guidance-tokenization.json")
    return SimpleNamespace(
        run=run,
        demo=demo,
        source=source,
        runtime=runtime,
        pi=pi,
        native=native,
        input_paths=inputs,
    )


def control_literals(native):
    values = list(getattr(native, "all_special_tokens", ()) or ())
    get_added = getattr(native, "get_added_vocab", None)
    if callable(get_added):
        values.extend(get_added())
    result = list(
        dict.fromkeys(value for value in values if isinstance(value, str) and value)
    )
    return result


def canonical_texts(native):
    cases = [
        ("typical", text)
        for text in (
            "",
            "  hello",
            "    def fn",
            "\t  def fn():\r\n    return x + 1\n",
            "I'm I'M we've WE'VE we'll we're she'd he'd it'ſ",
            "Kg Kg kg KG kG ſ s S",
            "123456789 12.34",
            "中文编码测试 日本語 한국어",
            "cafe\u0301 café a\u0345\u0301",
            "\u1100\u1161\u11a8",
            "😀\u200d🧑",
            "αΑ σΣς\tГгKKk",
            'JSON: {"path":"src/fix.py","count":12}',
            "hello\n\n ",
            "src/GLM5/./Minimax_M3.py",
            "汉字Hanzi漢字/abc'LL//\n",
        )
    ]
    rng = random.Random(20261120)
    for _ in range(100):
        points = [rng.randrange(0x110000) for _ in range(rng.randrange(1, 20))]
        cases.append(
            (
                "seeded_unicode",
                "".join(
                    chr(point) for point in points if not 0xD800 <= point <= 0xDFFF
                ),
            )
        )
    for token in control_literals(native):
        cases.extend(
            (("added_literal", token), ("added_in_text", "before" + token + "after"))
        )
    return cases


def compare_byte_views(original, transformed, pi):
    differences = []
    mismatches = 0
    for tid, (left, right) in enumerate(zip(original, transformed)):
        if pi.apply(left) != right:
            mismatches += 1
            if len(differences) < 16:
                differences.append(
                    {
                        "token_id": tid,
                        "native_hex": left.hex(),
                        "mixed_hex": right.hex(),
                        "expected_mixed_hex": pi.apply(left).hex(),
                    }
                )
    return {
        "status": "PASS"
        if len(original) == len(transformed) and mismatches == 0
        else "MISMATCH",
        "native_width": len(original),
        "mixed_width": len(transformed),
        "mismatch_count": mismatches,
        "differences": differences,
    }


def canonical(context, output):
    runtime, native, pi = context.runtime, context.native, context.pi
    frontend = TrustedFrontend(
        context.source,
        pi,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
        expected_source_files=runtime.source_files_sha256,
    )
    groups = defaultdict(Counter)
    differences, cases = [], canonical_texts(native)
    for group, text in cases:
        a = native.encode(text, add_special_tokens=False)
        b = encode_envelope(serialize_envelope(frontend.prepare_text(text)), runtime)
        status = "PASS" if a == b else "MISMATCH"
        groups[group][status] += 1
        if status != "PASS" and len(differences) < 20:
            differences.append(
                {"group": group, "text": text, "native_ids": a, "mixed_ids": b}
            )
    document = {
        "scope": "finite native prompt-ID/canonical callback cases plus complete per-ID byte views; no model forward",
        "input_case_count": len(cases),
        "input_groups": dict(groups),
        "input_differences": differences,
    }
    if "guidance" in context.run["selected_backends"]:
        if not GuidanceBackend.is_tokenizer_supported(native):
            raise ValueError(
                "selected Guidance cell is outside the actual native support"
            )
        a_ti = GuidanceBackend(
            configuration(), native, runtime.model_vocab_size
        ).ll_tokenizer
        tokenization = load_json(context.demo / "guidance-tokenization.json")
        b_ti = build_guidance_tokenizer(runtime, runtime.model_vocab_size, tokenization)
        document["guidance_byte_view"] = compare_byte_views(
            [a_ti.decode_bytes([tid]) for tid in range(runtime.model_vocab_size)],
            [b_ti.decode_bytes([tid]) for tid in range(runtime.model_vocab_size)],
            pi,
        )
        groups, differences = defaultdict(Counter), []
        for group, text in cases:
            a = a_ti.tokenize_str(text)
            b = b_ti.tokenize_str(pi.apply(text.encode()).decode())
            status = "PASS" if a == b else "MISMATCH"
            groups[group][status] += 1
            if status != "PASS" and len(differences) < 20:
                differences.append(
                    {"group": group, "text": text, "native_ids": a, "mixed_ids": b}
                )
        malformed = [bytes([value]) for value in range(0x80, 256)] + [
            b"a\xe4\xb8",
            b"\xff\x00\xc0\xaf",
            b"\xed\xa0\x80",
            b"g\xf0\x9f\x98",
            b"\x80 hello\x81",
        ]
        for value in malformed:
            a, b = a_ti.tokenize_bytes(value), b_ti.tokenize_bytes(pi.apply(value))
            status = "PASS" if a == b else "MISMATCH"
            groups["native_invalid_utf8_fallback"][status] += 1
            if status != "PASS" and len(differences) < 20:
                differences.append(
                    {"input_hex": value.hex(), "native_ids": a, "mixed_ids": b}
                )
        document["guidance_canonical_groups"] = dict(groups)
        document["guidance_canonical_differences"] = differences
    save(output / "canonical.json", document)
    return document


def xgrammar_cases(native):
    cases = load_json(PROTOTYPE / "tests/data/scheme31_extended_cases.json")
    for index, choices in enumerate(
        (
            ["build", "test"],
            ["pass", "fail"],
            ["修改源码", "运行测试"],
            ["git status", "git diff"],
            ["修复", "retry", "done"],
        )
    ):
        cases.append(
            {
                "id": f"model_choice_{index + 1:02d}",
                "category": "choice",
                "request": {"choice": choices},
                "valid_outputs": choices,
                "invalid_outputs": ["unknown"],
            }
        )
    markers = control_literals(native)[:5]
    for index, marker in enumerate(markers):
        cases.append(
            {
                "id": f"native_marker_{index + 1:02d}",
                "category": "native_marker_literal",
                "request": {
                    "grammar": "root ::= " + json.dumps(marker, ensure_ascii=False)
                },
                "valid_outputs": [marker],
                "invalid_outputs": ["unknown"],
            }
        )
    return cases


def model_bound_id_cases(context, backend):
    """Keep historical corpus intact; supplement with this model's valid IDs."""
    native, runtime = context.native, context.runtime
    special_ids = set(getattr(native, "all_special_ids", ()) or ())
    stops = set(runtime.control_ids["tokenizer_eos"]) | set(
        runtime.control_ids["generation_eos"]
    )
    ordinary = list(
        dict.fromkeys(
            token_id
            for text in ("a", "0", "中", " ", "git", "x")
            for token_id in native.encode(text, add_special_tokens=False)
            if token_id not in special_ids
        )
    )
    special = sorted(special_ids - stops)
    if len(ordinary) < 3 or not special:
        raise ValueError(
            "model-bound probe requires three ordinary IDs and a non-EOS special ID"
        )
    a, b, c, s = *ordinary[:3], special[0]

    def token(ids):
        return (
            "Token(" + ", ".join(map(str, ids)) + ")"
            if backend == "xgrammar"
            else "<[" + ",".join(map(str, ids)) + "]>"
        )

    def exclude(tid):
        return f"ExcludeToken({tid})" if backend == "xgrammar" else f"<[^{tid}]>"

    examples = (
        ("ordinary_one", token([a]), [[a]], [[b]]),
        ("ordinary_choice", token([a, b]), [[a], [b]], [[c]]),
        ("ordinary_sequence", token([a]) + " " + token([b]), [[a, b]], [[a, c]]),
        (
            "special_tail",
            token([s]) + ' "ok"',
            [[s] + native.encode("ok", add_special_tokens=False)],
            [[s] + native.encode("bad", add_special_tokens=False)],
        ),
        ("exclude_ordinary", exclude(a), [[b]], [[a]]),
        ("exclude_special", exclude(s), [[a], [b]], [[s]]),
    )
    prefix = "root ::= " if backend == "xgrammar" else "start: "
    return [
        {
            "id": "model_bound_ids_" + name,
            "category": "model_bound_explicit_and_excluded_ids",
            "supplemental_model_bound_case": True,
            "request": {"grammar": prefix + body},
            "valid_outputs": [],
            "invalid_outputs": [],
            "valid_token_ids": valid,
            "invalid_token_ids": invalid,
            "selected_native_ids": {"ordinary": [a, b, c], "special": s},
            "notes": "IDs come from this actual native tokenizer. Candidate path labels are probes; native acceptance is recorded, not assumed.",
        }
        for name, body, valid, invalid in examples
    ]


def summarize(rows):
    categories = defaultdict(Counter)
    for row in rows:
        categories[row["category"]][row["status"]] += 1
    return {
        "case_count": len(rows),
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "categories": dict(categories),
    }


def xgrammar(context, output):
    native, runtime, pi = context.native, context.runtime, context.pi
    a_backend = XgrammarBackend(configuration(), native, runtime.model_vocab_size)
    facade = MixedVllmTokenizer(context.demo / "service/tokenizer")
    with patch.dict(
        os.environ, {REGISTRY_ENV: str(context.demo / "service/scheme31-config.json")}
    ):
        b_backend = XgrammarBackend(configuration(), facade, runtime.model_vocab_size)
    # Native service generation uses generation_config EOS in addition to TI's
    # tokenizer EOS; the same Matcher override is applied to both sides.
    stops = sorted(
        set(runtime.control_ids["tokenizer_eos"])
        | set(runtime.control_ids["generation_eos"])
    )
    a_ti = a_backend.compiler.compile_regex("a").tokenizer_info
    b_ti = b_backend.tokenizer_backend_adapter.tokenizer_info
    byte_view = compare_byte_views(a_ti.decoded_vocab, b_ti.decoded_vocab, pi)
    rows = []
    for case in xgrammar_cases(native) + model_bound_id_cases(context, "xgrammar"):
        row = copy.deepcopy(case)
        row["proof_range_gate"] = False
        kind, original = next(iter(case["request"].items()))
        a = b = None
        try:
            a = a_backend.compile_grammar(
                *xg_helpers.native_key(case["request"]), set(stops)
            ).ctx
        except Exception as error:  # noqa: BLE001 - preserve per-case native/diagnostic failures
            row["native_error"] = str(error)
        try:
            effective_kind, _, transformed = rewrite_native_constraint(
                kind, original, pi, policy=EXTENDED_POLICY
            )
            row["mixed_request"] = {effective_kind: transformed}
            b = b_backend.compile_grammar(
                *xg_helpers.native_key(row["mixed_request"]), set(stops)
            ).ctx
        except Exception as error:  # noqa: BLE001 - preserve per-case native/diagnostic failures
            row["mixed_error"] = str(error)
        if a is None or b is None:
            row["status"] = (
                "NATIVE_ERROR_BOTH_FAIL"
                if a is None and b is None
                else "MIXED_ERROR_ONLY"
                if b is None
                else "NATIVE_ERROR_ONLY"
            )
        else:
            try:
                row["string_checks"], row["token_replays"] = [], []
                token_mode = bool(case.get("valid_token_ids"))
                if not token_mode:
                    for label in ("valid_outputs", "invalid_outputs"):
                        for text in case.get(label, []):
                            row["string_checks"].append(
                                {
                                    "label": label,
                                    "native": xg_helpers.accepts(a, text=text),
                                    "mixed": xg_helpers.accepts(
                                        b, text=pi.apply(text.encode()).decode()
                                    ),
                                }
                            )
                for label in ("valid", "invalid"):
                    paths = (
                        case.get(label + "_token_ids")
                        if token_mode
                        else [
                            native.encode(text, add_special_tokens=False)
                            for text in case.get(label + "_outputs", [])
                        ]
                    )
                    for path in paths or []:
                        row["token_replays"].append(
                            {
                                "label": label,
                                "token_ids": path,
                                **xg_helpers.replay(a, b, path, stops),
                            }
                        )
                equal = all(
                    all(
                        trace[key]
                        for key in (
                            "all_masks_equal",
                            "acceptance_equal",
                            "completed_equal",
                        )
                    )
                    for trace in row["token_replays"]
                ) and all(
                    trace["native"] == trace["mixed"] for trace in row["string_checks"]
                )
                row["status"] = "PASS_SAMPLED" if equal else "MISMATCH"
            except Exception as error:  # noqa: BLE001 - preserve per-case native/diagnostic failures
                row.update(status="DIAGNOSTIC_EXCEPTION", error=str(error))
        rows.append(row)
        save(output / "xgrammar-results.json", {"status": "RUNNING", "records": rows})
        print(context.run["name"], "xgrammar", case["id"], row["status"], flush=True)
    report = {
        "backend": "xgrammar",
        "full_vocab_size": runtime.model_vocab_size,
        "byte_view": byte_view,
        "matcher_stop_override": stops,
        "historical_and_model_literal_cases": 170,
        "additional_model_bound_id_cases": 6,
        "scope": "finite complete-vocabulary masks, not all-prefix proof",
        "proof_range_gate": False,
        "records": rows,
        **summarize(rows),
    }
    report["prefixes"] = sum(
        trace["compared_prefixes"]
        for row in rows
        for trace in row.get("token_replays", [])
    )
    save(output / "xgrammar-results.json", report)
    return report


def guidance(context, output):
    native, runtime, pi = context.native, context.runtime, context.pi
    supported = GuidanceBackend.is_tokenizer_supported(native)
    if not supported:
        error = None
        try:
            GuidanceBackend(configuration(), native, runtime.model_vocab_size)
        except Exception as caught:  # noqa: BLE001 - record the native unsupported boundary
            error = str(caught)
        report = {
            "backend": "guidance",
            "status": "NATIVE_TOKENIZER_UNSUPPORTED",
            "actual_native_support_check": False,
            "native_constructor_error": error,
            "mixed_bridge_created": False,
            "case_count": 0,
        }
        save(output / "guidance-results.json", report)
        return report
    if "guidance" not in context.run["selected_backends"]:
        raise ValueError("native supports Guidance but the supplied matrix excludes it")
    a_ti = GuidanceBackend(
        configuration(), native, runtime.model_vocab_size
    ).ll_tokenizer
    b_ti = build_guidance_tokenizer(
        runtime,
        runtime.model_vocab_size,
        load_json(context.demo / "guidance-tokenization.json"),
    )
    rows = []
    for case in (
        load_json(PROTOTYPE / "tests/data/scheme31_extended_cases.json")
        + extra_cases()
        + model_bound_id_cases(context, "guidance")
    ):
        row = copy.deepcopy(case)
        row["proof_range_gate"] = False
        kind, original = next(iter(case["request"].items()))
        try:
            a = serialize_guidance_grammar(
                StructuredOutputOptions[kind.upper()], original
            )
        except Exception as error:  # noqa: BLE001 - preserve per-case native/diagnostic failures
            row.update(status="NATIVE_SERIALIZE_ERROR", error=str(error))
        else:
            try:
                transformed = rewrite_guidance_constraint(kind, original, pi)
                row["mixed_request"] = {kind: transformed}
                b = serialize_guidance_grammar(
                    StructuredOutputOptions[kind.upper()], transformed
                )
                candidate_ids = (
                    case["valid_token_ids"] + case.get("invalid_token_ids", [])
                    if case.get("valid_token_ids")
                    else [
                        native.encode(text, add_special_tokens=False)
                        for text in case["valid_outputs"] + case["invalid_outputs"]
                    ]
                )
                paths = [ids + [a_ti.eos_token] for ids in candidate_ids]
                row.update(
                    compare_guidance_masks(a_ti, b_ti, a, b, paths, max_prefixes=512)
                )
            except Exception as error:  # noqa: BLE001 - preserve per-case native/diagnostic failures
                row.update(status="REWRITE_OR_DIAGNOSTIC_EXCEPTION", error=str(error))
        rows.append(row)
        save(output / "guidance-results.json", {"status": "RUNNING", "rows": rows})
        print(context.run["name"], "guidance", case["id"], row["status"], flush=True)
    report = {
        "backend": "guidance",
        "full_vocab_size": runtime.model_vocab_size,
        "scope": "finite complete-vocabulary masks, not all-prefix proof",
        "proof_range_gate": False,
        "default_forcing_preserved": True,
        "original_corpus_cases": 270,
        "additional_model_bound_id_cases": 6,
        "rows": rows,
        **summarize(rows),
    }
    report["prefixes"] = sum(row.get("prefixes", 0) for row in rows)
    save(output / "guidance-results.json", report)
    return report


def run_model(path, phase, output_name):
    run = load_json(path)
    output = path.parent / output_name
    output.mkdir(parents=True, exist_ok=False)
    before = source_snapshot()
    context = load_context(run)
    report = {
        "name": run["name"],
        "phase": phase,
        "native_tokenizer_class": type(context.native).__name__,
        "native_tokenizer_mode": run["tokenizer_mode"],
        "native_is_fast": bool(getattr(context.native, "is_fast", False)),
        "model_vocab_size": context.runtime.model_vocab_size,
        "runtime_digest": context.runtime.artifact_digest,
        "profile_id": context.runtime.profile_id,
        "selected_backends": run["selected_backends"],
        "reference_backends": run["reference_backends"],
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("xgrammar", "llguidance", "tokenizers", "transformers")
        },
        "results": {},
    }
    if phase in ("all", "canonical"):
        report["results"]["canonical"] = canonical(context, output)
    if phase in ("all", "masks"):
        report["results"]["xgrammar"] = {
            key: value
            for key, value in xgrammar(context, output).items()
            if key not in ("records",)
        }
        report["results"]["guidance"] = {
            key: value
            for key, value in guidance(context, output).items()
            if key not in ("rows",)
        }
    after = source_snapshot()
    report.update(
        source_unchanged=before == after,
        source_before_sha256=before,
        source_after_sha256=after,
        input_sha256={
            str(p.resolve()): digest(p)
            for p in context.input_paths
            + [path, PROTOTYPE / "tests/data/scheme31_extended_cases.json"]
        },
    )
    report["evidence_state"] = (
        "DEVELOPMENT_PROBE"
        if "development" in path.parts
        else "FROZEN_SOURCE_RUN"
        if before == after
        else "EXPLORATORY_SOURCE_CHANGED"
    )
    save(output / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument(
        "--model",
        action="append",
        help="Repeat to choose models; default all prepared run.json files",
    )
    parser.add_argument("--phase", choices=("all", "canonical", "masks"), default="all")
    parser.add_argument("--output-name", default="mask-canonical")
    args = parser.parse_args()
    paths = sorted(args.runs_root.glob("*/run.json"))
    if args.model:
        paths = [path for path in paths if path.parent.name in args.model]
    if not paths:
        raise SystemExit("no prepared run.json matched")
    for path in paths:
        run_model(path, args.phase, args.output_name)

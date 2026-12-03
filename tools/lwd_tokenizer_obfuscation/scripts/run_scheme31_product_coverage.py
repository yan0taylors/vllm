"""Exercise the integrated 134-byte path with the complete Qwen vocabulary.

Every case uses the public registrar, persisted admission store and unchanged
vLLM XgrammarBackend. No experiment frontend, proof bypass, mocked compiler or
synthetic vocabulary is substituted. Finite mask replay supplements actual
product evidence; it does not establish an all-prefix theorem.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import xgrammar as xgr
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.structured_output.backend_xgrammar import (
    XgrammarBackend,
    validate_xgrammar_grammar,
)
from vllm.v1.structured_output.request import get_structured_output_key

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY
from mixed_tokenizer.scheme31_registration import ConstraintRegistrar
from mixed_tokenizer.scheme31_runtime import REGISTRY_ENV, Scheme31Registry
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


def native_key(request):
    params = SamplingParams(
        temperature=0,
        structured_outputs=StructuredOutputsParams(**copy.deepcopy(request)),
    )
    validate_xgrammar_grammar(params)
    return get_structured_output_key(params.structured_outputs)


def accepts(compiled, text=None, ids=None):
    matcher = xgr.GrammarMatcher(compiled)
    accepted = (
        all(matcher.accept_token(tid) for tid in ids)
        if ids is not None
        else matcher.accept_string(text)
    )
    return {"accepted": accepted, "completed": accepted and matcher.is_completed()}


def replay(reference, actual, ids, stops):
    matchers = [
        xgr.GrammarMatcher(ctx, override_stop_tokens=stops)
        for ctx in (reference, actual)
    ]
    width = reference.tokenizer_info.vocab_size
    masks = [xgr.allocate_token_bitmask(1, width) for _ in matchers]
    result = {
        "compared_prefixes": 0,
        "all_masks_equal": True,
        "acceptance_equal": True,
        "completed_equal": True,
        "witness_completed": False,
        "witness_all_tokens_accepted": True,
        "native_witness_mask_omissions": [],
    }
    for position, token in enumerate([*ids, None]):
        for matcher, mask in zip(matchers, masks):
            matcher.fill_next_token_bitmask(mask)
            if width % 32:
                mask[0, -1] &= (1 << (width % 32)) - 1
        result["compared_prefixes"] += 1
        if not torch.equal(*masks):
            result["all_masks_equal"] = False
            result.setdefault("first_difference_prefix", list(ids[:position]))
        if token is None:
            break
        if not ((int(masks[0][0, token // 32]) >> (token % 32)) & 1):
            result["native_witness_mask_omissions"].append(
                {"prefix_length": position, "token_id": token}
            )
        outcomes = [matcher.accept_token(token) for matcher in matchers]
        result["acceptance_equal"] &= outcomes[0] == outcomes[1]
        if not all(outcomes):
            result["witness_all_tokens_accepted"] = False
            break
    result["completed_equal"] = matchers[0].is_completed() == matchers[1].is_completed()
    result["witness_completed"] = all(m.is_completed() for m in matchers)
    return result


def source_hashes():
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in ("src", "scripts", "tests")
        for path in sorted((ROOT / folder).rglob("*.py"))
    }


def run(args):
    if not __debug__:
        raise RuntimeError("coverage evidence requires assertions enabled")
    args.output.mkdir(parents=True, exist_ok=False)
    cases = json.loads(args.cases.read_text())
    before = source_hashes()
    artifact = args.demo / "service/tokenizer/mixed_tokenizer.json"
    mixed = MixedTokenizer.from_file(artifact)
    mapping = load_trusted_mapping(
        args.demo / "tokenizer-build/trusted/byte_permutation.json",
        profile_id=mixed.profile_id,
        artifact_digest=mixed.artifact_digest,
        permutation_commitment=mixed.permutation_commitment,
    )
    hf = AutoTokenizer.from_pretrained(
        args.source_dir, local_files_only=True, trust_remote_code=False
    )
    info = xgr.TokenizerInfo.from_huggingface(hf, vocab_size=mixed.model_vocab_size)
    # A separate empty store keeps this run reproducible even after E2E traffic
    # has populated the deployment's normal store.
    registrar = ConstraintRegistrar(mixed, mapping, info, policy=EXTENDED_POLICY)
    config = args.output / "dynamic.json"
    registrar.write_dynamic_config(config, args.output / "admission.sqlite3")
    registry = Scheme31Registry.from_file(config)
    facade = MixedVllmTokenizer(args.demo / "service/tokenizer")
    frontend = TrustedFrontend(
        args.source_dir,
        mapping,
        profile_id=mixed.profile_id,
        artifact_digest=mixed.artifact_digest,
        permutation_commitment=mixed.permutation_commitment,
    )
    backend_config = SimpleNamespace(
        structured_outputs_config=SimpleNamespace(disable_any_whitespace=False),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_5")),
        speculative_config=None,
    )
    native = XgrammarBackend(backend_config, hf, mixed.model_vocab_size)
    with patch.dict(os.environ, {REGISTRY_ENV: str(config.resolve())}):
        engine = XgrammarBackend(backend_config, facade, mixed.model_vocab_size)
    stops = sorted(registrar.native_stops)
    report = {
        "status": "RUNNING",
        "scope": "integrated native compilation, admission, "
        "runtime backend and finite full-ID mask replay; no model forward",
        "policy": EXTENDED_POLICY,
        "compiler_options": registrar.compiler_options,
        "model_vocab_size": mixed.model_vocab_size,
        "runtime_proof": False,
        "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "prototype_base_commit": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("xgrammar", "vllm", "torch", "transformers")
        },
        "source_sha256": before,
        "records": [],
    }

    def save():
        (args.output / "results.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )

    for case in cases:
        row = {"id": case["id"], "category": case["category"], "status": "RUNNING"}
        report["records"].append(row)
        try:
            original = copy.deepcopy(case["request"])
            kind, value = next(iter(original.items()))
            started = time.perf_counter()
            admitted = registrar.register(kind, value)
            row["cold_or_cached_admission_ms_diagnostic"] = (
                time.perf_counter() - started
            ) * 1000
            assert original == case["request"]
            row["evidence"] = admitted.registry_entry["certificate"]
            row["mixed_request"] = admitted.mixed_request
            registry.validate_http_request(
                {"structured_outputs": admitted.mixed_request}
            )
            key = native_key(admitted.mixed_request)
            runtime_grammar = engine.compile_grammar(*key, set(stops))
            again = engine.compile_grammar(*key, set(stops))
            assert again.matcher is not runtime_grammar.matcher
            assert again.ctx._handle.same_as(runtime_grammar.ctx._handle)
            reference = native.compile_grammar(*native_key(original), set(stops)).ctx
            # Cold and hot trusted admission return the same immutable evidence.
            cached = registrar.register(kind, value)
            assert cached.registry_entry == admitted.registry_entry
            prompt = case["scenario"]
            assert facade.encode(
                serialize_envelope(frontend.prepare_text(prompt)),
                add_special_tokens=False,
            ) == hf.encode(prompt, add_special_tokens=False)
            row["prompt_id_equality"] = True
            row["string_checks"] = []
            token_mode = bool(case.get("valid_token_ids"))
            if not token_mode:
                for label in ("valid_outputs", "invalid_outputs"):
                    for text in case.get(label, []):
                        a = accepts(reference, text=text)
                        b = accepts(
                            runtime_grammar.ctx,
                            text=mapping.apply(text.encode()).decode(),
                        )
                        row["string_checks"].append(
                            {"kind": label, "original": a, "mixed": b}
                        )
                        assert a == b
                        # accept_string accepts prefixes too. Language membership
                        # additionally requires an accepting final state; e.g.
                        # an open recursive bracket is not a complete output.
                        assert (a["accepted"] and a["completed"]) == (
                            label == "valid_outputs"
                        )
            else:
                for ids in case.get("invalid_token_ids", []):
                    a, b = [
                        accepts(ctx, ids=ids)
                        for ctx in (reference, runtime_grammar.ctx)
                    ]
                    assert a == b and not (a["accepted"] and a["completed"])
            paths = case.get("valid_token_ids") or [
                hf.encode(text, add_special_tokens=False)
                for text in case.get("valid_outputs", [])
            ]
            row["token_replays"] = [
                replay(reference, runtime_grammar.ctx, ids, stops) for ids in paths
            ]
            assert all(
                all(
                    trace[key]
                    for key in (
                        "all_masks_equal",
                        "acceptance_equal",
                        "completed_equal",
                        "witness_completed",
                        "witness_all_tokens_accepted",
                    )
                )
                for trace in row["token_replays"]
            )
            row["status"] = "PASS_PRODUCT_AND_OBSERVED_RUNTIME_EQUIVALENCE"
        except Exception as error:
            row["status"] = "FAIL"
            row["error_code"] = getattr(error, "code", type(error).__name__)
        save()
        print(case["id"], row["status"], row.get("error_code", ""), flush=True)
    report["summary"] = dict(Counter(row["status"] for row in report["records"]))
    report["source_unchanged"] = source_hashes() == before
    report["admission_cache"] = registrar.cache_info()
    report["runtime_cache"] = engine.tokenizer_backend_adapter.compiled_cache_info()
    report["native_witness_mask_omission_cases"] = [
        row["id"]
        for row in report["records"]
        if any(t["native_witness_mask_omissions"] for t in row.get("token_replays", []))
    ]
    report["status"] = (
        "PASS"
        if (
            report["source_unchanged"]
            and all(row["status"] != "FAIL" for row in report["records"])
        )
        else "FAIL"
    )
    save()
    return 0 if report["status"] == "PASS" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cases", type=Path, default=ROOT / "tests/data/scheme31_extended_cases.json"
    )
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())

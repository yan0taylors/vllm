"""Real CPU ngram speculative serving with native and mixed tokenizers.

This is a speculative pipeline smoke test, not an MTP-network or target-device
test. Both services must report nonzero proposed AND accepted draft tokens.
No model forward, sampler, proposer or native grammar function is mocked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

import run_scheme31_e2e as constrained
import run_task02_e2e as legacy
import xgrammar as xgr
from transformers import AutoTokenizer

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.frontend import (
    TrustedFrontend,
    TrustedOutputDecoder,
    serialize_envelope,
)
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_detokenizer import TEXT_CONFIG_ENV
from mixed_tokenizer.scheme31_registration import ConstraintRegistrar
from mixed_tokenizer.scheme31_speculative import ALLOW_SPECULATIVE_ENV
from mixed_tokenizer.service import service_command, service_environment
from mixed_tokenizer.transport import carrier_to_bytes


def speculative_metrics(base):
    """Read native Prometheus counters; startup log lines are not execution proof."""
    with urllib.request.urlopen(base + "/metrics", timeout=10) as response:
        text = response.read().decode("utf-8")
    names = ("num_drafts", "num_draft_tokens", "num_accepted_tokens")
    return {
        name: sum(
            float(value)
            for value in re.findall(
                rf"^vllm:spec_decode_{name}_total(?:\{{[^\n]*\}})?\s+([0-9.eE+\-]+)\s*$",
                text,
                flags=re.MULTILINE,
            )
        )
        for name in names
    }


def wait_for_speculative_work(base):
    deadline = time.monotonic() + 30
    while True:
        metrics = speculative_metrics(base)
        if all(metrics[name] > 0 for name in metrics):
            return metrics
        if time.monotonic() >= deadline:
            raise AssertionError(
                "no measured nonzero drafted-and-accepted speculative work"
            )
        time.sleep(0.25)


def run(args):
    if not __debug__:
        raise RuntimeError("speculative evidence requires assertions enabled")
    args.output.mkdir(parents=True, exist_ok=False)
    report_path = args.output / "results.json"
    report = {
        "status": "RUNNING",
        "method": "ngram",
        "num_speculative_tokens": 3,
        "real_model_forward": True,
        "real_rejection_sampler": True,
        "mtp_network_executed": False,
        "trained_27b_verified": False,
        "target_910b_verified": False,
        "async_scheduling_verified": False,
        "runtime_proof": False,
        "records": [],
    }

    def save():
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    save()
    before = legacy.source_hashes()
    report["engine"] = constrained.engine_evidence()
    report["source_sha256"] = before
    deployment = args.demo / "service"
    config = deployment / "scheme31-config.json"
    text_config = deployment / "text-config.json"
    if not text_config.is_file():
        raise FileNotFoundError("T05 speculative HTTP requires native text metadata")
    report["native_text_output_enabled"] = True
    report["text_config_sha256"] = hashlib.sha256(text_config.read_bytes()).hexdigest()
    runtime = MixedTokenizer.from_file(deployment / "tokenizer/mixed_tokenizer.json")
    mapping = load_trusted_mapping(
        args.demo / "tokenizer-build/trusted/byte_permutation.json",
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    frontend = TrustedFrontend(
        args.source_dir,
        mapping,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    hf = AutoTokenizer.from_pretrained(args.native_model, local_files_only=True)
    registrar = ConstraintRegistrar.from_dynamic_config(
        runtime,
        mapping,
        xgr.TokenizerInfo.from_huggingface(hf, vocab_size=runtime.model_vocab_size),
        config,
    )
    # A bounded repeated output gives the real ngram proposer opportunities to
    # draft; the grammar does not force a synthetic acceptance rate.
    cases = [
        ("repeated_text", "regex", "(?:gik){32}", "gik" * 32),
        ("repeated_json", "json", {"const": "gik" * 24}, json.dumps("gik" * 24)),
    ]
    admitted = {name: registrar.register(kind, spec) for name, kind, spec, _ in cases}
    prompt = "Repeat the pattern exactly: " + "gik" * 12
    envelope = serialize_envelope(frontend.prepare_text(prompt))
    spec = json.dumps(
        {
            "method": "ngram",
            "num_speculative_tokens": 3,
            "prompt_lookup_min": 1,
            "prompt_lookup_max": 4,
        }
    )
    extra = ["--speculative-config", spec, "--no-async-scheduling"]
    outputs = {}
    try:
        for side in ("reference", "mixed"):
            if side == "reference":
                command = constrained.native_command(args, legacy.free_port()) + extra
                environment = service_environment() | {"VLLM_PLUGINS": ""}
                environment.pop(TEXT_CONFIG_ENV, None)
            else:
                command = (
                    service_command(
                        deployment, legacy.free_port(), scheme31_config=config
                    )
                    + extra
                )
                environment = service_environment(scheme31_config=config) | {
                    ALLOW_SPECULATIVE_ENV: "1",
                    TEXT_CONFIG_ENV: str(text_config.resolve()),
                }
            with legacy.server(command, environment, args.output / f"{side}.log") as (
                base,
                pid,
            ):
                outputs[side] = {}
                for name, _, _, expected in cases:
                    pair = admitted[name]
                    request = (
                        pair.original_request
                        if side == "reference"
                        else pair.mixed_request
                    )
                    result = legacy.completion(
                        base,
                        prompt if side == "reference" else envelope,
                        structured_outputs=request,
                        max_tokens=128,
                        ignore_eos=False,
                    )
                    outputs[side][name] = result
                    if side == "reference":
                        assert result["text"] == expected
                    else:
                        original = outputs["reference"][name]
                        assert result["ids"] == original["ids"]
                        assert result["prompt_ids"] == original["prompt_ids"]
                        assert result["finish_reason"] == original["finish_reason"]
                        decoder = TrustedOutputDecoder(mapping)
                        restored = (
                            "".join(
                                decoder.feed_bytes(carrier_to_bytes(frame))
                                for frame in result["frames"]
                            )
                            + decoder.finish()
                        )
                        assert restored == expected == original["text"]
                        trace = constrained.compare_matchers(
                            pair.reference_compiled,
                            pair.mixed_compiled,
                            result["ids"],
                            registrar.native_stops,
                        )
                        assert trace["completed"]
                        report["records"].append(
                            {
                                "case": name,
                                "status": "PASS",
                                "token_count": len(result["ids"]),
                                "trace": trace,
                                "evidence_format": pair.registry_entry["certificate"][
                                    "format"
                                ],
                            }
                        )
                    save()
                report[f"{side}_speculative_metrics"] = wait_for_speculative_work(base)
                report[f"{side}_pid"] = pid
                save()
        report["source_unchanged"] = before == legacy.source_hashes()
        assert report["source_unchanged"]
        report["status"] = "PASS_NGRAM_SPECULATIVE_PIPELINE"
        report["logs_sha256"] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in args.output.glob("*.log")
        }
        save()
        return 0
    except Exception as error:
        report["status"] = "FAIL"
        report["error_type"] = type(error).__name__
        save()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--native-model", required=True, type=Path)
    parser.add_argument("--demo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())

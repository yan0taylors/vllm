"""Exercise real scheme 3.1 vLLM services; no model or sampler is mocked.

The full T02 HTTP suite is rerun first. Its source-binding helper is explicitly
replaced by this branch's stricter two-file binding, not its model/HTTP logic.
Constrained cases then use native XGrammar and the real CPU sampler.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import types
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import run_task02_e2e as legacy
import torch
import xgrammar as xgr
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.frontend import (
    TrustedFrontend,
    TrustedOutputDecoder,
    serialize_envelope,
)
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_certificate import (
    build_raw_tokenizer_info,
    compiled_fingerprint,
    verify_compiled_binding,
)
from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY
from mixed_tokenizer.scheme31_registration import ConstraintRegistrar, native_spec
from mixed_tokenizer.scheme31_runtime import Scheme31Registry
from mixed_tokenizer.service import service_command, service_environment
from mixed_tokenizer.transport import carrier_to_bytes


def engine_evidence():
    """Bind the paired source, including the additive Guidance tokenizer hook."""
    import vllm

    checkout = Path(vllm.__file__).resolve().parents[1]
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
    ).strip()
    branch = subprocess.check_output(
        ["git", "branch", "--show-current"], cwd=checkout, text=True
    ).strip()
    baseline = "5df63a7203cdb9328d824a27b682e77c7b9928be"
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", baseline, "HEAD"],
        cwd=checkout,
        check=True,
    )
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", baseline], cwd=checkout, text=True
    ).splitlines()
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "vllm"],
        cwd=checkout,
        text=True,
    ).splitlines()
    changed = sorted(set(changed) | set(untracked))
    expected = [
        "vllm/engine/arg_utils.py",
        "vllm/entrypoints/launchers/api_server/entry.py",
        "vllm/entrypoints/launchers/launcher.py",
        "vllm/multimodal/registry.py",
        "vllm/sampling_params.py",
        "vllm/utils/cpu_triton_utils.py",
        "vllm/utils/tokenizer_obfuscation.py",
        "vllm/v1/engine/detokenizer.py",
        "vllm/v1/structured_output/__init__.py",
        "vllm/v1/structured_output/backend_guidance.py",
        "vllm/v1/structured_output/backend_xgrammar.py",
    ]
    if changed != expected:
        raise RuntimeError("unexpected vLLM base or source changes")
    if branch != "demo/scheme3.1-structured-output":
        raise RuntimeError("E2E must run from the isolated scheme 3.1 branch")
    return {
        "commit": commit,
        "upstream_base_commit": baseline,
        "branch": branch,
        "checkout": str(checkout),
        "modified_files_sha256": {
            name: hashlib.sha256((checkout / name).read_bytes()).hexdigest()
            for name in changed
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("vllm", "xgrammar", "torch", "transformers", "tokenizers")
        },
    }


def native_command(args, port):
    return [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(args.native_model.resolve()),
        "--served-model-name",
        "mixed-tiny",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "float32",
        "--max-model-len",
        "512",
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        "512",
        "--enforce-eager",
        "--structured-outputs-config",
        '{"backend":"xgrammar"}',
    ]


def compare_matchers(reference, mixed, token_ids, stop_ids):
    """Replay actual sampled IDs and compare the complete next-ID mask each step.

    This is additional runtime evidence; the all-state certificate is still
    required, since a sampled path alone cannot certify unreachable prefixes.
    """
    left = xgr.GrammarMatcher(
        reference, override_stop_tokens=stop_ids, max_rollback_tokens=2
    )
    right = xgr.GrammarMatcher(
        mixed, override_stop_tokens=stop_ids, max_rollback_tokens=2
    )
    width = reference.tokenizer_info.vocab_size
    masks = [xgr.allocate_token_bitmask(1, width) for _ in range(2)]
    steps = []
    for token_id in token_ids:
        assert left.is_terminated() == right.is_terminated()
        if left.is_terminated():
            raise AssertionError("model emitted IDs after grammar termination")
        flags = [
            matcher.fill_next_token_bitmask(mask)
            for matcher, mask in zip((left, right), masks, strict=True)
        ]
        assert flags[0] == flags[1] and torch.equal(*masks), (
            "actual next-token masks differ"
        )
        assert (int(masks[0][0, token_id // 32]) >> (token_id % 32)) & 1
        outcomes = [matcher.accept_token(token_id) for matcher in (left, right)]
        assert outcomes == [True, True], "sampled token is rejected by native matcher"
        assert left.is_completed() == right.is_completed()
        steps.append(
            {
                "id": token_id,
                "full_mask_sha256": hashlib.sha256(
                    masks[0].numpy().tobytes()
                ).hexdigest(),
                "need_apply": flags[0],
            }
        )
    return {
        "steps": steps,
        "vocab_size": width,
        "completed": left.is_completed(),
        "terminated": left.is_terminated(),
    }


def run(args):
    if not __debug__:
        raise RuntimeError("E2E evidence requires assertions enabled")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.logs.mkdir(parents=True, exist_ok=True)
    report = {
        "task": "SCHEME31_REAL_VLLM_E2E",
        "status": "RUNNING",
        "records": [],
        "model_runner_mocked": False,
        "sampler_mocked": False,
        "trained_27b_verified": False,
        "NPU_MTP_verified": False,
        "commit_created": False,
    }
    args.report.write_bytes(canonical_json(report))
    engine_before, source_before = engine_evidence(), legacy.source_hashes()
    report.update(engine=engine_before, source_sha256=source_before)
    deployment = args.demo / "service"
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
    reference_tokenizer = Tokenizer.from_file(str(args.source_dir / "tokenizer.json"))
    dynamic_config = deployment / "scheme31-config.json"
    dynamic = dynamic_config.exists()
    registry_path = dynamic_config if dynamic else deployment / "scheme31-registry.json"
    registry = json.loads(registry_path.read_text())
    if dynamic:
        from prepare_scheme31_demo import EXAMPLES
        from vllm.v1.structured_output.utils import choice_as_grammar

        # Test schemas are deliberately introduced after the empty deployment
        # has been prepared; no per-schema certificate is built at startup.
        examples = list(EXAMPLES)
        if registry["policy"] == EXTENDED_POLICY:
            # Bounded, realistic schemas complete even with the random CPU
            # smoke model. CFG/macro/general-format coverage additionally uses
            # the full-vocabulary compile/mask runner, not generation luck.
            examples += [
                (
                    "dynamic_tool_json",
                    "json",
                    {
                        "type": "object",
                        "properties": {
                            "tool": {"enum": ["read", "grep"]},
                            "path": {"enum": ["src", "README.md"]},
                        },
                        "required": ["tool", "path"],
                        "additionalProperties": False,
                    },
                ),
                ("lark_casefold", "grammar", 'start: "pass"i | "fail"i'),
                (
                    "chinese_pattern_json",
                    "json",
                    {
                        "type": "string",
                        "pattern": "^(新增|修复)(测试|文档)$",
                    },
                ),
                (
                    "regex_casefold",
                    "grammar",
                    'root ::= "status:" Regex("pass|fail", flags="i")',
                ),
            ]
        cases = [
            {
                "name": name,
                "request_kind": kind,
                "request_specification": specification,
                "original": (
                    {"grammar": choice_as_grammar(specification)}
                    if kind == "choice"
                    else {kind: native_spec(kind, specification)}
                ),
            }
            for name, kind, specification in examples
        ]
    else:
        cases = json.loads((args.demo / "trusted-cases.json").read_text())
    if len(cases) < 3 or not {"infinite_fsm", "agent_json", "chinese_json"} <= {
        c["name"] for c in cases
    }:
        raise RuntimeError("required positive cases are missing")
    hf = AutoTokenizer.from_pretrained(args.native_model, local_files_only=True)
    original_ti = xgr.TokenizerInfo.from_huggingface(
        hf, vocab_size=runtime.model_vocab_size
    )
    mixed_ti = build_raw_tokenizer_info(
        runtime.vocab_bytes,
        vocab_size=runtime.model_vocab_size,
        stop_token_ids=runtime.control_ids["tokenizer_eos"],
    )
    compiled_pairs = {}
    registrar = (
        ConstraintRegistrar.from_dynamic_config(
            runtime, mapping, original_ti, registry_path
        )
        if dynamic
        else None
    )
    if dynamic:
        assert (
            json.loads((args.demo / "preparation.json").read_text())[
                "pre_registered_schemas"
            ]
            == 0
        )
        assert registry["compiler_options"]["max_threads"] == 8
        assert registry["compiler_options"]["cache_enabled"] is True
        report["dynamic_admission"] = {
            "schemas_at_deployment": 0,
            "compiler_options": registry["compiler_options"],
            "runtime_restarts_for_new_schema": 0,
        }
    for case in [] if dynamic else cases:
        pair = tuple(
            xgr.CompiledGrammar.deserialize_json(
                (
                    args.demo / "trusted-compiled" / f"{case['name']}.{side}.json"
                ).read_text(),
                ti,
            )
            for side, ti in (("reference", original_ti), ("mixed", mixed_ti))
        )
        verify_compiled_binding(pair[1], case["certificate"], runtime.profile_id)
        assert (
            compiled_fingerprint(pair[0])
            == case["certificate"]["reference_compiled_sha256"]
        ), "reference replay artifact differs from the certified baseline"
        compiled_pairs[case["name"]] = pair
    prompt = "根据约束输出工具结果。检查 bug，读取源码。"
    envelope = serialize_envelope(frontend.prepare_text(prompt))
    expected_ids = reference_tokenizer.encode(prompt).ids
    try:
        # Preserve every original T02 request assertion while updating only the
        # source-evidence contract to this explicitly isolated two-edit branch.
        legacy.engine_evidence = engine_evidence
        old_args = types.SimpleNamespace(
            source_dir=args.source_dir,
            native_model=args.native_model,
            deployment=deployment,
            trusted_map=args.demo / "tokenizer-build/trusted/byte_permutation.json",
            report=args.logs / "t02_regression.json",
            logs=args.logs / "t02",
        )
        legacy.run_cases(old_args)
        report["t02_regression"] = json.loads(old_args.report.read_text())
        report["weight_sha256"] = report["t02_regression"]["weight_sha256"]
        original = {}
        with legacy.server(
            native_command(args, legacy.free_port()),
            service_environment() | {"VLLM_PLUGINS": ""},
            args.logs / "native-constrained.log",
        ) as (base, pid):
            report["native_pid"] = pid
            for case in cases:
                original[case["name"]] = legacy.completion(
                    base,
                    prompt,
                    structured_outputs=case["original"],
                    max_tokens=128,
                    ignore_eos=False,
                )
            if dynamic:
                original["late_client"] = legacy.completion(
                    base,
                    prompt,
                    structured_outputs={"json": native_spec("json", {"const": "high"})},
                    max_tokens=128,
                    ignore_eos=False,
                )
        mixed_command = service_command(
            deployment, legacy.free_port(), scheme31_registry=registry_path
        )
        with legacy.server(
            mixed_command,
            service_environment(scheme31_registry=registry_path),
            args.logs / "mixed-constrained.log",
        ) as (base, pid):
            report["mixed_pid"] = pid
            if dynamic:
                from warmup_scheme31 import warmup

                trusted = TrustedInferenceClient(
                    args.source_dir,
                    deployment / "tokenizer/mixed_tokenizer.json",
                    args.demo / "tokenizer-build/trusted/byte_permutation.json",
                    base,
                    constraint_registrar=registrar,
                )
                # HTTP liveness does not initialize the lazy grammar backend.
                # Complete this real constrained request before business traffic;
                # retain the registrar for subsequent online schema admission.
                report["startup_warmup"] = warmup(trusted)
                report["records"].append(
                    {
                        "test": "startup_constrained_warmup_before_business_ready",
                        "result": "PASS",
                    }
                )
            for case in cases:
                if dynamic:
                    # This is after HTTP readiness, and later cases arrive after
                    # the existing engine/backend has served earlier schemas.
                    admitted = registrar.register(
                        case["request_kind"], case["request_specification"]
                    )
                    case["mixed"] = admitted.mixed_request
                    case["certificate"] = admitted.registry_entry["certificate"]
                    assert case["original"] == admitted.original_request
                    compiled_pairs[case["name"]] = (
                        admitted.reference_compiled,
                        admitted.mixed_compiled,
                    )
                    Scheme31Registry.from_file(registry_path).validate_http_request(
                        {"structured_outputs": admitted.mixed_request}
                    )
                native = original[case["name"]]
                for stream in (False, True):
                    result = legacy.completion(
                        base,
                        envelope,
                        structured_outputs=case["mixed"],
                        max_tokens=128,
                        ignore_eos=False,
                        stream=stream,
                    )
                    assert native["prompt_ids"] == result["prompt_ids"] == expected_ids
                    assert native["ids"] == result["ids"]
                    assert native["finish_reason"] == result["finish_reason"]
                    decoder = TrustedOutputDecoder(mapping)
                    restored = (
                        "".join(
                            decoder.feed_bytes(carrier_to_bytes(frame))
                            for frame in result["frames"]
                        )
                        + decoder.finish()
                    )
                    assert restored == native["text"], (
                        "restored constrained text differs"
                    )
                    trace = compare_matchers(
                        *compiled_pairs[case["name"]],
                        result["ids"],
                        registry["native_stop_token_ids"],
                    )
                    # Native JSON Schema admits unbounded whitespace by default.
                    # The random tiny model may keep selecting that loop until
                    # max_tokens; matching valid prefixes must not be reported
                    # as completed JSON documents. The literal-only historical
                    # fixtures and new non-JSON finite cases still must finish.
                    may_loop = case["name"] in {
                        "infinite_fsm",
                        "dynamic_tool_json",
                        "chinese_pattern_json",
                    }
                    if not may_loop:
                        assert trace["completed"], "finite constraint did not finish"
                    elif not trace["completed"]:
                        assert result["finish_reason"] == "length"
                    if case["name"].endswith("json") and trace["completed"]:
                        actual = json.loads(restored)
                        schema = json.loads(case["original"]["json"])
                        assert actual == schema.get("const", actual)
                        assert "enum" not in schema or actual in schema["enum"]
                    report["records"].append(
                        {
                            "test": (
                                f"{case['name']}_{'stream' if stream else 'completion'}"
                            ),
                            "result": "PASS",
                            "trace": trace,
                            "restored_utf8_bytes": len(restored.encode("utf-8")),
                            "finish_reason": result["finish_reason"],
                        }
                    )
            if dynamic:
                # No earlier register() call knows this fifth schema. The public
                # trusted-client API must perform cold admission itself.
                late_output = "".join(
                    trusted.generate(
                        text=prompt,
                        structured_outputs={"json": {"const": "high"}},
                        max_tokens=128,
                    )
                )
                assert late_output == original["late_client"]["text"]
                for stream in (False, True):
                    restored = "".join(
                        trusted.generate(
                            text=prompt,
                            structured_outputs={
                                "json": cases[1]["request_specification"]
                            },
                            max_tokens=128,
                            stream=stream,
                        )
                    )
                    assert restored == original[cases[1]["name"]]["text"]
                # New callers bind to the same configuration, without replacing
                # the live API or EngineCore process's admission snapshot.
                rebound = ConstraintRegistrar.from_dynamic_config(
                    runtime, mapping, original_ti, registry_path
                )
                rebound.register("regex", "[gh]*j[gh]*")
                before_failure = registrar.cache_info()
                try:
                    if registrar.policy == EXTENDED_POLICY:
                        # Exercise a real A/B artifact mismatch, not an obsolete
                        # unsupported-shape gate. Only this trusted compilation
                        # call is perturbed; the model and sampler stay native.
                        from mixed_tokenizer import scheme31_registration as admission

                        original_compile = admission.compile_native

                        def mismatched_product(compiler, kind, spec, **options):
                            if compiler is registrar.mixed_compiler:
                                return original_compile(
                                    compiler, "regex", "0", **options
                                )
                            return original_compile(compiler, kind, spec, **options)

                        with patch.object(
                            admission, "compile_native", mismatched_product
                        ):
                            list(
                                trusted.generate(
                                    text=prompt, structured_outputs={"regex": "[gh]+"}
                                )
                            )
                    else:
                        list(
                            trusted.generate(
                                text=prompt, structured_outputs={"regex": "[gh]+"}
                            )
                        )
                except ValueError:
                    pass
                else:
                    raise AssertionError("rejected A/B product was admitted")
                assert registrar.cache_info()["certification_rejections"] == (
                    before_failure["certification_rejections"] + 1
                )
                report["records"].append(
                    {
                        "test": "online_client_cold_hot_rebind_and_rejection",
                        "result": "PASS",
                        "cache_before_rejection": before_failure,
                        "cache_after_rejection": registrar.cache_info(),
                    }
                )
                # The native engine remains alive and keeps its compiler cache.
                # Clearing trusted evidence must reject, not silently bypass
                # admission; online revalidation then restores service access.
                registrar.clear_cache(clear_native=True, clear_published=True)
                try:
                    legacy.completion(
                        base,
                        envelope,
                        structured_outputs=cases[1]["mixed"],
                        max_tokens=128,
                        ignore_eos=False,
                    )
                except urllib.error.HTTPError as error:
                    assert error.code == 400
                    error.read()
                else:
                    raise AssertionError("cleared evidence still admitted a request")
                restored = "".join(
                    trusted.generate(
                        text=prompt,
                        structured_outputs={"json": cases[1]["request_specification"]},
                        max_tokens=128,
                    )
                )
                assert restored == original[cases[1]["name"]]["text"]
                for case in cases:
                    registrar.register(
                        case["request_kind"], case["request_specification"]
                    )
                report["records"].append(
                    {
                        "test": (
                            "cleared_evidence_rejects_then_online_revalidation_recovers"
                        ),
                        "result": "PASS",
                        "engine_restarted": False,
                    }
                )
            # Two different grammars execute concurrently through the actual
            # scheduler. A second batch checks two Matcher instances of one
            # grammar; neither condition is simulated by sequential replay.
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                results = list(
                    pool.map(
                        lambda case: legacy.completion(
                            base,
                            envelope,
                            structured_outputs=case["mixed"],
                            max_tokens=128,
                            ignore_eos=False,
                        ),
                        cases[1:3],
                    )
                )
            for case, result in zip(cases[1:3], results, strict=True):
                assert result["ids"] == original[case["name"]]["ids"]
            batch = legacy.request_json(
                base,
                "/v1/completions",
                {
                    "model": "mixed-tiny",
                    "prompt": [envelope, envelope],
                    "structured_outputs": cases[1]["mixed"],
                    "temperature": 0,
                    "seed": 19,
                    "max_tokens": 128,
                    "return_token_ids": True,
                    "skip_special_tokens": False,
                },
            )
            assert len(batch["choices"]) == 2
            assert all(
                row["token_ids"] == original[cases[1]["name"]]["ids"]
                for row in batch["choices"]
            )
            report["records"].append(
                {
                    "test": "concurrent_and_batched_matcher_isolation",
                    "result": "PASS",
                    "concurrent": 2,
                    "batch": 2,
                }
            )
            bad = [
                {"structured_outputs": {"regex": "private unregistered schema"}},
                {"structured_outputs": cases[0]["mixed"], "stop_token_ids": [0]},
                {"structured_outputs": {"json_object": True}},
                {"response_format": {"type": "json_object"}},
                {"prompt": "unmixed private prompt"},
            ]
            for change in bad:
                body = {
                    "model": "mixed-tiny",
                    "prompt": envelope,
                    "max_tokens": 4,
                } | change
                try:
                    legacy.request_json(base, "/v1/completions", body)
                except urllib.error.HTTPError as error:
                    content = error.read().decode()
                    assert error.code == 400
                    assert "private" not in content and "unmixed" not in content
                else:
                    raise AssertionError("unsafe request reached generation")
            recovery = legacy.completion(
                base,
                envelope,
                structured_outputs=cases[1]["mixed"],
                max_tokens=128,
                ignore_eos=False,
            )
            assert recovery["ids"] == original[cases[1]["name"]]["ids"]
            report["records"].append(
                {
                    "test": "request_rejection_and_recovery",
                    "result": "PASS",
                    "negative_requests": len(bad),
                }
            )
            # Close a real response before reading the complete SSE stream.
            # This exercises request cleanup, rather than substituting a fake
            # stream exception in the trusted decoder.
            interrupted = urllib.request.Request(
                base + "/v1/completions",
                data=canonical_json(
                    {
                        "model": "mixed-tiny",
                        "prompt": envelope,
                        "structured_outputs": cases[0]["mixed"],
                        "stream": True,
                        "max_tokens": 128,
                        "temperature": 0,
                    }
                ),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(interrupted, timeout=120) as response:
                response.readline()
            recovered = legacy.completion(
                base,
                envelope,
                structured_outputs=cases[1]["mixed"],
                max_tokens=128,
                ignore_eos=False,
            )
            assert recovered["ids"] == original[cases[1]["name"]]["ids"]
            report["records"].append(
                {"test": "SSE_disconnect_then_recovery", "result": "PASS"}
            )
        admission_log = (args.logs / "mixed-constrained.log").read_text()
        for case in cases:
            assert case["certificate"]["mixed_compiled_sha256"] in admission_log
        report["actual_backend_admission_log_count"] = admission_log.count(
            "Scheme31 admitted"
        )
        assert report["actual_backend_admission_log_count"] >= len(cases)
        report["actual_backend_reuse_log_count"] = admission_log.count(
            "Scheme31 reused"
        )
        report["actual_backend_bc_debug_verification_count"] = admission_log.count(
            "Scheme31 B/C debug verified"
        )
        if not registry.get("verification_options", {}).get(
            "debug_full_validation", False
        ):
            assert report["actual_backend_reuse_log_count"] > 0
            assert report["actual_backend_bc_debug_verification_count"] == 0
            assert (
                admission_log.count("policy=ingress_only bc_verified=false")
                == (report["actual_backend_admission_log_count"])
            )
            report["runtime_validation_policy"] = "ingress_only"
        else:
            report["runtime_validation_policy"] = "debug_bc_check"
        if dynamic:
            report["dynamic_admission"]["final_validation_cache"] = (
                registrar.cache_info()
            )
            report["dynamic_admission"]["accepted_schemas"] = len(cases) + 1
            report["dynamic_admission"]["startup_warmup_schemas"] = 1
        # The deployed file list is an explicit data boundary. Trusted original
        # schemas, the reference tokenizer and the byte table are sibling build
        # assets, never descendants of this runtime directory.
        files = sorted(
            str(p.relative_to(deployment)) for p in deployment.rglob("*") if p.is_file()
        )
        assert all(
            "trusted" not in name and "byte_permutation" not in name for name in files
        )
        report["runtime_files"] = files
        assert engine_before == engine_evidence(), "engine changed while testing"
        assert source_before == legacy.source_hashes(), (
            "prototype changed while testing"
        )
        report["status"] = "PASS"
    except Exception as error:
        report.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["logs_sha256"] = {
            str(path.relative_to(args.logs)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in args.logs.rglob("*.log")
        }
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"{report['status']}: {args.report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--native-model", type=Path, required=True)
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

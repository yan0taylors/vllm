"""Read-only evaluation of reviewed Scheme 3.1 startup and plain-request paths.

All timed delegates execute unmodified production functions. This benchmark is
component timing without HTTP/IPC, weights, scheduling, prefill or decode. Large
startup checks are NOT attributed to steady requests. The enabled output view is measured during tokenizer startup. Native decoding
continues to reuse its tokenizer. Imports are separated from component timings.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib
import json
import os
import platform
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
RUN = SOURCE = None


class Probe:
    def __init__(self):
        self.values = defaultdict(float)

    def call(self, key, fn, *args, **kwargs):
        begin = time.perf_counter_ns()
        try:
            return fn(*args, **kwargs)
        finally:
            self.values[key] += (time.perf_counter_ns() - begin) / 1e6
            self.values[key + "_calls"] += 1

    def wrap(self, key, fn):
        def wrapped(*args, **kwargs):
            return self.call(key, fn, *args, **kwargs)

        return wrapped


@contextlib.contextmanager
def clean_env():
    saved = dict(os.environ)
    for key in list(os.environ):
        if key.startswith("MIXED_"):
            os.environ.pop(key)
    os.environ.update(
        VLLM_PLUGINS="",
        VLLM_USE_RUST_FRONTEND="0",
        VLLM_XGRAMMAR_CACHE_MB="512",
        XGRAMMAR_MAX_RECURSION_DEPTH="10000",
    )
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def summary(rows):
    keys = set().union(*(row for row in rows))
    return {
        k: {
            "n": len(rows),
            "mean": statistics.mean(row.get(k, 0.0) for row in rows),
            "median": statistics.median(row.get(k, 0.0) for row in rows),
            "min": min(row.get(k, 0.0) for row in rows),
            "max": max(row.get(k, 0.0) for row in rows),
        }
        for k in sorted(keys)
    }


def main(args):
    global RUN, SOURCE
    RUN, SOURCE = args.run.resolve(), args.source_dir.resolve()
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "RUNNING",
        "boundary": "component timers, no model or HTTP",
        "inclusive_nested_timers": True,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version,
        "startup_trials": args.startup_trials,
        "request_trials": args.request_trials,
        "excluded": [
            "HTTP/IPC",
            "scheduler polling",
            "executor queue",
            "model loading",
            "prefill",
            "decode",
        ],
        "notes": [
            "Startup client setup is outside request-ready only when constructed before accepting traffic.",
            "Fresh per-request CLI/client repeats these startup costs.",
            "Output view is eagerly built during mixed tokenizer startup; request timers must not rebuild it.",
            "Native configuration baseline uses the trusted resolver internal preparation marker to bypass only mixed hooks.",
        ],
        "imports_ms": {},
        "startup": {},
        "ordinary": {},
    }

    def save():
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    p = Probe()

    def mod(name):
        begin = time.perf_counter_ns()
        m = importlib.import_module(name)
        report["imports_ms"][name] = (time.perf_counter_ns() - begin) / 1e6
        return m

    client_module = mod("mixed_tokenizer.client")
    loader = mod("mixed_tokenizer.scheme31_trusted_loader")
    startup = mod("mixed_tokenizer.scheme31_startup")
    runtime_module = mod("mixed_tokenizer.runtime")
    frontend = mod("mixed_tokenizer.frontend")
    mod("mixed_tokenizer.deployment")
    facade_module = mod("mixed_tokenizer.vllm_tokenizer")
    detok_module = mod("mixed_tokenizer.scheme31_detokenizer")
    guard = mod("mixed_tokenizer.service_guard")
    registration = mod("mixed_tokenizer.scheme31_registration")
    verified = mod("mixed_tokenizer.scheme31_verified")
    transformers = mod("transformers")
    xgr = mod("xgrammar")
    native_detok = mod("vllm.v1.engine.detokenizer")
    engine = mod("vllm.v1.engine")
    sampling = mod("vllm.sampling_params")
    prep = mod("mixed_tokenizer.scheme31_prepare_startup")
    cli = mod("mixed_tokenizer.scheme31_startup_cli")
    arg_utils = mod("vllm.engine.arg_utils")
    usage = mod("vllm.usage.usage_lib")
    from importlib.metadata import version

    report["versions"] = {
        name: version(name)
        for name in ("vllm", "xgrammar", "torch", "transformers", "tokenizers")
    }
    manifests = {
        k: Path((RUN / f"{k}-manifest.path").read_text().strip())
        for k in ("plain", "grammar")
    }
    trusted = Path((RUN / "trusted-root.path").read_text().strip())
    documents = {k: json.loads(v.read_text()) for k, v in manifests.items()}
    source_hashes = {
        str(path.relative_to(REPO)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((REPO / "src").rglob("*.py"))
    }
    report["source_sha256"] = source_hashes
    held = {}
    with contextlib.ExitStack() as stack:
        for owner, name, key in (
            (loader, "load_trusted_runtime", "trusted_load_runtime_ms"),
            (startup, "load_startup_manifest", "manifest_integrity_ms"),
            (loader, "_load_bound_mapping", "load_private_map_ms"),
            (loader, "validate_runtime_mapping", "binding_map_ms"),
            (
                runtime_module.MixedTokenizer,
                "__init__",
                "mixed_runtime_build_validate_ms",
            ),
            (frontend.TrustedFrontend, "__init__", "trusted_frontend_init_ms"),
            (
                frontend.TrustedFrontend,
                "prepare_chat_tokenizer",
                "trusted_chat_tokenizer_startup_ms",
            ),
            (frontend, "load_reference", "trusted_source_reference_ms"),
            (registration.ConstraintRegistrar, "__init__", "trusted_registrar_init_ms"),
            (transformers.AutoTokenizer, "from_pretrained", "native_hf_load_ms"),
            (xgr.TokenizerInfo, "from_huggingface", "native_tokenizer_info_ms"),
            (verified.ValidatedTokenizer, "__init__", "trusted_ti_snapshot_init_ms"),
            (verified.ValidatedPairContext, "__init__", "trusted_ti_pair_init_ms"),
            (startup, "_activate_assets", "cloud_activate_assets_ms"),
            (startup, "effective_config_snapshot", "cloud_minimal_snapshot_ms"),
            (startup, "validate_engine_config", "cloud_effective_config_validation_ms"),
            (startup, "configure_engine_args", "cloud_configure_engine_args_ms"),
            (detok_module, "_load_context", "startup_output_context_ms"),
        ):
            stack.enter_context(
                patch.object(owner, name, p.wrap(key, getattr(owner, name)))
            )
        for kind in ("plain", "grammar"):
            for constraints in [False] if kind == "plain" else [False, True]:
                label = f"trusted_client_{kind}_constraints_{constraints}"
                rows = []
                for i in range(args.startup_trials):
                    gc.collect()
                    p.values.clear()
                    with clean_env():
                        c = p.call(
                            "client_from_startup_total_ms",
                            client_module.TrustedInferenceClient.from_startup,
                            SOURCE,
                            manifests[kind],
                            trusted,
                            enable_constraints=constraints,
                        )
                    rows.append(dict(p.values))
                    held[(kind, constraints)] = c
                    print(
                        label,
                        i,
                        round(rows[-1]["client_from_startup_total_ms"], 3),
                        flush=True,
                    )
                report["startup"][label] = {"samples": rows, "summary": summary(rows)}
                save()
        # Native tokenizer initialization and mixed facade initialization are separate
        # process-lifetime baselines. A full native config does not load model weights.
        rows = []
        for i in range(args.startup_trials):
            gc.collect()
            p.values.clear()
            hf = p.call(
                "native_tokenizer_init_ms",
                transformers.AutoTokenizer.from_pretrained,
                SOURCE,
                local_files_only=True,
                trust_remote_code=False,
            )
            rows.append(dict(p.values))
        report["startup"]["native_tokenizer"] = {
            "samples": rows,
            "summary": summary(rows),
        }
        manifest_doc = documents["plain"]
        token_dir = manifests["plain"].parent / manifest_doc["assets"]["tokenizer"]
        rows = []
        for i in range(args.startup_trials):
            gc.collect()
            p.values.clear()
            with clean_env():
                startup._activate_assets(
                    startup.load_startup_manifest(manifests["plain"])
                )
                p.values.clear()
                prepared_facade = p.call(
                    "mixed_facade_init_ms", facade_module.MixedVllmTokenizer, token_dir
                )
                assert prepared_facade._text_detokenizer_cache is not None
            rows.append(dict(p.values))
        report["startup"]["mixed_facade"] = {"samples": rows, "summary": summary(rows)}
        save()
        # Use real native argument parsing and actual cloud startup hooks.
        parser = cli._native_parser()
        for kind in ("plain", "grammar"):
            argv = ["--config", str(RUN / "config/vllm.yaml")]
            if kind == "grammar":
                argv += ["--structured-outputs-config", '{"backend":"xgrammar"}']
            native_rows = []
            mixed_rows = []
            for i in range(args.startup_trials):
                gc.collect()
                p.values.clear()
                with clean_env():
                    _native_args, _native_config = p.call(
                        "native_configuration_total_ms",
                        prep.parse_native_service_args,
                        argv,
                        SOURCE,
                    )
                native_rows.append(dict(p.values))
                gc.collect()
                p.values.clear()
                with clean_env():
                    cloudargv = argv + startup.obfuscation_service_arguments(
                        manifests[kind]
                    )
                    ns = p.call("cloud_cli_parse_ms", parser.parse_args, cloudargv)
                    if startup.obfuscation_config_block_supported():
                        # The block is lifted onto the engine-arg fields inside
                        # AsyncEngineArgs.from_cli_args; apply the same lift
                        # before the timed configure hook so the measurement
                        # keeps covering the same work on both vllm lines.
                        from vllm.config.lwd.tokenizer_obfuscation import (
                            apply_obfuscation_additional_config,
                        )

                        apply_obfuscation_additional_config(ns)
                    p.call(
                        "cloud_configure_server_ms", startup.configure_server_args, ns
                    )
                    ea = p.call(
                        "cloud_engine_args_copy_ms",
                        arg_utils.AsyncEngineArgs.from_cli_args,
                        ns,
                    )
                    p.call(
                        "cloud_native_configuration_ms",
                        ea.create_engine_config,
                        usage.UsageContext.OPENAI_API_SERVER,
                    )
                    row = dict(p.values)
                    row["cloud_configuration_total_ms"] = sum(
                        row[k]
                        for k in (
                            "cloud_cli_parse_ms",
                            "cloud_configure_server_ms",
                            "cloud_engine_args_copy_ms",
                            "cloud_native_configuration_ms",
                        )
                    )
                mixed_rows.append(row)
            report["startup"][f"cloud_configuration_{kind}"] = {
                "native": native_rows,
                "mixed": mixed_rows,
                "native_summary": summary(native_rows),
                "mixed_summary": summary(mixed_rows),
            }
            save()
        # 3.5K means 3584 tokenizer IDs here; a realistic code-review paragraph is
        # truncated by Unicode character prefix, keeping the exact measured length.
        unit = "Review the parser change in src/agent.py. Verify schema validation, tool selection, cache reuse, and error handling. 检查中文输入与停止条件的一致性。\n"
        long = unit * 180
        lo, hi = 0, len(long)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(hf.encode(long[:mid], add_special_tokens=False)) <= 3584:
                lo = mid
            else:
                hi = mid - 1
        text = long[:lo]
        expected = hf.encode(text, add_special_tokens=False)
        report["prompt"] = {
            "utf8_bytes": len(text.encode()),
            "native_token_count": len(expected),
            "description": "repeated bilingual coding-agent review task, prefix cut near 3584 IDs; tokenizer-only, not tiny-model context admission",
        }

        def request(ids):
            return engine.EngineCoreRequest(
                request_id="latency",
                external_req_id="latency",
                prompt_token_ids=list(ids),
                mm_features=None,
                sampling_params=sampling.SamplingParams(temperature=0, max_tokens=50),
                pooling_params=None,
                arrival_time=0.0,
                lora_request=None,
                cache_salt=None,
                data_parallel_rank=None,
            )

        for kind in ("plain", "grammar"):
            c = held[(kind, False)]
            assert c.constraint_registrar is None
            rows = []
            with clean_env():
                # Activate the same public output metadata as real service startup.
                os.environ[detok_module.TEXT_CONFIG_ENV] = str(
                    manifests[kind].parent / documents[kind]["assets"]["text_config"]
                )
                # Real service ordering: activate text metadata, then eagerly construct view.
                service = facade_module.MixedVllmTokenizer(token_dir)
                assert service._text_detokenizer_cache is not None
                for i in range(args.request_trials + 1):
                    p.values.clear()

                    def native():
                        ids = p.call(
                            "native_encode_ms",
                            hf.encode,
                            text,
                            add_special_tokens=False,
                        )
                        p.call(
                            "native_detokenizer_request_init_ms",
                            native_detok.IncrementalDetokenizer.from_new_request,
                            hf,
                            request(ids),
                        )
                        return ids

                    def demo(c=c, service=service):
                        env = p.call(
                            "trusted_preprocess_map_ms", c.frontend.prepare_text, text
                        )
                        envelope = p.call(
                            "trusted_envelope_json_ms", frontend.serialize_envelope, env
                        )
                        p.call(
                            "cloud_plain_guard_ms",
                            guard.validate_completion_request,
                            {"prompt": envelope, "max_tokens": 50},
                        )
                        ids = p.call(
                            "cloud_mixed_encode_ms",
                            service.encode,
                            envelope,
                            add_special_tokens=False,
                        )
                        p.call(
                            "cloud_detokenizer_request_init_ms",
                            native_detok.IncrementalDetokenizer.from_new_request,
                            service,
                            request(ids),
                        )
                        return ids

                    if i % 2:
                        got = demo()
                        original = native()
                    else:
                        original = native()
                        got = demo()
                    assert original == got == expected
                    assert p.values.get("startup_output_context_ms_calls", 0) == 0
                    row = dict(p.values)
                    row["native_total_ms"] = (
                        row["native_encode_ms"]
                        + row["native_detokenizer_request_init_ms"]
                    )
                    row["mixed_total_ms"] = sum(
                        row[k]
                        for k in (
                            "trusted_preprocess_map_ms",
                            "trusted_envelope_json_ms",
                            "cloud_plain_guard_ms",
                            "cloud_mixed_encode_ms",
                            "cloud_detokenizer_request_init_ms",
                        )
                    )
                    row["added_ms"] = row["mixed_total_ms"] - row["native_total_ms"]
                    rows.append(row)
            report["ordinary"][kind] = {
                "first": rows[0],
                "hot_samples": rows[1:],
                "hot_summary": summary(rows[1:]),
                "registrar_created": False,
                "prompt_ids_equal": True,
            }
            save()
        # Chat template tokenizer is another actual lazy trusted initialization.
        # Compare equal template work with native's startup-loaded HF tokenizer;
        # do not present a mixed absolute time as an unexplained native delta.
        from transformers.utils.chat_template_utils import _compile_jinja_template

        rows = []
        for i in range(args.startup_trials):
            c = client_module.TrustedInferenceClient.from_startup(
                SOURCE, manifests["plain"], trusted
            )
            p.values.clear()
            messages = [{"role": "user", "content": "Review this parser change."}]
            _compile_jinja_template.cache_clear()
            rendered = p.call(
                "first_chat_render_ms",
                c.frontend.render_chat,
                messages,
            )
            p.call(
                "hot_chat_render_ms",
                c.frontend.render_chat,
                [{"role": "user", "content": "Review this parser change."}],
            )
            _compile_jinja_template.cache_clear()
            native_rendered = p.call(
                "native_first_chat_render_ms",
                hf.apply_chat_template,
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            assert rendered == native_rendered
            p.values["first_chat_added_ms"] = (
                p.values["first_chat_render_ms"]
                - p.values["native_first_chat_render_ms"]
            )
            rows.append(dict(p.values))
        report["startup"]["trusted_chat_lazy_template"] = {
            "samples": rows,
            "summary": summary(rows),
        }
        save()
    after = {
        str(path.relative_to(REPO)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((REPO / "src").rglob("*.py"))
    }
    assert source_hashes == after
    report["source_unchanged"] = True
    report["status"] = "PASS_MEASUREMENT"
    save()
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Prepared plain/grammar manifest.path files and config/vllm.yaml",
    )
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--startup-trials", type=int, default=3)
    parser.add_argument("--request-trials", type=int, default=30)
    main(parser.parse_args())

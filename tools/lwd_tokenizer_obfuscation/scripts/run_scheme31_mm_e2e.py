"""Real native/mixed CPU multimodal EngineInput transport and generation.

Runs each engine in a separate process with the same saved small random model.
The encoder observer is a read-only PyTorch hook; no forward/sampler is mocked.
The output directory retains the bound binary request and native dummy assets.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import msgspec
import numpy as np
import torch
import xgrammar as xgr
from PIL import Image
from transformers import AutoTokenizer
from vllm.config.structured_outputs import StructuredOutputsConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.renderers import renderer_from_config
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.sampling_params import SamplingParams, StructuredOutputsParams

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_control_queries import (
    CONTROL_CONFIG_ENV,
    build_control_query_config,
    publish_control_queries,
)
from mixed_tokenizer.scheme31_mm_processor import (
    MM_MANIFEST_ENV,
    export_processor_manifest,
    model_config_digest,
)
from mixed_tokenizer.scheme31_multimodal import (
    ProcessedInputBinding,
    ProcessedInputCodec,
)
from mixed_tokenizer.scheme31_native_session import TrustedNativeSession
from mixed_tokenizer.scheme31_registration import ConstraintRegistrar
from mixed_tokenizer.scheme31_runtime import REGISTRY_ENV


def engine_args(args, side):
    mixed = side == "mixed"
    reasoner = ""
    plugin = None
    if args.reasoning_store:
        reasoner = "scheme31_native" if mixed else "qwen3"
        if mixed:
            from vllm.reasoning import ReasoningParserManager

            plugin = str(
                Path(__file__).resolve().parents[1]
                / "src/mixed_tokenizer/scheme31_native_reasoning.py"
            )
            # Exercise the same path-import API as the CLI, before native
            # ReasoningConfig performs its first parser/token-ID query.
            ReasoningParserManager.import_reasoning_parser(plugin)
    return EngineArgs(
        model=str(
            (args.output / "mixed-model" if mixed else args.native_model).resolve()
        ),
        tokenizer=str(
            (args.demo / "service/tokenizer" if mixed else args.native_model).resolve()
        ),
        tokenizer_mode="mixed_bytes" if mixed else "auto",
        dtype="float32",
        max_model_len=512,
        max_num_seqs=2,
        max_num_batched_tokens=512,
        enforce_eager=True,
        distributed_executor_backend="uni",
        async_scheduling=False,
        # The independent tiny checkpoint has no linear-attention layer. Native
        # Qwen3.5's automatic align cache assumes one exists when prefix caching
        # is enabled; use the native no-prefix/no-Mamba policy on both sides.
        enable_prefix_caching=False,
        mamba_cache_mode="none",
        limit_mm_per_prompt={"image": 1, "video": 1},
        enable_mm_embeds=True,
        video_pruning_rate=args.pruning_rate or None,
        mm_processor_cache_gb=0,
        structured_outputs_config=StructuredOutputsConfig(backend="xgrammar"),
        reasoning_parser=reasoner,
        reasoning_parser_plugin=plugin,
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    import vllm

    native = Path(vllm.__file__).resolve().parents[1]
    return {
        str(path): sha(path)
        for path in (
            root / "src/mixed_tokenizer/scheme31_multimodal.py",
            root / "src/mixed_tokenizer/scheme31_mm_processor.py",
            root / "src/mixed_tokenizer/vllm_tokenizer.py",
            root / "src/mixed_tokenizer/scheme31_native_session.py",
            root / "src/mixed_tokenizer/scheme31_control_queries.py",
            root / "src/mixed_tokenizer/scheme31_native_reasoning.py",
            native / "vllm/multimodal/registry.py",
            native / "vllm/model_executor/models/qwen3_5.py",
            native / "vllm/model_executor/models/qwen3_vl.py",
            Path(__file__),
        )
    }


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=False)
    model_out = args.output / "mixed-model"
    model_out.mkdir()
    for name in (
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "processor_config.json",
    ):
        shutil.copyfile(args.native_model / name, model_out / name)
    runtime = MixedTokenizer.from_file(
        args.demo / "service/tokenizer/mixed_tokenizer.json"
    )
    cfg = engine_args(args, "reference").create_engine_config()
    renderer = renderer_from_config(cfg)
    processor_digest = hashlib.sha256(
        canonical_json(
            {
                "config": sha(args.native_model / "processor_config.json"),
                "weights": sha(args.native_model / "model.safetensors"),
                "native_processor": (
                    "vllm.model_executor.models.qwen3_vl.Qwen3VLMultiModalProcessor"
                ),
                "transformers": "5.19.0",
                "vllm": "0.32.0",
            }
        )
    ).hexdigest()
    binding = ProcessedInputBinding(
        runtime.profile_id,
        runtime.artifact_digest,
        model_config_digest(cfg.model_config.hf_config),
        processor_digest,
        runtime.model_vocab_size,
        512,
    )
    codec = ProcessedInputCodec(binding)
    tokenizer = renderer.get_tokenizer()
    manifest_path = export_processor_manifest(
        renderer.get_mm_processor(),
        binding,
        args.output / "processor",
    )
    mapping = load_trusted_mapping(
        args.demo / "tokenizer-build/trusted/byte_permutation.json",
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    hf = AutoTokenizer.from_pretrained(args.native_model, local_files_only=True)
    registrar = ConstraintRegistrar.from_dynamic_config(
        runtime,
        mapping,
        xgr.TokenizerInfo.from_huggingface(hf, vocab_size=runtime.model_vocab_size),
        args.demo / "service/scheme31-config.json",
    )
    admitted = registrar.register("choice", ["gik"])
    image = Image.new("RGB", (32, 32), "blue")
    frames = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    frames[1:, :, :, 2] = 255
    video = (
        frames,
        {
            "fps": 2.0,
            "duration": 2.0,
            "total_num_frames": 4,
            "frames_indices": list(range(4)),
            "video_backend": "opencv",
            "do_sample_frames": False,
        },
    )
    inputs = {
        "image": ("image", image, True),
        "video": ("video", video, True),
        # These deterministic precomputed features deliberately exercise the
        # native embedding-input path. They are not called encoder executions.
        "image_embeds": (
            "image",
            {
                "image_embeds": torch.arange(32, dtype=torch.float32).reshape(1, 32)
                / 32,
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            },
            False,
        ),
        "video_embeds": (
            "video",
            {
                "video_embeds": torch.arange(64, dtype=torch.float32).reshape(2, 32)
                / 64,
                "video_grid_thw": torch.tensor([[2, 2, 2]]),
                "timestamps": torch.tensor([[0.25, 1.25]]),
            },
            False,
        ),
    }
    cases, protocol_queries = {}, set()

    def save_case(name, native, requires_encoder):
        packet = codec.export_native(native)
        filename = f"{name}-input.bin"
        (args.output / filename).write_bytes(packet)
        for item in native.get("mm_kwargs", {}).get("video", []):
            for timestamp in item["timestamps"].data:
                protocol_queries.add((f"<{float(timestamp):.1f} seconds>", False))
        cases[name] = {
            "file": filename,
            "packet_bytes": len(packet),
            "packet_sha256": hashlib.sha256(packet).hexdigest(),
            "prompt_ids": native["prompt_token_ids"],
            "requires_encoder": requires_encoder,
        }

    for name, (modality, data, requires_encoder) in inputs.items():
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": modality},
                    {"type": "text", "text": f"Describe this {modality}."},
                ],
            }
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        (native,) = renderer.render_cmpl(
            [{"prompt": prompt, "multi_modal_data": {modality: data}}],
            renderer.default_cmpl_tok_params,
        )
        save_case(name, native, requires_encoder)

    # Exercise the user-facing native chat parser/media reader, not just a
    # hand-built TokensPrompt. This is the new trusted session entry used by
    # the deployment; its packet is submitted to both actual engines below.
    online = OnlineRenderer(
        cfg.model_config,
        renderer,
        request_logger=None,
        chat_template=None,
        chat_template_content_format="auto",
    )
    session = TrustedNativeSession(
        online, codec, registrar, mapping,
        runtime=runtime, source_tokenizer=args.native_model,
    )
    image_file = io.BytesIO()
    image.save(image_file, format="PNG")
    body = {
        "model": str(args.native_model),
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": (
                                "data:image/png;base64,"
                                + base64.b64encode(image_file.getvalue()).decode(
                                    "ascii"
                                )
                            )
                        },
                    },
                    {"type": "text", "text": "Describe this image."},
                ],
            }
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "structured_outputs": {"choice": ["gik"]},
        "max_tokens": 16,
        "temperature": 0,
    }
    chat = asyncio.run(session.prepare_chat(body))
    for kind, value in admitted.mixed_request.items():
        assert getattr(chat.sampling_params.structured_outputs, kind) == value
    save_case("native_chat_image", codec.decode(chat.processed_input), True)

    # A pruned-video worker rebuilds timestamp protocol tokens. Collect only
    # the exact public protocol queries used by this native model, including
    # startup dummy inputs. No ordinary prompt text is exported as a query.
    for filename in (args.output / "processor").glob("*.bin"):
        dummy_input = codec.decode(filename.read_bytes())
        for item in dummy_input.get("mm_kwargs", {}).get("video", []):
            for timestamp in item["timestamps"].data:
                protocol_queries.add((f"<{float(timestamp):.1f} seconds>", False))
    controls_path = args.output / "control-queries.json"
    controls = build_control_query_config(
        runtime, hf, encode_queries=sorted(protocol_queries)
    )
    publish_control_queries(runtime, controls, controls_path)
    report = {
        "status": "PREPARED",
        "binding": msgspec.to_builtins(binding),
        "source_sha256": source_hashes(),
        "model_weights_sha256": sha(args.native_model / "model.safetensors"),
        "mixed_model_weights_sha256": sha(model_out / "model.safetensors"),
        "processor_manifest": str(manifest_path.resolve()),
        "cases": cases,
        "control_queries": str(controls_path.resolve()),
        "control_query_count": len(controls["queries"]),
        "video_pruning_rate": args.pruning_rate,
        "reasoning_store": str(args.reasoning_store.resolve())
        if args.reasoning_store
        else None,
        "reasoning_store_sha256": sha(args.reasoning_store)
        if args.reasoning_store
        else None,
        "reasoning_case_scope": (
            "closed thinking in prompt; no generated boundary claim"
        ),
        "native_constraint": admitted.original_request,
        "mixed_constraint": admitted.mixed_request,
        "trained_model": False,
        "target_910b_verified": False,
        "mtp_verified": False,
        "audio_model_forward_verified": False,
        "encoder_decoder_model_forward_verified": False,
        "runtime_proof": False,
    }
    (args.output / "preparation.json").write_bytes(canonical_json(report))
    renderer.shutdown()
    return report


def run_side(args):
    from vllm.v1.engine.llm_engine import LLMEngine

    prepared = json.loads((args.output / "preparation.json").read_text())
    binding = msgspec.convert(prepared["binding"], ProcessedInputBinding)
    codec = ProcessedInputCodec(binding)
    engine = LLMEngine.from_engine_args(engine_args(args, args.side))
    core = engine.engine_core.engine_core
    model = core.model_executor.driver_worker.worker.model_runner.model
    calls = []

    def observe_visual(_module, _inputs, result):
        calls.append(
            {
                "shape": list(result.shape),
                "dtype": str(result.dtype),
                "sha256": hashlib.sha256(
                    result.detach().contiguous().cpu().numpy().tobytes()
                ).hexdigest(),
            }
        )

    observer = model.visual.register_forward_hook(observe_visual)
    constraint = prepared[
        "native_constraint" if args.side == "reference" else "mixed_constraint"
    ]
    params = SamplingParams(
        temperature=0,
        max_tokens=16,
        detokenize=False,
        structured_outputs=StructuredOutputsParams(**constraint),
    )
    try:
        cases = {}
        for name, case in prepared["cases"].items():
            payload = (args.output / case["file"]).read_bytes()
            assert hashlib.sha256(payload).hexdigest() == case["packet_sha256"]
            calls.clear()
            codec.add_request(engine, payload, params.clone(), name)
            completed = []
            while engine.has_unfinished_requests():
                for result in engine.step():
                    if result.finished:
                        completed.append(result)
            assert len(completed) == 1, "exactly one completed request required"
            assert bool(calls) == case["requires_encoder"], "encoder execution differs"
            output = completed[0].outputs[0]
            assert output.finish_reason != "length", (
                "constrained output did not complete"
            )
            cases[name] = {
                "status": "PASS_REAL_NATIVE_ENGINE",
                "output_ids": list(output.token_ids),
                "prompt_ids": completed[0].prompt_token_ids,
                "finish_reason": output.finish_reason,
                "real_vision_encoder_calls": list(calls),
                "tensor_transport_bytes": len(payload),
            }
        result = {
            "status": "PASS_REAL_VLLM_MULTIMODAL",
            "side": args.side,
            "cases": cases,
            "native_model_class": type(model).__name__,
            "native_visual_class": type(model.visual).__name__,
            "native_processed_input": True,
            "reasoner": engine.vllm_config.structured_outputs_config.reasoning_parser,
            "source_sha256": source_hashes(),
        }
        (args.output / f"{args.side}.json").write_bytes(canonical_json(result))
    finally:
        observer.remove()
        core.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-model", required=True, type=Path)
    parser.add_argument("--demo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--side", choices=("reference", "mixed"))
    parser.add_argument("--pruning-rate", type=float, default=0.0)
    parser.add_argument("--reasoning-store", type=Path)
    args = parser.parse_args()
    if args.side:
        run_side(args)
        return
    prepared = prepare(args)
    environment = dict(os.environ) | {
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_CPU_KVCACHE_SPACE": "1",
        "VLLM_CPU_OMP_THREADS_BIND": "nobind",
        "OMP_NUM_THREADS": "2",
    }
    for side in ("reference", "mixed"):
        env = dict(environment)
        env["VLLM_PLUGINS"] = "mixed_bytes" if side == "mixed" else ""
        if side == "mixed":
            env[MM_MANIFEST_ENV] = prepared["processor_manifest"]
            env[REGISTRY_ENV] = str(
                (args.demo / "service/scheme31-config.json").resolve()
            )
            env[CONTROL_CONFIG_ENV] = prepared["control_queries"]
            if args.reasoning_store:
                env["MIXED_TOKENIZER_NATIVE_REASONING_CONFIG"] = str(
                    args.reasoning_store.resolve()
                )
        else:
            env.pop(MM_MANIFEST_ENV, None)
            env.pop(REGISTRY_ENV, None)
            env.pop(CONTROL_CONFIG_ENV, None)
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--native-model",
            str(args.native_model.resolve()),
            "--demo",
            str(args.demo.resolve()),
            "--output",
            str(args.output.resolve()),
            "--side",
            side,
            "--pruning-rate",
            str(args.pruning_rate),
        ]
        if args.reasoning_store:
            command += ["--reasoning-store", str(args.reasoning_store.resolve())]
        with (args.output / f"{side}.log").open("w") as log:
            subprocess.run(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
    results = {
        side: json.loads((args.output / f"{side}.json").read_text())
        for side in ("reference", "mixed")
    }
    assert results["reference"]["cases"] == results["mixed"]["cases"], (
        "native/mixed cases"
    )
    assert source_hashes() == prepared["source_sha256"], "source changed during MM run"
    prepared.update(status="PASS_REAL_MM_ENGINE_INPUT_AND_NATIVE_CHAT", results=results)
    (args.output / "results.json").write_bytes(canonical_json(prepared))
    print(json.dumps({"status": prepared["status"], "cases": len(prepared["cases"])}))


if __name__ == "__main__":
    main()

"""Prepare and validate model tokenizers using one full-vocabulary HTTP harness.

Model entries supply only source identity, native loading mode and the reference
contract. Algorithm selection belongs to product tokenizer capabilities. The
surrogate is always a small random Llama, never a converted production network.
Run tiny/prepare while developing, then verify only after source is frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

FORMAT = "scheme31-tokenizer-matrix-v1"
BACKENDS = ("xgrammar", "guidance")
REFERENCE_KINDS = {"unchanged_native", "native_unsupported"}


def digest(path):
    """Hash the actual file, including large weights, without copying it."""
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load_matrix(path):
    """Resolve reviewed asset paths; do not infer algorithms from model names."""
    path = Path(path).resolve()
    document = json.loads(path.read_text())
    if document.get("format") != FORMAT or not document.get("models"):
        raise ValueError("matrix requires a nonempty model list and known format")
    seen, rows = set(), []
    for row in document["models"]:
        if not isinstance(row, dict):
            raise TypeError("matrix model must be an object")
        name = row.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
            raise ValueError("matrix name must be a safe directory identifier")
        if name in seen:
            raise ValueError("matrix model names must be unique")
        seen.add(name)
        if not all(
            isinstance(row.get(key), str) and row[key]
            for key in ("source_dir", "model_id", "revision", "tokenizer_mode")
        ):
            raise ValueError(
                "matrix needs pinned source identity and explicit native mode"
            )
        reference = row.get("reference_backends")
        if not isinstance(reference, dict) or set(reference) != set(BACKENDS):
            raise ValueError("matrix must describe both backend reference contracts")
        backends = row.get("selected_backends")
        if (
            not isinstance(backends, list)
            or not backends
            or len(backends) != len(set(backends))
            or not set(backends) <= set(BACKENDS)
        ):
            raise ValueError(
                "selected_backends requires a nonempty unique native subset"
            )
        for backend, contract in reference.items():
            if (
                not isinstance(contract, dict)
                or contract.get("kind") not in REFERENCE_KINDS
            ):
                raise ValueError(f"unknown reference contract for {backend}")
            if contract.get("environment"):
                raise ValueError(
                    "matrix does not add native capability through environment overrides"
                )
            if (backend in backends) != (contract["kind"] == "unchanged_native"):
                raise ValueError(
                    "selected backends must match native supported contracts"
                )
            if contract["kind"] == "native_unsupported" and not contract.get("reason"):
                raise ValueError(
                    "native unsupported cells require a reason and separate evidence"
                )
            if "evidence_path" in contract:
                evidence = Path(contract["evidence_path"])
                if not evidence.is_absolute():
                    evidence = path.parent / evidence
                if not evidence.is_file() or digest(evidence) != contract.get(
                    "evidence_sha256"
                ):
                    raise ValueError("native capability evidence changed or is missing")
                contract["evidence_path"] = str(evidence.resolve())
        source = Path(row["source_dir"])
        if not source.is_absolute():
            source = path.parent / source
        if not source.is_dir():
            raise ValueError(f"source directory does not exist: {source}")
        rows.append({**row, "source_dir": str(source.resolve())})
    return {"format": FORMAT, "models": rows}


def source_identity(reference):
    """Keep the semantic source binding with every reusable tiny fixture."""
    return dict(reference.source_binding)


def checked_reference(row):
    from mixed_tokenizer.reference import load_reference

    reference = load_reference(Path(row["source_dir"]))
    identity = source_identity(reference)
    if any(identity[key] != row[key] for key in ("model_id", "revision")):
        raise ValueError("matrix identity differs from the verified tokenizer source")
    return reference


def build_tiny(row, output, *, seed=20261120):
    """Build one full-width network and reuse its identical files for A/B.

    A replacement architecture must never select the tokenizer implicitly. The
    HTTP harness always passes this row's native mode and official source path.
    Source tokenizer/template files are not copied into or edited in the tiny
    model; the official directory remains the only tokenizer input.
    """
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    reference = checked_reference(row)
    output = Path(output)
    identity = source_identity(reference)
    width = reference.vocab_size
    tokenizer_kind = reference.tokenizer["model"]["type"]
    real_ids = set(reference.vocab) | {
        entry["id"] for entry in reference.tokenizer["added_tokens"]
    }
    if not real_ids or min(real_ids) < 0 or max(real_ids) >= width:
        raise ValueError("source vocabulary is outside the declared model width")
    if output.exists():
        existing = json.loads((output / "TINY_MODEL_BUILD.json").read_text())
        if (
            existing.get("source_identity") != identity
            or existing.get("seed") != seed
            or existing.get("vocab_size") != width
            or existing.get("weights_sha256") != digest(output / "model.safetensors")
            or existing.get("config_sha256") != digest(output / "config.json")
            or existing.get("generation_sha256")
            != digest(output / "generation_config.json")
        ):
            raise ValueError(
                "existing tiny fixture differs; use a new output directory"
            )
        # Metadata additions do not rebuild or alter the already verified
        # weights. They describe the same reviewed source used above.
        existing["source_tokenizer_kind"] = tokenizer_kind
        existing["trusted_source_code"] = tokenizer_kind == "Tiktoken"
        write_json(output / "TINY_MODEL_BUILD.json", existing)
        return existing
    output.mkdir(parents=True)
    source = Path(row["source_dir"])
    original = json.loads((source / "config.json").read_text())
    original_text = original.get("text_config", original)
    generation_path = source / "generation_config.json"
    if generation_path.is_file():
        # Preserve byte-identical fixtures for sources with a published file.
        generation = generation_path.read_bytes()
        generation_origin = "published_source_file"
    else:
        from mixed_tokenizer.reference import load_native_generation_defaults

        # The same native resolver used by source import supplies both roles
        # and sampling defaults. Write derived data only to the tiny fixture,
        # never repair an official source snapshot just to pass preparation.
        original_text, defaults = load_native_generation_defaults(
            source,
            reference.source_binding["files_sha256"],
            trust_remote_code=tokenizer_kind == "Tiktoken",
        )
        generation = (
            json.dumps(defaults, ensure_ascii=False, indent=2) + "\n"
        ).encode()
        generation_origin = "native_model_config_fallback"
    controls = reference.control_ids
    tokenizer_pad = controls.get("tokenizer_pad", controls.get("pad", []))
    torch.set_num_threads(2)
    # Isolate the generator so preparing a fixture does not alter callers' RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        config = LlamaConfig(
            architectures=["LlamaForCausalLM"],
            vocab_size=width,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=32,
            max_position_embeddings=512,
            bos_token_id=original_text.get("bos_token_id"),
            eos_token_id=original_text.get("eos_token_id"),
            pad_token_id=tokenizer_pad[0] if tokenizer_pad else None,
            tie_word_embeddings=False,
            attention_dropout=0.0,
            attention_bias=False,
            mlp_bias=False,
            dtype="float32",
            use_cache=True,
        )
        model = LlamaForCausalLM(config).float().eval()
        model.save_pretrained(output, safe_serialization=True)
    # Preserve the original generation roles/options rather than inventing a
    # second EOS policy for the tiny network. Both services use these same bytes.
    (output / "generation_config.json").write_bytes(generation)
    report = {
        "format": "scheme31-full-vocab-tiny-v1",
        "source_identity": identity,
        "seed": seed,
        "vocab_size": width,
        "real_token_count": len(real_ids),
        "padded_slots": width - len(real_ids),
        "vocabulary_reduced": False,
        "weights_sha256": digest(output / "model.safetensors"),
        "config_sha256": digest(output / "config.json"),
        "generation_sha256": digest(output / "generation_config.json"),
        "generation_origin": generation_origin,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "vocabulary_tensor_shapes": {
            "embed_tokens.weight": list(model.model.embed_tokens.weight.shape),
            "lm_head.weight": list(model.lm_head.weight.shape),
        },
        "native_tokenizer_mode": row["tokenizer_mode"],
        "source_tokenizer_kind": tokenizer_kind,
        "trusted_source_code": tokenizer_kind == "Tiktoken",
        "original_architecture": original.get("architectures"),
        "surrogate_architecture": ["LlamaForCausalLM"],
        "original_model_forward_tested": False,
        "chat_template_added": False,
        "scope": "Full tokenizer IDs with a random surrogate, not original weights, attention, MTP, multimodal or performance validation.",
    }
    write_json(output / "TINY_MODEL_BUILD.json", report)
    return report


def annotate_reference(report, row):
    """Keep native unsupported cells distinct from tested generation failures."""
    report = dict(report)
    report["reference_backends"] = row["reference_backends"]
    report["selected_backends"] = row["selected_backends"]
    report["native_unsupported"] = [
        {"backend": backend, "status": "NATIVE_UNSUPPORTED", **contract}
        for backend, contract in row["reference_backends"].items()
        if contract["kind"] == "native_unsupported"
    ]
    return report


def prepare_matrix(
    matrix, output, *, tiny_only=False, reuse_bundle=None, seed=20261120
):
    """Prepare independently per model; one unsupported model cannot hide others."""
    import prepare_model_tokenizer_fixture as fixture
    import validate_scheme31_model_tokenizer as single

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "matrix-config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != matrix:
        raise ValueError("prepared matrix configuration changed; use a new directory")
    write_json(config_path, matrix)
    rows = []
    for row in matrix["models"]:
        model_dir = output / row["name"]
        model_dir.mkdir(exist_ok=True)
        run_document = {
            "format": "scheme31-tokenizer-matrix-model-v1",
            "name": row["name"],
            "source_dir": row["source_dir"],
            "native_model": str((model_dir / "native-tiny").resolve()),
            "demo": str((model_dir / "demo").resolve()),
            "http": str((model_dir / "http").resolve()),
            "tokenizer_mode": row["tokenizer_mode"],
            "selected_backends": row["selected_backends"],
            "reference_backends": row["reference_backends"],
        }
        write_json(model_dir / "run.json", run_document)
        item = {"name": row["name"], "reference_backends": row["reference_backends"]}
        stage = "tiny"
        try:
            item["tiny"] = build_tiny(row, model_dir / "native-tiny", seed=seed)
            run_document.update(
                model_vocab_size=item["tiny"]["vocab_size"],
                trust_remote_code=item["tiny"]["trusted_source_code"],
            )
            write_json(model_dir / "run.json", run_document)
            if not tiny_only:
                stage = "obfuscated_fixture"
                fixture.prepare(
                    Path(row["source_dir"]),
                    model_dir / "native-tiny",
                    model_dir / "demo",
                    reuse_bundle,
                    backends=row["selected_backends"],
                )
                stage = "http_plan"
                single.prepare(
                    SimpleNamespace(
                        source_dir=Path(row["source_dir"]),
                        native_model=model_dir / "native-tiny",
                        demo=model_dir / "demo",
                        output=model_dir / "http",
                        tokenizer_mode=row["tokenizer_mode"],
                        backends=row["selected_backends"],
                    )
                )
            item["status"] = "TINY_PREPARED" if tiny_only else "PREPARED"
        except Exception as error:  # noqa: BLE001 - preserve per-model deployment gaps
            item.update(
                status="PREPARATION_ERROR",
                stage=stage,
                error_type=type(error).__name__,
                error=str(error),
            )
        rows.append(item)
        write_json(output / "matrix-preparation.json", {"format": FORMAT, "rows": rows})
        print(row["name"], item["status"], flush=True)
    return rows


def verify_matrix(matrix, output):
    """Sequential real HTTP runs with a source guard spanning the whole matrix."""
    import validate_scheme31_model_tokenizer as single

    output = Path(output)
    if (output / "matrix-results.json").exists():
        raise ValueError("matrix results exist; preserve them and use a new directory")
    if json.loads((output / "matrix-config.json").read_text()) != matrix:
        raise ValueError("matrix differs from prepared asset configuration")
    before = single.source_hashes()
    rows = []
    for row in matrix["models"]:
        http_output = output / row["name"] / "http"
        item = {"name": row["name"], "reference_backends": row["reference_backends"]}
        try:
            single.verify(SimpleNamespace(output=http_output))
            result_path = http_output / "results.json"
            result = annotate_reference(json.loads(result_path.read_text()), row)
            write_json(result_path, result)
            item.update(
                status="PASS" if result["all_checks_passed"] else "OBSERVED_FAILURES",
                result_path=str(result_path.resolve()),
                result_sha256=digest(result_path),
                status_counts=result["status_counts"],
            )
        except Exception as error:  # noqa: BLE001 - do not discard other model evidence
            item.update(
                status="VALIDATION_ERROR",
                error_type=type(error).__name__,
                error=str(error),
            )
        rows.append(item)
        write_json(
            output / "matrix-partial-results.json", {"format": FORMAT, "rows": rows}
        )
    after = single.source_hashes()
    report = {
        "format": FORMAT,
        "matrix_config_sha256": digest(output / "matrix-config.json"),
        "rows": rows,
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "source_before_sha256": before,
        "source_after_sha256": after,
        "source_unchanged": before == after,
        "selected_backend_combinations": sum(
            len(row["selected_backends"]) for row in matrix["models"]
        ),
        "native_unsupported": [
            {
                "model": row["name"],
                "backend": backend,
                "status": "NATIVE_UNSUPPORTED",
                **contract,
            }
            for row in matrix["models"]
            for backend, contract in row["reference_backends"].items()
            if contract["kind"] == "native_unsupported"
        ],
        "all_models_passed": before == after
        and bool(rows)
        and all(row["status"] == "PASS" for row in rows),
        "scope": "Finite full-vocabulary random-network HTTP evidence in selected native-supported combinations; native unsupported cells are not generation failures or passes.",
    }
    write_json(output / "matrix-results.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--phase", choices=("tiny", "prepare", "verify", "all"), default="prepare"
    )
    parser.add_argument("--reuse-bundle", type=Path)
    parser.add_argument("--seed", type=int, default=20261120)
    args = parser.parse_args(argv)
    matrix = load_matrix(args.matrix)
    if args.phase in {"tiny", "prepare", "all"}:
        prepared = prepare_matrix(
            matrix,
            args.output,
            tiny_only=args.phase == "tiny",
            reuse_bundle=args.reuse_bundle,
            seed=args.seed,
        )
        if any(row["status"] == "PREPARATION_ERROR" for row in prepared):
            raise SystemExit(1)
    if (
        args.phase in {"verify", "all"}
        and not verify_matrix(matrix, args.output)["all_models_passed"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

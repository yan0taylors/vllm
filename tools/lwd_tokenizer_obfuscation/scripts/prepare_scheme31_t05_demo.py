"""Build a fresh XML-safe T05 deployment; never mutate an earlier 134 export."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import prepare_scheme31_demo as base
from transformers import AutoTokenizer

from mixed_tokenizer import scheme31_reasoning
from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_detokenizer import TEXT_CONFIG_ENV, build_text_config
from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY
from mixed_tokenizer.scheme31_runtime import REGISTRY_ENV


def base_arguments(args) -> argparse.Namespace:
    """Use the base builder's complete current native-cache defaults.

    Keep this explicit contract covered by a lightweight test. T05 is dynamic
    admission only; the test-cycle flag changes randomness, not capability.
    """
    return argparse.Namespace(
        source_dir=Path(args.source_dir),
        native_model=Path(args.native_model),
        output=Path(args.output),
        policy=EXTENDED_POLICY,
        test_cycle=args.test_cycle,
        preserve_xml_delimiters=True,
        compiler_threads=8,
        compiler_cache_mb=512,
        disable_compiler_cache=False,
        validation_cache_capacity=128,
        admission_store_capacity=1024,
        verified_cache_capacity=128,
        debug_full_validation=False,
        legacy_static=False,
    )


def _write_new(path: Path, value) -> None:
    with path.open("xb") as stream:
        stream.write(canonical_json(value))


def prepare(args) -> dict:
    """Reuse the native build, then export only bounded runtime metadata."""
    selected = base_arguments(args)
    # Do not print the base builder's ready marker before T05 files exist.
    with contextlib.redirect_stdout(io.StringIO()):
        base.prepare(selected)
    output = selected.output
    runtime = MixedTokenizer.from_file(
        output / "tokenizer-build/runtime/mixed_tokenizer.json"
    )
    mapping = load_trusted_mapping(
        output / "tokenizer-build/trusted/byte_permutation.json",
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    if mapping.table[60] != 60 or mapping.table[62] != 62:
        raise ValueError("T05 builder did not preserve XML delimiters")
    original = AutoTokenizer.from_pretrained(
        selected.native_model, local_files_only=True, trust_remote_code=False
    )
    reason_path = output / "service/reasoning-profile.json"
    text_path = output / "service/text-config.json"
    _write_new(
        reason_path, scheme31_reasoning.build_reasoning_profile(runtime, original)
    )
    _write_new(
        text_path, build_text_config(runtime, mapping, source_dir=selected.native_model)
    )
    report = load_json(output / "preparation.json")
    report.update(
        stage="T05",
        effective_movable_set_size=132,
        actual_changed_bytes=sum(i != value for i, value in enumerate(mapping.table)),
        xml_delimiters_fixed=True,
        reasoning_profile=str(reason_path.resolve()),
        text_config=str(text_path.resolve()),
        default_request_template_kwargs={"enable_thinking": False},
        server_environment={
            REGISTRY_ENV: str((output / "service/scheme31-config.json").resolve()),
            TEXT_CONFIG_ENV: str(text_path.resolve()),
            scheme31_reasoning.REASONING_PROFILE_ENV: str(reason_path.resolve()),
        },
        reasoning_enabled_server_args=[
            "--reasoning-parser-plugin",
            str(Path(scheme31_reasoning.__file__).resolve()),
            "--reasoning-parser",
            scheme31_reasoning.REASONING_PARSER_NAME,
        ],
        reasoning_enabled_trusted_options={"reasoning_parser": "qwen3"},
        no_reasoner_trusted_options={"reasoning_parser": None},
        native_tool_parser="qwen3_xml",
        native_tool_strict_level="explicit caller option: auto/function/parameter",
        template_default_is_request_metadata_not_global_model_change=True,
        runtime_proof=False,
    )
    (output / "preparation.json").write_bytes(canonical_json(report))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--native-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-cycle", action="store_true")
    args = parser.parse_args()
    # Refuse reuse before invoking a builder that might write its failure
    # marker. A failed T05 build is separate from every existing deployment.
    if args.output.exists():
        parser.error("output already exists; use a new T05 deployment directory")
    try:
        report = prepare(args)
    except Exception as error:
        marker = args.output / "preparation.json"
        if marker.exists():
            marker.write_bytes(
                canonical_json({"status": "FAILED", "error_type": type(error).__name__})
            )
        raise
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

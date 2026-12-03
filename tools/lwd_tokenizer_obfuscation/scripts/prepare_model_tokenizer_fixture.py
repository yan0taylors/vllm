"""Prepare a full-vocabulary tokenizer fixture with supplied tiny model weights.

The native tiny model is a test input, not a production-model converter. This
command reuses normal artifact builders and never changes source IDs, templates
or weights. A source manifest declares the verified native tokenizer snapshot.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from mixed_tokenizer.build import build_bundle, load_trusted_mapping
from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.deployment import build_tokenizer_deployment
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_detokenizer import build_text_config
from mixed_tokenizer.scheme31_guidance_tokenization import build_guidance_tokenization
from mixed_tokenizer.scheme31_profiles import (
    EXTENDED_POLICY,
    generate_restricted_mapping,
)
from mixed_tokenizer.scheme31_rewriter import TrustedConstraintRewriter


def prepare(
    source: Path,
    model: Path,
    output: Path,
    reuse_bundle: Path | None = None,
    *,
    backends=("xgrammar", "guidance"),
):
    """Keep private pi separate from service files; verify the full ID width."""
    from validate_scheme31_model_tokenizer import selected_backends, weight_audit

    backends = selected_backends(backends)
    output.mkdir(parents=True, exist_ok=False)
    if reuse_bundle:
        previous = MixedTokenizer.from_file(
            reuse_bundle / "runtime/mixed_tokenizer.json"
        )
        mapping = load_trusted_mapping(
            reuse_bundle / "trusted/byte_permutation.json",
            profile_id=previous.profile_id,
            artifact_digest=previous.artifact_digest,
            permutation_commitment=previous.permutation_commitment,
        )
    else:
        table = bytearray(generate_restricted_mapping(EXTENDED_POLICY).table)
        table[60], table[62] = 60, 62
        mapping = BytePermutation(bytes(table))
    if mapping.table[60] != 60 or mapping.table[62] != 62:
        raise ValueError(
            "fixture requires the 132-byte subgroup with fixed angle brackets"
        )
    bundle = build_bundle(source, output / "tokenizer-build", permutation=mapping)
    runtime = MixedTokenizer.from_file(bundle.runtime_path)
    build_tokenizer_deployment(bundle.runtime_path, output / "service/tokenizer")
    model_out = output / "service/model"
    model_out.mkdir()
    for name in ("config.json", "generation_config.json", "model.safetensors"):
        shutil.copyfile(model / name, model_out / name)
    weights = weight_audit(model, model_out, runtime.model_vocab_size)
    (output / "service/text-config.json").write_bytes(
        canonical_json(build_text_config(runtime, mapping, source_dir=source))
    )
    TrustedConstraintRewriter(
        runtime, mapping, policy=EXTENDED_POLICY
    ).write_dynamic_config(
        output / "service/scheme31-config.json",
        output / "service/scheme31-admission.sqlite3",
    )
    # Native-unsupported combinations are not enabled merely for test parity.
    # A tokenizer exercised only with XGrammar needs no forcing artifact.
    if "guidance" in backends:
        document = build_guidance_tokenization(source, runtime, mapping)
        (output / "guidance-tokenization.json").write_bytes(canonical_json(document))
    result = {
        "status": "PREPARED",
        "vocab_size": runtime.model_vocab_size,
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "movable_subset": 132,
        "prepared_backends": list(backends),
        "weights": weights,
        "original_model_forward_validated": False,
    }
    (output / "preparation.json").write_bytes(canonical_json(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--native-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-bundle", type=Path)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=("xgrammar", "guidance"),
        default=("xgrammar", "guidance"),
    )
    args = parser.parse_args()
    print(
        prepare(
            args.source_dir,
            args.native_model,
            args.output,
            args.reuse_bundle,
            backends=args.backends,
        )
    )

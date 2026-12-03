"""Export a model-selected native reasoner configuration in the trusted process.

This does not start inference or copy the original tokenizer to the service.
Per-request template modes use the same builder/publisher functions and pass
their immutable context_id through TrustedNativeSession.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from vllm.tokenizers import get_tokenizer

from mixed_tokenizer import scheme31_native_reasoning as native
from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_detokenizer import TEXT_CONFIG_ENV, build_text_config


def prepare(args):
    if args.output.exists():
        raise ValueError("use a new control configuration directory")
    artifact = load_json(args.demo / "service/tokenizer/mixed_tokenizer.json")
    runtime = MixedTokenizer(artifact)
    # Do this once at export, not on every request. A correctly bound mixed
    # runtime cannot repair protocol IDs exported from the wrong source files.
    source_files = artifact["payload"]["source"]["files_sha256"]
    tokenizer_files = {
        name: digest
        for name, digest in source_files.items()
        if name.startswith("tokenizer")
    }
    if not tokenizer_files:
        raise ValueError("bound tokenizer source checksums required")
    for name, expected in tokenizer_files.items():
        if Path(name).name != name:
            raise ValueError("invalid bound tokenizer source filename")
        actual = hashlib.sha256((args.source_tokenizer / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("original tokenizer differs from the bound artifact")
    original = get_tokenizer(
        str(args.source_tokenizer.resolve()),
        tokenizer_mode=args.tokenizer_mode,
        trust_remote_code=False,
    )
    kwargs = {} if args.parser_kwargs is None else load_json(args.parser_kwargs)
    text_config = None
    if args.reasoning_parser in native.TEXT_GATE_NAMES:
        from mixed_tokenizer.scheme31_text_reasoning import (
            build_text_reasoning_context,
        )

        permutation = load_trusted_mapping(
            args.demo / "tokenizer-build/trusted/byte_permutation.json",
            profile_id=runtime.profile_id,
            artifact_digest=runtime.artifact_digest,
            permutation_commitment=runtime.permutation_commitment,
        )
        context = build_text_reasoning_context(
            runtime,
            original,
            args.reasoning_parser,
            permutation,
            parser_kwargs=kwargs,
        )
        text_config = build_text_config(
            runtime, permutation, source_dir=args.source_tokenizer
        )
    else:
        context = native.build_native_reasoning_context(
            runtime, original, args.reasoning_parser, parser_kwargs=kwargs
        )
    args.output.mkdir(parents=True)
    directory = args.output / "contexts"
    context_id = native.publish_native_reasoning_context(context, directory)
    manifest = args.output / "reasoning-store.json"
    manifest.write_bytes(
        canonical_json(
            {
                "format": native.STORE_FORMAT,
                "contexts_dir": str(directory.resolve()),
                "default_context_id": context_id,
            }
        )
    )
    environment = {native.NATIVE_REASONING_CONFIG_ENV: str(manifest.resolve())}
    if text_config is not None:
        text_path = args.output / "text-config.json"
        text_path.write_bytes(canonical_json(text_config))
        environment[TEXT_CONFIG_ENV] = str(text_path.resolve())
    return {
        "context_id": context_id,
        "context_bytes": len(canonical_json(context)),
        "environment": environment,
        "server_args": [
            "--reasoning-parser-plugin",
            str(Path(native.__file__).resolve()),
            "--reasoning-parser",
            native.NATIVE_REASONING_PARSER_NAME,
        ],
        "trusted_reasoning_parser": args.reasoning_parser,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--source-tokenizer", type=Path, required=True)
    parser.add_argument("--tokenizer-mode", default="auto")
    parser.add_argument("--reasoning-parser", required=True)
    parser.add_argument("--parser-kwargs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(prepare(parser.parse_args()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Trusted bound tiktoken source import and exact input segmentation.

Trusted callers may execute the reviewed, hash-bound native tokenizer loader.
The resulting common BPE artifact contains only mixed bytes and numeric ranks.
This trusted module is never used by the cloud source-tokenizer loader.
This module does not pretend a tiktoken tokenizer is an HF fast tokenizer.
"""

from __future__ import annotations

import hashlib
from importlib.metadata import version
from pathlib import Path

from .codec import digest_json, encode_bytes, load_json

NATIVE_DEPENDENCIES_FILE = "scheme31-native-dependencies.json"


def tiktoken_encoding(tokenizer):
    """Find a native Encoding, without assuming a model-specific attribute."""
    import tiktoken

    if isinstance(tokenizer, tiktoken.Encoding):
        return tokenizer
    for name in ("model", "tokenizer", "encoding"):
        candidate = getattr(tokenizer, name, None)
        if isinstance(candidate, tiktoken.Encoding):
            return candidate
    return None


def _verify_source(source_dir, source_files_sha256):
    from .reference import validate_generation_file_binding

    source_dir = Path(source_dir)
    validate_generation_file_binding(source_dir, source_files_sha256)
    required = {"tiktoken.model", "tokenizer_config.json", NATIVE_DEPENDENCIES_FILE}
    if not required <= source_files_sha256.keys():
        raise ValueError("bound tiktoken source is missing required files")
    # Remote-code imports can affect native semantics. Binding tokenizer_config
    # alone is insufficient: all local Python modules must be in the manifest.
    for path in source_dir.rglob("*.py"):
        if path.parent != source_dir or path.name not in source_files_sha256:
            raise ValueError(f"unbound tiktoken source module: {path.name}")
    for filename, expected in source_files_sha256.items():
        if Path(filename).name != filename:
            raise ValueError("tiktoken source needs direct bound filenames")
        path = source_dir / filename
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(f"tiktoken source checksum mismatch: {filename}")
    # Ranks and Python source do not identify the compiled BPE/regex library.
    # Check this dependency only in the trusted source loader. The cloud keeps
    # the file's hash but executes independent byte BPE without tiktoken.
    dependencies = load_json(source_dir / NATIVE_DEPENDENCIES_FILE)
    if (
        not isinstance(dependencies, dict)
        or set(dependencies) != {"format", "versions"}
        or dependencies["format"] != "scheme31-native-dependencies-v1"
        or not isinstance(dependencies["versions"], dict)
        or set(dependencies["versions"]) != {"tiktoken"}
        or not isinstance(dependencies["versions"]["tiktoken"], str)
    ):
        raise ValueError("invalid bound tiktoken native-dependencies document")
    expected_version = dependencies["versions"]["tiktoken"]
    actual_version = version("tiktoken")
    if actual_version != expected_version:
        raise ValueError(
            f"tiktoken version mismatch in {NATIVE_DEPENDENCIES_FILE}: "
            f"artifact={expected_version}, trusted_runtime={actual_version}; "
            "rebuild trusted source artifacts with the intended native dependency"
        )
    # AutoTokenizer can name an external repository in auto_map even when
    # source_dir itself is local. Do not allow that to escape this snapshot.
    for filename, auto_class in (
        ("tokenizer_config.json", "AutoTokenizer"),
        ("config.json", "AutoConfig"),
    ):
        path = source_dir / filename
        if not path.is_file():
            continue
        target = load_json(path).get("auto_map", {}).get(auto_class)
        for item in target if isinstance(target, list) else [target]:
            if item is None:
                continue
            parts = item.split(".") if isinstance(item, str) else []
            if (
                len(parts) != 2
                or not all(part.isidentifier() for part in parts)
                or parts[0] + ".py" not in source_files_sha256
            ):
                raise ValueError(f"unbound tiktoken native loader: {auto_class}")


def load_bound_native_tokenizer(source_dir, source_files_sha256):
    """Load a reviewed local native source; reject any missing/changed module.

    This is a trusted-only API. ``trust_remote_code`` executes the local,
    manifest-bound source; it is never enabled for a cloud artifact loader.
    Rechecking after construction also catches a file changed during loading.
    """
    from transformers import AutoTokenizer

    _verify_source(source_dir, source_files_sha256)
    tokenizer = AutoTokenizer.from_pretrained(
        str(source_dir), local_files_only=True, trust_remote_code=True
    )
    _verify_source(source_dir, source_files_sha256)
    if tiktoken_encoding(tokenizer) is None:
        raise ValueError("bound source did not load a native tiktoken Encoding")
    return tokenizer


def native_tiktoken_snapshot(native):
    """Canonical trusted semantic identity, independent of source location."""
    encoding = tiktoken_encoding(native)
    if encoding is None:
        raise ValueError("native tokenizer has no tiktoken Encoding")
    return {
        "pattern": encoding._pat_str,
        "ranks": [
            [rank, encode_bytes(raw)]
            for raw, rank in sorted(
                encoding._mergeable_ranks.items(), key=lambda x: x[1]
            )
        ],
        "special_tokens": sorted(encoding._special_tokens.items(), key=lambda x: x[1]),
    }


def load_tiktoken_reference(source_dir, binding, native_mode, documents):
    """Return the common source IR using tiktoken ranks, not invented HF merges.

    For token-rank BPE, every pair whose concatenation is in the vocabulary is
    a possible merge, and its rank is the resulting token ID. Multiple splits
    may therefore share a rank. The runtime preserves leftmost tie breaking.
    """
    from .reference import ReferenceTokenizer, _ids, source_control_documents

    native = load_bound_native_tokenizer(source_dir, binding["files_sha256"])
    encoding = tiktoken_encoding(native)
    ranks = encoding._mergeable_ranks
    vocab = {token_id: raw for raw, token_id in ranks.items()}
    if len(vocab) != len(ranks) or any(bytes([b]) not in ranks for b in range(256)):
        raise ValueError(
            "tiktoken ranks must have unique IDs and a complete byte alphabet"
        )
    merges = []
    for raw, result_id in sorted(ranks.items(), key=lambda x: x[1]):
        for split in range(1, len(raw)):
            left, right = ranks.get(raw[:split]), ranks.get(raw[split:])
            if left is not None and right is not None:
                merges.append((left, right, result_id, result_id))
    added = [
        {
            "id": token_id,
            "content": text,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            # Every Encoding special is recognized on input, but native HF
            # skip_special_tokens removes only its effective role/added list.
            "special": token_id in native.all_special_ids,
        }
        for text, token_id in sorted(
            encoding._special_tokens.items(), key=lambda x: x[1]
        )
    ]
    config, generation = source_control_documents(
        source_dir, binding["files_sha256"], documents, trust_remote_code=True
    )
    controls = {
        "tokenizer_eos": _ids(native.eos_token_id),
        "tokenizer_bos": _ids(native.bos_token_id),
        "tokenizer_pad": _ids(native.pad_token_id),
        "model_eos": _ids(config.get("eos_token_id")),
        "generation_eos": _ids(
            generation.get("eos_token_id", config.get("eos_token_id"))
        ),
        "generation_bos": _ids(
            generation.get("bos_token_id", config.get("bos_token_id"))
        ),
        "generation_pad": _ids(
            generation.get("pad_token_id", config.get("pad_token_id"))
        ),
    }
    snapshot = {
        "type": "Tiktoken",
        "model": {"type": "Tiktoken", "pattern": encoding._pat_str},
        "normalizer": None,
        "pre_tokenizer": {"type": "Tiktoken", "pattern": encoding._pat_str},
        "decoder": {"type": "ByteLevel"},
        "post_processor": None,
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "native_snapshot_sha256": digest_json(native_tiktoken_snapshot(native)),
    }
    return ReferenceTokenizer(
        snapshot,
        vocab,
        tuple(merges),
        config["vocab_size"],
        controls,
        binding,
        documents["tokenizer_config.json"],
        native_mode,
        {"ignore_merges": True, "rank_kind": "token_rank"},
    )


def token_ids_to_segments(token_ids, *, native_tokenizer, permutation):
    """Preserve a trusted native encode's exact segmentation and control IDs.

    Unlike the HF path, this adapter reuses full native tokenization on the
    trusted side. Each ordinary token is transmitted as mixed bytes, and the
    cloud token-rank BPE re-encodes it through its whole-piece lookup. The
    envelope still carries special events by ID; no native bytes go to cloud.
    Native ``apply_chat_template(tokenize=True)`` must be used for chat so that
    user text cannot accidentally acquire structural-marker permissions.
    """
    encoding = tiktoken_encoding(native_tokenizer)
    if encoding is None:
        raise ValueError("native tokenizer has no tiktoken Encoding")
    special = set(encoding._special_tokens.values())
    result = []
    for token_id in token_ids:
        if type(token_id) is not int:
            raise ValueError("native tiktoken output must contain integer IDs")
        if token_id in special:
            result.append({"kind": "added", "id": token_id})
        else:
            raw = encoding.decode_single_token_bytes(token_id)
            result.append(
                {"kind": "ordinary", "bytes_b64": encode_bytes(permutation.apply(raw))}
            )
    return result

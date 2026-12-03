"""Hash-bound trusted sources selected by tokenizer capabilities, not names.

The historical Qwen snapshot remains the default. Other snapshots provide an
explicit trusted source manifest; this is an integrity/provenance declaration,
not permission to approximate unsupported tokenizer algorithms.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from .bytelevel import decode_vocab_spelling
from .codec import parse_json, read_bounded_bytes, require_sha256

MODEL_ID = "Qwen/Qwen3.8-27B"
REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
SOURCE_SHA256 = {
    "tokenizer.json": (
        "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
    ),
    "tokenizer_config.json": (
        "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27"
    ),
    "config.json": "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab",
    "generation_config.json": (
        "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e"
    ),
    "model_info.json": (
        "9139d718ba3cea8df06b31972b9f4f2dbe23ddc4185e002b98ad888a1f03774e"
    ),
}
BPE_OPTIONS = {
    "type": "BPE",
    "dropout": None,
    "unk_token": None,
    "continuing_subword_prefix": "",
    "end_of_word_suffix": "",
    "fuse_unk": False,
    "byte_fallback": False,
    "ignore_merges": False,
}
SOURCE_MANIFEST = "scheme31-source.json"
TOKENIZER_AUXILIARY_FILES = (
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "tiktoken.model",
)


def validate_generation_file_binding(source_dir: Path, files: dict) -> None:
    """Bind the presence and contents of the optional native generation file.

    A missing key in the existing source hash map means that this file was
    absent when the artifact was built. Do not let a later, unbound file change
    native defaults silently. This small-file check is also usable by trusted
    online assembly without traversing the vocabulary again.
    """
    name = "generation_config.json"
    path = Path(source_dir) / name
    if name not in files:
        if path.exists():
            raise ValueError(f"unbound native generation file: {name}")
        return
    if (
        not path.is_file()
        or hashlib.sha256(read_bounded_bytes(path)).hexdigest() != files[name]
    ):
        raise ValueError(f"source checksum mismatch: {name}")


def validate_source_file_binding(source_dir: Path, files: dict) -> None:
    """Bind optional files the native HF factory may consume, not just JSON."""
    source_dir = Path(source_dir)
    validate_generation_file_binding(source_dir, files)
    discovered = {p.name for p in source_dir.glob("tokenizer*.json")}
    discovered.update(
        name for name in TOKENIZER_AUXILIARY_FILES if (source_dir / name).is_file()
    )
    if (source_dir / "tiktoken.model").is_file():
        # A native Python tokenizer can import local helpers. Bind their code
        # alongside ranks/config before the trusted loader executes any of it.
        discovered.update(p.name for p in source_dir.glob("*.py"))
    missing = discovered - files.keys()
    if missing:
        raise ValueError(
            "unbound native tokenizer files: " + ", ".join(sorted(missing))
        )
    if (source_dir / "chat_templates").exists():
        raise ValueError("chat_templates directory requires a source binding adapter")
    for name, expected in files.items():
        if (
            Path(name).name != name
            or hashlib.sha256(read_bounded_bytes(source_dir / name)).hexdigest()
            != expected
        ):
            raise ValueError(f"source checksum mismatch: {name}")
    config_path = source_dir / "tokenizer_config.json"
    if config_path.is_file():
        config = parse_json(read_bounded_bytes(config_path))
        # HF can select a versioned tokenizer from this list. Its regex-based
        # selector also accepts nested paths; our manifest intentionally binds
        # direct files only, so reject that unsupported deployment shape here.
        for name in config.get("fast_tokenizer_files", ()):
            if (
                not isinstance(name, str)
                or Path(name).name != name
                or name not in files
            ):
                raise ValueError(
                    "versioned tokenizer must be a bound direct source file"
                )


def is_identity_normalizer(value: object) -> bool:
    """Recognize declarative no-op normalization, including nested sequences."""
    return value is None or (
        isinstance(value, dict)
        and value.get("type") == "Sequence"
        and all(is_identity_normalizer(x) for x in value.get("normalizers", ()))
    )


def is_id_preserving_postprocessor(value: object) -> bool:
    """Recognize native offset-only or exact identity input processing.

    HF can install TemplateProcessing after loading a source whose raw JSON
    had no processor. Only the identity single-A/pair-A+B forms are admitted;
    inserted IDs and reordered inputs need other paths. Pair B may use its
    native segment type 1: this predicate promises token IDs for our single
    text/canonical interfaces, not pair token_type_ids equivalence.
    """
    if value is None:
        return True
    if not isinstance(value, dict):
        return False
    kind = value.get("type")
    if kind == "ByteLevel":
        return True
    if kind == "Sequence":
        return all(
            is_id_preserving_postprocessor(x) for x in value.get("processors", ())
        )
    a = {"Sequence": {"id": "A", "type_id": 0}}
    b = {"Sequence": {"id": "B", "type_id": 0}}
    return (
        kind == "TemplateProcessing"
        and value.get("single") == [a]
        and value.get("pair") in ([a, b], [a, {"Sequence": {"id": "B", "type_id": 1}}])
        and value.get("special_tokens") == {}
    )


def validate_byte_bpe_options(model: dict) -> None:
    """Canonicalize native defaults; reject modes our ranked BPE cannot run."""
    options = {k: v for k, v in model.items() if k not in {"vocab", "merges"}}
    for name in ("continuing_subword_prefix", "end_of_word_suffix"):
        if options.get(name) is None:
            options[name] = ""
    options.setdefault("ignore_merges", False)
    ignore_merges = options.get("ignore_merges")
    if type(ignore_merges) is not bool or options != dict(
        BPE_OPTIONS, ignore_merges=ignore_merges
    ):
        raise ValueError("unsupported BPE options")


@dataclass(frozen=True)
class ReferenceTokenizer:
    """Trusted source data. Never pass this object into the service runtime."""

    tokenizer: dict
    vocab: dict[int, bytes]
    merges: tuple[tuple[int, int, int, int], ...]
    vocab_size: int
    control_ids: dict[str, list[int]]
    source_binding: dict
    tokenizer_config: dict
    native_tokenizer_mode: str
    bpe_options: dict


def _source_binding(source_dir: Path) -> tuple[dict, str]:
    """Resolve an explicit offline source snapshot, retaining legacy hashes."""
    path = source_dir / SOURCE_MANIFEST
    if not path.exists():
        return {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "files_sha256": dict(SOURCE_SHA256),
        }, "auto"
    raw = read_bounded_bytes(path)
    spec = parse_json(raw)
    if (
        set(spec)
        != {"format", "model_id", "revision", "files_sha256", "native_tokenizer_mode"}
        or spec["format"] != "scheme31-source-v1"
    ):
        raise ValueError("invalid trusted source manifest")
    if not all(isinstance(spec[k], str) and spec[k] for k in ("model_id", "revision")):
        raise ValueError("source manifest needs a model and pinned revision")
    hashes = spec["files_sha256"]
    if (
        not isinstance(hashes, dict)
        or not {
            "tokenizer_config.json",
            "config.json",
        }
        <= hashes.keys()
        or not ({"tokenizer.json", "tiktoken.model"} & hashes.keys())
    ):
        raise ValueError("source manifest is missing required source files")
    for name, checksum in hashes.items():
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or name == SOURCE_MANIFEST
        ):
            raise ValueError("source manifest requires direct source filenames")
        require_sha256(checksum, "source checksum")
    mode = spec["native_tokenizer_mode"]
    from vllm.tokenizers.registry import TokenizerRegistry

    if mode not in {"auto", "hf"} and mode not in TokenizerRegistry.tokenizers:
        raise ValueError("unsupported trusted template tokenizer mode")
    # Bind the adapter selection too. The private source manifest is not copied
    # into cloud assets; only its digest accompanies the existing source hashes.
    return {
        "model_id": spec["model_id"],
        "revision": spec["revision"],
        "files_sha256": {**hashes, SOURCE_MANIFEST: hashlib.sha256(raw).hexdigest()},
    }, mode


def _ids(value) -> list[int]:
    """Preserve absent/scalar/list control settings without inventing IDs."""
    if value is None:
        return []
    values = value if isinstance(value, list) else [value]
    if any(type(x) is not int or x < 0 for x in values):
        raise ValueError("invalid source control ID")
    return list(values)


def load_native_generation_defaults(
    source_dir: Path, files: dict, *, trust_remote_code: bool = False
) -> tuple[dict, dict]:
    """Resolve native model/generation defaults for sources without that file.

    This is a trusted preparation-time operation, not a cloud tokenizer path.
    The fixed vLLM loader owns top-level/text-config selection and the native
    GenerationConfig fallback. For example, DeepSeek V4.1 flattens its nested
    text fields while retaining top-level EOS; a raw ``text_config`` lookup
    would lose that role. Validate around native file reads and never create a
    replacement generation file in the official source snapshot.
    """
    from vllm.transformers_utils.config import (
        get_config,
        get_hf_text_config,
        try_get_generation_config,
    )

    source_dir = Path(source_dir)
    validate_source_file_binding(source_dir, files)
    model = get_config(str(source_dir), trust_remote_code=trust_remote_code)
    generation = try_get_generation_config(
        str(source_dir), trust_remote_code=trust_remote_code
    )
    if generation is None:
        raise ValueError("native generation defaults are unavailable for this source")
    text_config = get_hf_text_config(model)
    validate_source_file_binding(source_dir, files)
    return text_config.to_dict(), generation.to_dict()


def source_control_documents(
    source_dir: Path,
    files: dict,
    documents: dict,
    *,
    trust_remote_code: bool = False,
) -> tuple[dict, dict]:
    """Keep existing artifacts stable; use native fallback only when needed.

    Sources that already provide generation_config retain their established
    role interpretation and byte-identical artifacts. Newly admitted sources
    without it use effective native configurations for both model and
    generation roles. HF and tiktoken share this selection, not model tables.
    """
    if "generation_config.json" in documents:
        config = documents["config.json"]
        return config.get("text_config", config), documents["generation_config.json"]
    return load_native_generation_defaults(
        source_dir, files, trust_remote_code=trust_remote_code
    )


def load_reference(source_dir: Path) -> ReferenceTokenizer:
    """Verify every source file before interpreting its contents.

    This adapter deliberately has no 'skip verification' switch. A different
    snapshot must be reviewed rather than changing golden data until tests pass.
    """
    source_dir = Path(source_dir)
    binding, native_mode = _source_binding(source_dir)
    generic = (source_dir / SOURCE_MANIFEST).is_file()
    if generic:
        validate_source_file_binding(source_dir, binding["files_sha256"])
    documents = {}
    for filename, expected in binding["files_sha256"].items():
        path = Path(source_dir) / filename
        raw = read_bounded_bytes(path)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"source checksum mismatch: {filename}")
        # Parsing the same buffer closes a file-swap window between validation
        # and use. Reopening the path here would invalidate the hash guarantee.
        if filename.endswith(".json"):
            documents[filename] = parse_json(raw)
    if (
        "tiktoken.model" in binding["files_sha256"]
        and "tokenizer.json" not in documents
    ):
        from .scheme31_tiktoken_source import load_tiktoken_reference

        return load_tiktoken_reference(source_dir, binding, native_mode, documents)
    tokenizer = documents["tokenizer.json"]
    native_tokenizer = None
    if generic:
        # tokenizer_config can override added-token flags and special roles.
        # Interpret the same fully loaded backend used by native compiler
        # adapters, rather than importing tokenizer.json alone.
        from transformers import AutoTokenizer

        native_tokenizer = AutoTokenizer.from_pretrained(
            source_dir, local_files_only=True, trust_remote_code=False
        )
        tokenizer = parse_json(native_tokenizer.backend_tokenizer.to_str().encode())
        validate_source_file_binding(source_dir, binding["files_sha256"])
    model = tokenizer["model"]
    validate_byte_bpe_options(model)
    info = documents.get("model_info.json")
    if info and (
        info["id"] != binding["model_id"] or info["sha"] != binding["revision"]
    ):
        raise ValueError("source model identity mismatch")

    # Tokenizer display spellings are an alphabet, not UTF-8 token text.
    spellings = model["vocab"]
    added_by_id = {e["id"]: e for e in tokenizer["added_tokens"]}
    # Some HF models list the same control ID in both tables. It is one added
    # event, not an ordinary carrier spelling. Removing it is valid only when
    # no merge references it; otherwise this adapter must not change the BPE.
    overlap = set(spellings.values()) & added_by_id.keys()
    for text, token_id in spellings.items():
        if token_id in overlap and text != added_by_id[token_id]["content"]:
            raise ValueError("overlapping added ID has a different vocabulary spelling")
    vocab = {
        token_id: decode_vocab_spelling(text)
        for text, token_id in spellings.items()
        if token_id not in overlap
    }
    merges = []
    for rank, pair in enumerate(model["merges"]):
        left, right = pair.split(" ") if isinstance(pair, str) else pair
        if any(spellings[x] in overlap for x in (left, right, left + right)):
            raise ValueError(
                "added/model vocabulary overlap participates in BPE merges"
            )
        # Preserve all four fields. In particular, result_id is not the rank.
        merges.append(
            (spellings[left], spellings[right], spellings[left + right], rank)
        )
    config, generation = source_control_documents(
        source_dir, binding["files_sha256"], documents
    )
    tokenizer_config = documents["tokenizer_config.json"]
    tokenizer_eos = tokenizer_config.get("eos_token")
    if isinstance(tokenizer_eos, dict):
        tokenizer_eos = tokenizer_eos["content"]
    added_ids = {entry["content"]: entry["id"] for entry in tokenizer["added_tokens"]}
    # These are distinct configuration roles, not an inferred XGrammar policy.
    controls = {
        "tokenizer_eos": (
            _ids(native_tokenizer.eos_token_id)
            if native_tokenizer is not None
            else []
            if tokenizer_eos is None
            else [added_ids[tokenizer_eos]]
        ),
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
    if native_tokenizer is not None:
        controls["tokenizer_bos"] = _ids(native_tokenizer.bos_token_id)
        controls["tokenizer_pad"] = _ids(native_tokenizer.pad_token_id)
    return ReferenceTokenizer(
        tokenizer,
        vocab,
        tuple(merges),
        config["vocab_size"],
        controls,
        binding,
        tokenizer_config,
        native_mode,
        {
            "ignore_merges": model.get("ignore_merges", False),
            "rank_kind": "merge_order",
        },
    )

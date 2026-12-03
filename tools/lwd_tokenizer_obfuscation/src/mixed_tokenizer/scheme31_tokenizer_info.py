"""Small, lifecycle-scoped TokenizerInfo checks and optional object ownership.

Production validation reads exactly four native metadata properties. It never
serializes the TI or retrieves its decoded vocabulary, sorted indices or trie.
The caller owns the lifetime: validate immediately after constructing the TI,
then retain that native object for all compilers using the same profile.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class TokenizerInfoMetadata:
    vocab_type: object
    vocab_size: int
    add_prefix_space: bool
    stop_token_ids: tuple[int, ...]


def validate_tokenizer_info_metadata(
    tokenizer_info,
    *,
    vocab_type,
    vocab_size: int,
    add_prefix_space: bool,
    stop_token_ids,
) -> TokenizerInfoMetadata:
    """Check expected metadata once without examining any vocabulary contents.

    Expected values must come from the verified deployment and constructor
    arguments, not from the request or from the TI being checked. Stop IDs are
    an unordered set, but duplicates and values outside the model width reject.
    """
    expected_stops = tuple(sorted(stop_token_ids))
    if (
        type(vocab_size) is not int
        or vocab_size <= 0
        or type(add_prefix_space) is not bool
        or len(set(expected_stops)) != len(expected_stops)
        or any(
            type(tid) is not int or not 0 <= tid < vocab_size for tid in expected_stops
        )
    ):
        raise ValueError("invalid expected TokenizerInfo metadata")
    # Each property is read once. In particular, dump_metadata/serialize_json
    # are deliberately not used even if a future backend makes them convenient.
    actual_type = tokenizer_info.vocab_type
    actual_size = tokenizer_info.vocab_size
    actual_prefix = tokenizer_info.add_prefix_space
    actual_stops = tokenizer_info.stop_token_ids
    if actual_type != vocab_type:
        raise ValueError("TokenizerInfo vocab_type differs from deployment")
    if type(actual_size) is not int or actual_size != vocab_size:
        raise ValueError("TokenizerInfo vocab_size differs from deployment")
    if type(actual_prefix) is not bool or actual_prefix != add_prefix_space:
        raise ValueError("TokenizerInfo add_prefix_space differs from deployment")
    if (
        not isinstance(actual_stops, (list, tuple))
        or any(type(tid) is not int for tid in actual_stops)
        or len(set(actual_stops)) != len(actual_stops)
        or tuple(sorted(actual_stops)) != expected_stops
    ):
        raise ValueError("TokenizerInfo stop_token_ids differ from deployment")
    return TokenizerInfoMetadata(
        actual_type, actual_size, actual_prefix, expected_stops
    )


@dataclass(frozen=True, slots=True, init=False)
class MetadataTokenizerOwner:
    """Retain compiler provenance for A/B debug without a full TI snapshot.

    This owner does not claim to have computed the full TI digest. Deployment
    identity and the four-field check are its preconditions; only TI-debug
    mode independently reconstructs and checks that digest.
    """

    _tokenizer_info: Any = field(repr=False)
    _owner: object = field(repr=False)

    def __init__(self, tokenizer_info):
        object.__setattr__(self, "_tokenizer_info", copy.copy(tokenizer_info))
        object.__setattr__(self, "_owner", object())

    @property
    def tokenizer_info(self):
        return copy.copy(self._tokenizer_info)

    def create_compiler(self, **options):
        from .scheme31_verified import OwnedGrammarCompiler

        return OwnedGrammarCompiler(self, **options)

    def validate_origin(self, compiled):
        from .scheme31_verified import ValidatedTokenizer

        # Origin checking uses only retained native handles, not TI snapshots.
        ValidatedTokenizer.validate_origin(self, compiled)

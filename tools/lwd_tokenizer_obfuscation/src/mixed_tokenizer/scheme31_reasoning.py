"""Qwen reasoning gate using bound control IDs, without plaintext decoding.

This plugin is only the EngineCore constraint gate. Restore output at the
trusted frontend before using the native text/tool parser. Do not replace the
mixed tokenizer's public vocabulary with this deliberately small control view.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

from vllm.parser.engine.adapters import ParserEngineReasoningAdapter
from vllm.parser.qwen3 import Qwen3Parser
from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager

from mixed_tokenizer.codec import (
    decode_bytes,
    encode_bytes,
    parse_json,
    require_keys,
    require_sha256,
)
from mixed_tokenizer.frontend import INPUT_FORMAT, serialize_envelope
from mixed_tokenizer.runtime import validate_profile_id

REASONING_PROFILE_ENV = "MIXED_TOKENIZER_REASONING_PROFILE"
REASONING_PROFILE_FORMAT = "scheme31-qwen-reasoning-ids-v1"
REASONING_PARSER_NAME = "scheme31_qwen3"
_MARKERS = MappingProxyType(
    {
        "think_start": "<think>",
        "think_end": "</think>",
        "tool_start": "<tool_call>",
        "tool_end": "</tool_call>",
        "turn_start": "<|im_start|>",
        "turn_end": "<|im_end|>",
    }
)


def build_reasoning_profile(runtime, original_tokenizer) -> dict:
    """Trusted export: resolve only the fixed Qwen protocol's six marker IDs.

    The service receives IDs and their mixed byte spellings, never the original
    vocabulary or byte permutation. Artifact/profile binding prevents loading a
    manifest for another deployment; it is not a signature against its owner.
    """
    vocab = original_tokenizer.get_vocab()
    controls = {}
    for role, marker in _MARKERS.items():
        token_id = vocab.get(marker)
        if type(token_id) is not int or token_id not in runtime.added_ids:
            raise ValueError("reasoning protocol marker is not a bound added ID")
        controls[role] = {
            "id": token_id,
            "mixed_bytes_b64": encode_bytes(runtime.token_bytes(token_id)),
        }
    profile = {
        "format": REASONING_PROFILE_FORMAT,
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "model_vocab_size": runtime.model_vocab_size,
        "controls": controls,
    }
    validate_reasoning_profile(profile, runtime)
    return profile


def validate_reasoning_profile(profile, runtime) -> dict[str, int]:
    """Validate six control entries without scanning the full tokenizer again."""
    require_keys(
        profile,
        {"format", "profile_id", "artifact_sha256", "model_vocab_size", "controls"},
        "reasoning profile",
    )
    validate_profile_id(profile["profile_id"])
    require_sha256(profile["artifact_sha256"], "reasoning artifact")
    if (
        profile["format"] != REASONING_PROFILE_FORMAT
        or profile["profile_id"] != runtime.profile_id
        or profile["artifact_sha256"] != runtime.artifact_digest
        or type(profile["model_vocab_size"]) is not int
        or profile["model_vocab_size"] != runtime.model_vocab_size
    ):
        raise ValueError("reasoning profile differs from the loaded deployment")
    controls = require_keys(profile["controls"], set(_MARKERS), "reasoning controls")
    resolved = {}
    for role, marker in _MARKERS.items():
        item = require_keys(
            controls[role], {"id", "mixed_bytes_b64"}, "reasoning control"
        )
        token_id = item["id"]
        if (
            type(token_id) is not int
            or not 0 <= token_id < runtime.model_vocab_size
            or token_id not in runtime.added_ids
            or decode_bytes(item["mixed_bytes_b64"]) != runtime.token_bytes(token_id)
        ):
            raise ValueError("reasoning control differs from the bound mixed ID")
        resolved[marker] = token_id
    if len(set(resolved.values())) != len(resolved):
        raise ValueError("reasoning protocol markers must use distinct IDs")
    return resolved


@lru_cache(maxsize=16)
def _read_profile(path: str) -> dict:
    """Freeze a small startup manifest for this process; reload requires restart.

    Profile files are deployment configuration, not request-supplied state.
    Cache the parsed file, then recheck its six bindings against each loaded
    tokenizer. No global/tokenizer vocabulary is retained or reconstructed.
    """
    with Path(path).open("rb") as stream:
        data = stream.read(16_385)
    if len(data) > 16_384:
        raise ValueError("reasoning profile exceeds the size limit")
    return parse_json(data)


class ControlVocabularyView:
    """Native Qwen gate lookup only; text encoding/decoding is forbidden."""

    def __init__(self, marker_ids: dict[str, int]):
        self._vocab = MappingProxyType(dict(marker_ids))

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, *args, **kwargs):
        raise ValueError("reasoning gate cannot encode text")

    def decode(self, *args, **kwargs):
        raise ValueError("reasoning gate cannot decode text")


@ReasoningParserManager.register_module(REASONING_PARSER_NAME)
class MixedQwenReasoningParser(ParserEngineReasoningAdapter):
    """Retain native Qwen ID transitions, including implicit tool-call start.

    The adapter type is significant: StructuredOutputManager recognizes it and
    includes an implicit tool-start ID in the grammar, while an explicit
    think-end ID is excluded. Reimplementing only is_reasoning_end would lose
    that distinction in the native fallback path.
    """

    _parser_engine_cls = Qwen3Parser

    def __init__(self, tokenizer, *args, reasoning_profile=None, **kwargs):
        runtime = getattr(tokenizer, "mixed", None)
        if runtime is None:
            raise ValueError("mixed reasoner requires the mixed tokenizer adapter")
        if reasoning_profile is None:
            path = os.environ.get(REASONING_PROFILE_ENV)
            if not path:
                raise ValueError("mixed reasoner requires a bound control profile")
            reasoning_profile = _read_profile(str(Path(path).resolve()))
        marker_ids = validate_reasoning_profile(reasoning_profile, runtime)
        view = ControlVocabularyView(marker_ids)
        # ReasoningConfig encodes these two properties during service startup.
        # Give the envelope-only facade its existing bound added-ID protocol;
        # never permit plaintext control strings through the public encoder.
        # The internal Qwen engine keeps its original marker strings and ID
        # transitions, including the separate implicit tool-start transition.
        self._control_envelopes = {
            marker: serialize_envelope(
                {
                    "format": INPUT_FORMAT,
                    "profile_id": runtime.profile_id,
                    "artifact_sha256": runtime.artifact_digest,
                    "segments": [{"kind": "added", "id": marker_ids[marker]}],
                }
            )
            for marker in ("<think>", "</think>")
        }
        super().__init__(view, *args, **kwargs)

    @property
    def reasoning_start_str(self) -> str:
        """Return the startup encoder's envelope, not a text-parser delimiter."""
        return self._control_envelopes["<think>"]

    @property
    def reasoning_end_str(self) -> str:
        """Keep native forced/natural end IDs equal to the bound think-end ID."""
        return self._control_envelopes["</think>"]

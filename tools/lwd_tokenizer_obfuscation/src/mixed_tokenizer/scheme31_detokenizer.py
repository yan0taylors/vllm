"""Optional native text/stop semantics for Scheme 3.1's 134-byte profile.

The grammar and input tokenizer keep the original mixed-byte namespace pi.
This module creates a *separate output view* in namespace sigma(pi(bytes)).
Sigma fixes the image of UTF-8's replacement character, making native lossy
UTF-8 decoding and DecodeStream's replacement-suffix delay commute with pi.
Native vLLM therefore retains responsibility for stop matching, Unicode
character offsets, token trimming, minimum-token handling and stream buffering.
No original vocabulary or inverse pi table is loaded by this runtime module.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from .bytelevel import BYTE_TO_CARRIER
from .codec import load_json, require_keys
from .transport import bytes_to_carrier, carrier_to_bytes

TEXT_CONFIG_ENV = "MIXED_TOKENIZER_TEXT_CONFIG"
TEXT_CONFIG_FORMAT = "scheme31-native-text-v1"
TEXT_POLICY = "jf_casefold_cjk134"
_REPLACEMENT = b"\xef\xbf\xbd"
_LEAD_GROUP = bytes((0xE1, 0xE2, 0xE3, 0xEA, 0xEB, 0xEC, 0xEE, 0xEF))
_TAIL_GROUP = bytes(range(0xB8, 0xC0))


def build_text_config(runtime, permutation, *, source_dir=None) -> dict:
    """Trusted-only export: publish three images and immutable artifact binding.

    The full private mapping is checked here, then discarded. Its commitment
    binds the small output metadata to the same tokenizer export. This is an
    accidental-mismatch check, not authentication against a process that can
    replace both the artifact and its expected metadata.
    """
    from .scheme31_profiles import validate_restricted_mapping

    validate_restricted_mapping(permutation, TEXT_POLICY)
    if permutation.commitment(runtime.profile_id) != runtime.permutation_commitment:
        raise ValueError("text mapping differs from the tokenizer profile")
    config = {
        "format": TEXT_CONFIG_FORMAT,
        "policy": TEXT_POLICY,
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "permutation_commitment": runtime.permutation_commitment,
        "replacement_image": list(permutation.apply(_REPLACEMENT)),
    }
    if getattr(runtime, "bpe_options", {}).get("rank_kind") == "token_rank":
        try:
            from vllm.v1.engine.detokenizer import uses_fast_detokenizer
        except ImportError:
            # Pre-v0.32 vLLM selects the fast path by isinstance, not a helper.
            from transformers import TokenizersBackend
            from vllm.v1.engine.detokenizer import USE_FAST_DETOKENIZER

            def uses_fast_detokenizer(native):
                return USE_FAST_DETOKENIZER and isinstance(
                    native, TokenizersBackend
                )

        from .scheme31_tiktoken_source import load_bound_native_tokenizer

        if source_dir is None:
            raise ValueError(
                "tiktoken output configuration requires its trusted source"
            )
        native = load_bound_native_tokenizer(source_dir, runtime.source_files_sha256)
        # Match vLLM's actual decoder selection, not a model-name heuristic.
        # Input special recognition (all Encoding specials), output added-word
        # splitting, and skip-special IDs are three distinct native sets.
        if uses_fast_detokenizer(native):
            raise ValueError(
                "token-rank native fast output requires a deployment adapter"
            )
        else:
            added = native.get_added_vocab()
            special_ids = sorted(native.all_special_ids)
            if set(special_ids) != set(runtime.special_ids):
                raise ValueError(
                    "native output special IDs differ from mixed tokenizer"
                )
            for text, token_id in added.items():
                if token_id not in runtime.added_ids or permutation.apply(
                    text.encode()
                ) != runtime.token_bytes(token_id):
                    raise ValueError(
                        "native added output vocabulary differs from artifact"
                    )
            config["native_output"] = {
                "kind": "slow-bytelevel",
                "added_vocab_ids": sorted(added.values()),
                "special_token_ids": special_ids,
            }
    return config


def parse_text_config(document) -> dict:
    """Validate the shared output/HTTP-stop contract without loading a vocabulary.

    Legacy HF Fast uses no optional output field. Only the already implemented
    slow ByteLevel adapter has additional metadata. Runtime vocabulary membership
    remains the tokenizer loader's responsibility, after this structural check.
    """
    config = require_keys(
        document,
        {
            "format",
            "policy",
            "profile_id",
            "artifact_sha256",
            "permutation_commitment",
            "replacement_image",
        }
        | (
            {"native_output"}
            if isinstance(document, dict) and "native_output" in document
            else set()
        ),
        "native text configuration",
    )
    if config["format"] != TEXT_CONFIG_FORMAT or config["policy"] != TEXT_POLICY:
        raise ValueError("unsupported native text configuration format or policy")
    if "native_output" in config:
        output = require_keys(
            config["native_output"],
            {"kind", "added_vocab_ids", "special_token_ids"},
            "native slow output configuration",
        )
        if output["kind"] != "slow-bytelevel":
            raise ValueError("unsupported native output kind")
        for field in ("added_vocab_ids", "special_token_ids"):
            values = output[field]
            if (
                not isinstance(values, list)
                or any(type(tid) is not int or tid < 0 for tid in values)
                or len(values) != len(set(values))
            ):
                raise ValueError(f"invalid native output token IDs: {field}")
    return config


def replacement_coordinates(images: object) -> tuple[bytes, bytes]:
    """Construct sigma and its inverse from only pi(EF), pi(BF), pi(BD).

    Swapping the preimage of each target with its desired image cannot disturb
    an earlier assignment: all three source images and target bytes differ.
    Every swap stays within a UTF-8/CJK-preserving group. Sigma is not pi's
    inverse; it only changes coordinates for native output decoding.
    """
    if (
        not isinstance(images, list)
        or len(images) != 3
        or any(type(value) is not int for value in images)
        or images[0] not in _LEAD_GROUP
        or images[1] not in _TAIL_GROUP
        or images[2] not in _TAIL_GROUP
        or images[1] == images[2]
    ):
        raise ValueError("invalid replacement-character image")
    sigma = list(range(256))
    for source, target in zip(images, _REPLACEMENT):
        previous = sigma.index(target)
        sigma[source], sigma[previous] = sigma[previous], sigma[source]
    forward = bytes(sigma)
    inverse = bytes(sigma.index(value) for value in range(256))
    return forward, inverse


@dataclass(frozen=True)
class _OutputContext:
    path: Path
    tokenizer: object
    sigma: bytes
    sigma_inverse: bytes
    valid_ids: frozenset[int]
    decoder_kind: str = "fast-bytelevel"

    def native_stop(self, carrier: str) -> str:
        """Decode the trusted mixed stop into native output coordinates."""
        return carrier_to_bytes(carrier).translate(self.sigma).decode("utf-8")

    def output_carrier(self, text: str) -> str:
        """Export only native visible text, including native incomplete tails."""
        return bytes_to_carrier(text.encode("utf-8").translate(self.sigma_inverse))


class _SlowByteLevelOutput:
    """Mixed-coordinate protocol for vLLM's unchanged slow detokenizer.

    Only vocabulary projection lives here. Native vLLM helpers retain added-word
    splitting, spaces, prefix windows, UTF-8 buffering, stop and token trimming.
    The public ByteLevel decoder decodes ordinary carrier strings, matching the
    bound tiktoken wrapper's carrier-to-bytes then UTF-8-replacement operation.
    """

    is_fast = False

    def __init__(self, runtime, sigma, added_ids, special_ids):
        from tokenizers import decoders

        self._width = runtime.model_vocab_size
        self._special_ids = frozenset(special_ids)
        self._decoder = decoders.ByteLevel()
        self._tokens = {
            tid: "".join(BYTE_TO_CARRIER[b] for b in raw.translate(sigma))
            for tid, raw in runtime.vocab_bytes.items()
        }
        self._added = {
            runtime.token_bytes(tid).translate(sigma).decode(): tid for tid in added_ids
        }
        for text, tid in self._added.items():
            self._tokens[tid] = text
        self.all_special_tokens = [self._tokens[tid] for tid in special_ids]
        self.all_special_ids = list(special_ids)

    def __len__(self):
        return self._width

    def get_added_vocab(self):
        return self._added

    def convert_ids_to_tokens(self, ids, skip_special_tokens=False):
        if isinstance(ids, int):
            return self._tokens.get(ids)
        return [
            self._tokens.get(tid)
            for tid in ids
            if not skip_special_tokens or tid not in self._special_ids
        ]

    def convert_tokens_to_string(self, tokens):
        return self._decoder.decode(tokens)


def _load_context(facade, path: Path) -> _OutputContext:
    from tokenizers import AddedToken, Tokenizer, decoders, models

    runtime = facade.mixed
    config = parse_text_config(load_json(path))
    expected = {
        "format": TEXT_CONFIG_FORMAT,
        "policy": TEXT_POLICY,
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "permutation_commitment": runtime.permutation_commitment,
    }
    if any(config[key] != value for key, value in expected.items()):
        raise ValueError("native text configuration differs from the tokenizer")
    sigma, sigma_inverse = replacement_coordinates(config["replacement_image"])

    output = config.get("native_output")
    if output is not None:
        added_ids, special_ids = output["added_vocab_ids"], output["special_token_ids"]
        if not set(added_ids) <= set(runtime.added_ids) or set(special_ids) != set(
            runtime.special_ids
        ):
            raise ValueError("native slow output configuration differs from tokenizer")
        return _OutputContext(
            path,
            _SlowByteLevelOutput(runtime, sigma, added_ids, special_ids),
            sigma,
            sigma_inverse,
            frozenset(runtime.vocab_bytes),
            "slow-bytelevel",
        )
    if (
        output is None
        and getattr(runtime, "bpe_options", {}).get("rank_kind") == "token_rank"
    ):
        raise ValueError("tiktoken output requires bound native decoder metadata")

    def spelling(raw: bytes) -> str:
        return "".join(BYTE_TO_CARRIER[value] for value in raw.translate(sigma))

    vocab = {spelling(raw): tid for tid, raw in runtime.vocab_bytes.items()}
    if len(vocab) != runtime.real_token_count:
        raise ValueError("native text output requires distinct byte spellings")
    for tid in range(runtime.model_vocab_size):
        if tid not in runtime.vocab_bytes:
            # Outside the ByteLevel alphabet, hence cannot alias a real token.
            # update() rejects these padding IDs before native detokenization.
            vocab[f"\ue100INVALID_ID_{tid}"] = tid
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token=None))
    backend.decoder = decoders.ByteLevel()
    added = []
    visible_added = {}
    for tid in sorted(runtime.added_ids):
        raw = runtime.token_bytes(tid)
        text = spelling(raw)
        # DecodeStream requires the ByteLevel carrier spelling, whereas vLLM's
        # consecutive-added-token fast path emits added_token_ids[id] directly.
        # Supply that existing native cache in visible output coordinates. This
        # preserves non-ASCII markers such as DeepSeek's full-width vertical bar
        # without changing either native decoding path or loading inverse pi.
        visible_added[tid] = raw.translate(sigma).decode("utf-8")
        added.append(
            AddedToken(text, normalized=False, special=tid in runtime.special_ids)
        )
    backend.add_tokens(added)
    backend.added_token_ids = visible_added
    if backend.get_vocab() != vocab:
        raise ValueError("native text output changed the vocabulary ID mapping")
    return _OutputContext(
        path,
        SimpleNamespace(_tokenizer=backend),
        sigma,
        sigma_inverse,
        frozenset(runtime.vocab_bytes),
    )


class _MixedTextDetokenizer:
    """Thin coordinate adapter around an independent native per-request state.

    The delegate follows the actual native tokenizer's fast/slow selection,
    exported offline. Native buffering and termination semantics stay intact.
    """

    def __init__(self, context: _OutputContext, request):
        from vllm.v1.engine.detokenizer import (
            FastIncrementalDetokenizer,
            SlowIncrementalDetokenizer,
        )

        self._context = context
        # SamplingParams and request can be shared with scheduler/output state.
        # Translate stops in a private shallow copy, never mutate those objects.
        internal = copy.copy(request)
        internal.sampling_params = copy.copy(request.sampling_params)
        stop = internal.sampling_params.stop
        stops = [] if stop is None else [stop] if isinstance(stop, str) else stop
        internal.sampling_params.stop = [context.native_stop(value) for value in stops]
        prompt = request.prompt_token_ids or []
        self._check_ids(prompt)
        decoder = (
            SlowIncrementalDetokenizer
            if context.decoder_kind == "slow-bytelevel"
            else FastIncrementalDetokenizer
        )
        self._native = decoder(context.tokenizer, internal)

    def _check_ids(self, token_ids) -> None:
        if any(
            type(tid) is not int or tid not in self._context.valid_ids
            for tid in token_ids
        ):
            raise ValueError("native text output received an unassigned token ID")

    @property
    def output_token_ids(self) -> list[int]:
        return self._native.output_token_ids

    def num_output_tokens(self) -> int:
        return self._native.num_output_tokens()

    def update(self, new_token_ids: list[int], stop_terminated: bool) -> str | None:
        self._check_ids(new_token_ids)
        matched = self._native.update(new_token_ids, stop_terminated)
        return None if matched is None else self._context.output_carrier(matched)

    def get_next_output_text(self, finished: bool, delta: bool) -> str:
        return self._context.output_carrier(
            self._native.get_next_output_text(finished, delta)
        )


def prepare_output_context(facade) -> _OutputContext | None:
    """Build the bound output view once, before an enabled service is ready.

    Only MixedVllmTokenizer calls this during construction. Native tokenizers
    keep their existing decoder and never enter this helper. An absent text
    configuration preserves the legacy mixed-byte carrier path. Standalone
    callers can also use this helper before creating their first request.
    """
    configured = os.environ.get(TEXT_CONFIG_ENV)
    with facade._text_detokenizer_lock:
        context = facade._text_detokenizer_cache
        if not configured:
            if context is not None:
                raise ValueError(
                    "native text configuration changed after initialization"
                )
            return None
        path = Path(configured).resolve()
        if context is None:
            context = _load_context(facade, path)
            facade._text_detokenizer_cache = context
        elif context.path != path:
            raise ValueError("native text configuration changed after initialization")
    return context


def init_incremental_detokenizer(facade, request):
    """Reuse the startup output view and create private per-request stream state.

    MixedVllmTokenizer has already prepared its context when a bound service
    constructs it. The helper also supports legacy standalone facades whose
    text configuration is explicitly installed later. Once initialized, a
    changed/removed configuration still requires a new service instance.
    """
    context = prepare_output_context(facade)
    if context is None:
        return None
    return _MixedTextDetokenizer(context, request)

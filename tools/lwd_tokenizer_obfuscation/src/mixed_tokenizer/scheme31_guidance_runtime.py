"""Experimental llguidance 1.7.6 vocabulary bridge for Scheme 3.1.

Only mixed bytes and numeric control IDs enter this module. The output facade's
PUA carrier is not a grammar vocabulary. Native Guidance matcher, slicer and
rollback code remain unchanged; no schema support gate is introduced here.

A bound canonical-tokenization artifact supplies conjugated normalization,
pre-tokenization and added-token matching for native forcing. The legacy
single-segment callback remains available only for standalone historical
experiments without that artifact; it is not a general HF-equivalence claim.
Default forcing and the native matcher/slicer algorithms are never disabled.
"""

from __future__ import annotations

from importlib.metadata import version

GUIDANCE_VERSION = "1.7.6"


def guidance_version() -> str:
    """Bind this source-level adapter to the inspected upstream implementation."""
    actual = version("llguidance")
    if actual != GUIDANCE_VERSION:
        raise ValueError(f"scheme31 Guidance requires llguidance=={GUIDANCE_VERSION}")
    return actual


def validate_guidance_environment_binding(mixed, vocab_size):
    """Reject a configured service registry for another backend or artifact.

    This is called by the vLLM facade, not the standalone constructor: trusted
    local A/B tools may legitimately inherit a cloud environment. The unified
    startup entry also checks whitespace/options against parsed service config.
    """
    import os
    from pathlib import Path

    from .codec import load_json
    from .scheme31_guidance import GuidanceRegistry

    path = os.environ.get("MIXED_SCHEME31_REGISTRY")
    if not path:
        return
    registry = GuidanceRegistry(load_json(Path(path)))
    if (
        registry.profile_id != mixed.profile_id
        or registry.artifact_digest != mixed.artifact_digest
        or registry.permutation_commitment != mixed.permutation_commitment
        or registry.vocab_size != vocab_size
        or registry.native_stop_token_ids
        != tuple(sorted(set(mixed.control_ids["generation_eos"])))
    ):
        raise ValueError("Guidance service configuration differs from mixed artifact")


class _MixedGuidanceVocabulary:
    """Supply the public TokenizerWrapper contract without original plaintext.

    HF Guidance classifies every added ``<...>`` token as special even if its
    HF ``special`` flag is false. The current T05 profile fixes angle brackets,
    so the same classification can be recovered from its mixed spelling.
    Padding slots use Guidance's native synthetic special-token names; empty
    entries instead would change explicit token references and special masks.
    """

    def __init__(self, mixed, vocab_size, canonical=None):
        if type(vocab_size) is not int or vocab_size != mixed.model_vocab_size:
            raise ValueError("Guidance vocabulary width differs from mixed artifact")
        stops = tuple(mixed.control_ids["tokenizer_eos"])
        if not stops or any(
            type(t) is not int or not 0 <= t < vocab_size for t in stops
        ):
            raise ValueError("Guidance requires bound tokenizer EOS IDs")
        self.eos_token_id = stops[0]
        bos = mixed.control_ids.get("generation_bos", ())
        self.bos_token_id = bos[0] if bos else None
        self.tokens = []
        self.special_token_ids = []
        for tid in range(vocab_size):
            data = mixed.vocab_bytes.get(tid)
            if data is None:
                # ByteTokenizerEnv::new pads only after the HF vocabulary.
                data = f"<[{tid}]>".encode("ascii")
                self.special_token_ids.append(tid)
            elif (canonical is not None and tid in canonical.special_token_ids) or (
                canonical is None
                and (
                    tid in mixed.special_ids
                    or (
                        tid in mixed.added_ids
                        and data.startswith(b"<")
                        and data.endswith(b">")
                    )
                )
            ):
                self.special_token_ids.append(tid)
            self.tokens.append(data)
        self._mixed = mixed
        self._canonical = canonical

    def __call__(self, data):
        if self._canonical is not None:
            return self._canonical(data)
        if isinstance(data, str):
            data = data.encode("utf-8")
        return self._mixed.encode_segment(data)


def build_guidance_tokenizer(mixed, vocab_size: int, tokenization_document=None):
    """Build the native LLTokenizer once per backend lifetime from mixed bytes.

    The default upstream slicer is retained. It affects token-trie acceleration,
    not schema rewriting, and its actual results are covered by A/B masks.
    Four-field XGrammar TI validation does not apply to this different API;
    check the exposed vocabulary width and EOS list once instead.
    """
    import llguidance

    guidance_version()
    from .scheme31_guidance_tokenization import (
        GuidanceTokenization,
        load_guidance_tokenization_from_environment,
    )

    canonical = (
        GuidanceTokenization(tokenization_document, mixed)
        if tokenization_document is not None
        else load_guidance_tokenization_from_environment(mixed)
    )
    vocabulary = _MixedGuidanceVocabulary(mixed, vocab_size, canonical)
    tokenizer = llguidance.LLTokenizer(
        llguidance.TokenizerWrapper(vocabulary),
        eos_token=list(mixed.control_ids["tokenizer_eos"]),
    )
    if tokenizer.vocab_size != vocab_size:
        raise ValueError("Guidance constructed vocabulary width differs from artifact")
    if tuple(tokenizer.eos_tokens) != tuple(mixed.control_ids["tokenizer_eos"]):
        raise ValueError("Guidance constructed EOS IDs differ from artifact")
    return tokenizer

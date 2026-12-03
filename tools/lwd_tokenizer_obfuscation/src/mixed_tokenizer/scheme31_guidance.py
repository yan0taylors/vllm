"""Experimental Guidance deployment binding and trusted request adapter.

This owns no XGrammar compiler/certificate and never exports the private map.
Unproved schemas still reach the native compiler. A debug walk can discover a
counterexample, but its finite success is not an all-prefix certificate.
"""

from __future__ import annotations

import copy
import json
from importlib.metadata import version

from .codec import require_int, require_keys, require_sha256
from .runtime import validate_profile_id
from .scheme31_profiles import EXTENDED_POLICY, validate_restricted_mapping

GUIDANCE_FORMAT = "scheme31-guidance-v1"
GUIDANCE_VERSION = "1.7.6"
REQUEST_TYPES = frozenset(
    {"json", "json_object", "regex", "grammar", "choice", "structural_tag"}
)


def guidance_options(config):
    """Only native options that affect this backend, never XGrammar settings."""
    if version("llguidance") != GUIDANCE_VERSION:
        raise ValueError("Guidance adaptation requires llguidance 1.7.6")
    return {
        "backend": "guidance",
        "llguidance_version": GUIDANCE_VERSION,
        "disable_any_whitespace": bool(config.disable_any_whitespace),
        "disable_additional_properties": bool(config.disable_additional_properties),
    }


def prepare_guidance_config(runtime, config, *, policy=EXTENDED_POLICY):
    """Export small immutable options, without constructing a token trie."""
    return {
        "format": GUIDANCE_FORMAT,
        "profile_id": runtime.profile_id,
        "artifact_digest": runtime.artifact_digest,
        "permutation_commitment": runtime.permutation_commitment,
        "model_vocab_size": runtime.model_vocab_size,
        "native_stop_token_ids": sorted(set(runtime.control_ids["generation_eos"])),
        "policy": policy,
        **guidance_options(config),
    }


class GuidanceRegistry:
    """Validate identity and wire shape; native compilation decides syntax."""

    def __init__(self, document):
        document = require_keys(
            document,
            {
                "format",
                "profile_id",
                "artifact_digest",
                "permutation_commitment",
                "model_vocab_size",
                "native_stop_token_ids",
                "policy",
                "backend",
                "llguidance_version",
                "disable_any_whitespace",
                "disable_additional_properties",
            },
            "Guidance configuration",
        )
        if (
            document["format"] != GUIDANCE_FORMAT
            or document["backend"] != "guidance"
            or document["llguidance_version"] != GUIDANCE_VERSION
            or version("llguidance") != GUIDANCE_VERSION
        ):
            raise ValueError("Guidance configuration requires pinned llguidance 1.7.6")
        self.profile_id = validate_profile_id(document["profile_id"])
        self.artifact_digest = require_sha256(document["artifact_digest"], "artifact")
        self.permutation_commitment = require_sha256(
            document["permutation_commitment"], "permutation commitment"
        )
        self.vocab_size = require_int(
            document["model_vocab_size"], "vocabulary", 1 << 24
        )
        if not self.vocab_size or document["policy"] != EXTENDED_POLICY:
            raise ValueError("Guidance requires a nonempty restricted-134 vocabulary")
        for key in ("disable_any_whitespace", "disable_additional_properties"):
            if type(document[key]) is not bool:
                raise ValueError("invalid Guidance boolean option")
            setattr(self, key, document[key])
        self.native_stop_token_ids = tuple(document["native_stop_token_ids"])
        for token in self.native_stop_token_ids:
            require_int(token, "stop token ID", self.vocab_size)
        if not self.native_stop_token_ids or self.native_stop_token_ids != tuple(
            sorted(set(self.native_stop_token_ids))
        ):
            raise ValueError("Guidance generation stops must be sorted unique IDs")
        self.binding = copy.deepcopy(document)

    def validate_http_request(self, body):
        constraint = body.get("structured_outputs")
        if not isinstance(constraint, dict) or len(constraint) != 1:
            raise ValueError("one native mixed constraint is required")
        kind, value = next(iter(constraint.items()))
        if kind not in REQUEST_TYPES:
            raise ValueError("unknown native constraint entry")
        # These are wire types, not a schema-feature or proof-scope allowlist.
        valid = (
            isinstance(value, (dict, str))
            if kind == "json"
            else isinstance(value, list) and all(isinstance(x, str) for x in value)
            if kind == "choice"
            else value is True
            if kind == "json_object"
            else isinstance(value, str)
        )
        if not valid:
            raise ValueError("invalid native constraint wire type")


class TrustedGuidanceRewriter:
    """Backend-specific rewriting; optional finite diagnostics stay local."""

    def __init__(self, runtime, permutation, document, *, debug_checker=None):
        registry = GuidanceRegistry(document)
        validate_restricted_mapping(permutation, registry.binding["policy"])
        if (
            registry.profile_id != runtime.profile_id
            or registry.artifact_digest != runtime.artifact_digest
            or registry.vocab_size != runtime.model_vocab_size
            or registry.native_stop_token_ids
            != tuple(sorted(set(runtime.control_ids["generation_eos"])))
            or registry.permutation_commitment != runtime.permutation_commitment
            or permutation.commitment(runtime.profile_id)
            != runtime.permutation_commitment
        ):
            raise ValueError("Guidance rewriter differs from runtime/map binding")
        self.runtime, self.permutation = runtime, permutation
        self.registry = registry
        self.debug_checker = debug_checker

    def register(self, request_type, specification, *, stop_token_ids=()):
        from .scheme31_guidance_frontend import rewrite_guidance_constraint
        from .scheme31_rewriter import RewrittenConstraint

        for token in stop_token_ids:
            require_int(token, "stop token ID", self.runtime.model_vocab_size)
        mixed = rewrite_guidance_constraint(
            request_type, specification, self.permutation
        )
        # Native choice remains a list; do not convert it to XGrammar's EBNF.
        if request_type in {"json", "structural_tag"} and not isinstance(mixed, str):
            mixed = json.dumps(mixed, ensure_ascii=True, allow_nan=False)
        if self.debug_checker is not None:
            self.debug_checker(request_type, specification, mixed)
        return RewrittenConstraint(
            {request_type: copy.deepcopy(specification)}, {request_type: mixed}
        )

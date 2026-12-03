"""Immutable compiler settings shared by trusted admission and native runtime."""

from __future__ import annotations

import importlib.metadata

DEFAULT_COMPILER_OPTIONS = {
    "max_threads": 8,
    "cache_enabled": True,
    "cache_limit_bytes": 512 * 1024 * 1024,
}
DEFAULT_VERIFICATION_OPTIONS = {
    "debug_ab_validation": False,
    "debug_ti_validation": False,
    "debug_full_validation": False,
    # Historical persisted key retained for v1/v2 compatibility. This bounds
    # runtime admitted products; default mode no longer verifies product B/C.
    "verified_cache_capacity": 128,
}


def native_stop_ids(control_ids: dict) -> list[int]:
    """Mirror vLLM's default generation-config stop context without merging roles.

    SamplingParams.update_from_generation_config retains the tokenizer EOS
    and adds generation EOS IDs. They need not be identical (Kimi-K3 uses
    163585 and 163586). TokenizerInfo still receives tokenizer EOS only;
    the matcher request override receives this union, plus request stops.
    """
    return sorted(
        set(control_ids["tokenizer_eos"]) | set(control_ids["generation_eos"])
    )


def verification_options(value: object | None = None) -> dict:
    """Normalize independent A/B and TI diagnostics, both disabled by default.

    Historical two-field configurations remain readable. The old full-debug
    switch explicitly requests the entire former diagnostic path, so it also
    enables A/B and TI validation. An explicit conflicting false is rejected
    instead of silently ignoring the caller's selected validation policy.
    """
    if value is None:
        return dict(DEFAULT_VERIFICATION_OPTIONS)
    if not isinstance(value, dict) or set(value) - set(DEFAULT_VERIFICATION_OPTIONS):
        raise ValueError("invalid verification options")
    legacy_keys = {"debug_full_validation", "verified_cache_capacity"}
    if not legacy_keys.issubset(value):
        raise ValueError("invalid verification options")
    normalized = DEFAULT_VERIFICATION_OPTIONS | value
    if (
        any(
            type(normalized[key]) is not bool
            for key in (
                "debug_ab_validation",
                "debug_ti_validation",
                "debug_full_validation",
            )
        )
        or type(normalized["verified_cache_capacity"]) is not int
        or not 1 <= normalized["verified_cache_capacity"] <= 1_000_000
    ):
        raise ValueError("invalid verification options")
    if normalized["debug_full_validation"]:
        for key in ("debug_ab_validation", "debug_ti_validation"):
            if key in value and not value[key]:
                raise ValueError("full debug requires A/B and TI validation")
            normalized[key] = True
    return normalized


def compiler_options(value: object | None = None) -> dict:
    """Validate the native API options without conflating caches with ID masks.

    Native ``cache_enabled`` controls cross-request and cross-rule reuse. The
    CompiledGrammar's token-mask precomputation remains enabled in either mode.
    Return a new mapping so callers cannot mutate the deployment's settings.
    """
    if value is None:
        return dict(DEFAULT_COMPILER_OPTIONS)
    if not isinstance(value, dict) or set(value) != set(DEFAULT_COMPILER_OPTIONS):
        raise ValueError("invalid native compiler options")
    threads, enabled, capacity = (
        value["max_threads"],
        value["cache_enabled"],
        value["cache_limit_bytes"],
    )
    if (
        type(threads) is not int
        or not 1 <= threads <= 256
        or type(enabled) is not bool
        or type(capacity) is not int
        or not 0 <= capacity <= (1 << 63) - 1
    ):
        raise ValueError("invalid native compiler options")
    return dict(value)


def native_version() -> str:
    """Bind persisted admission evidence to the tested native serialization ABI."""
    version = importlib.metadata.version("xgrammar")
    if version != "0.2.8":
        raise ValueError("scheme 3.1 requires XGrammar 0.2.8")
    return version

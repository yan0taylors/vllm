"""Explicit opt-in for the native speculative structured-output path.

The byte mapping and compiled grammar do not depend on draft length. vLLM owns
draft validation, per-position masks, rejection sampling and Matcher rollback;
this module only keeps the previously disabled path an explicit deployment
choice. Enabling it is not evidence that an MTP model or target device was run.
"""

from __future__ import annotations

import os

ALLOW_SPECULATIVE_ENV = "MIXED_TOKENIZER_ALLOW_SPECULATIVE"


def validate_speculative_activation(num_speculative_tokens: int) -> None:
    """Validate K and require an explicit startup opt-in when K is nonzero.

    Reject misspelled environment values even when K is zero: otherwise a
    deployment could appear configured for speculation while silently staying
    on the old path. K remains a Matcher/scheduler setting, not a grammar cache
    key or an A/B admission-evidence field.
    """
    if type(num_speculative_tokens) is not int or num_speculative_tokens < 0:
        raise ValueError("speculative token count must be a nonnegative integer")
    enabled = os.environ.get(ALLOW_SPECULATIVE_ENV, "0")
    if enabled not in {"0", "1"}:
        raise ValueError("speculative startup flag must be 0 or 1")
    if num_speculative_tokens and enabled != "1":
        raise ValueError("scheme 3.1 speculative decoding requires explicit opt-in")

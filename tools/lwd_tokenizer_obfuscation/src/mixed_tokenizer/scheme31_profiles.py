"""Restricted byte permutations for Scheme 3.1's unchanged native frontend.

Each group contains bytes with the same role in the selected implicit JSON and
UTF-8 rules. Bytes may move *within* a group, never across groups. This language
condition does not certify XGrammar's actual token masks. The independent
certificate check remains an optional A/B debug diagnostic; production
rewriting does not claim to issue certificates.

These substitutions are obfuscation, not encryption. Fixed words, JSON escapes
and unchanged public token IDs can reveal original text.
"""

from __future__ import annotations

import secrets

from .permutation import BytePermutation

# J0 preserves JSON structure, number spelling, escapes and constant emission.
# E is fixed for numeric exponents; lowercase hexadecimal letters remain fixed.
_J0_ASCII = (
    b"ABCDF",
    b"!#$%&'()*;<=>?@GHIJKLMNOPQRSTUVWXYZ^_`ghijkmopqvwxyz|~",
)

# JF additionally preserves the 14 implicit format regexes in XGrammar 0.2.8.
# In particular, '<'/'>' are interchangeable only for standard JSON, not XML.
_JF_ASCII = (
    b"ghijkmopqvwxyz",
    b"GIJKLNOQRUVX",
    b"ABCF",
    b"!&=",
    b"()",
    b"<>",
    b"^`",
)

_UTF8 = (
    bytes(range(0x80, 0x90)),
    bytes(range(0x90, 0xA0)),
    bytes(range(0xA0, 0xC0)),
    bytes(range(0xC2, 0xE0)),
    bytes(range(0xE1, 0xED)) + bytes(range(0xEE, 0xF0)),
    bytes(range(0xF1, 0xF4)),
)

# Refining the UTF-8 classes preserves U+4E00..U+9FFF as a set. E4 is fixed;
# E5..E9 and the second-byte classes may only move within the listed groups.
_CJK = (
    bytes(range(0x80, 0x90)),
    bytes(range(0x90, 0xA0)),
    bytes(range(0xA0, 0xB8)),
    bytes(range(0xB8, 0xC0)),
    bytes(range(0xC2, 0xE0)),
    bytes(range(0xE5, 0xEA)),
    bytes(range(0xE1, 0xE4)) + bytes(range(0xEA, 0xED)) + bytes(range(0xEE, 0xF0)),
    bytes(range(0xF1, 0xF4)),
)

# ASCII case folding is an implicit native operation in Lark ``"text"i`` and
# Regex(flags="i"). The two letter groups must therefore use ONE permutation,
# not independent shuffles. '=' is fixed so JSON Pointer's native character
# classes remain separately closed under this map. The high-byte groups retain
# the existing UTF-8/basic-CJK invariants. 134 is the movable-set size; a random
# draw may legitimately contain fixed points.
EXTENDED_POLICY = "jf_casefold_cjk134"
_CASEFOLD_LOWER = b"gijkoqvx"
_CASEFOLD_UPPER = b"GIJKOQVX"
_CASEFOLD_ASCII = (
    _CASEFOLD_LOWER,
    _CASEFOLD_UPPER,
    b"!&",
    b"()",
    b"<>",
    b"^`",
)

_POLICIES = {
    "jf_ascii": _JF_ASCII,
    "j0_ascii": _J0_ASCII,
    "jf_utf8": _JF_ASCII + _UTF8,
    "j0_utf8": _J0_ASCII + _UTF8,
    "jf_cjk": _JF_ASCII + _CJK,
    # This policy permits ASCII changes too. A fixture that changes *only*
    # E5..E9 leaves the seven ASCII groups at identity; see the RP6 test.
    "jf_cjk_leads": _JF_ASCII + (bytes(range(0xE5, 0xEA)),),
    EXTENDED_POLICY: _CASEFOLD_ASCII + _CJK,
}


def groups_for_policy(policy: str) -> tuple[bytes, ...]:
    """Return immutable, disjoint movable groups; all unlisted bytes are fixed."""
    if not isinstance(policy, str) or policy not in _POLICIES:
        raise ValueError("unknown restricted mapping policy")
    return _POLICIES[policy]


def validate_restricted_mapping(permutation: BytePermutation, policy: str) -> None:
    """Reject a cross-group or fixed-byte change before any schema is compiled.

    A full 256-byte bijection is necessary but insufficient. For example, an
    E0/E1 swap still is a bijection, but turns some valid UTF-8 into invalid text.
    The error deliberately does not print the private table or payload.
    """
    if not isinstance(permutation, BytePermutation):
        raise TypeError("restricted mapping requires a BytePermutation")
    groups = groups_for_policy(policy)
    movable: set[int] = set()
    for group in groups:
        allowed = set(group)
        if allowed & movable or len(allowed) != len(group):
            raise RuntimeError("invalid built-in restricted groups")
        movable.update(allowed)
        if {permutation.table[value] for value in group} != allowed:
            raise ValueError("mapping violates restricted byte groups")
    if any(
        permutation.table[value] != value
        for value in range(256)
        if value not in movable
    ):
        raise ValueError("mapping changes a fixed byte")
    if policy == EXTENDED_POLICY and any(
        permutation.table[upper] != permutation.table[lower] - 32
        for lower, upper in zip(_CASEFOLD_LOWER, _CASEFOLD_UPPER)
    ):
        # Group membership alone would allow p/P-like counterexamples: the
        # transformed lowercase literal's native uppercase alternative must be
        # exactly the transformed original uppercase byte.
        raise ValueError("mapping does not preserve ASCII case folding")


def generate_restricted_mapping(policy: str) -> BytePermutation:
    """Draw unbiased group permutations using OS randomness.

    Fixed points are legal. Production has no deterministic seed argument;
    tests construct their own explicit cycle/reversal fixtures instead.
    """
    table = bytearray(range(256))
    for group in groups_for_policy(policy):
        if policy == EXTENDED_POLICY and group == _CASEFOLD_UPPER:
            # Lowercase was drawn once immediately before this group. Mirroring
            # its indices is essential; an independent valid shuffle is unsafe.
            for lower, upper in zip(_CASEFOLD_LOWER, _CASEFOLD_UPPER):
                table[upper] = table[lower] - 32
            continue
        shuffled = list(group)
        for right in range(len(shuffled) - 1, 0, -1):
            left = secrets.randbelow(right + 1)
            shuffled[left], shuffled[right] = shuffled[right], shuffled[left]
        for original, mapped in zip(group, shuffled):
            table[original] = mapped
    permutation = BytePermutation(bytes(table))
    validate_restricted_mapping(permutation, policy)
    return permutation

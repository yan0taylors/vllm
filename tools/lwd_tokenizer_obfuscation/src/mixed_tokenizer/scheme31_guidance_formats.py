"""Preserve llguidance 1.7.6's implicit JSON-format language under Scheme 3.1.

This module uses the upstream format implementation, not a replacement RFC
validator. Under the validated ``jf_casefold_cjk134`` permutation family (also
its XML-safe 132-byte subgroup), every native format byte class is invariant.
URI's IPvFuture prefix is the one non-invariant literal: ``v``. Exposing that
format as an anchored pattern lets the unchanged native compiler consume the
correct literal without expanding already-invariant character classes.

The URI regex is mechanically concatenated from parser/src/json/formats.rs in
guidance-ai/llguidance v1.7.6, commit 0384f3f6aab6cebe8abf9b74db0079b96f5837ef.
Its Microsoft MIT license is reproduced below the implementation.
"""

from __future__ import annotations

from .permutation import BytePermutation

NATIVE_FORMAT_SOURCE_COMMIT = "0384f3f6aab6cebe8abf9b74db0079b96f5837ef"
NATIVE_FORMAT_SOURCE_SHA256 = (
    "411a7783048374c68e7f4acfd0d6b9d120a36b64ec976270ac864ab4fef0ceec"
)
# Keep the exact upstream spelling. A source-level regression independently
# extracts its concat! operands; matcher tests check anchoring and intersections.
_NATIVE_URI_REGEX = (
    "(?P<scheme>[a-zA-Z][a-zA-Z0-9+\\-.]*)"
    ":"
    "(?:"
    "//"
    "(?:"
    "(?P<userinfo>(?:[a-zA-Z0-9\\-._~!$&'()*+,;=:]|%[0-9a-fA-F]{2})*)"
    "@"
    ")?"
    "(?P<host>"
    "\\["
    "(?:"
    "(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}|"
    "(?:[0-9a-fA-F]{1,4}:){1,7}:|"
    "(?:[0-9a-fA-F]{1,4}:){1,6}:[0-9a-fA-F]{1,4}|"
    "(?:[0-9a-fA-F]{1,4}:){1,5}(?::[0-9a-fA-F]{1,4}){1,2}|"
    "(?:[0-9a-fA-F]{1,4}:){1,4}(?::[0-9a-fA-F]{1,4}){1,3}|"
    "(?:[0-9a-fA-F]{1,4}:){1,3}(?::[0-9a-fA-F]{1,4}){1,4}|"
    "(?:[0-9a-fA-F]{1,4}:){1,2}(?::[0-9a-fA-F]{1,4}){1,5}|"
    "[0-9a-fA-F]{1,4}:(?::[0-9a-fA-F]{1,4}){1,6}|"
    ":(?::[0-9a-fA-F]{1,4}){1,7}|"
    "::|"
    "v[0-9a-fA-F]+\\.[a-zA-Z0-9\\-._~!$&'()*+,;=:]+"
    ")"
    "\\]|"
    "(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\\.){3}(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])|"
    "(?:[a-zA-Z0-9\\-._~!$&'()*+,;=]|%[0-9a-fA-F]{2})*"
    ")"
    "(?::(?P<port>[0-9]*))?"
    "(?P<path_abempty>(?:/(?:[a-zA-Z0-9\\-._~!$&'()*+,;=:@]|%[0-9a-fA-F]{2})*)*)"
    "|"
    "(?P<path_absolute>/(?:(?:[a-zA-Z0-9\\-._~!$&'()*+,;=:@]|%[0-9a-fA-F]{2})+(?:/(?:[a-zA-Z0-9\\-._~!$&'()*+,;=:@]|%[0-9a-fA-F]{2})*)*)?)"
    "|"
    "(?P<path_rootless>(?:[a-zA-Z0-9\\-._~!$&'()*+,;=:@]|%[0-9a-fA-F]{2})+(?:/(?:[a-zA-Z0-9\\-._~!$&'()*+,;=:@]|%[0-9a-fA-F]{2})*)*)"
    "|"
    "(?P<path_empty>)"
    ")"
    "(?:\\?(?P<query>(?:[a-zA-Z0-9\\-._~!$&'()*+,;=:@/?]|%[0-9a-fA-F]{2})*))?"
    "(?:\\#(?P<fragment>(?:[a-zA-Z0-9\\-._~!$&'()*+,;=:@/?]|%[0-9a-fA-F]{2})*))?"
)


def rewrite_guidance_format(name: object, permutation: BytePermutation) -> str | None:
    """Return an anchored replacement pattern only when a format changes.

    The caller has already validated the restricted profile. ``None`` means
    retain the original format, including unknown/invalid values: native
    lenient/error handling still applies and this is not an admission gate.
    If a pattern already exists, append this constraint to its native ``allOf``
    list rather than overwriting it. Removing ``format`` must not remove other
    string constraints or change existing JSON Pointer locations.
    """
    if name != "uri" or permutation.table[ord("v")] == ord("v"):
        return None
    # The movable lower-case group contains ASCII letters only, so the new
    # literal needs no regex escaping. Every other URI class is a union of
    # whole permutation groups and is left byte-for-byte native.
    native_prefix = r"v[0-9a-fA-F]+\."
    mixed_prefix = chr(permutation.table[ord("v")]) + native_prefix[1:]
    return "^(?:" + _NATIVE_URI_REGEX.replace(native_prefix, mixed_prefix, 1) + ")$"


# Upstream license covering the derived _NATIVE_URI_REGEX above.
# MIT License
#
# Copyright (c) Microsoft Corporation.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE

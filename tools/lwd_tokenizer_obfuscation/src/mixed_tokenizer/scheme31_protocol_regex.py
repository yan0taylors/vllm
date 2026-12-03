"""Translate trusted protocol regex predicates into native output coordinates.

Only the trusted builder receives pi. The cloud loads version-bound JSON native
bytecode, with no source pattern, full map, inverse map, pickle or eval. This is
an adapter for regex 2026.11.9's private compiler, not a hostile-bytecode sandbox:
records must come from the bound, trusted deployment configuration.
"""

from __future__ import annotations

import hashlib
import json
from array import array

import regex
from regex import _main as native
from regex import _regex_core as core

from .scheme31_detokenizer import replacement_coordinates
from .scheme31_profiles import EXTENDED_POLICY, validate_restricted_mapping

REGEX_VERSION = "2026.11.9"
FORMAT = "scheme31-protocol-regex-v1"
_MAX_CODE = 8_000_000


class ProtocolRegexUnsupported(ValueError):
    """A protocol construct has no established coordinate equivalence."""


def _version():
    if regex.__version__ != REGEX_VERSION:
        raise ProtocolRegexUnsupported("protocol regex version mismatch")


def _digest(record):
    payload = {key: value for key, value in record.items() if key != "sha256"}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _points(info, points):
    """Represent a finite exact set with maximal contiguous ranges."""
    values = sorted(points)
    if not values:
        return None
    spans = []
    first = last = values[0]
    for value in values[1:]:
        if value == last + 1:
            last = value
        else:
            spans.append(
                core.Character(first) if first == last else core.Range(first, last)
            )
            first = last = value
    spans.append(core.Character(first) if first == last else core.Range(first, last))
    return spans[0] if len(spans) == 1 else core.SetUnion(info, spans)


class ProtocolRegexCompiler:
    """Trusted per-profile compiler; the Unicode scan is performed only once.

    mu = sigma o pi preserves UTF-8 scalar boundaries and fixes U+FFFD. Surrogate
    code points use surrogatepass, matching Python regex's complete str domain.
    The retained arrays and map are trusted-only and never included in records.
    """

    def __init__(self, permutation):
        _version()
        validate_restricted_mapping(permutation, EXTENDED_POLICY)
        sigma, _ = replacement_coordinates(list(permutation.apply(b"\xef\xbf\xbd")))
        self._mu = bytes(sigma[value] for value in permutation.table)
        self._from = array("I")
        self._to = array("I")
        for cp in range(0x110000):
            mapped = self.map_codepoint(cp)
            if mapped != cp:
                self._from.append(cp)
                self._to.append(mapped)
        self._predicate_deltas = {}

    def map_text(self, text):
        return (
            text.encode("utf-8", "surrogatepass")
            .translate(self._mu)
            .decode("utf-8", "surrogatepass")
        )

    def map_codepoint(self, cp):
        return ord(self.map_text(chr(cp)))

    def _predicate(self, node, info):
        # Unicode Property.matches ignores encoding; ASCII properties need the
        # native domain restriction before applying a negative predicate.
        if type(node) is core.Property:
            key = ("property", node.value, node.positive, node.encoding)

            def matches(cp):
                raw = bool(native._regex.has_property_value(node.value, cp))
                if node.encoding == core.ASCII_ENCODING and cp > 127:
                    raw = False
                return raw == node.positive
        else:
            key = ("range", node.lower, node.upper, node.positive)

            def matches(cp):
                return (node.lower <= cp <= node.upper) == node.positive

        if key not in self._predicate_deltas:
            removed, added = [], []
            for original, mapped in zip(self._from, self._to):
                old, new = matches(mapped), matches(original)
                if old and not new:
                    removed.append(mapped)
                elif new and not old:
                    added.append(mapped)
            self._predicate_deltas[key] = (removed, added)
        removed, added = self._predicate_deltas[key]
        # image(P) = (P - removed) union added. This avoids materializing every
        # member of P, including complements and very large Unicode classes.
        result = node
        minus = _points(info, removed)
        plus = _points(info, added)
        if minus is not None:
            result = core.SetDiff(info, [result, minus])
        if plus is not None:
            result = core.SetUnion(info, [result, plus])
        return result

    def _rewrite(self, node, info):
        kind = type(node)
        if getattr(node, "case_flags", 0) & core.IGNORECASE:
            raise ProtocolRegexUnsupported("Unicode case folding is not mapped")
        if getattr(node, "zerowidth", False):
            raise ProtocolRegexUnsupported("unknown zero-width character predicate")

        def rewrite(child):
            return self._rewrite(child, info)

        if kind is core.Character:
            return core.Character(self.map_codepoint(node.value), node.positive)
        if kind in (core.Range, core.Property):
            return self._predicate(node, info)
        if kind in (core.SetUnion, core.SetInter, core.SetDiff, core.SetSymDiff):
            return kind(info, [rewrite(child) for child in node.items], node.positive)
        if kind is core.Sequence:
            return core.Sequence([rewrite(child) for child in node.items])
        if kind is core.Branch:
            return core.Branch([rewrite(child) for child in node.branches])
        if kind in (core.GreedyRepeat, core.LazyRepeat, core.PossessiveRepeat):
            return kind(rewrite(node.subpattern), node.min_count, node.max_count)
        if kind is core.Atomic:
            return core.Atomic(rewrite(node.subpattern))
        if kind is core.Group:
            return core.Group(info, node.group, rewrite(node.subpattern))
        if kind is core.LookAround:
            return core.LookAround(node.behind, node.positive, rewrite(node.subpattern))
        if kind is core.LookAroundConditional:
            return kind(
                node.behind,
                node.positive,
                rewrite(node.subpattern),
                rewrite(node.yes_item),
                rewrite(node.no_item),
            )
        if kind is core.Conditional:
            return kind(
                info,
                node.group,
                rewrite(node.yes_item),
                rewrite(node.no_item),
                node.position,
            )
        if kind is core.RefGroup:
            return core.RefGroup(info, node.group, node.position)
        if kind is core.CallGroup:
            return core.CallGroup(info, node.group, node.position)
        if kind in (core.Boundary, core.StartOfWord, core.EndOfWord):
            word = self._predicate(
                core.lookup_property(None, "Word", True, encoding=node.encoding), info
            )

            def before(positive):
                return core.LookAround(True, positive, word)

            def after(positive):
                return core.LookAround(False, positive, word)

            if kind is core.Boundary:
                # XOR, or its complement for \B, including string boundaries.
                pairs = (
                    ((True, False), (False, True))
                    if node.positive
                    else ((True, True), (False, False))
                )
                return core.Branch(
                    [core.Sequence([before(a), after(b)]) for a, b in pairs]
                )
            pair = (False, True) if kind is core.StartOfWord else (True, False)
            result = core.Sequence([before(pair[0]), after(pair[1])])
            return result if node.positive else core.LookAround(False, False, result)
        if kind in (core.Any, core.AnyAll):
            # The only excluded character of ordinary dot is LF, fixed by pi.
            return node
        if kind in (
            core.StartOfString,
            core.EndOfString,
            core.StartOfLine,
            core.EndOfLine,
            core.EndOfStringLine,
            core.SearchAnchor,
            core.Keep,
            core.Prune,
            core.Skip,
            core.Failure,
        ):
            return node
        # WORD/UAX boundaries, grapheme segmentation, fuzzy matching, named
        # lists and future opcodes need a separate equivalence argument.
        raise ProtocolRegexUnsupported("unsupported protocol regex AST node")

    def compile(self, pattern: str, flags: int = 0) -> dict:
        """Compile a source pattern without touching regex's global cache/state."""
        _version()
        if not isinstance(pattern, str) or len(pattern) > 65536:
            raise ProtocolRegexUnsupported("protocol pattern must be bounded text")
        if not isinstance(flags, int) or isinstance(flags, bool):
            raise ProtocolRegexUnsupported("invalid protocol regex flags")
        flags = int(flags)
        allowed_flags = int(
            regex.A
            | regex.U
            | regex.M
            | regex.S
            | regex.X
            | regex.R
            | regex.P
            | regex.V0
            | regex.V1
            | regex.F
        )
        if flags < 0 or flags & ~allowed_flags:
            raise ProtocolRegexUnsupported("unsupported protocol regex flags")
        if core.DEFAULT_VERSION != regex.DEFAULT_VERSION:
            raise ProtocolRegexUnsupported("native regex defaults changed")
        global_flags = flags
        try:
            while True:
                source = native._Source(pattern)
                info = native._Info(global_flags, source.char_type, {})
                info.guess_encoding = core.UNICODE
                source.ignore_space = bool(info.flags & core.VERBOSE)
                try:
                    parsed = native._parse_pattern(source, info)
                    break
                except native._UnscopedFlagSet:
                    global_flags = info.global_flags
            if not source.at_end():
                raise ProtocolRegexUnsupported("invalid protocol regex syntax")
            if int(info.flags) & ~allowed_flags:
                raise ProtocolRegexUnsupported("unsupported inline protocol flags")
            if info.inline_locale or info.named_lists_used:
                raise ProtocolRegexUnsupported("unsupported protocol regex dependency")
            if not (info.flags & core._ALL_ENCODINGS):
                info.flags |= core.UNICODE
            if info.flags & core._ALL_ENCODINGS not in (core.ASCII, core.UNICODE):
                raise ProtocolRegexUnsupported("conflicting protocol encodings")
            version = (info.flags & core._ALL_VERSIONS) or regex.DEFAULT_VERSION
            parsed = self._rewrite(parsed, info)
            reverse = bool(info.flags & core.REVERSE)
            parsed.fix_groups(pattern, reverse, False)
            parsed = parsed.optimise(info, reverse).pack_characters(info)
            req_offset, req_chars, req_flags = native._get_required_string(
                parsed, info.flags
            )
            native._check_group_features(info, parsed)
            code = parsed.compile(reverse)
            ref = info.call_refs.get((0, reverse, False))
            if ref is not None:
                code = [(core.OP.CALL_REF, ref)] + code + [(core.OP.END,)]
            code += [(core.OP.SUCCESS,)]
            for group, rev, fuzzy in info.additional_groups:
                code += group.compile(rev, fuzzy)
            code = native._flatten_code(code)
            # Preserve native search startup, including its observable partial
            # matching behavior on empty/short input before a lookbehind.
            if not parsed.has_simple_start():
                try:
                    first = native._compile_firstset(info, parsed.get_firstset(reverse))
                    code = native._flatten_code(first) + code
                except native._FirstSetError:
                    pass
            record = {
                "format": FORMAT,
                "regex_version": REGEX_VERSION,
                "flags": int(info.flags | version),
                "code": list(code),
                "group_index": dict(info.group_index),
                "group_count": info.group_count,
                "required_offset": req_offset,
                "required_chars": list(req_chars),
                "required_flags": req_flags,
            }
            record["sha256"] = _digest(record)
            load_protocol_regex(record)
            return record
        except ProtocolRegexUnsupported:
            raise
        except (regex.error, ValueError, TypeError, KeyError, OverflowError):
            # Native syntax diagnostics contain the original pattern. Do not
            # echo it into deployment errors, logs or the cloud configuration.
            raise ProtocolRegexUnsupported(
                "protocol regex compilation failed"
            ) from None


def load_protocol_regex(record: dict):
    """Load trusted, integrity-checked final code; never parse original text."""
    _version()
    fields = {
        "format",
        "regex_version",
        "flags",
        "code",
        "group_index",
        "group_count",
        "required_offset",
        "required_chars",
        "required_flags",
        "sha256",
    }
    if not isinstance(record, dict) or set(record) != fields:
        raise ProtocolRegexUnsupported("invalid protocol regex record")
    if record["format"] != FORMAT or record["regex_version"] != REGEX_VERSION:
        raise ProtocolRegexUnsupported("incompatible protocol regex record")
    if record["sha256"] != _digest(record):
        raise ProtocolRegexUnsupported("protocol regex record integrity mismatch")
    for name in ("flags", "group_count", "required_offset", "required_flags"):
        if type(record[name]) is not int:
            raise ProtocolRegexUnsupported("invalid protocol regex integer")
    if not 0 <= record["group_count"] <= 65535:
        raise ProtocolRegexUnsupported("invalid protocol regex group count")
    for name in ("code", "required_chars"):
        values = record[name]
        if (
            not isinstance(values, list)
            or len(values) > _MAX_CODE
            or any(
                type(value) is not int or not 0 <= value <= 0xFFFFFFFF
                for value in values
            )
        ):
            raise ProtocolRegexUnsupported("invalid protocol regex code")
    groups = record["group_index"]
    if not isinstance(groups, dict) or any(
        not isinstance(key, str)
        or type(value) is not int
        or not 1 <= value <= record["group_count"]
        for key, value in groups.items()
    ):
        raise ProtocolRegexUnsupported("invalid protocol regex groups")
    return native._regex.compile(
        "",
        record["flags"],
        record["code"],
        groups,
        {value: key for key, value in groups.items()},
        {},
        [],
        record["required_offset"],
        tuple(record["required_chars"]),
        record["required_flags"],
        record["group_count"],
    )

"""Exact pinned Rust Unicode tables and explicit regex character-set rewriting.

The public data was exported from regex-syntax 0.8.5, SHA pinned by Guidance
1.7.6. Python's Unicode database and third-party regex predicates are never
used as semantic oracles. Unsupported parsing paths return to native syntax
validation through the caller; they are not an admission gate.
"""

from __future__ import annotations

import bisect
import gzip
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

SCALARS = ((0, 0xD7FF), (0xE000, 0x10FFFF))
ASCII = ((0, 127),)
RULES_PATH = Path(__file__).with_name("data") / "guidance_unicode_0_8_5.json.gz"
RULES_SHA256 = "83098b8e1826351e4a32036ef019ea1920773bdeff4ffdb4be635ac57f96ede9"


class NativeSyntaxFallback(Exception):
    """The caller must retain the native compiler's final syntax decision."""

    def __init__(self, message, *, preserve_original=False):
        super().__init__(message)
        self.preserve_original = preserve_original


def union(*sets):
    result = []
    for low, high in sorted(pair for ranges in sets for pair in ranges):
        if result and low <= result[-1][1] + 1:
            result[-1] = (result[-1][0], max(high, result[-1][1]))
        else:
            result.append((low, high))
    return tuple(result)


def intersect(left, right):
    result, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        if max(a, c) <= min(b, d):
            result.append((max(a, c), min(b, d)))
        if b < d:
            i += 1
        else:
            j += 1
    return tuple(result)


def difference(left, right):
    result, at = [], 0
    for low, high in left:
        while at < len(right) and right[at][1] < low:
            at += 1
        j = at
        while j < len(right) and right[j][0] <= high:
            start, end = right[j]
            if low < start:
                result.append((low, start - 1))
            low = max(low, end + 1)
            if low > high:
                break
            j += 1
        if low <= high:
            result.append((low, high))
    return tuple(result)


def normalize_name(value):
    # regex-syntax unicode.rs UAX44-LM3 implementation, including the isc
    # exception. This is ASCII syntax normalization, not Unicode case folding.
    prefix = value[:2].lower() == "is"
    value = value[2:] if prefix else value
    result = "".join(c.lower() for c in value if ord(c) < 128 and c not in " _-")
    return "isc" if prefix and result == "c" else result


class UnicodeRules:
    def __init__(self, document):
        if (
            document.get("format") != "scheme31-guidance-unicode-v1"
            or document.get("regex_syntax_version") != "0.8.5"
            or document.get("llguidance_version") != "1.7.6"
            or document.get("unicode_version") != "16.0.0"
        ):
            raise ValueError(
                "Guidance Unicode rules differ from pinned native semantics"
            )
        self.document = document
        self.tables = {
            # Rust char endpoints are scalar values, but an interval between
            # two valid endpoints can straddle the surrogate gap. Native
            # ClassUnicode/UTF-8 expansion excludes that gap automatically.
            family: {
                name: intersect(tuple(map(tuple, ranges)), SCALARS)
                for name, ranges in table.items()
            }
            for family, table in document["tables"].items()
        }
        self.folds = {
            int(cp): tuple(values) for cp, values in document["case_folds"].items()
        }
        self.fold_points = sorted(self.folds)

    def fold(self, ranges, unicode=True):
        additions = []
        if unicode:
            for low, high in ranges:
                start = bisect.bisect_left(self.fold_points, low)
                end = bisect.bisect_right(self.fold_points, high)
                for cp in self.fold_points[start:end]:
                    additions.extend((other, other) for other in self.folds[cp])
        else:
            for cp in range(65, 91):
                if intersect(ranges, ((cp, cp), (cp + 32, cp + 32))):
                    additions.extend(((cp, cp), (cp + 32, cp + 32)))
        return union(ranges, additions)

    def perl(self, name, unicode=True):
        if not unicode:
            return {
                "d": ((48, 57),),
                "w": ((48, 57), (65, 90), (95, 95), (97, 122)),
                "s": ((9, 13), (32, 32)),
            }[name]
        family, key = {
            "d": ("perl_decimal", "Decimal_Number"),
            "w": ("perl_word", "PERL_WORD"),
            "s": ("perl_space", "White_Space"),
        }[name]
        return self.tables[family][key]

    def property(self, query):
        normalized = normalize_name(query)
        names, values = (
            self.document["property_names"],
            self.document["property_values"],
        )
        families = {
            "General_Category": "general_category",
            "Script": "script",
            "Script_Extensions": "script_extension",
            "Grapheme_Cluster_Break": "grapheme_cluster_break",
            "Word_Break": "word_break",
            "Sentence_Break": "sentence_break",
            "Age": "age",
        }
        split = re.fullmatch(r"([^:=!]+)(!=|=|:)(.*)", query)
        if split:
            prop = names.get(normalize_name(split[1]))
            normalized_value = normalize_name(split[3])
            name = values.get(prop, {}).get(normalized_value)
            if prop == "General_Category":
                name = {"any": "Any", "assigned": "Assigned", "ascii": "ASCII"}.get(
                    normalized_value, name
                )
            # Pinned regex-syntax 0.8.5 hir/translate.rs:1043 ignores the
            # NamedValue operator and uses only ast_class.negated. Retain that
            # observed native behavior; do not silently repair it in only B.
            negative = False
        else:
            negative, prop, name = False, None, None
            if normalized not in {"cf", "sc", "lc"}:
                canonical = names.get(normalized)
                if canonical is not None:
                    try:
                        return self.tables["property_bool"][canonical]
                    except KeyError:
                        if canonical == "Decimal_Number":
                            return self.perl("d")
                        if canonical == "White_Space":
                            return self.perl("s")
                        raise NativeSyntaxFallback(
                            "unsupported native Unicode property"
                        ) from None
            name = {"any": "Any", "assigned": "Assigned", "ascii": "ASCII"}.get(
                normalized
            )
            name = name or values["General_Category"].get(normalized)
            prop = "General_Category"
            if name is None:
                prop, name = "Script", values["Script"].get(normalized)
        if prop == "General_Category" and name in {"Any", "Assigned", "ASCII"}:
            ranges = (
                SCALARS
                if name == "Any"
                else ASCII
                if name == "ASCII"
                else difference(SCALARS, self.tables["general_category"]["Unassigned"])
            )
        elif prop == "Age" and name in self.tables["age"]:
            target = tuple(map(int, name[1:].split("_")))
            ranges = union(
                *(
                    r
                    for key, r in self.tables["age"].items()
                    if tuple(map(int, key[1:].split("_"))) <= target
                )
            )
        else:
            try:
                ranges = self.tables[families[prop]][name]
            except KeyError:
                raise NativeSyntaxFallback("unknown native Unicode property") from None
        return difference(SCALARS, ranges) if negative else ranges


@lru_cache(maxsize=1)
def load_unicode_rules():
    raw = RULES_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != RULES_SHA256:
        raise ValueError("Guidance Unicode rule package checksum mismatch")
    return UnicodeRules(json.loads(gzip.decompress(raw)))


def _escape(cp):
    # Universal Rust escapes also protect Lark / delimiters and x-mode #/space.
    return f"\\x{{{cp:x}}}"


def _render_ranges(ranges, *, negated=False):
    if not ranges:
        return (
            r"[\x{0}&&[^\x{0}]]"
            if not negated
            else r"[\x{0}-\x{d7ff}\x{e000}-\x{10ffff}]"
        )
    return (
        "["
        + ("^" if negated else "")
        + "".join(
            _escape(a) if a == b else _escape(a) + "-" + _escape(b) for a, b in ranges
        )
        + "]"
    )


@lru_cache(maxsize=512)
def mapped_ranges(ranges, permutation_bytes):
    """Translate codepoint sets in vectorized batches, without Python per-byte work.

    UTF-8 stability is guaranteed by the profile validator before this module.
    The cache is process-local and keyed by the actual private table, not its
    label. No π-dependent result is exported to a cloud artifact.
    """
    import numpy as np

    arrays = [np.arange(a, b + 1, dtype="<u4") for a, b in ranges]
    if not arrays:
        return ()
    values = np.concatenate(arrays)
    source = values.tobytes().decode("utf-32-le")
    mixed = source.encode("utf-8").translate(permutation_bytes).decode("utf-8")
    translated = np.frombuffer(mixed.encode("utf-32-le"), dtype="<u4").copy()
    translated.sort()
    boundaries = np.flatnonzero(np.diff(translated) > 1)
    starts = np.concatenate(([0], boundaries + 1))
    ends = np.concatenate((boundaries, [len(translated) - 1]))
    return tuple((int(translated[a]), int(translated[b])) for a, b in zip(starts, ends))


class RegexTranslator:
    """Resolve native sets/flags, then emit explicit π-images of character atoms."""

    def __init__(self, source, permutation, rules=None):
        self.source, self.at = source, 0
        self.permutation = bytes(permutation.table)
        self.rules = rules or load_unicode_rules()
        self.flags = {"i": False, "u": True, "s": False, "x": False, "R": False}

    def _fold(self, values):
        return self.rules.fold(values, self.flags["u"]) if self.flags["i"] else values

    def _negate(self, values):
        return difference(SCALARS if self.flags["u"] else ((0, 255),), values)

    def _atom(self, values):
        if not self.flags["u"] and values and values[-1][1] > 127:
            # Native UTF-8 regex rejects byte classes matching invalid UTF-8.
            # Do not accidentally turn that rejected byte language into Unicode.
            raise NativeSyntaxFallback(
                "native byte class needs direct validation", preserve_original=True
            )
        complement = difference(SCALARS, values)
        negative = sum(b - a + 1 for a, b in complement) < sum(
            b - a + 1 for a, b in values
        )
        selected = complement if negative else values
        result = _render_ranges(
            mapped_ranges(selected, self.permutation), negated=negative
        )
        # Local i must be disabled after its complete original orbit was mapped;
        # leaving i enabled would fold again in the *mapped* alphabet.
        return "(?-i:" + result + ")"

    def _space(self):
        if not self.flags["x"]:
            return
        while self.at < len(self.source):
            if intersect(
                ((ord(self.source[self.at]), ord(self.source[self.at])),),
                self.rules.perl("s"),
            ):
                self.at += 1
            elif self.source[self.at] == "#":
                end = self.source.find("\n", self.at)
                self.at = len(self.source) if end < 0 else end + 1
            else:
                return

    def _escape(self):
        start = self.at
        self.at += 2
        if self.at > len(self.source):
            raise NativeSyntaxFallback("incomplete escape")
        op = self.source[start + 1]
        if op in "dDwWsS":
            values = self._fold(self.rules.perl(op.lower(), self.flags["u"]))
            return self._negate(values) if op.isupper() else values
        if op in "pP":
            if not self.flags["u"]:
                raise NativeSyntaxFallback("native Unicode-disabled property")
            if self.at < len(self.source) and self.source[self.at] == "{":
                end = self.source.find("}", self.at)
                if end < 0:
                    raise NativeSyntaxFallback("unclosed Unicode property")
                query, self.at = self.source[self.at + 1 : end], end + 1
            else:
                query, self.at = self.source[self.at : self.at + 1], self.at + 1
            negative = op == "P"
            if "!=" in query:
                # See UnicodeRules.property: the pinned native translator
                # treats != like =; only the outer P negates the class.
                query = query.replace("!=", "=", 1)
            values = self._fold(self.rules.property(query))
            return self._negate(values) if negative else values
        if op in "xuU":
            if self.at < len(self.source) and self.source[self.at] == "{":
                end = self.source.find("}", self.at)
                if end < 0:
                    raise NativeSyntaxFallback("unclosed numeric escape")
                raw, self.at = self.source[self.at + 1 : end], end + 1
            else:
                width = {"x": 2, "u": 4, "U": 8}[op]
                raw, self.at = self.source[self.at : self.at + width], self.at + width
                if len(raw) != width:
                    raise NativeSyntaxFallback("incomplete numeric escape")
            try:
                point = int(raw, 16)
            except ValueError:
                raise NativeSyntaxFallback("invalid numeric escape") from None
            if point > 0x10FFFF or 0xD800 <= point <= 0xDFFF:
                raise NativeSyntaxFallback("non-scalar native escape")
        elif op in "nrtfav":
            point = {"n": 10, "r": 13, "t": 9, "f": 12, "a": 7, "v": 11}[op]
        elif ord(op) < 128 and not op.isalnum() and op not in "<>":
            point = ord(op)
        else:
            raise NativeSyntaxFallback("native assertion or unsupported escape")
        return ((point, point),)

    def _unit(self):
        self._space()
        if self.at >= len(self.source):
            raise NativeSyntaxFallback(
                "unclosed character class", preserve_original=True
            )
        if self.source[self.at] == "[":
            return self._class()
        if self.source[self.at] == "\\":
            return self._escape()
        cp = ord(self.source[self.at])
        self.at += 1
        return ((cp, cp),)

    def _class(self):
        self.at += 1
        self._space()
        negative = self.source[self.at : self.at + 1] == "^"
        self.at += negative
        terms, operations, current = [], [], ()
        first = True
        while self.at < len(self.source):
            self._space()
            if self.source[self.at : self.at + 1] == "]" and not first:
                self.at += 1
                terms.append(self._fold(current))
                break
            operation = self.source[self.at : self.at + 2]
            if operation in {"&&", "--", "~~"} and not first:
                terms.append(self._fold(current))
                operations.append(operation)
                current = ()
                self.at += 2
                continue
            # POSIX classes have fixed ASCII semantics in Rust, including when
            # the containing regex is Unicode-aware.
            posix = re.match(r"\[:(\^?)([a-z]+):\]", self.source[self.at :])
            if posix:
                classes = {
                    "alnum": ((48, 57), (65, 90), (97, 122)),
                    "alpha": ((65, 90), (97, 122)),
                    "ascii": ASCII,
                    "blank": ((9, 9), (32, 32)),
                    "cntrl": ((0, 31), (127, 127)),
                    "digit": ((48, 57),),
                    "graph": ((33, 126),),
                    "lower": ((97, 122),),
                    "print": ((32, 126),),
                    "punct": ((33, 47), (58, 64), (91, 96), (123, 126)),
                    "space": ((9, 13), (32, 32)),
                    "upper": ((65, 90),),
                    "word": ((48, 57), (65, 90), (95, 95), (97, 122)),
                    "xdigit": ((48, 57), (65, 70), (97, 102)),
                }
                if posix[2] not in classes:
                    raise NativeSyntaxFallback("unknown POSIX class")
                values = self._fold(classes[posix[2]])
                values = self._negate(values) if posix[1] else values
                self.at += len(posix[0])
            else:
                values = self._unit()
                self._space()
                if (
                    self.source[self.at : self.at + 1] == "-"
                    and self.source[self.at : self.at + 2] != "--"
                    and self.source[self.at + 1 : self.at + 2] != "]"
                ):
                    self.at += 1
                    end = self._unit()
                    if (
                        len(values) != 1
                        or values[0][0] != values[0][1]
                        or len(end) != 1
                        or end[0][0] != end[0][1]
                        or values[0][0] > end[0][0]
                    ):
                        raise NativeSyntaxFallback("invalid native range")
                    values = intersect(((values[0][0], end[0][0]),), SCALARS)
            current = union(current, values)
            first = False
        else:
            raise NativeSyntaxFallback(
                "unclosed character class", preserve_original=True
            )
        result = terms[0]
        for op, rhs in zip(operations, terms[1:]):
            result = (
                intersect(result, rhs)
                if op == "&&"
                else difference(result, rhs)
                if op == "--"
                else union(difference(result, rhs), difference(rhs, result))
            )
        result = self._fold(result)
        return self._negate(result) if negative else result

    def translate(self, nested=False):
        output = []
        while self.at < len(self.source):
            self._space()
            if self.at == len(self.source):
                break
            c = self.source[self.at]
            if c == ")":
                if not nested:
                    raise NativeSyntaxFallback("unmatched group end")
                self.at += 1
                return "".join(output)
            if c == "(":
                match = re.match(
                    r"\(\?([imsRUux]*)(?:-([imsRUux]+))?([:)])", self.source[self.at :]
                )
                previous = self.flags.copy()
                if match:
                    for flag in match[1]:
                        self.flags[flag] = True
                    for flag in match[2] or "":
                        self.flags[flag] = False
                    self.at += len(match[0])
                    # Keep flags affecting anchors/greediness. i is resolved
                    # into classes; x syntax was removed; u false is retained
                    # so native UTF-8 validation is never broadened.
                    output.append(match[0])
                    if match[3] == ")":
                        continue
                else:
                    group = re.match(r"\(\?(?:P?<[^>]+>|:)", self.source[self.at :])
                    if self.source.startswith("(?", self.at) and not group:
                        raise NativeSyntaxFallback("native unsupported group")
                    prefix = group[0] if group else "("
                    output.append(prefix)
                    self.at += len(prefix)
                output.append(self.translate(nested=True))
                output.append(")")
                self.flags = previous
                continue
            if c == "[":
                output.append(self._atom(self._class()))
            elif c == "\\":
                # Native boundary lookarounds are currently unsupported by
                # derivre. Preserve them for its actual diagnostic, not a gate.
                if self.source[self.at + 1 : self.at + 2] in {"b", "B", "A", "z"}:
                    output.append(self.source[self.at : self.at + 2])
                    self.at += 2
                else:
                    output.append(self._atom(self._fold(self._escape())))
            elif c == ".":
                self.at += 1
                excluded = (
                    ()
                    if self.flags["s"]
                    else ((10, 10), (13, 13))
                    if self.flags["R"]
                    else ((10, 10),)
                )
                output.append(
                    self._atom(
                        difference(
                            SCALARS if self.flags["u"] else ((0, 255),), excluded
                        )
                    )
                )
            elif c == "{":
                repeat = re.match(r"\{[0-9]+(?:,[0-9]*)?\}\??", self.source[self.at :])
                if not repeat:
                    raise NativeSyntaxFallback("native repetition syntax")
                output.append(repeat[0])
                self.at += len(repeat[0])
            elif c in "|*+?^$":
                output.append(c)
                self.at += 1
            else:
                output.append(self._atom(self._fold(((ord(c), ord(c)),))))
                self.at += 1
        if nested:
            raise NativeSyntaxFallback("unclosed group", preserve_original=True)
        return "".join(output)


def rewrite_unicode_regex(
    source, permutation, *, json_pattern=False, native_lark=False
):
    if not native_lark:
        import llguidance

        # Invoke the pinned native lexical prepass, not Python's dialect.
        # It also escapes real newlines/tabs before the Lark regex parser; that
        # matters for x-mode comments and must preserve native error behavior.
        source = llguidance.regex_to_lark(source, "dw" if json_pattern else "")
    return RegexTranslator(source, permutation).translate()

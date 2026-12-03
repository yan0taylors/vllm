"""Conjugate canonical tokenization for Guidance's native forcing callback.

Only ``build_guidance_tokenization`` runs in the trusted build environment. It
exports NFC operations, regex predicates and added-token literals in mixed
Unicode coordinates. The cloud receives neither pi nor an inverse table and
never reconstructs an original string. Deployment adapters inspect native
Split/ByteLevel BPE operations rather than model names. NFC/identity and simple
added-token matching are supported. This is a tokenizer deployment boundary, not a
restriction on request schemas or a request-time equivalence admission gate.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from functools import cmp_to_key, lru_cache
from importlib.metadata import version
from pathlib import Path

from .codec import canonical_json, load_json
from .scheme31_profiles import EXTENDED_POLICY, validate_restricted_mapping

FORMAT = "scheme31-guidance-tokenization-v1"
TOKENIZATION_ENV = "MIXED_GUIDANCE_TOKENIZATION_CONFIG"
TOKENIZERS_VERSION = "0.23.2"
GUIDANCE_VERSION = "1.7.6"
QWEN_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _digest(document):
    return hashlib.sha256(
        canonical_json(
            {key: value for key, value in document.items() if key != "sha256"}
        )
    ).hexdigest()


def _scalars():
    return (point for point in range(0x110000) if not 0xD800 <= point <= 0xDFFF)


def _backend_text_oracle(normalizer=None, pattern=None):
    """Trusted-only public oracle using Guidance's actual embedded tokenizer.

    Guidance 1.7.6 embeds a different Rust tokenizers/regex build than the Python
    wheel. A complete byte vocabulary with no merges returns each retained byte
    as its numeric ID, exposing normalization/filter results without relying on
    another engine's Unicode tables. This synthetic tokenizer is never exported.
    """
    import llguidance
    from tokenizers import (
        AddedToken,
        Regex,
        Tokenizer,
        decoders,
        models,
        normalizers,
        pre_tokenizers,
    )

    from .bytelevel import BYTE_TO_CARRIER

    tokenizer = Tokenizer(
        models.BPE(vocab={char: i for i, char in enumerate(BYTE_TO_CARRIER)}, merges=[])
    )
    if normalizer is not None:
        tokenizer.normalizer = getattr(normalizers, normalizer)()
    bytelevel = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.pre_tokenizer = (
        pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(pattern), behavior="removed", invert=True),
                bytelevel,
            ]
        )
        if pattern is not None
        else bytelevel
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens([AddedToken("<eos>", special=True, normalized=False)])
    native = llguidance.LLTokenizer(
        tokenizer.to_str(), n_vocab=257, eos_token=256, slices=[]
    )

    def transform(text):
        return bytes(native.tokenize_str(text)).decode("utf-8")

    return transform


@lru_cache(maxsize=1)
def _native_unicode_tables():
    """Derive canonical normalization entirely from the pinned Rust API.

    Python's unicodedata and Python tokenizers may use different Unicode/regex
    revisions. Both NFD and NFC are queried through Guidance's embedded build.
    CCC numeric values are not needed: native reordering gives equivalence
    classes and their strict order. Store positive ranks, preserving NFC's
    blocking comparison without substituting another Unicode database.
    """
    nfd, nfc = _backend_text_oracle("NFD"), _backend_text_oracle("NFC")
    decomposition, marks, composition = {}, [], {}
    low, high = "\u0334", "\u0345"  # Stable native CCC extrema, 1 and 240.
    for point in _scalars():
        char = chr(point)
        expanded = nfd(char)
        if expanded != char:
            decomposition[point] = tuple(map(ord, expanded))
        elif nfd(high + char + low) != high + char + low:
            # CCC=0 separates the two sentinel marks and cannot reorder. Every
            # positive CCC moves the trailing low mark before the high mark.
            marks.append(point)

    def compare(left, right):
        if left == right:
            return 0
        a, b = chr(left), chr(right)
        ab, ba = nfd(a + b), nfd(b + a)
        if ab == ba:
            return -1 if ab == a + b else 1
        return 0

    marks.sort(key=cmp_to_key(compare))
    combining_classes, rank, previous = {}, 0, None
    for point in marks:
        if previous is None or compare(previous, point) != 0:
            rank += 1
        combining_classes[point] = rank
        previous = point
    for point, expanded in decomposition.items():
        text = "".join(map(chr, expanded))
        if nfc(text) != chr(point):
            continue  # Canonical composition exclusion.
        prefix = chr(expanded[0])
        for following in expanded[1:]:
            before = nfc(prefix)
            after = nfc(prefix + chr(following))
            if len(before) == len(after) == 1 and before != after:
                composition[(ord(before), following)] = ord(after)
            prefix += chr(following)
    return decomposition, combining_classes, composition


@lru_cache(maxsize=1)
def _native_predicates():
    """Read the embedded native regex predicates via public LLTokenizer calls."""
    # Removed + invert retains exactly the matched scalar occurrences, so no
    # Python/regex Unicode category implementation participates in the export.
    patterns = {"L": r"\p{L}", "M": r"\p{M}", "N": r"\p{N}", "S": r"\s"}
    patterns.update({char: f"(?i:{char})" for char in "strevml d" if char != " "})
    result = {}
    for name, pattern in patterns.items():
        keep = _backend_text_oracle(pattern=pattern)
        points = []
        for start in range(0, 0x110000, 0x10000):
            text = "".join(
                chr(p)
                for p in range(start, min(start + 0x10000, 0x110000))
                if not 0xD800 <= p <= 0xDFFF
            )
            points.extend(map(ord, keep(text)))
        result[name] = tuple(points)
    return result


def _character_class(points):
    """Emit maximal exact Unicode ranges accepted by native Oniguruma."""
    values = sorted(set(points))
    ranges = []
    first = last = values[0]
    for point in values[1:]:
        if point == last + 1:
            last = point
        else:
            ranges.append((first, last))
            first = last = point
    ranges.append((first, last))

    def literal(point):
        # Oniguruma supports fixed-width Unicode escapes for BMP and uses the
        # literal scalar beyond it. All regex metacharacters are BMP escaped.
        return f"\\u{point:04x}" if point <= 0xFFFF else chr(point)

    return "".join(
        literal(a) if a == b else literal(a) + "-" + literal(b) for a, b in ranges
    )


def _mixed_split_pattern(map_point):
    classes = {
        name: _character_class(map_point(p) for p in points)
        for name, points in _native_predicates().items()
    }
    letter, mark, number, space = (classes[name] for name in ("L", "M", "N", "S"))
    contractions = [
        "'" + "".join("[" + classes[char] + "]" for char in text)
        for text in ("s", "t", "re", "ve", "m", "ll", "d")
    ]
    return (
        "|".join(contractions)
        + f"|[^\\r\\n{letter}{number}]?[{letter}{mark}]+"
        + f"|[{number}]| ?[^{space}{letter}{mark}{number}]+[\\r\\n]*"
        + f"|[{space}]*[\\r\\n]+|[{space}]+(?![^{space}])|[{space}]+"
    )


@lru_cache(maxsize=64)
def _native_atom_points(atom):
    """Query the actual embedded regex engine, not a Python Unicode substitute."""
    keep = _backend_text_oracle(pattern=atom)
    values = []
    for start in range(0, 0x110000, 0x10000):
        text = "".join(
            chr(p)
            for p in range(start, min(start + 0x10000, 0x110000))
            if not 0xD800 <= p <= 0xDFFF
        )
        values.extend(map(ord, keep(text)))
    return tuple(values)


def _translate_split_pattern(pattern, map_point):
    """Conjugate native character predicates while retaining regex operators.

    Character sets are evaluated by Guidance's embedded HF tokenizer offline.
    Scoped/global i and -i are evaluated in original Unicode coordinates before
    mapping. Retaining an i flag over mapped letters would be incorrect (for
    example, native Kelvin-sign folding is not closed under an arbitrary pi).
    Quantifiers, alternation and lookahead keep their native structure; they
    operate on the same one-scalar-per-scalar sequence. Backreferences, word
    boundaries and other inline flags need distinct adapters and are not
    silently approximated. This restriction is on tokenizer deployment regex,
    never on a request's schema or Guidance regex language.

    """
    if pattern == QWEN_PATTERN:
        return _mixed_split_pattern(map_point)
    output, index, groups = [], 0, []
    insensitive = False

    def atom(expression):
        # Applying native case folding to the *whole* atom retains complement
        # and set-intersection semantics. Folding only range endpoints, or
        # folding a mapped complement after export, changes the accepted set.
        if insensitive:
            expression = "(?i:" + expression + ")"
        points = _native_atom_points(expression)
        return (
            "[" + _character_class(map_point(p) for p in points) + "]"
            if points
            else "(?!)"
        )

    def literal(char):
        if insensitive:
            point = ord(char)
            expression = f"\\u{point:04x}" if point <= 0xFFFF else char
            return atom(expression)
        point = map_point(ord(char))
        return f"\\u{point:04x}" if point <= 0xFFFF else chr(point)

    while index < len(pattern):
        char = pattern[index]
        if char == "[":
            end, depth = index + 1, 1
            while end < len(pattern) and depth:
                if pattern[end] == "\\":
                    end += 2
                    continue
                if pattern[end] == "[":
                    depth += 1
                elif pattern[end] == "]":
                    depth -= 1
                end += 1
            if depth:
                raise ValueError("unterminated native pre-tokenizer character set")
            output.append(atom(pattern[index:end]))
            index = end
        elif char == "\\":
            match = re.match(r"\\[pP]\{[^}]+\}|\\[sSdDwW]", pattern[index:])
            if match:
                output.append(atom(match[0]))
                index += len(match[0])
                continue
            match = re.match(
                r"\\u([0-9a-fA-F]{4})|\\x([0-9a-fA-F]{2})", pattern[index:]
            )
            if match:
                output.append(literal(chr(int(match[1] or match[2], 16))))
                index += len(match[0])
                continue
            if index + 1 == len(pattern):
                raise ValueError("trailing native pre-tokenizer escape")
            escaped = pattern[index + 1]
            controls = {
                "r": "\r",
                "n": "\n",
                "t": "\t",
                "f": "\f",
                "a": "\a",
                "e": "\x1b",
            }
            if escaped in controls:
                output.append(literal(controls[escaped]))
            elif not escaped.isalnum():
                output.append(literal(escaped))
            else:
                raise ValueError("unsupported native pre-tokenizer escape operator")
            index += 2
        elif char == "{" and (match := re.match(r"\{\d+(?:,\d*)?\}", pattern[index:])):
            output.append(match[0])
            index += len(match[0])
        elif pattern.startswith("(?", index):
            flag = re.match(r"\(\?(i|-i)(:|\))", pattern[index:])
            if flag:
                if flag[2] == ":":
                    groups.append(insensitive)
                    output.append("(?:")
                insensitive = flag[1] == "i"
                index += len(flag[0])
                continue
            prefix = next(
                (
                    p
                    for p in ("(?:", "(?=", "(?!", "(?<=", "(?<!")
                    if pattern.startswith(p, index)
                ),
                None,
            )
            if prefix is None:
                raise ValueError("unsupported native pre-tokenizer inline flags")
            groups.append(insensitive)
            output.append(prefix)
            index += len(prefix)
        elif char == "(":
            groups.append(insensitive)
            output.append(char)
            index += 1
        elif char == ")":
            if not groups:
                raise ValueError("unbalanced native pre-tokenizer group")
            insensitive = groups.pop()
            output.append(char)
            index += 1
        elif char in "|*+?^$.":
            # pi fixes CR/LF and preserves scalar count, so dot and position
            # anchors retain their meaning. Predicates inside assertions move.
            output.append(char)
            index += 1
        else:
            output.append(literal(char))
            index += 1
    if groups:
        raise ValueError("unclosed native pre-tokenizer group")
    return "".join(output)


def build_guidance_tokenization(source_dir, runtime, permutation):
    """Trusted offline export; bind a conjugate pipeline to its mixed artifact."""
    from transformers import AutoTokenizer

    from .reference import (
        SOURCE_MANIFEST,
        is_id_preserving_postprocessor,
        is_identity_normalizer,
        validate_byte_bpe_options,
        validate_source_file_binding,
    )

    if (
        version("tokenizers") != TOKENIZERS_VERSION
        or version("llguidance") != GUIDANCE_VERSION
    ):
        raise ValueError("Guidance canonical tokenization requires pinned tokenizers")
    validate_restricted_mapping(permutation, EXTENDED_POLICY)
    if permutation.commitment(runtime.profile_id) != runtime.permutation_commitment:
        raise ValueError("Guidance tokenization permutation/artifact mismatch")
    source_dir = Path(source_dir)
    if SOURCE_MANIFEST in runtime.source_files_sha256:
        validate_source_file_binding(source_dir, runtime.source_files_sha256)
    for name, expected in runtime.source_files_sha256.items():
        if (
            name.startswith("tokenizer")
            and hashlib.sha256((source_dir / name).read_bytes()).hexdigest() != expected
        ):
            raise ValueError(
                "Guidance tokenization source differs from bound tokenizer"
            )
    native = AutoTokenizer.from_pretrained(source_dir, local_files_only=True)
    snapshot = json.loads(native.backend_tokenizer.to_str())
    validate_byte_bpe_options(snapshot["model"])
    postprocessor = snapshot.get("post_processor")
    if not is_id_preserving_postprocessor(postprocessor):
        raise ValueError(
            "Guidance canonical tokenizer needs an ID-preserving postprocessor"
        )
    split = snapshot.get("pre_tokenizer")
    operations = (
        split.get("pretokenizers", [])
        if isinstance(split, dict) and split.get("type") == "Sequence"
        else [split]
    )
    if (
        not operations
        or operations[-1].get("type") != "ByteLevel"
        or operations[-1].get("add_prefix_space") is not False
        or operations[-1].get("use_regex") is not False
    ):
        raise ValueError(
            "Guidance canonical tokenizer adapter does not implement this pre-tokenizer"
        )
    split_operations = []
    supported_behaviors = {
        "Removed",
        "Isolated",
        "MergedWithPrevious",
        "MergedWithNext",
        "Contiguous",
    }
    for operation in operations[:-1]:
        if (
            operation.get("type") != "Split"
            or operation.get("behavior") not in supported_behaviors
            or type(operation.get("invert")) is not bool
            or set(operation.get("pattern", {})) != {"Regex"}
        ):
            raise ValueError("unsupported native pre-tokenizer operation")
        # Removed/invert=True is used by MiniMax. Turning it into the old
        # Isolated/False default can retain text the native splitter discards.
        split_operations.append(operation)
    normalizer = snapshot.get("normalizer")
    identity = is_identity_normalizer(normalizer)
    if not identity and normalizer != {"type": "NFC"}:
        raise ValueError(
            "Guidance canonical tokenizer adapter supports only NFC or no normalizer"
        )

    def map_point(point):
        return ord(permutation.apply(chr(point).encode()).decode())

    normalizer_document = {"kind": "identity"}
    if not identity:
        decomposition, combining_classes, composition = _native_unicode_tables()
        normalizer_document = {
            "kind": "NFC",
            "decomposition": [
                [map_point(p), list(map(map_point, values))]
                for p, values in decomposition.items()
            ],
            "combining_classes": [
                [map_point(p), rank] for p, rank in combining_classes.items()
            ],
            "composition": [
                [map_point(a), map_point(b), map_point(c)]
                for (a, b), c in composition.items()
            ],
        }
    added_tokens = []
    for entry in snapshot["added_tokens"]:
        if (entry.get("normalized") is not False and not identity) or any(
            entry.get(flag) is not False for flag in ("single_word", "lstrip", "rstrip")
        ):
            raise ValueError(
                "Guidance canonical tokenizer adapter needs simple added-token matching"
            )
        token_id = entry["id"]
        mapped = permutation.apply(entry["content"].encode())
        if runtime.vocab_bytes.get(token_id) != mapped:
            raise ValueError("Guidance added token differs from mixed vocabulary")
        added_tokens.append(
            {
                "id": token_id,
                "text": mapped.decode(),
                "normalized": entry["normalized"],
                "special": entry["special"]
                or (
                    entry["content"].startswith("<") and entry["content"].endswith(">")
                ),
            }
        )
    if {entry["id"] for entry in added_tokens} != set(runtime.added_ids):
        raise ValueError("Guidance added-token set differs from mixed vocabulary")
    document = {
        "format": FORMAT,
        "profile_id": runtime.profile_id,
        "artifact_digest": runtime.artifact_digest,
        "permutation_commitment": runtime.permutation_commitment,
        "tokenizer_version": TOKENIZERS_VERSION,
        "llguidance_version": GUIDANCE_VERSION,
        "source_tokenizer_sha256": runtime.source_files_sha256["tokenizer.json"],
        "native_snapshot_sha256": hashlib.sha256(canonical_json(snapshot)).hexdigest(),
        "normalizer": normalizer_document,
        "pretokenizer": {
            "kind": "native-split-operations-bytelevel",
            "operations": [
                {
                    "pattern": _translate_split_pattern(
                        operation["pattern"]["Regex"], map_point
                    ),
                    "behavior": operation["behavior"],
                    "invert": operation["invert"],
                }
                for operation in split_operations
            ],
        },
        "added_tokens": added_tokens,
    }
    document["sha256"] = _digest(document)
    return document


class GuidanceTokenization:
    """Cloud mixed-domain NFC + native Split + unchanged mixed BPE callback."""

    def __init__(self, document, runtime):
        from tokenizers import Regex, pre_tokenizers

        if (
            document.get("format") != FORMAT
            or document.get("sha256") != _digest(document)
            or document.get("tokenizer_version") != version("tokenizers")
            or document.get("llguidance_version") != version("llguidance")
            or document.get("source_tokenizer_sha256")
            != runtime.source_files_sha256.get("tokenizer.json")
            or any(
                document.get(key) != getattr(runtime, key)
                for key in ("profile_id", "artifact_digest", "permutation_commitment")
            )
        ):
            raise ValueError("Guidance tokenization artifact binding mismatch")
        self.document_digest = document["sha256"]
        self.runtime = runtime
        normalization = document["normalizer"]
        if normalization["kind"] not in {"NFC", "identity"}:
            raise ValueError("unsupported mixed canonical normalizer")
        self._decomposition = {
            point: tuple(values)
            for point, values in normalization.get("decomposition", ())
        }
        self._classes = dict(normalization.get("combining_classes", ()))
        self._composition = {
            (a, b): c for a, b, c in normalization.get("composition", ())
        }
        split = document["pretokenizer"]
        if split["kind"] not in {
            "qwen-split-bytelevel",
            "native-split-sequence-bytelevel",
            "native-split-operations-bytelevel",
        }:
            raise ValueError("unsupported mixed canonical pre-tokenizer")
        if split["kind"] == "native-split-operations-bytelevel":
            operations = split["operations"]
        else:
            # Previously exported documents had only Isolated/False. Retain
            # their exact interpretation; never guess a missing behavior from
            # a model name or from the regex's apparent matching coverage.
            patterns = (
                [split["pattern"]]
                if split["kind"] == "qwen-split-bytelevel"
                else split["patterns"]
            )
            operations = [
                {"pattern": pattern, "behavior": "Isolated", "invert": False}
                for pattern in patterns
            ]
        behavior_names = {
            "Removed": "removed",
            "Isolated": "isolated",
            "MergedWithPrevious": "merged_with_previous",
            "MergedWithNext": "merged_with_next",
            "Contiguous": "contiguous",
        }
        if not isinstance(operations, list) or any(
            not isinstance(operation, dict)
            or operation.get("behavior") not in behavior_names
            or type(operation.get("invert")) is not bool
            or not isinstance(operation.get("pattern"), str)
            for operation in operations
        ):
            raise ValueError("invalid mixed canonical Split operations")
        self._split = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(
                    Regex(operation["pattern"]),
                    behavior=behavior_names[operation["behavior"]],
                    invert=operation["invert"],
                )
                for operation in operations
            ]
        )
        self._added = {
            entry["text"]: entry["id"]
            for entry in document["added_tokens"]
            if not entry.get("normalized", False)
        }
        self._normalized_added = {
            entry["text"]: entry["id"]
            for entry in document["added_tokens"]
            if entry.get("normalized", False)
        }
        self.special_token_ids = frozenset(
            entry["id"] for entry in document["added_tokens"] if entry["special"]
        )
        self._added_pattern = self._literal_pattern(self._added)
        self._normalized_added_pattern = self._literal_pattern(self._normalized_added)

    @staticmethod
    def _literal_pattern(entries):
        return (
            re.compile(
                "|".join(
                    re.escape(text)
                    for text in sorted(entries, key=lambda text: (-len(text), text))
                )
            )
            if entries
            else None
        )

    def normalize(self, text):
        # Fully decomposed entries came from native NFD. Reorder only positive
        # CCC runs, then apply canonical composition including Hangul pairs.
        ordered = []
        for char in text:
            for point in self._decomposition.get(ord(char), (ord(char),)):
                rank = self._classes.get(point, 0)
                pos = len(ordered)
                while rank and pos and self._classes.get(ordered[pos - 1], 0) > rank:
                    pos -= 1
                ordered.insert(pos, point)
        if not ordered:
            return ""
        result, starter, previous_rank = (
            [ordered[0]],
            0,
            self._classes.get(ordered[0], 0),
        )
        for point in ordered[1:]:
            rank = self._classes.get(point, 0)
            composed = self._composition.get((result[starter], point))
            if composed is not None and (previous_rank == 0 or previous_rank < rank):
                result[starter] = composed
            else:
                if rank == 0:
                    starter = len(result)
                result.append(point)
                previous_rank = rank
        return "".join(map(chr, result))

    def _ordinary(self, text):
        normalized = self.normalize(text)
        if self._normalized_added_pattern is not None:
            result, cursor = [], 0
            for match in self._normalized_added_pattern.finditer(normalized):
                result.extend(self._segments(normalized[cursor : match.start()]))
                result.append(self._normalized_added[match.group()])
                cursor = match.end()
            result.extend(self._segments(normalized[cursor:]))
            return result
        return self._segments(normalized)

    def _segments(self, text):
        result = []
        for segment, _offsets in self._split.pre_tokenize_str(text):
            result.extend(self.runtime.encode_segment(segment.encode()))
        return result

    def __call__(self, data):
        # LLTokenizer's common greedy fallback handles malformed UTF-8 outside
        # this callback. Calling the callback directly therefore requires text.
        text = data if isinstance(data, str) else data.decode("utf-8")
        result, cursor = [], 0
        if self._added_pattern is not None:
            for match in self._added_pattern.finditer(text):
                result.extend(self._ordinary(text[cursor : match.start()]))
                result.append(self._added[match.group()])
                cursor = match.end()
        result.extend(self._ordinary(text[cursor:]))
        return result


def load_guidance_tokenization_from_environment(runtime):
    """Only the selected Guidance candidate installs this optional artifact."""
    path = os.environ.get(TOKENIZATION_ENV)
    return GuidanceTokenization(load_json(Path(path)), runtime) if path else None

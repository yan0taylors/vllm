"""Fail-closed certificates for the scheme 3.1 native XGrammar byte-FSM path.

This is an external verifier, not a compiler repair.  It compares *actual* native
graphs and every cached token-ID bit, so a native vocabulary-order bug remains a
rejection instead of being hidden by a language-equivalence argument.  Only the
version-pinned, single-rule, ordinary-byte FSM path is admitted.

Source basis (XGrammar 0.2.8): EarleyParser::RootInitialState/Predict/Scan use the
per-rule FSM when rule_id >= 0.  With references, budgets, captures, lazy rules,
suffix stops and lookahead excluded, source expression contents do not execute;
body_expr_id is still checked as part of each cache key.  FillNextTokenBitmask
unions the leaf caches, then applies the numeric stop-token policy.  Empty U sets
remove its vocabulary-trie traversal.  Strong graph isomorphism, same-ID token
bytes and identical full-ID caches therefore preserve every transition and mask,
including NFA state sets, failed accepts, completion, reset, fork and rollback.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import struct
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

try:
    # vLLM already depends on msgspec. Standalone prototype users may omit it;
    # both parsers feed the same strict version, shape and numeric validators.
    from msgspec.json import decode as _native_json_decode
except ImportError:
    _native_json_decode = None

from .permutation import BytePermutation
from .runtime import validate_profile_id

FORMAT = "scheme31-native-certificate-v1"
XGRAMMAR_VERSION = "0.2.8"
SERIALIZATION_VERSION = "v16"
MATCHER_CONTRACT = {
    "override_stop_tokens": "absent_or_superset_of_tokenizer_stop_ids",
    "terminate_without_stop_token": False,
}


class CertificateError(ValueError):
    """An explicit rejection; messages contain no schema or token spellings."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(code + (": " + detail if detail else ""))


@dataclass(frozen=True)
class CertificateLimits:
    """Cooperative verifier bounds; native compilation is a separate operation."""

    max_states: int = 4096
    max_edges: int = 1_000_000
    max_cache_entries: int = 4096
    max_vocab_bytes: int = 64 * 1024 * 1024
    max_serialized_bytes: int = 512 * 1024 * 1024
    max_graph_candidates: int = 100_000
    timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value <= 0
                or not math.isfinite(value)
                or (name != "timeout_seconds" and type(value) is not int)
            ):
                raise ValueError(
                    "certificate limits must be finite and positive; counts are integers"
                )


class _Budget:
    def __init__(self, limits: CertificateLimits) -> None:
        self.limits = limits
        self.deadline = time.monotonic() + limits.timeout_seconds
        self.candidates = 0

    def check(self) -> None:
        if time.monotonic() > self.deadline:
            raise CertificateError("RESOURCE_LIMIT", "certificate timeout")

    def bound(self, value: int, name: str) -> None:
        self.check()
        if value > getattr(self.limits, name):
            raise CertificateError("RESOURCE_LIMIT", name)


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def _native_version() -> dict[str, str]:
    if importlib.metadata.version("xgrammar") != XGRAMMAR_VERSION:
        raise CertificateError("NATIVE_VERSION")
    return {
        "xgrammar_version": XGRAMMAR_VERSION,
        "serialization_version": SERIALIZATION_VERSION,
    }


def _keys(value: Any, names: set[str], code: str) -> dict:
    if not isinstance(value, dict) or set(value) != names:
        raise CertificateError(code)
    return value


def _integer(value: Any, low: int, high: int, code: str) -> int:
    if type(value) is not int or not low <= value < high:
        raise CertificateError(code)
    return value


def _json(serialized: str, budget: _Budget) -> dict:
    budget.bound(len(serialized.encode("utf-8")), "max_serialized_bytes")
    try:
        result = (
            _native_json_decode(serialized)
            if _native_json_decode is not None
            else json.loads(serialized)
        )
    except (ValueError, TypeError):
        raise CertificateError("SERIALIZATION_INVALID") from None
    if (
        not isinstance(result, dict)
        or result.get("__VERSION__") != SERIALIZATION_VERSION
    ):
        raise CertificateError("SERIALIZATION_VERSION")
    budget.check()
    return result


def build_raw_tokenizer_info(
    vocab_by_id: Mapping[int, bytes] | Sequence[bytes],
    *,
    vocab_size: int,
    stop_token_ids: Sequence[int],
):
    """Build native RAW TI from real ID slots, without PUA or padding sentinels.

    Empty *real* entries remain empty and native XGrammar classifies them.  The
    HF adapter pads its decoded list with empty bytes to model width; reproduce
    those exact native padding entries, without inventing printable sentinels.
    EOS comes from the
    tokenizer configuration, independently of Matcher override_stop_tokens.
    """
    import xgrammar as xgr

    _native_version()
    if isinstance(vocab_by_id, Mapping):
        if set(vocab_by_id) != set(range(len(vocab_by_id))):
            raise CertificateError("VOCAB_ID_GAP")
        vocab = [vocab_by_id[i] for i in range(len(vocab_by_id))]
    else:
        vocab = list(vocab_by_id)
    if not vocab or any(not isinstance(item, bytes) for item in vocab):
        raise CertificateError("VOCAB_BYTES_REQUIRED")
    _integer(vocab_size, len(vocab), 1 << 24, "VOCAB_WIDTH")
    stops = list(stop_token_ids)
    if len(set(stops)) != len(stops):
        raise CertificateError("STOP_IDS")
    for token_id in stops:
        _integer(token_id, 0, len(vocab), "STOP_IDS")
    vocab.extend([b""] * (vocab_size - len(vocab)))
    return xgr.TokenizerInfo(
        vocab,
        vocab_type=xgr.VocabType.RAW,
        vocab_size=vocab_size,
        stop_token_ids=stops,
        add_prefix_space=False,
    )


@dataclass(frozen=True)
class _Tokenizer:
    serialized: Mapping[str, Any]
    decoded: Sequence[bytes]
    sorted_ids: Sequence[int]
    width: int
    stops: Sequence[int]
    specials: Sequence[int]
    ordinary_bits: int
    digest: str


def _tokenizer(ti: Any, budget: _Budget) -> _Tokenizer:
    d = _json(ti.serialize_json(), budget)
    _keys(
        d,
        {
            "vocab_type",
            "vocab_size",
            "add_prefix_space",
            "stop_token_ids",
            "special_token_ids",
            "decoded_vocab",
            "sorted_decoded_vocab",
            "trie_subtree_nodes_range",
            "__VERSION__",
        },
        "TI_SHAPE",
    )
    width = _integer(d["vocab_size"], 1, 1 << 24, "VOCAB_WIDTH")
    if d["add_prefix_space"] is not False:
        raise CertificateError("PREFIX_SPACE_UNSUPPORTED")
    try:
        # XGrammar json_serializer.h uses ByteToLatin1, not UTF-8 decoding.
        decoded = [item.encode("latin-1") for item in d["decoded_vocab"]]
    except (UnicodeEncodeError, AttributeError, TypeError):
        raise CertificateError("TI_BYTE_SERIALIZATION") from None
    budget.bound(sum(map(len, decoded)), "max_vocab_bytes")
    if len(decoded) > width or decoded != ti.decoded_vocab:
        raise CertificateError("TI_DECODED_VOCAB")
    stops, specials = d["stop_token_ids"], d["special_token_ids"]
    for ids in (stops, specials):
        if not isinstance(ids, list) or len(ids) != len(set(ids)):
            raise CertificateError("TI_CLASSIFICATION")
        for token_id in ids:
            _integer(token_id, 0, width, "TI_CLASSIFICATION")
    if set(stops) & set(specials):
        raise CertificateError("TI_CLASSIFICATION")
    sorted_ids = []
    last = None
    for row in d["sorted_decoded_vocab"]:
        if not isinstance(row, list) or len(row) != 2:
            raise CertificateError("TI_SORTED_VOCAB")
        token_id = _integer(row[0], 0, len(decoded), "TI_SORTED_VOCAB")
        try:
            spelling = row[1].encode("latin-1")
        except (UnicodeEncodeError, AttributeError):
            raise CertificateError("TI_BYTE_SERIALIZATION") from None
        if spelling != decoded[token_id] or (last is not None and spelling < last):
            raise CertificateError("TI_SORTED_VOCAB")
        sorted_ids.append(token_id)
        last = spelling
    if len(set(sorted_ids)) != len(sorted_ids) or set(sorted_ids) != set(
        range(width)
    ) - set(stops) - set(specials):
        raise CertificateError("TI_CLASSIFICATION")
    if len(d["trie_subtree_nodes_range"]) != len(sorted_ids):
        raise CertificateError("TI_TRIE_SHAPE")
    # Construct once. Repeated per-mask summation would be needlessly quadratic
    # for rejected-list masks on a large model vocabulary.
    ordinary = bytearray((width + 7) // 8)
    for token_id in sorted_ids:
        ordinary[token_id // 8] |= 1 << (token_id % 8)
    return _Tokenizer(
        d,
        decoded,
        sorted_ids,
        width,
        stops,
        specials,
        int.from_bytes(ordinary, "little"),
        _digest(d),
    )


def tokenizer_info_digest(ti: Any) -> str:
    """Bind full native TI, including duplicate IDs, ordering and trie data."""
    _native_version()
    return _tokenizer(ti, _Budget(CertificateLimits())).digest


def _mask_bits(mask: Any, ti: _Tokenizer) -> int:
    _keys(
        mask,
        {
            "store_type",
            "accepted_indices",
            "rejected_indices",
            "accepted_bitset",
            "uncertain_indices",
        },
        "CACHE_MASK_SHAPE",
    )
    if mask["uncertain_indices"] != []:
        raise CertificateError("UNCERTAIN_CACHE_UNSUPPORTED")
    for name in ("accepted_indices", "rejected_indices"):
        indices = mask[name]
        if not isinstance(indices, list) or indices != sorted(set(indices)):
            raise CertificateError("CACHE_INDEX_ORDER")
        for index in indices:
            _integer(index, 0, len(ti.sorted_ids), "CACHE_INDEX_RANGE")
    kind = _integer(mask["store_type"], 0, 3, "CACHE_STORAGE_TYPE")
    if kind == 2:
        values = mask["accepted_bitset"]
        words = (ti.width + 31) // 32
        if (
            not isinstance(values, list)
            or any(type(value) is not int for value in values[:2])
            or values[:2] != [ti.width, words]
            or len(values) != words + 2
        ):
            raise CertificateError("CACHE_BITSET_WIDTH")
        payload = values[2:]
        # Preserve exact integer semantics: struct.pack alone would accept
        # bool (and objects with __index__). Range validation then runs inside
        # its C loop, avoiding three Python calls for every 32-bit mask word.
        # Explicit little endian keeps this identical on all host platforms.
        if any(type(word) is not int for word in payload):
            raise CertificateError("CACHE_BITSET_WORD")
        try:
            raw = struct.pack(f"<{words}I", *payload)
        except struct.error:
            raise CertificateError("CACHE_BITSET_WORD") from None
        bits = int.from_bytes(raw, "little")
        # Stored accepted bitsets already use token IDs, not sorted indices.
        if bits & ~ti.ordinary_bits:
            raise CertificateError("CACHE_NONORDINARY_ID")
        return bits
    indices = mask["accepted_indices" if kind == 0 else "rejected_indices"]
    raw = bytearray((ti.width + 7) // 8)
    for index in indices:
        token_id = ti.sorted_ids[index]
        raw[token_id // 8] |= 1 << (token_id % 8)
    bits = int.from_bytes(raw, "little")
    return bits if kind == 0 else ti.ordinary_bits ^ bits


@dataclass
class _Compiled:
    data: dict
    ti: _Tokenizer
    graph: list[dict[int, tuple[int, ...]]]
    start: int
    ends: frozenset[int]
    masks: dict[int, int]
    fingerprint: str
    edge_count: int


def _graph(fsm: Any, budget: _Budget) -> tuple[list[dict[int, tuple[int, ...]]], int]:
    _keys(fsm, {"edges", "edge_aux_data", "edge_num"}, "FSM_SHAPE")
    if fsm["edge_aux_data"] != []:
        raise CertificateError("AUXILIARY_FSM_UNSUPPORTED")
    edges = _keys(fsm["edges"], {"data_", "indptr_"}, "FSM_EDGES_SHAPE")
    rows, ptr = edges["data_"], edges["indptr_"]
    if not isinstance(rows, list) or not isinstance(ptr, list) or len(ptr) < 2:
        raise CertificateError("FSM_EDGES_SHAPE")
    states = len(ptr) - 1
    budget.bound(states, "max_states")
    budget.bound(len(rows), "max_edges")
    if (
        ptr[0] != 0
        or ptr[-1] != len(rows)
        or ptr != sorted(ptr)
        or fsm["edge_num"] != len(rows)
    ):
        raise CertificateError("FSM_OFFSETS")
    for value in ptr:
        _integer(value, 0, len(rows) + 1, "FSM_OFFSETS")
    result = []
    expanded = 0
    for state in range(states):
        adjacency = defaultdict(list)
        for row in rows[ptr[state] : ptr[state + 1]]:
            if not isinstance(row, list) or len(row) != 3:
                raise CertificateError("FSM_EDGE_SHAPE")
            lo = _integer(row[0], 0, 256, "NONBYTE_EDGE_UNSUPPORTED")
            hi = _integer(row[1], lo, 256, "NONBYTE_EDGE_UNSUPPORTED")
            target = _integer(row[2], 0, states, "FSM_TARGET")
            expanded += hi - lo + 1
            budget.bound(expanded, "max_edges")
            for byte in range(lo, hi + 1):
                adjacency[byte].append(target)
        # Multiplicity is retained: the certificate is a strong sufficient
        # condition, rather than an unsupported automaton-minimization claim.
        result.append(
            {byte: tuple(sorted(targets)) for byte, targets in adjacency.items()}
        )
    return result, expanded


def _compiled(
    compiled: Any, budget: _Budget, *, tokenizer: _Tokenizer | None = None
) -> _Compiled:
    # A cached snapshot may only be supplied by the owned-compiler boundary in
    # scheme31_verified. Standalone callers retain the complete native TI check.
    ti = (
        tokenizer
        if tokenizer is not None
        else _tokenizer(compiled.tokenizer_info, budget)
    )
    d = _json(compiled.serialize_json(), budget)
    _keys(
        d,
        {"grammar", "tokenizer_metadata", "adaptive_token_mask_cache", "__VERSION__"},
        "COMPILED_SHAPE",
    )
    if d["tokenizer_metadata"] != json.loads(compiled.tokenizer_info.dump_metadata()):
        raise CertificateError("COMPILED_TI_METADATA")
    g = _keys(
        d["grammar"],
        {
            "rules",
            "suffix_stop_infos",
            "grammar_expr_data",
            "grammar_expr_indptr",
            "root_rule_id",
            "complete_fsm",
            "per_rule_fsms",
            "allow_empty_rule_ids",
            "optimized",
        },
        "GRAMMAR_SHAPE",
    )
    if g["root_rule_id"] != 0 or len(g["rules"]) != 1 or len(g["per_rule_fsms"]) != 1:
        raise CertificateError("SINGLE_ROOT_REQUIRED")
    rule = g["rules"][0]
    if (
        not isinstance(rule, list)
        or len(rule) != 9
        or rule[2:] != [-1, False, -1, -1, "", False, None]
        or g["suffix_stop_infos"] != []
        or g["optimized"] is not True
        or g["allow_empty_rule_ids"] not in ([], [0])
    ):
        raise CertificateError("AUXILIARY_RULE_UNSUPPORTED")
    body = _integer(rule[1], 0, len(g["grammar_expr_indptr"]), "RULE_BODY")
    graph, count = _graph(g["complete_fsm"], budget)
    p = g["per_rule_fsms"][0]
    if (
        not isinstance(p, list)
        or len(p) != 3
        or not isinstance(p[0], list)
        or len(p[0]) != 5
        or p[0][0] != g["complete_fsm"]
        or p[1:] != [g["complete_fsm"]["edge_num"], len(graph)]
        or p[0][4] != g["complete_fsm"]["edge_num"]
        or type(p[0][3]) is not bool
    ):
        raise CertificateError("PER_RULE_FSM_MISMATCH")
    start = _integer(p[0][1], 0, len(graph), "FSM_START")
    if not isinstance(p[0][2], list) or p[0][2] != sorted(set(p[0][2])):
        raise CertificateError("FSM_END_ORDER")
    ends = frozenset(_integer(s, 0, len(graph), "FSM_END") for s in p[0][2])
    if (g["allow_empty_rule_ids"] == [0]) != (start in ends):
        raise CertificateError("NULLABLE_FSM_MISMATCH")
    # All represented states must be reachable; otherwise a missing cache could
    # be disguised as an unreachable state and later activated by a bad binding.
    reached, pending = {start}, [start]
    while pending:
        for targets in graph[pending.pop()].values():
            for target in targets:
                if target not in reached:
                    reached.add(target)
                    pending.append(target)
    if len(reached) != len(graph):
        raise CertificateError("UNREACHABLE_STATE_UNSUPPORTED")
    entries = d["adaptive_token_mask_cache"]
    budget.bound(len(entries), "max_cache_entries")
    masks, normalized = {}, []
    for entry in entries:
        if not isinstance(entry, list) or len(entry) != 2:
            raise CertificateError("CACHE_ENTRY_SHAPE")
        key, mask = entry
        if (
            not isinstance(key, list)
            or len(key) != 10
            or key[:2] != [0, body]
            or key[3:] != [-1, 0, 0, 0, 0, -1, -1]
        ):
            raise CertificateError("CACHE_STATE_UNSUPPORTED")
        state = _integer(key[2], 0, len(graph), "CACHE_STATE_RANGE")
        if state in masks or not graph[state]:
            raise CertificateError("CACHE_STATE_DUPLICATE_OR_UNUSED")
        masks[state] = _mask_bits(mask, ti)
        normalized.append([key, format(masks[state], "x")])
        budget.check()
    if set(masks) != {s for s, row in enumerate(graph) if row}:
        raise CertificateError("CACHE_STATE_MISSING")
    normalized.sort(key=lambda row: row[0])
    fingerprint = _digest(
        {
            "grammar": g,
            "tokenizer_sha256": ti.digest,
            "caches_by_id": normalized,
            "version": SERIALIZATION_VERSION,
        }
    )
    return _Compiled(d, ti, graph, start, ends, masks, fingerprint, count)


def compiled_fingerprint(compiled: Any) -> str:
    """Bind all runtime data; normalize unordered caches and mask storage only."""
    _native_version()
    return _compiled(compiled, _Budget(CertificateLimits())).fingerprint


def _complete_mapping_matches(
    left: _Compiled,
    right: _Compiled,
    graphs: list[list[dict[int, tuple[int, ...]]]],
    mapping: list[int],
    budget: _Budget,
) -> bool:
    """Verify a complete candidate once, including every edge and cached ID bit.

    This is the same sufficient isomorphism condition as the general search,
    not a topology-only shortcut. Native compilation often preserves numbering;
    verifying that candidate directly avoids repeatedly rechecking prefixes of
    a long path. Target multiplicity is significant for nondeterministic FSMs.
    """
    n = len(left.graph)
    if len(mapping) != n or set(mapping) != set(range(n)):
        return False
    if (
        mapping[left.start] != right.start
        or {mapping[state] for state in left.ends} != right.ends
    ):
        return False
    for source, target in enumerate(mapping):
        budget.check()
        if left.masks.get(source) != right.masks.get(target):
            return False
        row, other = graphs[0][source], graphs[1][target]
        if row.keys() != other.keys():
            return False
        for byte, destinations in row.items():
            mapped = tuple(mapping[state] for state in destinations)
            actual = other[byte]
            # Identical ordering is common for the identity candidate. A
            # renumbering may change ordering, so compare multisets otherwise.
            if mapped != actual and Counter(mapped) != Counter(actual):
                return False
    return True


def _isomorphism(
    left: _Compiled, right: _Compiled, table: bytes, budget: _Budget
) -> list[int]:
    if len(left.graph) != len(right.graph):
        raise CertificateError("GRAPH_STATE_COUNT")
    n = len(left.graph)
    graphs = [
        [{table[b]: targets for b, targets in row.items()} for row in left.graph],
        right.graph,
    ]
    identity = list(range(n))
    if _complete_mapping_matches(left, right, graphs, identity, budget):
        # Keep the existing bound's state-assignment accounting, even though
        # this complete proof avoids the old quadratic incremental search.
        budget.candidates += n
        budget.bound(budget.candidates, "max_graph_candidates")
        return identity
    # Cache bits participate in colors so symmetric NFA states may be paired
    # correctly; topology alone can choose a cache-incompatible automorphism.
    base = [
        [
            (
                s == c.start,
                s in c.ends,
                c.masks.get(s),
                tuple(sorted((b, len(t)) for b, t in graphs[i][s].items())),
            )
            for s in range(n)
        ]
        for i, c in enumerate((left, right))
    ]
    colors = [[0] * n, [0] * n]
    previous = None
    for _ in range(2 * n + 1):
        signatures = [
            [
                (
                    base[i][s],
                    tuple(
                        sorted(
                            (b, tuple(sorted(colors[i][t] for t in ts)))
                            for b, ts in graphs[i][s].items()
                        )
                    ),
                )
                for s in range(n)
            ]
            for i in range(2)
        ]
        identifiers = {}
        new = [[], []]
        for i in range(2):
            for signature in signatures[i]:
                new[i].append(identifiers.setdefault(signature, len(identifiers)))
        if Counter(new[0]) != Counter(new[1]):
            raise CertificateError("GRAPH_OR_CACHE_MISMATCH")
        partition = tuple(tuple(row) for row in new)
        colors = new
        if partition == previous:
            break
        previous = partition
        budget.check()
    classes = defaultdict(list)
    for state, color in enumerate(colors[1]):
        classes[color].append(state)
    if all(len(targets) == 1 for targets in classes.values()):
        unique = [classes[color][0] for color in colors[0]]
        if _complete_mapping_matches(left, right, graphs, unique, budget):
            budget.candidates += n
            budget.bound(budget.candidates, "max_graph_candidates")
            return unique
    mapping, used = {}, set()

    def compatible(source: int, target: int) -> bool:
        trial = dict(mapping)
        trial[source] = target
        for s, t in trial.items():
            if set(graphs[0][s]) != set(graphs[1][t]):
                return False
            for byte, destinations in graphs[0][s].items():
                known = Counter(trial[d] for d in destinations if d in trial)
                actual = Counter(graphs[1][t][byte])
                if any(actual[d] < amount for d, amount in known.items()):
                    return False
                if len(trial) == n and known != actual:
                    return False
        return True

    # Iterative bounded DFS avoids a Python recursion-depth dependency for
    # large literal graphs. Unique color classes take the same verified path.
    order = sorted(
        range(n), key=lambda s: (len(classes[colors[0][s]]), s != left.start, s)
    )
    choices = [iter(classes[colors[0][order[0]]])]
    depth = 0
    while depth >= 0:
        budget.check()
        source = order[depth]
        old = mapping.pop(source, None)
        if old is not None:
            used.remove(old)
        candidate = next(choices[depth], None)
        if candidate is None:
            choices.pop()
            depth -= 1
            continue
        budget.candidates += 1
        budget.bound(budget.candidates, "max_graph_candidates")
        if candidate in used or not compatible(source, candidate):
            continue
        mapping[source] = candidate
        used.add(candidate)
        if depth == n - 1:
            return [mapping[s] for s in range(n)]
        depth += 1
        choices.append(iter(classes[colors[0][order[depth]]]))
    raise CertificateError("GRAPH_NOT_ISOMORPHIC")


def certify_compiled_pair(
    reference: Any,
    mixed: Any,
    permutation: BytePermutation,
    *,
    profile_id: str,
    limits: CertificateLimits | None = None,
) -> dict:
    """Prove actual native equivalence, or reject without a partial certificate.

    Both Matchers must use the same numeric options and either native TI stops
    or an override containing all TI stops.  Otherwise a rejected-list cache can
    leave a forgotten native EOS bit set while an accepted-list cache clears it.
    terminate_without_stop_token is fixed to False for the registered Demo path.
    Reasoning/tool parsing and sampling policy are separate request contracts.
    """
    native = _native_version()
    validate_profile_id(profile_id)
    if not isinstance(permutation, BytePermutation):
        raise CertificateError("BYTE_PERMUTATION_REQUIRED")
    budget = _Budget(limits or CertificateLimits())
    left, right = _compiled(reference, budget), _compiled(mixed, budget)
    _validate_tokenizer_relation(left.ti, right.ti, permutation, budget)
    return _certify_snapshots(left, right, permutation, profile_id, native, budget)


def _validate_tokenizer_relation(
    left: _Tokenizer, right: _Tokenizer, permutation: BytePermutation, budget: _Budget
) -> None:
    """Check the ID/byte relation once for a fixed pair of immutable tables."""
    if (
        left.width != right.width
        or left.stops != right.stops
        or left.specials != right.specials
        or len(left.decoded) != len(right.decoded)
    ):
        raise CertificateError("TI_CLASSIFICATION_MISMATCH")
    # vocab_type may differ (HF BYTE_LEVEL versus RAW). The bytes actually used
    # by Matcher, every numeric slot and classification must still correspond.
    for original, transformed in zip(left.decoded, right.decoded):
        if permutation.apply(original) != transformed:
            raise CertificateError("TI_ID_BYTES_MISMATCH")
    budget.check()


def _certify_snapshots(
    left: _Compiled,
    right: _Compiled,
    permutation: BytePermutation,
    profile_id: str,
    native: dict,
    budget: _Budget,
) -> dict:
    """Keep the per-schema graph and full ID-mask proof mandatory on both paths."""
    if (
        left.data["grammar"]["per_rule_fsms"][0][0][3]
        != right.data["grammar"]["per_rule_fsms"][0][0][3]
    ):
        raise CertificateError("FSM_DFA_FLAG_MISMATCH")
    mapping = _isomorphism(left, right, permutation.table, budget)
    if any(left.masks[s] != right.masks[mapping[s]] for s in left.masks):
        raise CertificateError("CACHE_ID_MASK_MISMATCH")
    result = {
        "format": FORMAT,
        "profile_id": profile_id,
        "status": "CERTIFIED",
        "native": native,
        "matcher_contract": dict(MATCHER_CONTRACT),
        "reference_compiled_sha256": left.fingerprint,
        "mixed_compiled_sha256": right.fingerprint,
        "reference_tokenizer_sha256": left.ti.digest,
        "mixed_tokenizer_sha256": right.ti.digest,
        "vocab_size": left.ti.width,
        # Optimized contexts retain these arrays across requests. A returned
        # certificate must never expose mutable aliases into their snapshots.
        "stop_token_ids": list(left.ti.stops),
        "special_token_ids": list(left.ti.specials),
        "state_mapping": mapping,
        "checks": {
            "states": len(mapping),
            "byte_edges": left.edge_count,
            "cache_states": len(left.masks),
            "ids_per_mask": left.ti.width,
        },
    }
    result["certificate_sha256"] = _digest(result)
    return result


def verify_compiled_binding(compiled: Any, certificate: dict, profile_id: str) -> None:
    """Validate a trusted registry certificate against cloud-side recompilation.

    This checksum is an integrity/binding check, not an authentication scheme.
    The registry must itself be trusted. Neither original TI nor pi is needed.
    """
    _validate_certificate(certificate, profile_id)
    actual = _compiled(compiled, _Budget(CertificateLimits()))
    _validate_compiled_fingerprint(actual, certificate)


def _validate_certificate(certificate: dict, profile_id: str) -> None:
    """Validate the small trusted evidence binding on every request, including hits."""
    native = _native_version()
    if not isinstance(certificate, dict):
        raise CertificateError("CERTIFICATE_FORMAT")
    supplied = certificate.get("certificate_sha256")
    body = {k: v for k, v in certificate.items() if k != "certificate_sha256"}
    if (
        certificate.get("format") != FORMAT
        or certificate.get("status") != "CERTIFIED"
        or supplied != _digest(body)
        or certificate.get("native") != native
        or certificate.get("matcher_contract") != MATCHER_CONTRACT
    ):
        raise CertificateError("CERTIFICATE_INTEGRITY")
    if certificate.get("profile_id") != profile_id:
        raise CertificateError("CERTIFICATE_PROFILE")


def _validate_compiled_fingerprint(actual: _Compiled, certificate: dict) -> None:
    if actual.ti.digest != certificate.get(
        "mixed_tokenizer_sha256"
    ) or actual.fingerprint != certificate.get("mixed_compiled_sha256"):
        raise CertificateError("CERTIFICATE_COMPILED_BINDING")

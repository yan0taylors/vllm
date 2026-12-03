"""Owned v16 compiled-product correspondence for the extended native path.

MATCH means all supported serialized execution fields and full-ID cache classes
match after byte and state normalization. It does not prove runtime uncertain
trie traversal. DIFF denotes an observed normalized product-field difference,
not automatically a language/mask counterexample. Unsupported representations
or unresolved renumbering produce INDETERMINATE; comparison continues elsewhere.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import time
from collections import Counter, defaultdict
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from . import scheme31_certificate as proof
from .permutation import BytePermutation
from .runtime import validate_profile_id
from .scheme31_verified import ValidatedPairContext, ValidatedTokenizer

FORMAT = "scheme31-product-equivalence-v1"
PRODUCT_CERTIFICATE_FORMAT = FORMAT
COMPARATOR_VERSION = "scheme31-product-compare-v1"
MATCH = "COMPILED_PRODUCT_MATCH"
_ACTIVE_BUDGET: ContextVar[Any] = ContextVar("scheme31_product_budget", default=None)


@dataclass(frozen=True, slots=True)
class ProductComparisonLimits:
    """Cooperative Python bounds, separate from native compilation allocation.

    Native serialization returns one string before Python can inspect its size;
    this is not a hard process-memory or native-call timeout. Deployments that
    require those limits must isolate native compilation in a bounded worker.
    """

    max_serialized_bytes: int = 512 * 1024 * 1024
    max_rules: int = 4096
    max_expressions: int = 131072
    max_states: int = 65536
    max_edges: int = 1_000_000
    max_total_states: int = 2_000_000
    max_total_edges: int = 8_000_000
    max_normalized_edges: int = 16_000_000
    max_cache_entries: int = 4096
    timeout_seconds: float = 120.0

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value <= 0
                or not math.isfinite(value)
                or (name != "timeout_seconds" and type(value) is not int)
            ):
                raise ValueError("product limits must be positive finite counts")


class _ProductBudget:
    def __init__(self, limits):
        self.limits = limits
        self.deadline = time.monotonic() + limits.timeout_seconds
        self.normalized_edges = 0

    def check(self):
        if time.monotonic() > self.deadline:
            raise proof.CertificateError("PRODUCT_RESOURCE_LIMIT")

    def bound(self, value, name):
        self.check()
        if value > getattr(self.limits, name):
            raise proof.CertificateError("PRODUCT_RESOURCE_LIMIT")


def _check_budget():
    budget = _ACTIVE_BUDGET.get()
    if budget is not None:
        budget.check()


def _count_normalized_edges(count):
    budget = _ACTIVE_BUDGET.get()
    if budget is not None:
        budget.normalized_edges += count
        budget.bound(budget.normalized_edges, "max_normalized_edges")


def _reason_code(error):
    """Never put exception text, schema strings or mapping bytes in evidence."""
    if isinstance(error, proof.CertificateError):
        # Resource exhaustion must abort, not be swallowed into a partial scan.
        raise error
    if isinstance(error, str):
        # All string reasons are static implementation messages, never input.
        return re.sub(r"[^A-Z0-9]+", "_", error.upper()).strip("_")
    if isinstance(error, UnicodeError):
        return "CODEPOINT_BYTE_IMAGE_UNDEFINED"
    if isinstance(error, (IndexError, KeyError)):
        return "PRODUCT_INDEX_UNRESOLVED"
    if isinstance(error, RecursionError):
        return "EXPRESSION_DEPTH_UNRESOLVED"
    return "PRODUCT_STRUCTURE_UNSUPPORTED"


def _snapshot_view(owner):
    snapshot = owner._snapshot
    return {
        "width": snapshot.width,
        "sorted": snapshot.sorted_ids,
        "ordinary": snapshot.ordinary_bits,
    }


def _read_product(compiled, budget):
    """Deserialize and bound every actual product before normalization."""
    try:
        serialized = compiled.serialize_json()
        budget.bound(len(serialized), "max_serialized_bytes")
        budget.bound(len(serialized.encode("utf-8")), "max_serialized_bytes")
        data = json.loads(serialized)
        if not isinstance(data, dict):
            raise ValueError
        grammar = data["grammar"]
        budget.bound(len(grammar["rules"]), "max_rules")
        budget.bound(len(grammar["grammar_expr_indptr"]), "max_expressions")
        budget.bound(len(data["adaptive_token_mask_cache"]), "max_cache_entries")
        fsms = [grammar["complete_fsm"]]
        fsms.extend(
            entry[0][0] for entry in grammar["per_rule_fsms"] if entry is not None
        )
        states = edges = 0
        for fsm in fsms:
            if fsm is None:
                continue
            count = len(fsm["edges"]["indptr_"]) - 1
            edge_count = len(fsm["edges"]["data_"])
            budget.bound(count, "max_states")
            budget.bound(edge_count, "max_edges")
            states += count
            edges += edge_count
        budget.bound(states, "max_total_states")
        budget.bound(edges, "max_total_edges")
        budget.check()
        return data
    except proof.CertificateError:
        raise
    except Exception:
        raise proof.CertificateError("PRODUCT_SERIALIZATION_INVALID") from None


@dataclass(frozen=True, slots=True, init=False)
class ProductPairContext:
    """Own a fixed TI/profile pair and inspect each actual A/B native product.

    MATCH is a normalized execution-product result, not a theorem for all
    contextual Matcher prefixes. The single-root certificate remains separate.
    Compiler owners bind private native handles to immutable TI snapshots; an
    arbitrary external CompiledGrammar or supplied metadata cannot enter here.
    """

    reference: ValidatedTokenizer
    mixed: ValidatedTokenizer
    permutation: BytePermutation = field(repr=False)
    profile_id: str
    limits: ProductComparisonLimits
    debug_full_validation: bool
    _reference_metadata_digest: str = field(repr=False)
    _mixed_metadata_digest: str = field(repr=False)

    def __init__(
        self,
        reference,
        mixed,
        permutation,
        *,
        profile_id,
        limits=None,
        validated_pair=None,
    ):
        validate_profile_id(profile_id)
        if validated_pair is None:
            validated_pair = ValidatedPairContext(
                reference, mixed, permutation, profile_id=profile_id
            )
        if (
            not isinstance(validated_pair, ValidatedPairContext)
            or validated_pair.reference is not reference
            or validated_pair.mixed is not mixed
            or validated_pair.permutation != permutation
            or validated_pair.profile_id != profile_id
        ):
            raise proof.CertificateError("PRODUCT_PAIR_BINDING")
        selected = limits or ProductComparisonLimits()
        if not isinstance(selected, ProductComparisonLimits):
            raise TypeError("limits must be ProductComparisonLimits")
        # Complement classes need a bijection of their complete encoding domain.
        # Do this once per fixed profile, never once per schema or request.
        budget = _ProductBudget(selected)
        ticket = _ACTIVE_BUDGET.set(budget)
        try:
            domain = _mapped_character_class((0, 0, 0x10FFFF), permutation.table)
            if domain != (0, (0, 0x10FFFF)):
                raise proof.CertificateError("PRODUCT_CODEPOINT_DOMAIN")
        except proof.CertificateError:
            raise
        except Exception:
            raise proof.CertificateError("PRODUCT_CODEPOINT_DOMAIN") from None
        finally:
            _ACTIVE_BUDGET.reset(ticket)
        for name, value in (
            ("reference", reference),
            ("mixed", mixed),
            ("permutation", permutation),
            ("profile_id", profile_id),
            ("limits", selected),
            ("debug_full_validation", validated_pair.debug_full_validation),
        ):
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "_reference_metadata_digest",
            _hash(json.loads(reference.tokenizer_info.dump_metadata())),
        )
        object.__setattr__(
            self,
            "_mixed_metadata_digest",
            _hash(json.loads(mixed.tokenizer_info.dump_metadata())),
        )

    def compare(self, reference, mixed):
        """Return a JSON-safe full report; origins and resource failures reject."""
        proof._native_version()
        self.reference.validate_origin(reference)
        self.mixed.validate_origin(mixed)
        if self.debug_full_validation:
            # Independent development oracle only. Default requests retain the
            # validated immutable TI snapshots and never traverse vocabulary.
            for compiled, owner in ((reference, self.reference), (mixed, self.mixed)):
                actual = proof._tokenizer(
                    compiled.tokenizer_info, proof._Budget(owner.limits)
                )
                if actual.digest != owner.digest:
                    raise proof.CertificateError("PRODUCT_DEBUG_TOKENIZER_BINDING")
        budget = _ProductBudget(self.limits)
        ticket = _ACTIVE_BUDGET.set(budget)
        try:
            left = _read_product(reference, budget)
            right = _read_product(mixed, budget)
            if (
                _hash(left.get("tokenizer_metadata")) != self._reference_metadata_digest
                or _hash(right.get("tokenizer_metadata")) != self._mixed_metadata_digest
            ):
                raise proof.CertificateError("PRODUCT_METADATA_BINDING")
            report = _compare_snapshots(
                left,
                right,
                _snapshot_view(self.reference),
                _snapshot_view(self.mixed),
                self.permutation.table,
            )
            budget.check()
            report["profile_id"] = self.profile_id
            report["comparator_version"] = COMPARATOR_VERSION
            report["object_binding"] = (
                "retained_native_handle_and_validated_tokenizer_owner"
            )
            return report
        except proof.CertificateError:
            raise
        except Exception:
            raise proof.CertificateError("PRODUCT_COMPARISON_INVALID") from None
        finally:
            _ACTIVE_BUDGET.reset(ticket)

    def certify(self, reference, mixed):
        """Return small trusted evidence only for complete product MATCH."""
        report = self.compare(reference, mixed)
        if report["status"] != MATCH:
            code = (
                "PRODUCT_DIFFERENT"
                if report["differences"]
                else "PRODUCT_INDETERMINATE"
            )
            raise proof.CertificateError(code)
        snapshot = self.reference._snapshot
        result = {
            "format": FORMAT,
            "profile_id": self.profile_id,
            "status": MATCH,
            "evidence_kind": "product_equivalence",
            "comparator_version": COMPARATOR_VERSION,
            "native": proof._native_version(),
            "runtime_proof": False,
            "product_equivalence": "NORMALIZED_EXECUTION_DATA",
            "matcher_contract": dict(proof.MATCHER_CONTRACT),
            "reference_compiled_sha256": report["actual_product_sha256"]["A"],
            "mixed_compiled_sha256": report["actual_product_sha256"]["B"],
            "reference_tokenizer_sha256": self.reference.digest,
            "mixed_tokenizer_sha256": self.mixed.digest,
            "vocab_size": snapshot.width,
            "stop_token_ids": list(snapshot.stops),
            "special_token_ids": list(snapshot.specials),
            "comparison_report_sha256": _hash(report),
            "checks": {
                "rules": report["dimensions"]["rules"]["A"],
                "cache_states": report["dimensions"]["adaptive_cache"][
                    "compared_entries"
                ],
                "ids_per_mask": snapshot.width,
                "all_serialized_dimensions_resolved": True,
            },
        }
        result["certificate_sha256"] = _hash(result)
        return result


def validate_product_certificate(certificate, profile_id):
    """Validate trusted small evidence without repeating product or TI scans."""
    if not isinstance(certificate, dict):
        raise proof.CertificateError("PRODUCT_CERTIFICATE_FORMAT")
    body = {k: v for k, v in certificate.items() if k != "certificate_sha256"}
    try:
        required = {
            "format",
            "profile_id",
            "status",
            "native",
            "runtime_proof",
            "evidence_kind",
            "comparator_version",
            "product_equivalence",
            "matcher_contract",
            "reference_compiled_sha256",
            "mixed_compiled_sha256",
            "reference_tokenizer_sha256",
            "mixed_tokenizer_sha256",
            "vocab_size",
            "stop_token_ids",
            "special_token_ids",
            "comparison_report_sha256",
            "checks",
            "certificate_sha256",
        }
        digest_fields = [key for key in required if key.endswith("sha256")]
        width = certificate.get("vocab_size")
        identifiers_valid = type(width) is int and 0 < width < 2**31
        for name in ("stop_token_ids", "special_token_ids"):
            ids = certificate.get(name)
            identifiers_valid = (
                identifiers_valid
                and isinstance(ids, list)
                and all(
                    type(token_id) is int and 0 <= token_id < width for token_id in ids
                )
            )
            if identifiers_valid:
                identifiers_valid = len(set(ids)) == len(ids)
        valid = (
            set(certificate) == required
            and identifiers_valid
            and all(
                isinstance(certificate.get(key), str)
                and re.fullmatch(r"[0-9a-f]{64}", certificate[key])
                for key in digest_fields
            )
            and certificate.get("checks", {}).get("all_serialized_dimensions_resolved")
            is True
            and certificate.get("format") == FORMAT
            and certificate.get("status") == MATCH
            and certificate.get("runtime_proof") is False
            and certificate.get("evidence_kind") == "product_equivalence"
            and certificate.get("comparator_version") == COMPARATOR_VERSION
            and certificate.get("product_equivalence") == "NORMALIZED_EXECUTION_DATA"
            and certificate.get("native") == proof._native_version()
            and certificate.get("matcher_contract") == proof.MATCHER_CONTRACT
            and certificate.get("certificate_sha256") == _hash(body)
        )
    except Exception:
        valid = False
    if not valid:
        raise proof.CertificateError("PRODUCT_CERTIFICATE_INTEGRITY")
    if certificate.get("profile_id") != profile_id:
        raise proof.CertificateError("PRODUCT_CERTIFICATE_PROFILE")


def verify_product_binding(compiled, certificate, profile_id, owner):
    """Optional B/C debug check against full canonical native serialization."""
    validate_product_certificate(certificate, profile_id)
    if not isinstance(owner, ValidatedTokenizer):
        raise proof.CertificateError("PRODUCT_OWNER_REQUIRED")
    owner.validate_origin(compiled)
    actual_ti = proof._tokenizer(compiled.tokenizer_info, proof._Budget(owner.limits))
    if actual_ti.digest != owner.digest:
        raise proof.CertificateError("PRODUCT_DEBUG_TOKENIZER_BINDING")
    actual = _read_product(compiled, _ProductBudget(ProductComparisonLimits()))
    if (
        owner.digest != certificate["mixed_tokenizer_sha256"]
        or _hash(actual) != certificate["mixed_compiled_sha256"]
    ):
        raise proof.CertificateError("PRODUCT_COMPILED_BINDING")


def _hash(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode()
    ).hexdigest()


def _first_ids(bits, limit=8):
    out = []
    while bits and len(out) < limit:
        low = bits & -bits
        out.append(low.bit_length() - 1)
        bits ^= low
    return out


def _index_bits(indices, ti):
    buf = bytearray((ti["width"] + 7) // 8)
    for position, index in enumerate(indices):
        if position % 4096 == 0:
            _check_budget()
        if type(index) is not int or not 0 <= index < len(ti["sorted"]):
            raise ValueError("cache sorted index out of range")
        tid = ti["sorted"][index]
        buf[tid // 8] |= 1 << (tid % 8)
    return int.from_bytes(buf, "little")


def _cache_id_partition(mask, ti):
    """Expand every native cache storage form into complete A/R/U Token-ID sets.

    Native accepted/rejected/uncertain lists contain vocabulary-sort indices,
    while accepted_bitset already uses numeric model IDs. Comparing the raw
    sorted indices would be incorrect after byte permutation reorders the trie.
    """
    if set(mask) != {
        "store_type",
        "accepted_indices",
        "rejected_indices",
        "accepted_bitset",
        "uncertain_indices",
    }:
        raise ValueError("unknown adaptive cache fields")
    u = _index_bits(mask["uncertain_indices"], ti)
    kind = mask["store_type"]
    ordinary = ti["ordinary"]
    if kind == 0:
        a = _index_bits(mask["accepted_indices"], ti)
        r = ordinary & ~(a | u)
    elif kind == 1:
        r = _index_bits(mask["rejected_indices"], ti)
        a = ordinary & ~(r | u)
    elif kind == 2:
        raw = mask["accepted_bitset"]
        words = (ti["width"] + 31) // 32
        if raw[:2] != [ti["width"], words] or len(raw) != words + 2:
            raise ValueError("accepted bitset shape")
        a = int.from_bytes(struct.pack("<" + "I" * words, *raw[2:]), "little")
        r = ordinary & ~(a | u)
    else:
        raise ValueError("unknown cache store type")
    if a & u or r & u or a & r or (a | r | u) != ordinary:
        raise ValueError("A/R/U classes do not partition ordinary IDs")
    return a, r, u


@lru_cache(maxsize=64)
def _mapped_character_class(data, table):
    _check_budget()
    # Exact image of the full serialized 0..10FFFF codepoint domain. Retain
    # surrogate encodings: dropping them would silently weaken byte comparison.
    # surrogatepass supplies their three-byte representation without assuming
    # whether a particular native matching path accepts or rejects that domain.
    sign, *ranges = data
    if len(ranges) % 2:
        raise ValueError("character class range layout")
    if any(not 0 <= lo <= hi <= 0x10FFFF for lo, hi in zip(ranges[::2], ranges[1::2])):
        raise ValueError("invalid Unicode interval")
    if table == bytes(range(256)):
        merged = []
        for lo, hi in sorted(zip(ranges[::2], ranges[1::2])):
            if merged and lo <= merged[-1] + 1:
                merged[-1] = max(merged[-1], hi)
            else:
                merged.extend([lo, hi])
        return sign, tuple(merged)
    values = set()
    for i in range(0, len(ranges), 2):
        lo, hi = ranges[i : i + 2]
        if not 0 <= lo <= hi <= 0x10FFFF:
            raise ValueError("invalid Unicode interval")
        for point in range(lo, hi + 1):
            if point % 4096 == 0:
                _check_budget()
            mapped = (
                chr(point)
                .encode("utf-8", "surrogatepass")
                .translate(table)
                .decode("utf-8", "surrogatepass")
            )
            if len(mapped) != 1:
                raise ValueError("byte map not one-codepoint preserving")
            values.add(ord(mapped))
    result = []
    for point in sorted(values):
        if result and point == result[-1] + 1:
            result[-1] = point
        else:
            result.extend([point, point])
        if len(result) > 131072:
            raise proof.CertificateError("PRODUCT_RESOURCE_LIMIT")
    return sign, tuple(result)


class _ExpressionNormalizer:
    """Normalize executable AST fields while keeping control IDs unchanged."""

    def __init__(self, grammar, table, regex_bindings=None):
        self.g = grammar
        self.table = table
        self.memo = {}
        self.active = set()
        self.errors = {}
        self.regex_bindings = regex_bindings or {}

    def get(self, index):
        _check_budget()
        if len(self.active) >= 128:
            raise ValueError("EXPRESSION_DEPTH_LIMIT")
        if index < 0:
            return ("sentinel", index)
        if index in self.memo:
            return self.memo[index]
        if index in self.active:
            raise ValueError("direct expression cycle")
        self.active.add(index)
        try:
            offsets = self.g["grammar_expr_indptr"]
            raw = self.g["grammar_expr_data"]
            start = offsets[index]
            end = offsets[index + 1] if index + 1 < len(offsets) else len(raw)
            op, size, *data = raw[start:end]
            if size != len(data):
                raise ValueError("expression length")
            if op == 0:
                value = (op, tuple(bytes(data).translate(self.table)))
            elif op in (1, 2):
                value = (op, *_mapped_character_class(tuple(data), self.table))
            elif op == 3:
                value = (op, tuple(data))
            elif op == 4:
                value = (op, tuple(data))  # rule ID; this version anchors rule IDs.
            elif op in (5, 6):
                value = (op, tuple(self.get(x) for x in data))
            elif op == 7:
                if len(data) < 2 or len(data) % 2:
                    raise ValueError("TagDispatch layout")
                value = (
                    op,
                    tuple(
                        (self.get(data[i]), data[i + 1])
                        for i in range(0, len(data) - 2, 2)
                    ),
                    data[-2],
                    self.get(data[-1]),
                )
            elif op == 8:
                value = (op, tuple(data))
            elif op in (9, 10):
                value = (op, tuple(sorted(data)))
            elif op == 11:
                value = (
                    op,
                    tuple(data),
                )  # IDs/control integers, never byte-translated.
            elif op == 12:
                # v0.2.8 compiles rule-body Regex source to its FSM. Runtime
                # Scan/Expand uses that FSM, never reparses this source. Bind
                # only after checking the complete actual execution FSM and
                # excluding direct AST/lookahead uses. Preserve json_string.
                if index not in self.regex_bindings:
                    raise ValueError(
                        "Regex source lacks verified exclusive rule-body FSM binding"
                    )
                value = (op, "verified_rule_fsm", self.regex_bindings[index], data[0])
            elif op == 13:
                pos = 0
                chunks = []
                while pos < len(data):
                    n = data[pos]
                    pos += 1
                    chunk = data[pos : pos + n]
                    if n < 0 or len(chunk) != n:
                        raise ValueError("Substring layout")
                    chunks.append(tuple(bytes(chunk).translate(self.table)))
                    pos += n
                value = (op, tuple(chunks))
            else:
                raise ValueError("unknown expression opcode " + str(op))
            self.memo[index] = value
            return value
        except Exception as error:
            self.errors[index] = str(error)
            raise
        finally:
            self.active.discard(index)


def _normalize_fsm(fsm, table):
    """Map byte edges and retain epsilon/rule/repeat/Token-ID edge semantics.

    Negative edge tags are actions, not byte values. Their auxiliary integers
    remain rule IDs, token IDs and repetition bounds and must not pass through π.
    """
    _check_budget()
    if set(fsm) != {"edges", "edge_aux_data", "edge_num"}:
        raise ValueError("unknown FSM fields")
    edges = fsm["edges"]
    ptr = edges["indptr_"]
    rows = edges["data_"]
    aux = fsm["edge_aux_data"]
    if (
        ptr[0] != 0
        or ptr[-1] != len(rows)
        or ptr != sorted(ptr)
        or len(rows) != fsm["edge_num"]
    ):
        raise ValueError("FSM CSR shape")
    result = []
    for state in range(len(ptr) - 1):
        if state % 256 == 0:
            _check_budget()
        grouped = defaultdict(Counter)
        for lo, hi, target in rows[ptr[state] : ptr[state + 1]]:
            _count_normalized_edges(hi - lo + 1 if lo >= 0 else 1)
            if not 0 <= target < len(ptr) - 1:
                raise ValueError("FSM target range")
            if lo >= 0:
                if not lo <= hi < 256:
                    raise ValueError("nonbyte FSM range")
                for b in range(lo, hi + 1):
                    grouped[target][("byte", table[b])] += 1
            elif lo in (-1, -3):
                grouped[target][("special", lo)] += 1
            elif lo == -2:
                grouped[target][("rule", hi)] += 1
            elif lo == -4:
                part = aux[hi : hi + 3]
                if len(part) != 3:
                    raise ValueError("repeat aux range")
                grouped[target][("repeat", *part)] += 1
            elif lo in (-5, -6):
                n = aux[hi]
                ids = aux[hi + 1 : hi + 1 + n]
                if n < 0 or len(ids) != n:
                    raise ValueError("token aux range")
                grouped[target][
                    ("token" if lo == -5 else "exclude_token", *sorted(ids))
                ] += 1
            else:
                raise ValueError("unknown special edge " + str(lo))
        result.append(
            tuple(
                (target, tuple(sorted(labels.items())))
                for target, labels in sorted(grouped.items())
            )
        )
    return tuple(result)


def _apply_state_mapping(graph, mapping):
    rows = [None] * len(graph)
    for s, edges in enumerate(graph):
        rows[mapping[s]] = tuple(sorted((mapping[t], label) for t, label in edges))
    return tuple(rows)


def _find_state_mapping(a, b, start_a, start_b, ends_a, ends_b):
    """Return only an explicitly verified full graph-state correspondence.

    Ambiguous colour refinement stays unresolved; this is neither a language
    equivalence solver nor a reason to reject native compilation itself.
    """
    if len(a) != len(b):
        return None, "state_count_diff"
    n = len(a)
    if a == b and start_a == start_b and set(ends_a) == set(ends_b):
        return dict(enumerate(range(n))), "identity"
    if n > 10000:
        return None, "state_refinement_budget"

    # Simultaneous colour refinement is a sufficient canonical relabelling,
    # not a complete graph isomorphism or language equivalence decision.
    def seeds(start, ends):
        return [(i == start, i in ends) for i in range(n)]

    colors_a = seeds(start_a, set(ends_a))
    colors_b = seeds(start_b, set(ends_b))

    def refine(graph, colors):
        incoming = [[] for _ in graph]
        for s, edges in enumerate(graph):
            for t, label in edges:
                incoming[t].append((label, colors[s]))
        return [
            (
                colors[s],
                tuple(sorted((label, colors[t]) for t, label in edges)),
                tuple(sorted(incoming[s])),
            )
            for s, edges in enumerate(graph)
        ]

    for _ in range(24):
        _check_budget()
        sa = refine(a, colors_a)
        sb = refine(b, colors_b)
        palette = {value: i for i, value in enumerate(sorted(set(sa + sb), key=repr))}
        colors_a = [palette[x] for x in sa]
        colors_b = [palette[x] for x in sb]
        if Counter(colors_a) != Counter(colors_b):
            return None, "coloured_graph_diff"
        if len(set(colors_a)) == n:
            inverse = {color: i for i, color in enumerate(colors_b)}
            mapping = {i: inverse[color] for i, color in enumerate(colors_a)}
            if _apply_state_mapping(a, mapping) == b:
                return mapping, "unique_colour_relabel"
            return None, "relabel_adjacency_diff"
    return None, "ambiguous_state_relabel"


def _regex_bindings(ag, bg, table, notes):
    """Bind redundant Regex source only to fully compared actual rule FSMs.

    This is an execution-product comparison, not a proof that a forged source
    string describes its own FSM. Inputs are actual native compiler outputs.
    All rule metadata, nullable lists, complete FSM and token caches remain
    independently compared by compare_products.
    """

    def inventory(g):
        exprs = []
        direct_children = set()
        owners = defaultdict(list)
        offsets = g["grammar_expr_indptr"]
        raw = g["grammar_expr_data"]
        for i, start in enumerate(offsets):
            end = offsets[i + 1] if i + 1 < len(offsets) else len(raw)
            op, size, *data = raw[start:end]
            if size != len(data):
                raise ValueError("expression length")
            exprs.append((op, data))
            if op in (5, 6):
                direct_children.update(data)
            elif op == 7:
                direct_children.update(data[:-2:2])
                direct_children.add(data[-1])
        for rid, rule in enumerate(g["rules"]):
            if len(rule) != 9:
                raise ValueError("unknown rule layout")
            owners[rule[1]].append(rid)
            if rule[2] >= 0:
                direct_children.add(rule[2])
        return exprs, owners, direct_children

    left = {}
    right = {}
    if len(ag["rules"]) != len(bg["rules"]):
        return left, right
    ae, ao, ac = inventory(ag)
    be, bo, bc = inventory(bg)
    for ai, owners in ao.items():
        _check_budget()
        if ai in ac or ae[ai][0] != 12:
            continue
        paired = {bg["rules"][rid][1] for rid in owners}
        if len(paired) != 1:
            continue
        bi = next(iter(paired))
        if bi in bc or be[bi][0] != 12 or bo[bi] != owners:
            continue
        verified = True
        for rid in owners:
            if rid >= len(ag["per_rule_fsms"]) or rid >= len(bg["per_rule_fsms"]):
                verified = False
                break
            a = ag["per_rule_fsms"][rid]
            b = bg["per_rule_fsms"][rid]
            if a is None or b is None or a[0][3] != b[0][3]:
                verified = False
                break
            ga = _normalize_fsm(a[0][0], table)
            gb = _normalize_fsm(b[0][0], bytes(range(256)))
            mapping, _ = _find_state_mapping(ga, gb, a[0][1], b[0][1], a[0][2], b[0][2])
            if mapping is None:
                verified = False
                break
        if verified:
            left[ai] = right[bi] = tuple(owners)
            notes.append(
                {
                    "path": f"Regex[{ai},{bi}]",
                    "kind": "source_bound_to_verified_execution_FSM",
                    "rule_ids": owners,
                    "json_string_A": ae[ai][1][0],
                    "json_string_B": be[bi][1][0],
                    "source_equal": ae[ai][1][1:] == be[bi][1][1:],
                }
            )
    return left, right


def _compare_snapshots(ad, bd, at, bt, table):
    """Compare actual execution data after public ownership and bounds checks."""
    result = {
        "status": "INDETERMINATE",
        "runtime_proof": False,
        "runtime_equivalence": "UNKNOWN",
        "scope": "normalized actual serialized execution data",
        "rule_id_mapping": "identity_only",
        "dimensions": {},
        "differences": [],
        "unknowns": [],
        "representation_notes": [],
        "actual_product_sha256": {"A": _hash(ad), "B": _hash(bd)},
    }
    dims = result["dimensions"]
    unknown = result["unknowns"]
    diff = result["differences"]
    notes = result["representation_notes"]
    dims["tokenizer_relation"] = {
        "match": True,
        "binding": "owned_compiler_and_once_validated_pair",
    }

    def issue(where, error):
        _check_budget()
        unknown.append({"path": where, "code": _reason_code(error)})

    def difference(where, kind, **extra):
        _check_budget()
        diff.append({"path": where, "code": kind.upper(), **extra})

    for side, data in (("A", ad), ("B", bd)):
        if set(data) != {
            "grammar",
            "tokenizer_metadata",
            "adaptive_token_mask_cache",
            "__VERSION__",
        }:
            issue(side, "UNKNOWN_COMPILED_FIELDS")
        if data.get("__VERSION__") != "v16":
            issue(side, "SERIALIZATION_VERSION")
    ag = ad.get("grammar", {})
    bg = bd.get("grammar", {})
    expected = {
        "rules",
        "suffix_stop_infos",
        "grammar_expr_data",
        "grammar_expr_indptr",
        "root_rule_id",
        "complete_fsm",
        "per_rule_fsms",
        "allow_empty_rule_ids",
        "optimized",
    }
    if set(ag) != expected or set(bg) != expected:
        issue("grammar", "unknown grammar fields")
    arules = ag.get("rules", [])
    brules = bg.get("rules", [])
    dims["rules"] = {
        "A": len(arules),
        "B": len(brules),
        "multi_rule_not_rejected": True,
    }
    if len(arules) != len(brules):
        issue(
            "grammar.rules",
            "rule count differs; rule/language correspondence unresolved",
        )
    try:
        regex_a, regex_b = _regex_bindings(ag, bg, table, notes)
    except Exception as error:
        issue("grammar.Regex_binding", error)
        regex_a = regex_b = {}
    expr_a = _ExpressionNormalizer(ag, table, regex_a)
    expr_b = _ExpressionNormalizer(bg, bytes(range(256)), regex_b)
    dims["regex_source_bindings"] = {
        "A": len(regex_a),
        "B": len(regex_b),
        "each_binding_has_verified_execution_FSM": True,
        "json_string_flag_preserved": True,
    }
    for field_name in ["root_rule_id", "allow_empty_rule_ids", "optimized"]:
        if ag.get(field_name) != bg.get(field_name):
            issue(
                "grammar." + field_name, "different rule indexing/metadata; unresolved"
            )
    for i, (a, b) in enumerate(zip(arules, brules)):
        _check_budget()
        try:
            if len(a) != 9 or len(b) != 9:
                raise ValueError("unknown rule tuple layout")
            if a[0] != b[0]:
                notes.append(
                    {"path": f"rules[{i}].name", "kind": "nonexecuting_rule_name_diff"}
                )
            if a[3:] != b[3:]:
                difference(f"grammar.rules[{i}].metadata", "exact_metadata_diff")
            for name, ai, bi in [("body", a[1], b[1]), ("lookahead", a[2], b[2])]:
                if expr_a.get(ai) != expr_b.get(bi):
                    issue(
                        f"grammar.rules[{i}].{name}",
                        "expression forms differ; not automatically semantic mismatch",
                    )
        except Exception as error:
            issue(f"grammar.rules[{i}]", error)
    if ag.get("suffix_stop_infos") != bg.get("suffix_stop_infos"):
        difference("grammar.suffix_stop_infos", "metadata_diff_under_identity_rule_ids")
    # Walk every AST entry, including entries not selected as a rule body.
    expr_counts = []
    for side, arena in [("A", expr_a), ("B", expr_b)]:
        signatures = []
        for i in range(len(arena.g.get("grammar_expr_indptr", []))):
            try:
                signatures.append(_hash(arena.get(i)))
            except Exception as error:
                issue(f"{side}.expr[{i}]", error)
        expr_counts.append(Counter(signatures))
    dims["expressions"] = {
        "A_count": len(ag.get("grammar_expr_indptr", [])),
        "B_count": len(bg.get("grammar_expr_indptr", [])),
        "normalized_arena_multiset_equal": expr_counts[0] == expr_counts[1],
    }
    if expr_counts[0] != expr_counts[1]:
        issue(
            "grammar.expression_arena",
            "normalized arena differs; may be interning/lowering, "
            "not established language mismatch",
        )
    maps = {}
    fsm_rows = []
    for i in range(
        max(len(ag.get("per_rule_fsms", [])), len(bg.get("per_rule_fsms", [])))
    ):
        row = {"rule_id": i}
        fsm_rows.append(row)
        try:
            if i >= len(ag.get("per_rule_fsms", [])) or i >= len(
                bg.get("per_rule_fsms", [])
            ):
                row["status"] = "UNKNOWN"
                issue(
                    f"per_rule_fsms[{i}]",
                    "no counterpart under identity rule-ID mapping; "
                    "different lowering remains unresolved",
                )
                continue
            a = ag["per_rule_fsms"][i]
            b = bg["per_rule_fsms"][i]
            if a is None or b is None:
                row["status"] = "MATCH" if a is b else "UNKNOWN"
                if a is not b:
                    issue(f"per_rule_fsms[{i}]", "FSM existence differs")
                continue
            ga = _normalize_fsm(a[0][0], table)
            gb = _normalize_fsm(b[0][0], bytes(range(256)))
            mapping, mode = _find_state_mapping(
                ga, gb, a[0][1], b[0][1], a[0][2], b[0][2]
            )
            row.update(
                states_A=len(ga),
                states_B=len(gb),
                mapping=mode,
                status="MATCH" if mapping is not None else "UNKNOWN",
            )
            if mapping is None:
                issue(f"per_rule_fsms[{i}]", mode)
                if mode == "coloured_graph_diff":
                    difference(
                        f"per_rule_fsms[{i}]",
                        "normalized_FSM_graph_difference_not_runtime_counterexample",
                    )
            else:
                maps[i] = mapping
            if a[0][3] != b[0][3]:
                difference(f"per_rule_fsms[{i}].is_dfa", "flag_diff")
            if a[0][4:] != b[0][4:] or a[1:] != b[1:]:
                notes.append(
                    {
                        "path": f"per_rule_fsms[{i}].sizes",
                        "kind": "physical_size_metadata_diff",
                    }
                )
        except Exception as error:
            row["status"] = "UNKNOWN"
            issue(f"per_rule_fsms[{i}]", error)
    dims["per_rule_fsms"] = fsm_rows
    try:
        a = ag.get("complete_fsm")
        b = bg.get("complete_fsm")
        if a is None or b is None:
            dims["complete_fsm"] = {"status": "MATCH" if a is b else "UNKNOWN"}
            if a is not b:
                issue("complete_fsm", "existence differs")
        else:
            ga = _normalize_fsm(a, table)
            gb = _normalize_fsm(b, bytes(range(256)))
            if ga == gb:
                dims["complete_fsm"] = {"status": "MATCH", "mapping": "identity"}
            else:
                mapping, mode = _find_state_mapping(ga, gb, -1, -1, [], [])
                dims["complete_fsm"] = {
                    "status": "MATCH" if mapping is not None else "UNKNOWN",
                    "mapping": mode,
                }
                if mapping is None:
                    issue("complete_fsm", mode)
                    if mode == "coloured_graph_diff":
                        difference(
                            "complete_fsm",
                            "normalized_FSM_graph_difference_not_runtime_counterexample",
                        )
    except Exception as error:
        issue("complete_fsm", error)
    caches = []
    cache_stats = []
    for side, data, ti, arena in [("A", ad, at, expr_a), ("B", bd, bt, expr_b)]:
        normalized = {}
        stat = {
            "entries": len(data.get("adaptive_token_mask_cache", [])),
            "normalized_entries": 0,
            "uncertain_entries": 0,
            "uncertain_ID_total": 0,
            "store_types": dict(
                Counter(
                    str(x[1].get("store_type"))
                    for x in data.get("adaptive_token_mask_cache", [])
                )
            ),
        }
        for index, (key, value) in enumerate(data.get("adaptive_token_mask_cache", [])):
            _check_budget()
            try:
                if ti is None:
                    raise ValueError("TI unavailable")
                if len(key) != 10:
                    raise ValueError("unknown ParserState layout")
                rid, sequence, state = key[:3]
                tail = key[3:]
                if key[7] != 0:
                    raise ValueError(
                        "nonzero partial_codepoint state mapping unresolved"
                    )
                own_grammar = ag if side == "A" else bg
                if rid >= len(own_grammar.get("per_rule_fsms", [])):
                    raise ValueError("cache rule ID has no own serialized FSM slot")
                if (
                    rid >= 0
                    and state >= 0
                    and own_grammar["per_rule_fsms"][rid] is not None
                ):
                    if rid not in maps:
                        raise ValueError(
                            "cache state has no verified FSM correspondence"
                        )
                    if side == "A":
                        state = maps[rid][state]
                canonical = (rid, _hash(arena.get(sequence)), state, *tail)
                classes = _cache_id_partition(value, ti)
                if canonical in normalized:
                    raise ValueError("duplicate normalized cache key")
                normalized[canonical] = classes
                stat["normalized_entries"] += 1
                stat["uncertain_entries"] += bool(classes[2])
                stat["uncertain_ID_total"] += classes[2].bit_count()
            except Exception as error:
                issue(f"{side}.cache[{index}]", error)
        caches.append(normalized)
        cache_stats.append(stat)
    dims["adaptive_cache"] = {
        "A": cache_stats[0],
        "B": cache_stats[1],
        "keys_equal": set(caches[0]) == set(caches[1]),
        "compared_entries": 0,
        "different_entries": 0,
    }
    if set(caches[0]) != set(caches[1]):
        issue(
            "adaptive_cache.keys",
            "normalized keys differ or incomplete; cannot align every parser state",
        )
    for key in sorted(set(caches[0]) & set(caches[1])):
        dims["adaptive_cache"]["compared_entries"] += 1
        if caches[0][key] != caches[1][key]:
            dims["adaptive_cache"]["different_entries"] += 1
            difference(
                "adaptive_cache",
                "full_ID_classification_diff",
                rule_id=key[0],
                state_id=key[2],
                changes={
                    name: {"count": (a ^ b).bit_count(), "first_IDs": _first_ids(a ^ b)}
                    for name, a, b in zip(
                        ["accepted", "rejected", "uncertain"],
                        caches[0][key],
                        caches[1][key],
                    )
                    if a != b
                },
            )
    result["runtime_uncertain_path_present"] = bool(
        cache_stats[0]["uncertain_entries"] or cache_stats[1]["uncertain_entries"]
    )
    result["unknown_count"] = len(unknown)
    result["difference_count"] = len(diff)
    # Definite normalized field differences remain visible even if other
    # dimensions are unresolved. Neither result claims a runtime counterexample.
    result["status"] = (
        "COMPILED_PRODUCT_DIFF"
        if diff
        else ("INDETERMINATE" if unknown else "COMPILED_PRODUCT_MATCH")
    )
    result["all_serialized_dimensions_resolved"] = not unknown
    result["runtime_note"] = (
        "Runtime uncertain traversal, parser stacks, UTF-8 budgets, lazy/capture "
        "actions and all-prefix behavior require a separate proof or concrete "
        "runtime counterexample; finite replay alone does not promote this flag."
    )
    return result

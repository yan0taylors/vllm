"""Bounded semantic frontend for the opt-in 134-byte Scheme 3.1 profile.

This module only rewrites data operands. Native compilation remains required;
actual A/B product admission is an optional debug operation. A successful rewrite
is never a claim of complete runtime equivalence. The older profiles continue
to use their established frontend in ``scheme31_schema``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from .permutation import BytePermutation


class FrontendError(ValueError):
    """Fixed diagnostic reason only; never include schema text or mapping data."""


@dataclass
class RewriteBudget:
    """Bound input traversal and explicit character-set expansion per request.

    Limits apply to the whole constraint, including annotation data and nested
    tag schemas. References are retargeted, never expanded recursively.
    """

    max_depth: int = 64
    max_nodes: int = 100_000
    max_text_bytes: int = 1_048_576
    max_pattern_bytes: int = 65_536
    max_expanded_points: int = 131_072
    max_repeat: int = 100_000
    nodes: int = 0
    text_bytes: int = 0
    expanded_points: int = 0

    def visit(self, depth: int) -> None:
        self.nodes += 1
        if depth > self.max_depth or self.nodes > self.max_nodes:
            raise FrontendError("frontend resource limit")

    def text(self, value: object, *, pattern: bool = False) -> str:
        if not isinstance(value, str):
            raise FrontendError("string operand required")
        try:
            size = len(value.encode("utf-8", errors="strict"))
        except UnicodeError:
            raise FrontendError("non-scalar text") from None
        self.text_bytes += size
        if self.text_bytes > self.max_text_bytes or (
            pattern and size > self.max_pattern_bytes
        ):
            raise FrontendError("frontend text limit")
        if pattern and "\0" in value:
            raise FrontendError("NUL in grammar text")
        return value

    def expand(self, count: int) -> None:
        self.expanded_points += count
        if count < 0 or self.expanded_points > self.max_expanded_points:
            raise FrontendError("character class expansion limit")

    def validate_tree(self, value: object, depth: int = 0) -> None:
        self.visit(depth)
        if isinstance(value, str):
            self.text(value)
        elif isinstance(value, dict):
            for key, child in value.items():
                self.text(key)
                self.validate_tree(child, depth + 1)
        elif isinstance(value, list):
            for child in value:
                self.validate_tree(child, depth + 1)
        elif (
            value is None
            or type(value) in (bool, int)
            or type(value) is float
            and math.isfinite(value)
        ):
            return
        else:
            raise FrontendError("non-JSON operand")


def map_text(value: object, permutation: BytePermutation) -> str:
    """Map a scalar UTF-8 data operand; grammar punctuation is handled elsewhere."""
    if not isinstance(value, str):
        raise FrontendError("string operand required")
    try:
        return permutation.apply(value.encode("utf-8")).decode("utf-8")
    except UnicodeError:
        raise FrontendError("non-scalar mapped operand") from None


def load_json(value: object, budget: RewriteBudget) -> object:
    """Load JSON without duplicate keys or non-finite numbers; redact errors."""
    if isinstance(value, str):
        budget.text(value)

        def unique(pairs: list[tuple[str, object]]) -> dict:
            result = {}
            for key, child in pairs:
                if key in result:
                    raise FrontendError("duplicate JSON key")
                result[key] = child
            return result

        def nonfinite(_: str) -> None:
            raise FrontendError("non-finite JSON number")

        try:
            value = json.loads(
                value, object_pairs_hook=unique, parse_constant=nonfinite
            )
        except (json.JSONDecodeError, RecursionError, OverflowError):
            raise FrontendError("invalid constraint JSON") from None
    budget.validate_tree(value)
    return value


def rewrite_extended_constraint(
    request_type: str, spec: object, permutation: BytePermutation
) -> object:
    """Preserve the established request-value contract for all native entries.

    The caller validates the 134-byte profile first. JSON always returns a dict;
    structural-tag input preserves its string/dict representation. The engine
    adapter owns JSON_OBJECT canonicalization and native Lark/EBNF dispatch.
    """
    from .scheme31_extended_grammar import rewrite_grammar, rewrite_regex, rewrite_tag
    from .scheme31_extended_json import rewrite_json_schema

    budget = RewriteBudget()
    try:
        if request_type == "json":
            return rewrite_json_schema(load_json(spec, budget), permutation, budget)
        if request_type == "json_object":
            if spec is not True and spec != "":
                raise FrontendError("json_object requires an enabled flag")
            return True
        if request_type == "regex":
            return rewrite_regex(spec, permutation, budget, entry="native_regex")
        if request_type == "grammar":
            return rewrite_grammar(spec, permutation, budget)
        if request_type == "structural_tag":
            was_text = isinstance(spec, str)
            value = rewrite_tag(load_json(spec, budget), permutation, budget)
            return (
                json.dumps(value, ensure_ascii=False, allow_nan=False)
                if was_text
                else value
            )
        if request_type == "choice":
            budget.validate_tree(spec)
            if not isinstance(spec, list) or not spec:
                raise FrontendError("choice requires a nonempty string array")
            return [map_text(value, permutation) for value in spec]
        raise FrontendError("unsupported native request type")
    except (RecursionError, OverflowError):
        raise FrontendError("frontend resource limit") from None

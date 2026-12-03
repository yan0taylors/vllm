"""Semantic constraint rewriting for the restricted Scheme 3.1 frontend.

Only fields that describe output data are transformed. Control words such as
``type``/``string`` and numeric bounds stay unchanged. Regexes are parsed into
an AST, and character classes are mapped as complete sets, not by endpoints.

A successful rewrite is not an actual compiled-product equivalence proof.
Native compilation follows it; helper rules, trie behavior and cache masks
can additionally be checked by the optional A/B debug certificate path.
This module neither changes XGrammar nor repairs its behavior.
Unimplemented or known-to-be-ignored semantic features fail closed.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from .permutation import BytePermutation
from .scheme31_profiles import EXTENDED_POLICY, validate_restricted_mapping


class UnsupportedConstraint(ValueError):
    """Safe frontend rejection; messages never include input text or a table."""


_FORMATS = frozenset(
    {
        "email",
        "date",
        "time",
        "date-time",
        "duration",
        "ipv4",
        "ipv6",
        "hostname",
        "uuid",
        "uri",
        "uri-reference",
        "uri-template",
        "json-pointer",
        "relative-json-pointer",
    }
)
_TYPES = frozenset(
    {"object", "array", "string", "integer", "number", "boolean", "null"}
)
_NUMBER_KEYS = frozenset(
    {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}
)
_LENGTH_KEYS = frozenset({"minLength", "maxLength", "minItems", "maxItems"})
_KEYS = (
    frozenset(
        {
            "type",
            "const",
            "enum",
            "properties",
            "required",
            "additionalProperties",
            "items",
            "prefixItems",
            "pattern",
            "format",
            "anyOf",
        }
    )
    | _NUMBER_KEYS
    | _LENGTH_KEYS
)
_MAX_DEPTH = 64
_MAX_NODES = 100_000
_MAX_REGEX_BYTES = 65_536
_MAX_REPEAT = 100_000


def _fail(reason: str) -> UnsupportedConstraint:
    return UnsupportedConstraint("scheme31 constraint rejected: " + reason)


class _Budget:
    """Bound recursion and total work; exhaustion never becomes a partial pass."""

    def __init__(self) -> None:
        self.nodes = 0

    def visit(self, depth: int) -> None:
        self.nodes += 1
        if depth > _MAX_DEPTH or self.nodes > _MAX_NODES:
            raise _fail("frontend resource limit")


def _map_text(text: str, permutation: BytePermutation) -> str:
    if not isinstance(text, str):
        raise _fail("string required")
    try:
        return permutation.apply(text.encode("utf-8", errors="strict")).decode(
            "utf-8", errors="strict"
        )
    except UnicodeError:
        raise _fail("non-scalar text") from None


def _map_json_value(
    value: object, permutation: BytePermutation, budget: _Budget, depth: int
) -> object:
    """Map nested enum/const data, including object keys, without stringifying it.

    Mapping a serialized JSON document directly would also alter schema syntax.
    Conversely, restoring only parsed JSON strings misses escaped output bytes.
    The client must restore emitted bytes before parsing the returned JSON.
    """
    budget.visit(depth)
    if isinstance(value, str):
        return _map_text(value, permutation)
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, list):
        return [_map_json_value(item, permutation, budget, depth + 1) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            mapped_key = _map_text(key, permutation)
            if mapped_key in result:
                raise _fail("duplicate transformed data key")
            result[mapped_key] = _map_json_value(item, permutation, budget, depth + 1)
        return result
    raise _fail("non-JSON value")


@dataclass(frozen=True, slots=True)
class _RegexNode:
    kind: str
    value: object = None
    children: tuple[_RegexNode, ...] = ()


class _RegexParser:
    """Parse the deliberate native-compatible subset, with no recovery rules.

    Unicode literals are supported; Unicode classes/ranges, dot, whitespace
    shorthand (native includes NBSP), flags and lookarounds are rejected. ASCII
    negated classes remain native negated classes, so a native Unicode helper
    can still cause the later certificate to reject the result.
    """

    def __init__(self, pattern: str) -> None:
        if not isinstance(pattern, str):
            raise _fail("regex must be a string")
        try:
            raw = pattern.encode("utf-8")
        except UnicodeError:
            raise _fail("non-scalar regex") from None
        if b"\0" in raw or len(raw) > _MAX_REGEX_BYTES:
            raise _fail("NUL or oversized regex")
        self.pattern = pattern
        self.position = 0
        self.budget = _Budget()

    def parse(self) -> _RegexNode:
        # XGrammar ignores anchors. We accept only the conventional outside
        # anchors, avoiding its warning-and-ignore treatment of middle anchors.
        leading = self.pattern.startswith("^")
        if leading:
            self.pattern = self.pattern[1:]
        trailing = False
        if self.pattern.endswith("$"):
            slashes = 0
            index = len(self.pattern) - 2
            while index >= 0 and self.pattern[index] == "\\":
                slashes += 1
                index -= 1
            trailing = slashes % 2 == 0
            if trailing:
                self.pattern = self.pattern[:-1]
        root = self._alternate(0)
        if self.position != len(self.pattern):
            raise _fail("unmatched regex delimiter")
        return _RegexNode("anchors", (leading, trailing), (root,))

    def _peek(self) -> str:
        return self.pattern[self.position : self.position + 1]

    def _alternate(self, depth: int) -> _RegexNode:
        self.budget.visit(depth)
        branches = [self._concat(depth + 1)]
        while self._peek() == "|":
            self.position += 1
            branches.append(self._concat(depth + 1))
        return _RegexNode("alternate", children=tuple(branches))

    def _concat(self, depth: int) -> _RegexNode:
        self.budget.visit(depth)
        terms = []
        while self._peek() and self._peek() not in "|)":
            term = self._atom(depth + 1)
            if self._peek() and self._peek() in "*+?{":
                term = _RegexNode("repeat", self._quantifier(), (term,))
            terms.append(term)
        return _RegexNode("concat", children=tuple(terms))

    def _atom(self, depth: int) -> _RegexNode:
        self.budget.visit(depth)
        char = self._peek()
        self.position += 1
        if char == "(":
            if self._peek() == "?":
                if self.pattern[self.position : self.position + 2] != "?:":
                    raise _fail("regex modifiers and lookarounds unsupported")
                self.position += 2
            child = self._alternate(depth + 1)
            if self._peek() != ")":
                raise _fail("unclosed regex group")
            self.position += 1
            return _RegexNode("group", children=(child,))
        if char == "[":
            return self._character_class()
        if char == "\\":
            return self._escape()
        if char in ".^$*+?{}]":
            raise _fail("unsupported or misplaced regex operator")
        return _RegexNode("literal", char)

    def _escape(self) -> _RegexNode:
        char = self._peek()
        self.position += 1
        if not char:
            raise _fail("unfinished regex escape")
        if char in "dDwW":
            members = set(range(ord("0"), ord("9") + 1))
            if char.lower() == "w":
                members |= set(range(ord("a"), ord("z") + 1))
                members |= set(range(ord("A"), ord("Z") + 1)) | {ord("_")}
            return _RegexNode("class", (frozenset(members), char.isupper()))
        controls = {"n": "\n", "r": "\r", "t": "\t", "f": "\f", "v": "\v"}
        if char in controls:
            return _RegexNode("literal", controls[char])
        if char in r"^$.*+?\()[]{}|/-":
            return _RegexNode("literal", char)
        if char in "xu":
            width = 2 if char == "x" else 4
            if char == "u" and self._peek() == "{":
                self.position += 1
                stop = self.pattern.find("}", self.position)
                if stop < 0 or not 1 <= stop - self.position <= 6:
                    raise _fail("invalid Unicode regex escape")
                digits = self.pattern[self.position : stop]
                self.position = stop + 1
            else:
                digits = self.pattern[self.position : self.position + width]
                self.position += width
                if len(digits) != width:
                    raise _fail("unfinished numeric regex escape")
            if not digits or any(
                item not in "0123456789abcdefABCDEF" for item in digits
            ):
                raise _fail("invalid numeric regex escape")
            point = int(digits, 16)
            if point > 0x10FFFF or 0xD800 <= point <= 0xDFFF:
                raise _fail("non-scalar regex escape")
            return _RegexNode("literal", chr(point))
        raise _fail("unsupported regex escape")

    def _class_atom(self) -> set[int]:
        char = self._peek()
        if not char or char == "]":
            raise _fail("missing regex class member")
        self.position += 1
        node = self._escape() if char == "\\" else _RegexNode("literal", char)
        if node.kind == "class":
            members, negate = node.value
            if negate:
                raise _fail("complement shorthand inside class unsupported")
            return set(members)
        if ord(node.value) >= 128:
            raise _fail("Unicode regex classes and ranges unsupported")
        return {ord(node.value)}

    def _character_class(self) -> _RegexNode:
        negate = self._peek() == "^"
        if negate:
            self.position += 1
        members: set[int] = set()
        while self._peek() and self._peek() != "]":
            start = self._class_atom()
            if (
                self._peek() == "-"
                and self.pattern[self.position + 1 : self.position + 2] != "]"
            ):
                self.position += 1
                end = self._class_atom()
                if len(start) != 1 or len(end) != 1 or min(start) > min(end):
                    raise _fail("invalid ASCII regex range")
                members.update(range(min(start), min(end) + 1))
            else:
                members.update(start)
        if self._peek() != "]" or not members:
            raise _fail("empty or unclosed regex class")
        self.position += 1
        return _RegexNode("class", (frozenset(members), negate))

    def _quantifier(self) -> str:
        operator = self._peek()
        self.position += 1
        if operator == "{":
            end = self.pattern.find("}", self.position)
            if end < 0:
                raise _fail("unclosed repetition")
            parts = self.pattern[self.position : end].split(",")
            if (
                len(parts) not in (1, 2)
                or not parts[0]
                or any(
                    item and (not item.isascii() or not item.isdigit())
                    for item in parts
                )
            ):
                raise _fail("invalid repetition")
            if any(len(item) > 6 for item in parts):
                raise _fail("repetition resource limit")
            minimum = int(parts[0])
            maximum = (
                minimum if len(parts) == 1 else (int(parts[1]) if parts[1] else None)
            )
            if minimum > _MAX_REPEAT or (
                maximum is not None and (maximum < minimum or maximum > _MAX_REPEAT)
            ):
                raise _fail("invalid or oversized repetition")
            operator = "{" + ",".join(parts) + "}"
            self.position = end + 1
        # Greedy/lazy choice has no language effect in the native grammar. Keep
        # the spelling so the transformed request follows the same parser path.
        if self._peek() == "?":
            operator += "?"
            self.position += 1
        if self._peek() and self._peek() in "*+?{":
            raise _fail("consecutive repetition operators")
        return operator


def _render_regex(node: _RegexNode, permutation: BytePermutation) -> str:
    if node.kind == "literal":
        mapped = _map_text(node.value, permutation)
        # Hex spelling prevents a mapped 'g' -> '*' from becoming a quantifier.
        return f"\\x{ord(mapped):02x}" if ord(mapped) < 128 else mapped
    if node.kind == "class":
        members, negate = node.value
        mapped = sorted(permutation.table[member] for member in members)
        return (
            "["
            + ("^" if negate else "")
            + "".join(f"\\x{value:02x}" for value in mapped)
            + "]"
        )
    if node.kind == "concat":
        return "".join(_render_regex(child, permutation) for child in node.children)
    if node.kind == "alternate":
        return "|".join(_render_regex(child, permutation) for child in node.children)
    if node.kind == "group":
        return "(?:" + _render_regex(node.children[0], permutation) + ")"
    if node.kind == "repeat":
        return _render_regex(node.children[0], permutation) + node.value
    if node.kind == "anchors":
        before, after = node.value
        return (
            ("^" if before else "")
            + _render_regex(node.children[0], permutation)
            + ("$" if after else "")
        )
    raise RuntimeError("unknown regex node")


def _rewrite_regex(pattern: object, permutation: BytePermutation) -> str:
    return _render_regex(_RegexParser(pattern).parse(), permutation)


def _matches_type(value: object, kind: str) -> bool:
    if kind == "null":
        return value is None
    if kind == "boolean":
        return type(value) is bool
    if kind == "integer":
        return _finite_number(value) and int(value) == value
    if kind == "number":
        return _finite_number(value)
    return isinstance(value, {"string": str, "array": list, "object": dict}[kind])


def _finite_number(value: object) -> bool:
    # Do not pass a large Python integer to math.isfinite: its implicit float
    # conversion can overflow before the native numeric range gate runs.
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _rewrite_schema(
    schema: object,
    permutation: BytePermutation,
    policy: str,
    budget: _Budget,
    depth: int,
) -> dict:
    budget.visit(depth)
    if not isinstance(schema, dict) or any(not isinstance(key, str) for key in schema):
        raise _fail("schema must be an object")
    if not set(schema) <= _KEYS:
        # Includes refs, annotations, native ignored keywords, XML, unknown
        # extension words and oneOf/allOf fallback paths. Never silently drop.
        raise _fail("unsupported schema keyword")
    kind = schema.get("type")
    if kind is not None and (not isinstance(kind, str) or kind not in _TYPES):
        raise _fail("unsupported schema type")
    constants = [key for key in ("const", "enum") if key in schema]
    if constants:
        if len(constants) != 1 or not set(schema) <= {"type", constants[0]}:
            raise _fail("constant precedence would ignore another constraint")
        values = schema["enum"] if "enum" in schema else [schema["const"]]
        if not isinstance(values, list) or not values:
            raise _fail("enum must be a nonempty array")
        if kind is not None and any(not _matches_type(value, kind) for value in values):
            raise _fail("constant type mismatch")
    elif "anyOf" in schema:
        if (
            set(schema) != {"anyOf"}
            or not isinstance(schema["anyOf"], list)
            or not schema["anyOf"]
        ):
            raise _fail("unsupported anyOf combination")
    elif kind is None:
        # An empty schema is native unconstrained JSON, but its general recursive
        # helpers are outside this frontend's explicit structured subset.
        raise _fail("explicit schema type required")

    object_keys = {"properties", "required", "additionalProperties"}
    array_keys = {"items", "prefixItems", "minItems", "maxItems"}
    string_keys = {"pattern", "format", "minLength", "maxLength"}
    for expected, keys in (
        ("object", object_keys),
        ("array", array_keys),
        ("string", string_keys),
    ):
        if set(schema) & keys and kind != expected:
            raise _fail("schema keyword type mismatch")
    if set(schema) & _NUMBER_KEYS and kind not in {"number", "integer"}:
        raise _fail("numeric keyword type mismatch")
    if "pattern" in schema and "format" in schema:
        raise _fail("pattern and format precedence unsupported")
    if set(schema) & {"pattern", "format"} and set(schema) & {"minLength", "maxLength"}:
        raise _fail("native pattern or format ignores length")
    for low, high in (("minLength", "maxLength"), ("minItems", "maxItems")):
        for key in (low, high):
            if key in schema and (type(schema[key]) is not int or schema[key] < 0):
                raise _fail("invalid nonnegative count")
        if low in schema and high in schema and schema[low] > schema[high]:
            raise _fail("inconsistent count bounds")
    if "properties" in schema and not isinstance(schema["properties"], dict):
        raise _fail("properties must be an object")
    if "required" in schema:
        required = schema["required"]
        if not isinstance(required, list) or any(
            not isinstance(name, str) for name in required
        ):
            raise _fail("required must be string names")
        if len(set(required)) != len(required) or not set(required) <= set(
            schema.get("properties", {})
        ):
            raise _fail("required must reference distinct declared properties")

    result = {}
    for key, value in schema.items():
        if key == "type":
            result[key] = value
        elif key in {"const", "enum"}:
            result[key] = _map_json_value(value, permutation, budget, depth + 1)
        elif key == "properties":
            result[key] = {
                _map_text(name, permutation): _rewrite_schema(
                    item, permutation, policy, budget, depth + 1
                )
                for name, item in value.items()
            }
        elif key == "required":
            result[key] = [_map_text(name, permutation) for name in value]
        elif key in {"items", "additionalProperties"}:
            result[key] = (
                value
                if type(value) is bool
                else _rewrite_schema(value, permutation, policy, budget, depth + 1)
            )
        elif key in {"prefixItems", "anyOf"}:
            if not isinstance(value, list):
                raise _fail("schema alternatives must be an array")
            result[key] = [
                _rewrite_schema(item, permutation, policy, budget, depth + 1)
                for item in value
            ]
        elif key == "pattern":
            result[key] = _rewrite_regex(value, permutation)
        elif key == "format":
            if (
                not policy.startswith("jf_")
                or not isinstance(value, str)
                or value not in _FORMATS
            ):
                raise _fail("unsupported format and policy combination")
            result[key] = value
        elif key in _NUMBER_KEYS:
            if not _finite_number(value) or (key == "multipleOf" and value <= 0):
                raise _fail("invalid numeric bound")
            result[key] = value
        elif key in _LENGTH_KEYS:
            result[key] = value
        else:
            raise RuntimeError("unhandled supported schema keyword")
    return result


def _load_schema(text: str) -> dict:
    def unique(pairs: list[tuple[str, object]]) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise _fail("duplicate schema key")
            result[key] = value
        return result

    def bad_constant(value: str) -> None:
        raise _fail("non-JSON number")

    try:
        return json.loads(text, object_pairs_hook=unique, parse_constant=bad_constant)
    except (json.JSONDecodeError, RecursionError):
        raise _fail("invalid schema JSON") from None


def rewrite_constraint(
    request_type: str, spec: object, permutation: BytePermutation, *, policy: str
) -> object:
    """Return the native request value for a JSON/regex/choice supported subset.

    ``json`` accepts an object or JSON-encoded object and returns a new dict;
    ``regex`` returns a regex string; ``choice`` returns a new string list.
    Input objects are not mutated. No native compile/cache/Matcher is invoked.
    """
    validate_restricted_mapping(permutation, policy)
    if policy == EXTENDED_POLICY:
        # Keep old profiles' admission and error behavior unchanged. The new
        # semantic frontend is opt-in. Successful rewriting does not itself
        # claim the independent native A/B product check, now optional debug.
        from .scheme31_frontend import FrontendError, rewrite_extended_constraint

        try:
            return rewrite_extended_constraint(request_type, spec, permutation)
        except FrontendError as error:
            raise _fail(str(error)) from None
    if request_type == "regex":
        return _rewrite_regex(spec, permutation)
    if request_type == "json":
        schema = _load_schema(spec) if isinstance(spec, str) else spec
        return _rewrite_schema(schema, permutation, policy, _Budget(), 0)
    if request_type == "choice":
        if not isinstance(spec, list) or not spec or len(spec) > _MAX_NODES:
            raise _fail("choice must be a bounded nonempty string array")
        return [_map_text(value, permutation) for value in spec]
    raise _fail("unsupported native request type")

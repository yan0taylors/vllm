"""JSON Schema data-operand rewriting without changing schema composition.

Control keywords, annotations and definition symbols retain their original
spelling. Property names and const/enum values are output data. Local refs are
retargeted through the original schema-location map, without inlining them.
This keeps recursive schemas finite and preserves the original native A path.
"""

from __future__ import annotations

import copy

from .permutation import BytePermutation
from .scheme31_frontend import FrontendError, RewriteBudget, map_text

_ANNOTATIONS = frozenset(
    {
        "title",
        "description",
        "$comment",
        "default",
        "examples",
        "deprecated",
        "readOnly",
        "writeOnly",
        "contentMediaType",
        "contentEncoding",
    }
)
_CONTROLS = frozenset(
    {
        "type",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "uniqueItems",
        "minContains",
        "maxContains",
        "minProperties",
        "maxProperties",
        "$schema",
        "$id",
        "id",
        "$anchor",
    }
)
_SCHEMA_VALUES = frozenset(
    {
        "additionalProperties",
        "unevaluatedProperties",
        "propertyNames",
        "items",
        "additionalItems",
        "unevaluatedItems",
        "contains",
        "not",
        "if",
        "then",
        "else",
    }
)
_SCHEMA_ARRAYS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
_SYMBOL_MAPS = frozenset({"$defs", "definitions"})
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
    {"object", "array", "string", "number", "integer", "boolean", "null"}
)
_COUNTS = frozenset(
    {
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "minProperties",
        "maxProperties",
        "minContains",
        "maxContains",
    }
)


def _validate_shape(node: dict) -> None:
    """Reject known native ignored combinations instead of inventing semantics.

    These checks mirror the pinned vLLM XGrammar feature exclusions that affect
    the requested semantic operators. Native compilation remains the final
    authority on the complete grammar; this is not a replacement JSON validator.
    """
    kind = node.get("type")
    if kind is None:
        kinds = set()
    elif isinstance(kind, str):
        kinds = {kind}
    elif isinstance(kind, list) and kind and all(isinstance(v, str) for v in kind):
        kinds = set(kind)
    else:
        raise FrontendError("invalid schema type")
    if not kinds <= _TYPES:
        raise FrontendError("unknown schema type")
    for key in _COUNTS & node.keys():
        if type(node[key]) is not int or not 0 <= node[key] <= 100_000:
            raise FrontendError("invalid or oversized schema count")
    for low, high in (
        ("minLength", "maxLength"),
        ("minItems", "maxItems"),
        ("minProperties", "maxProperties"),
        ("minContains", "maxContains"),
    ):
        if low in node and high in node and node[low] > node[high]:
            raise FrontendError("inconsistent schema count bounds")
    if kinds & {"number", "integer"} and "multipleOf" in node:
        raise FrontendError("native numeric multipleOf unsupported")
    if "array" in kinds and node.keys() & {
        "uniqueItems",
        "contains",
        "minContains",
        "maxContains",
    }:
        raise FrontendError("native array semantic combination unsupported")
    if (
        "string" in kinds
        and node.keys() & {"pattern", "format"}
        and node.keys() & {"minLength", "maxLength"}
    ):
        raise FrontendError("native string pattern or format length unsupported")
    if "pattern" in node and "format" in node:
        raise FrontendError("pattern and format precedence unsupported")
    if "object" in kinds:
        if "propertyNames" in node:
            names = node["propertyNames"]
            if (
                isinstance(names, dict)
                and names.keys() & {"pattern", "format"}
                and names.keys() & {"minLength", "maxLength"}
            ):
                raise FrontendError(
                    "native property name length combination unsupported"
                )
            if (
                node.keys() & {"properties", "patternProperties"}
                or node.get("unevaluatedProperties", True) is not True
            ):
                raise FrontendError("native property name combination unsupported")
        patterns = node.get("patternProperties")
        if isinstance(patterns, dict) and (len(patterns) > 1 or "properties" in node):
            raise FrontendError("native pattern property combination unsupported")
    if isinstance(node.get("allOf"), list) and len(node["allOf"]) >= 2:
        raise FrontendError("native multi-branch allOf unsupported")


def rewrite_json_schema(
    schema: object, permutation: BytePermutation, budget: RewriteBudget
) -> dict:
    """Map JSON data fields while preserving all retained keyword structure.

    This frontend deliberately does not turn oneOf into anyOf or constant forms
    into enums. Annotation values remain opaque metadata; callers must not
    mistake this behavior for annotation confidentiality.
    """
    from .scheme31_extended_grammar import rewrite_regex

    if not isinstance(schema, dict):
        raise FrontendError("root schema must be an object")
    locations: dict[tuple, tuple] = {}
    references: list[tuple[tuple, str]] = []
    nested_resources: list[tuple] = []

    def names(value: object) -> list[str]:
        if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
            raise FrontendError("property names require a string array")
        return [map_text(v, permutation) for v in value]

    def data(value: object, depth: int) -> object:
        budget.visit(depth)
        if isinstance(value, str):
            return map_text(value, permutation)
        if isinstance(value, list):
            return [data(v, depth + 1) for v in value]
        if isinstance(value, dict):
            return {
                map_text(k, permutation): data(v, depth + 1) for k, v in value.items()
            }
        return copy.deepcopy(value)

    def walk(node: object, old_path: tuple, new_path: tuple, depth: int) -> object:
        budget.visit(depth)
        locations[old_path] = new_path
        if type(node) is bool:
            return node
        if not isinstance(node, dict):
            raise FrontendError("subschema must be an object or boolean")
        _validate_shape(node)
        output = {}
        for key, value in node.items():
            old_child, new_child = old_path + (key,), new_path + (key,)
            if key in _ANNOTATIONS or key in _CONTROLS:
                output[key] = copy.deepcopy(value)
                if key in {"$id", "id"} and old_path:
                    nested_resources.append(old_path)
            elif key in {"const", "enum"}:
                if key == "enum" and (not isinstance(value, list) or not value):
                    raise FrontendError("enum requires a nonempty array")
                output[key] = data(value, depth + 1)
            elif key == "required":
                output[key] = names(value)
            elif (
                key in {"properties", "patternProperties", "dependentSchemas"}
                or key in _SYMBOL_MAPS
            ):
                if not isinstance(value, dict):
                    raise FrontendError("schema mapping field must be an object")
                children = {}
                for name, target in value.items():
                    mapped = (
                        name
                        if key in _SYMBOL_MAPS
                        else rewrite_regex(
                            name, permutation, budget, entry="regex_macro"
                        )
                        if key == "patternProperties"
                        else map_text(name, permutation)
                    )
                    if mapped in children:
                        raise FrontendError("transformed schema key collision")
                    children[mapped] = walk(
                        target, old_child + (name,), new_child + (mapped,), depth + 1
                    )
                output[key] = children
            elif key == "dependentRequired":
                if not isinstance(value, dict):
                    raise FrontendError("dependentRequired must be an object")
                output[key] = {
                    map_text(name, permutation): names(items)
                    for name, items in value.items()
                }
            elif key == "dependencies":
                if not isinstance(value, dict):
                    raise FrontendError("dependencies must be an object")
                output[key] = {}
                for name, target in value.items():
                    mapped = map_text(name, permutation)
                    output[key][mapped] = (
                        names(target)
                        if isinstance(target, list)
                        else walk(
                            target,
                            old_child + (name,),
                            new_child + (mapped,),
                            depth + 1,
                        )
                    )
            elif key in _SCHEMA_VALUES:
                if key == "items" and isinstance(value, list):
                    output[key] = [
                        walk(v, old_child + (i,), new_child + (i,), depth + 1)
                        for i, v in enumerate(value)
                    ]
                else:
                    output[key] = walk(value, old_child, new_child, depth + 1)
            elif key in _SCHEMA_ARRAYS:
                if not isinstance(value, list) or not value:
                    raise FrontendError("schema composition requires a nonempty array")
                output[key] = [
                    walk(v, old_child + (i,), new_child + (i,), depth + 1)
                    for i, v in enumerate(value)
                ]
            elif key == "pattern":
                # JSON pattern is compiled through the native Regex FSM path;
                # its \s differs from the standalone regex frontend's \s.
                output[key] = rewrite_regex(
                    value, permutation, budget, entry="regex_macro"
                )
            elif key == "format":
                if not isinstance(value, str) or value not in _FORMATS:
                    raise FrontendError("unknown implicit format language")
                output[key] = value
            elif key == "$ref":
                if not isinstance(value, str):
                    raise FrontendError("reference must be a string")
                output[key] = value
                references.append((new_child, value))
            elif key in {
                "$dynamicRef",
                "$recursiveRef",
                "$dynamicAnchor",
                "$recursiveAnchor",
            }:
                raise FrontendError("dynamic references unsupported")
            else:
                raise FrontendError("unknown schema keyword semantics")
        return output

    result = walk(schema, (), (), 0)
    if references and nested_resources:
        raise FrontendError("nested resource reference resolution unsupported")

    def retarget(reference: str) -> str:
        if reference == "#":
            return "#"
        if not reference.startswith("#/"):
            raise FrontendError("external or anchor reference unsupported")
        # XGrammar 0.2.8 resolves raw '/' object keys; it does not decode URI
        # percent escapes or JSON-Pointer ~0/~1, nor traverse array positions.
        # Declining these forms is safer than silently using standard semantics
        # that the actual pinned native implementation does not implement.
        fragment = reference[2:]
        if "%" in fragment or "~" in fragment:
            raise FrontendError("escaped native reference unsupported")
        path = tuple(fragment.split("/"))
        cursor = schema
        for part in path:
            if not part or not isinstance(cursor, dict) or part not in cursor:
                raise FrontendError("unresolved native reference")
            cursor = cursor[part]
        mapped = locations.get(path)
        if mapped is None or any(
            not isinstance(p, str) or any(c in p for c in "/~%") for p in mapped
        ):
            raise FrontendError("reference target mapping unsupported")
        return "#/" + "/".join(mapped)

    for path, reference in references:
        cursor = result
        for component in path[:-1]:
            cursor = cursor[component]
        cursor[path[-1]] = retarget(reference)
    return result

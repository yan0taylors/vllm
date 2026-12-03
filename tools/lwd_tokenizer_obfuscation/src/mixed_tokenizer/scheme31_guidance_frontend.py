"""Experimental semantic rewriting for the pinned llguidance 1.7.6 frontend.

This module deliberately has no proof-range admission list. Pinned native
Unicode tables resolve character classes/case folding before byte mapping;
the URI format adapter preserves its implicit fixed literal. Native compilation
still diagnoses unsupported syntax. Successful rewriting alone is NOT a
certificate of token-mask equivalence for arbitrary grammar combinations.
"""

from __future__ import annotations

import copy
import json
import re
from urllib.parse import unquote

from .scheme31_extended_grammar import (
    _map_codepoint,
    _parse_escape,
    _read_quoted_string,
    _render_character_class,
    _render_literal,
)
from .scheme31_frontend import FrontendError, RewriteBudget, load_json, map_text
from .scheme31_profiles import EXTENDED_POLICY, validate_restricted_mapping


def _escaped(source, at, permutation, *, json_pattern=False):
    """Map literals, retaining native property/assertion syntax verbatim.

    llguidance converts JSON-pattern d/w classes to ASCII. Standalone regex and
    Lark regex use Rust Unicode classes, which are not the XGrammar classes.
    Keeping those predicates is intentional for exploratory A/B coverage; their
    invariance is not presumed. The development report lists actual failures.
    """
    match = re.match(r"\\[pP](?:\{[^}]*\}|.)", source[at:])
    if match:
        return match.group(), at + len(match.group())
    if at + 1 >= len(source):
        return source[at:], len(source)
    op = source[at + 1]
    if op in "dDwWsS":
        if json_pattern and op in "dDwW":
            points, negative, end = _parse_escape(source, at, entry="regex_macro")
            return _render_character_class(
                (_map_codepoint(x, permutation) for x in points), negated=negative
            ), end
        return source[at : at + 2], at + 2
    if op in "bBAZzG123456789kK":
        return source[at : at + 2], at + 2
    try:
        points, negative, end = _parse_escape(source, at, entry="regex_macro")
    except FrontendError:
        # Leave unknown native escapes for native syntax/semantic validation;
        # do not block a request merely because it has not been proved.
        return source[at : at + 2], at + 2
    mapped = [_map_codepoint(x, permutation) for x in points]
    return (
        _render_character_class(mapped, negated=negative)
        if len(mapped) != 1 or negative
        else _render_literal(mapped[0])
    ), end


def _rewrite_guidance_regex_fallback(
    source, permutation, budget, *, json_pattern=False
):
    """Rewrite literal sets, never map just the endpoints of a range.

    Native operators, inline flags and names remain native. JSON pattern d/w
    are expanded explicitly while Unicode properties are retained for probes.
    """
    source = budget.text(source, pattern=True)
    out = []
    at = 0

    def class_unit(index):
        if source[index] == "\\":
            try:
                points, negative, end = _parse_escape(
                    source, index, entry="regex_macro"
                )
                if (
                    source[index + 1] not in "dDwWsS"
                    and not negative
                    and len(points) == 1
                ):
                    return next(iter(points)), end
            except FrontendError:
                pass
            return None, index
        if source[index] in "[]":
            return None, index
        return ord(source[index]), index + 1

    class_depth = 0
    while at < len(source):
        budget.visit(0)
        char = source[at]
        if char == "\\" and not class_depth:
            part, at = _escaped(source, at, permutation, json_pattern=json_pattern)
            out.append(part)
            continue
        if char == "[":
            class_depth += 1
            out.append(char)
            at += 1
            if at < len(source) and source[at] == "^":
                out.append("^")
                at += 1
            continue
        if char == "]" and class_depth:
            class_depth -= 1
            out.append(char)
            at += 1
            continue
        if class_depth:
            # Preserve native class intersection/subtraction/symmetric-difference.
            if source[at : at + 2] in {"&&", "--", "~~"}:
                out.append(source[at : at + 2])
                at += 2
                continue
            low, end = class_unit(at)
            if (
                low is not None
                and end < len(source)
                and source[end] == "-"
                and end + 1 < len(source)
                and source[end + 1] != "]"
            ):
                high, upper_end = class_unit(end + 1)
                if high is not None and high >= low:
                    budget.expand(high - low + 1)
                    rendered = _render_character_class(
                        (_map_codepoint(cp, permutation) for cp in range(low, high + 1))
                    )
                    out.append(rendered[1:-1])
                    at = upper_end
                    continue
            if char == "\\":
                part, at = _escaped(source, at, permutation, json_pattern=json_pattern)
                out.append(part)
            else:
                out.append(_render_literal(_map_codepoint(ord(char), permutation)))
                at += 1
            continue
        if source.startswith("(?", at):
            group = re.match(
                r"\(\?(?:P?<[^>]*>|[imsUux-]+:|[imsUux-]+\)|[:=!]|<[=!])", source[at:]
            )
            if group:
                out.append(group.group())
                at += len(group.group())
                continue
        if char == "{":
            repeat = re.match(r"\{[0-9]*(?:,[0-9]*)?\}", source[at:])
            if repeat:
                out.append(repeat.group())
                at += len(repeat.group())
                continue
        if char in "().|*+?^$":
            out.append(char)
        else:
            out.append(_render_literal(_map_codepoint(ord(char), permutation)))
        at += 1
    result = "".join(out)
    budget.text(result)
    return result


def rewrite_guidance_regex(
    source, permutation, budget, *, json_pattern=False, native_lark=False
):
    """Resolve pinned Rust character sets before applying the byte permutation.

    Unknown native syntax still reaches the existing forwarding path so native
    compilation remains the acceptance authority; this is not a proof gate.
    """
    from .scheme31_guidance_unicode import NativeSyntaxFallback, rewrite_unicode_regex

    source = budget.text(source, pattern=True)
    try:
        result = rewrite_unicode_regex(
            source, permutation, json_pattern=json_pattern, native_lark=native_lark
        )
    except NativeSyntaxFallback as error:
        if error.preserve_original:
            return source
        return _rewrite_guidance_regex_fallback(
            source, permutation, budget, json_pattern=json_pattern
        )
    budget.text(result)
    return result


def rewrite_guidance_json(schema, permutation, budget):
    """Map output-data operands without XGrammar-specific feature exclusions.

    allOf, multipleOf and pattern/length combinations reach Guidance unchanged
    in structure. Unknown keywords remain intact and are accepted or diagnosed
    by Guidance, including its explicit lenient mode. No unknown schema metadata
    is claimed confidential. Local references follow renamed property paths.
    """
    locations = {}
    refs = []
    schema_values = {
        "items",
        "additionalItems",
        "additionalProperties",
        "unevaluatedProperties",
        "unevaluatedItems",
        "propertyNames",
        "contains",
        "not",
        "if",
        "then",
        "else",
        "contentSchema",
    }
    schema_arrays = {"allOf", "anyOf", "oneOf", "prefixItems"}
    schema_maps = {
        "properties",
        "patternProperties",
        "$defs",
        "definitions",
        "dependentSchemas",
    }

    def data(node):
        if isinstance(node, str):
            return map_text(node, permutation)
        if isinstance(node, list):
            return [data(item) for item in node]
        if isinstance(node, dict):
            return {
                map_text(key, permutation): data(value) for key, value in node.items()
            }
        return copy.deepcopy(node)

    def walk(node, old=(), new=(), depth=0):
        budget.visit(depth)
        locations[old] = new
        if not isinstance(node, dict):
            return copy.deepcopy(node)
        result = {}
        for key, value in node.items():
            old_child, new_child = old + (key,), new + (key,)
            if key in {"const", "enum"}:
                result[key] = data(value)
            elif key == "required" and isinstance(value, list):
                result[key] = [map_text(name, permutation) for name in value]
            elif key == "pattern" and isinstance(value, str):
                result[key] = rewrite_guidance_regex(
                    value, permutation, budget, json_pattern=True
                )
            elif key in schema_maps and isinstance(value, dict):
                children = {}
                for name, target in value.items():
                    mapped = (
                        name
                        if key in {"$defs", "definitions"}
                        else (
                            rewrite_guidance_regex(
                                name, permutation, budget, json_pattern=True
                            )
                            if key == "patternProperties"
                            else map_text(name, permutation)
                        )
                    )
                    children[mapped] = walk(
                        target, old_child + (name,), new_child + (mapped,), depth + 1
                    )
                result[key] = children
            elif key in {"dependentRequired", "dependencies"} and isinstance(
                value, dict
            ):
                result[key] = {}
                for name, target in value.items():
                    mapped = map_text(name, permutation)
                    result[key][mapped] = (
                        [map_text(name, permutation) for name in target]
                        if isinstance(target, list)
                        else walk(
                            target,
                            old_child + (name,),
                            new_child + (mapped,),
                            depth + 1,
                        )
                    )
            elif key in schema_values:
                result[key] = (
                    [
                        walk(v, old_child + (i,), new_child + (i,), depth + 1)
                        for i, v in enumerate(value)
                    ]
                    if isinstance(value, list)
                    else walk(value, old_child, new_child, depth + 1)
                )
            elif key in schema_arrays and isinstance(value, list):
                result[key] = [
                    walk(v, old_child + (i,), new_child + (i,), depth + 1)
                    for i, v in enumerate(value)
                ]
            elif key == "x-guidance" and isinstance(value, dict):
                # Separators and custom whitespace are regex data. Remaining
                # options (lenient, coerce_one_of, escapes) control compilation.
                result[key] = {
                    name: rewrite_guidance_regex(
                        item, permutation, budget, native_lark=True
                    )
                    if name in {"item_separator", "key_separator", "whitespace_pattern"}
                    and isinstance(item, str)
                    else copy.deepcopy(item)
                    for name, item in value.items()
                }
            else:
                result[key] = copy.deepcopy(value)
                if key == "$ref" and isinstance(value, str):
                    refs.append((new_child, value))
        if isinstance(result.get("format"), str):
            from .scheme31_guidance_formats import rewrite_guidance_format

            pattern = rewrite_guidance_format(result["format"], permutation)
            if pattern is not None:
                result.pop("format")
                if "pattern" in result:
                    result.setdefault("allOf", []).append({"pattern": pattern})
                else:
                    result["pattern"] = pattern
        return result

    result = walk(schema)
    for path, reference in refs:
        if not reference.startswith("#/"):
            continue
        parts = tuple(
            part.replace("~1", "/").replace("~0", "~")
            for part in unquote(reference[2:]).split("/")
        )
        # Numeric array indices are traversed as integers in the location map.
        cursor = schema
        resolved = []
        try:
            for part in parts:
                part = int(part) if isinstance(cursor, list) else part
                resolved.append(part)
                cursor = cursor[part]
        except (KeyError, IndexError, ValueError, TypeError):
            continue  # Native diagnoses an unresolved reference.
        target = locations.get(tuple(resolved))
        if target is not None:
            cursor = result
            for part in path[:-1]:
                cursor = cursor[part]
            cursor[path[-1]] = "#/" + "/".join(
                str(part).replace("~", "~0").replace("/", "~1") for part in target
            )
    return result


def _read_regex(source, at):
    end = at + 1
    class_depth = 0
    while end < len(source):
        if source[end] == "\\":
            end += 2
            continue
        if source[end] == "[":
            class_depth += 1
        elif source[end] == "]":
            class_depth = max(0, class_depth - 1)
        elif source[end] == "/" and not class_depth:
            return source[at + 1 : end], end + 1
        end += 1
    raise FrontendError("unterminated Lark regex")


def rewrite_guidance_lark(source, permutation, budget):
    """Rewrite Lark operands, including JSON nodes and token-aware metadata.

    Special token references and capture names are control identifiers. stop and
    suffix strings are emitted/consumed data. Rule counts, temperatures and
    parametric expressions stay unchanged. Native imports remain native and are
    explicitly part of unproved A/B coverage instead of a frontend range gate.
    """
    source = budget.text(source, pattern=True)
    out, at = [], 0
    while at < len(source):
        budget.visit(0)
        if source[at] == "#" or source.startswith("//", at):
            end = source.find("\n", at)
            end = len(source) if end < 0 else end
            out.append(source[at:end])
            at = end
            continue
        directive = re.match(r"%(json|regex|llguidance)\s*", source[at:])
        if directive:
            start = at + len(directive.group())
            try:
                value, count = json.JSONDecoder().raw_decode(source[start:])
            except json.JSONDecodeError:
                # This is a syntactic extraction failure, not a proof gate.
                raise FrontendError("invalid embedded JSON grammar operand") from None
            kind = directive.group(1)
            if kind == "json":
                value = rewrite_guidance_json(value, permutation, budget)
            elif kind == "regex" and isinstance(value, dict):
                value = copy.deepcopy(value)
                for name in ("substring_chars", "substring_words"):
                    if isinstance(value.get(name), str):
                        value[name] = map_text(value[name], permutation)
                if isinstance(value.get("substring_chunks"), list):
                    value["substring_chunks"] = [
                        map_text(v, permutation) for v in value["substring_chunks"]
                    ]
            out.append(
                directive.group()
                + json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            )
            at = start + count
            continue
        if source[at] == "<":
            end = source.find(">", at + 1)
            if end >= 0:
                token_reference = source[at : end + 1]
                # Named special references resolve through the tokenizer's
                # transformed spellings. Numeric ID/range references are
                # already model identifiers and remain unchanged.
                out.append(
                    token_reference
                    if token_reference.startswith("<[")
                    else map_text(token_reference, permutation)
                )
                at = end + 1
                continue
        if source[at] == '"':
            value, end = _read_quoted_string(source, at)
            after = end
            while after < len(source) and source[after].isspace():
                after += 1
            if source.startswith("..", after):
                upper_start = after + 2
                while upper_start < len(source) and source[upper_start].isspace():
                    upper_start += 1
                upper, upper_end = _read_quoted_string(source, upper_start)
                if len(value) != 1 or len(upper) != 1 or ord(upper) < ord(value):
                    raise FrontendError("invalid Lark character range")
                budget.expand(ord(upper) - ord(value) + 1)
                out.append(
                    "/"
                    + _render_character_class(
                        (
                            _map_codepoint(cp, permutation)
                            for cp in range(ord(value), ord(upper) + 1)
                        )
                    )
                    + "/"
                )
                at = upper_end
                continue
            # capture names are labels, not bytes accepted by the grammar.
            before = source[max(0, at - 80) : at]
            control = re.search(r"(?:\bcapture|\bstop_capture)\s*=\s*$", before)
            if not control and source[end : end + 1] == "i":
                # Lark's quoted-string i suffix folds in the original alphabet.
                # Resolve its complete native orbit before mapping, just like
                # a regex with an inline i flag.
                pattern = "(?i)" + "".join(f"\\x{{{ord(c):x}}}" for c in value)
                out.append(
                    "/"
                    + rewrite_guidance_regex(
                        pattern, permutation, budget, native_lark=True
                    )
                    + "/"
                )
                at = end + 1
                continue
            out.append(
                json.dumps(
                    value if control else map_text(value, permutation),
                    ensure_ascii=False,
                )
            )
            at = end
            continue
        if source[at] == "/":
            pattern, at = _read_regex(source, at)
            flags = re.match(r"[imsUuxRl]+", source[at:])
            if flags:
                pattern = "(?" + flags[0] + ")" + pattern
                at += len(flags[0])
            out.append(
                "/"
                + rewrite_guidance_regex(pattern, permutation, budget, native_lark=True)
                + "/"
            )
            continue
        out.append(source[at])
        at += 1
    return "".join(out)


def rewrite_guidance_constraint(request_type, specification, permutation):
    """Return the same native request type with data operands transformed.

    This is experimental forwarding, not input admission. In particular an
    unproved but syntactically transferable input reaches native A/B compilation.
    Only actual serialization/extraction/resource failures raise here.
    """
    validate_restricted_mapping(permutation, EXTENDED_POLICY)
    budget = RewriteBudget()
    if request_type == "json":
        return rewrite_guidance_json(
            load_json(specification, budget), permutation, budget
        )
    if request_type == "json_object":
        return specification
    if request_type == "choice":
        budget.validate_tree(specification)
        return [map_text(value, permutation) for value in specification]
    if request_type == "regex":
        return rewrite_guidance_regex(specification, permutation, budget)
    if request_type == "grammar":
        return rewrite_guidance_lark(specification, permutation, budget)
    if request_type == "structural_tag":
        was_text = isinstance(specification, str)
        value = copy.deepcopy(load_json(specification, budget))
        if isinstance(value, dict) and "structures" in value:
            value["triggers"] = [
                map_text(item, permutation) for item in value.get("triggers", [])
            ]
            for item in value["structures"]:
                for key in ("begin", "end"):
                    item[key] = map_text(item[key], permutation)
                item["schema"] = rewrite_guidance_json(
                    load_json(item["schema"], budget), permutation, budget
                )
        # The new XGrammar tag envelope is not interpreted as a legacy tag.
        # Guidance's native serializer returns the actual unsupported error.
        return json.dumps(value, ensure_ascii=False) if was_text else value
    raise FrontendError("unknown native request type")

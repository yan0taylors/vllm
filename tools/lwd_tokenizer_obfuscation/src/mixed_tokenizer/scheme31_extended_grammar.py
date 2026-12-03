"""Grammar operand rewriting for XGrammar 0.2.8's native frontends.

Byte mapping applies only to literals and full character sets. Rule names,
explicit token IDs, macro controls and composition syntax remain intact.
Unknown operators are rejected with fixed, payload-free reasons. The later
actual-product comparison remains mandatory; this module is not a proof gate.
"""

from __future__ import annotations

import json
import re

from .scheme31_frontend import FrontendError, RewriteBudget, map_text


def _map_codepoint(cp, permutation):
    if 0xD800 <= cp <= 0xDFFF:
        raise FrontendError("surrogate codepoint in explicit character set")
    text = map_text(chr(cp), permutation)
    if len(text) != 1:
        raise FrontendError("byte mapping did not preserve one scalar")
    return ord(text)


def _render_codepoint_escape(cp, dialect="regex"):
    if cp <= 0xFF:
        return "\\x%02x" % cp
    if cp <= 0xFFFF:
        return "\\u%04x" % cp
    return ("\\U%08x" % cp) if dialect == "ebnf" else ("\\u{%x}" % cp)


def _render_literal(cp):
    # Unicode literals contain no ASCII regex operators. Keeping their native
    # spelling avoids an observed XGrammar optimization-path change: the Chinese
    # JSON pattern fixture had 3 rules in A but 2 with escaped B, while literal B
    # retains all 3 corresponding rules. ASCII stays escaped to protect syntax.
    return chr(cp) if cp >= 128 else _render_codepoint_escape(cp)


def _render_character_class(points, *, negated=False, dialect="regex"):
    values = sorted(set(points))
    if not values:
        raise FrontendError("empty explicit character class")
    spans = []
    lo = hi = values[0]
    for value in values[1:]:
        if value == hi + 1:
            hi = value
        else:
            spans.append((lo, hi))
            lo = hi = value
    spans.append((lo, hi))
    body = "".join(
        _render_codepoint_escape(lo, dialect)
        if lo == hi
        else _render_codepoint_escape(lo, dialect)
        + "-"
        + _render_codepoint_escape(hi, dialect)
        for lo, hi in spans
    )
    return "[" + ("^" if negated else "") + body + "]"


def _parse_escape(pattern, pos, *, entry, in_class=False):
    """Return (positive set, complement flag, new position) for one escape."""
    assert pattern[pos] == "\\"
    if pos + 1 >= len(pattern):
        raise FrontendError("trailing escape")
    ch = pattern[pos + 1]
    end = pos + 2
    if ch in "dDwWsS":
        if ch.lower() == "d":
            points = set(range(48, 58))
        elif ch.lower() == "w":
            points = (
                set(range(48, 58)) | set(range(65, 91)) | set(range(97, 123)) | {95}
            )
        else:
            points = (
                set(range(9, 14)) | {32} | ({160} if entry == "native_regex" else set())
            )
        return points, ch.isupper(), end
    if ch in "pPkK123456789B" or ch == "b" and not in_class:
        raise FrontendError("unsupported assertion/property/backreference escape")
    controls = {
        "n": 10,
        "r": 13,
        "t": 9,
        "f": 12,
        "v": 11,
        "a": 7,
        "e": 27,
        "0": 0,
        "b": 8,
    }
    if ch in controls:
        return {controls[ch]}, False, end
    if ch in "xuU":
        if ch == "u" and end < len(pattern) and pattern[end] == "{":
            close = pattern.find("}", end + 1)
            if close < 0:
                raise FrontendError("unfinished codepoint escape")
            raw = pattern[end + 1 : close]
            end = close + 1
        else:
            width = {"x": 2, "u": 4, "U": 8}[ch]
            raw = pattern[end : end + width]
            end += width
            if len(raw) != width:
                raise FrontendError("unfinished codepoint escape")
        if not raw or any(c not in "0123456789abcdefABCDEF" for c in raw):
            raise FrontendError("invalid codepoint escape")
        value = int(raw, 16)
        if value > 0x10FFFF:
            raise FrontendError("codepoint out of range")
        return {value}, False, end
    if ch == "c":
        if (
            end >= len(pattern)
            or not pattern[end].isascii()
            or not pattern[end].isalpha()
        ):
            raise FrontendError("invalid control escape")
        return {ord(pattern[end]) % 32}, False, end + 1
    if ch.isalnum():
        raise FrontendError("unknown native escape semantics")
    return {ord(ch)}, False, end


def _rewrite_character_class(
    pattern, pos, permutation, budget, *, entry, dialect="regex"
):
    assert pattern[pos] == "["
    p = pos + 1
    negative = p < len(pattern) and pattern[p] == "^"
    if negative:
        p += 1
    points = set()

    def unit(at):
        if at >= len(pattern):
            raise FrontendError("unfinished character class")
        if pattern[at] == "\\":
            return _parse_escape(pattern, at, entry=entry, in_class=True)
        return {ord(pattern[at])}, False, at + 1

    while p < len(pattern) and pattern[p] != "]":
        values, complement, end = unit(p)
        if complement:
            raise FrontendError(
                "complement shorthand inside class requires native union semantics"
            )
        if (
            len(values) == 1
            and end < len(pattern)
            and pattern[end] == "-"
            and end + 1 < len(pattern)
            and pattern[end + 1] != "]"
        ):
            upper, comp, newend = unit(end + 1)
            if comp or len(upper) != 1:
                raise FrontendError("invalid range endpoint")
            lo, hi = next(iter(values)), next(iter(upper))
            if hi < lo:
                raise FrontendError("reversed character range")
            budget.expand(hi - lo + 1)
            values = set(range(lo, hi + 1))
            end = newend
        points.update(values)
        p = end
    if p >= len(pattern):
        raise FrontendError("unfinished character class")
    return _render_character_class(
        (_map_codepoint(c, permutation) for c in points),
        negated=negative,
        dialect=dialect,
    ), p + 1


def rewrite_regex(
    pattern: str, permutation, budget: RewriteBudget, *, entry="native_regex"
) -> str:
    """Map literal/codepoint sets; preserve syntax and complete set semantics.

    native_regex uses RegexToEBNF's whitespace set including NBSP. regex_macro
    uses FSM Regex parsing (also used by JSON pattern), whose whitespace set
    contains ASCII whitespace only. Callers must not JSON-unescape twice.
    """
    if entry not in {"native_regex", "regex_macro"}:
        raise FrontendError("unknown regex entry")
    pattern = budget.text(pattern, pattern=True)
    out = []
    i = 0
    depth = 0
    while i < len(pattern):
        budget.visit(0)
        c = pattern[i]
        if c == "[":
            part, i = _rewrite_character_class(
                pattern, i, permutation, budget, entry=entry
            )
            out.append(part)
            continue
        if c == "\\":
            values, negative, i = _parse_escape(pattern, i, entry=entry)
            mapped = {_map_codepoint(x, permutation) for x in values}
            out.append(
                _render_character_class(mapped, negated=negative)
                if negative or len(mapped) > 1
                else _render_literal(next(iter(mapped)))
            )
            continue
        if c == "(" and pattern[i : i + 2] == "(?":
            depth += 1
            budget.visit(depth)
            if pattern[i : i + 3] == "(?:":
                out.append("(?:")
                i += 3
                continue
            match = re.match(r"\(\?<([A-Za-z_][A-Za-z_0-9]*)>", pattern[i:])
            if match:
                out.append(match.group())
                i += len(match.group())
                continue
            raise FrontendError("inline regex flags or lookaround unsupported")
        if c == "{":
            match = re.match(r"\{[0-9]+(?:,[0-9]*)?\}", pattern[i:])
            if not match:
                raise FrontendError("unparsed repetition")
            counts = match.group()[1:-1].split(",")
            if any(len(v) > 6 or int(v) > budget.max_repeat for v in counts if v):
                raise FrontendError("repetition resource limit")
            if len(counts) == 2 and counts[1] and int(counts[0]) > int(counts[1]):
                raise FrontendError("reversed repetition bounds")
            out.append(match.group())
            i += len(match.group())
            continue
        if c in "()|*+?^$":
            if c == "(":
                depth += 1
                budget.visit(depth)
            elif c == ")":
                depth -= 1
                if depth < 0:
                    raise FrontendError("unmatched regex group")
            out.append(c)
            i += 1
            continue
        if c == ".":
            # Both native entry points accept every scalar unless the macro's
            # flags argument explicitly rewrites dot. The selected UTF-8
            # profile permutes the scalar universe and preserves newline.
            out.append(".")
            i += 1
            continue
        if c in "]}":
            raise FrontendError("unmatched regex delimiter")
        out.append(_render_literal(_map_codepoint(ord(c), permutation)))
        i += 1
    if depth:
        raise FrontendError("unclosed regex group")
    result = "".join(out)
    budget.text(result)
    return result


def _read_quoted_string(source, pos):
    if pos >= len(source) or source[pos] != '"':
        raise FrontendError("double quoted literal required")
    i = pos + 1
    while i < len(source):
        if source[i] == "\\":
            i += 2
            continue
        if source[i] == '"':
            raw = source[pos : i + 1]
            try:
                return json.loads(raw), i + 1
            except json.JSONDecodeError:
                raise FrontendError("unhandled native literal escape") from None
        i += 1
    raise FrontendError("unclosed literal")


def _find_macro_end(source, pos, budget):
    depth = 0
    i = pos
    while i < len(source):
        if source[i] == '"':
            _, i = _read_quoted_string(source, i)
            continue
        if source[i] == "(":
            depth += 1
            budget.visit(depth)
        if source[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise FrontendError("unclosed macro")


def _rewrite_regex_macro(source, start, permutation, budget):
    opening = source.index("(", start)
    end = _find_macro_end(source, opening, budget)
    i = opening + 1
    while i < len(source) and source[i].isspace():
        i += 1
    pattern, p = _read_quoted_string(source, i)
    tail = source[p : end - 1]
    # The opt-in profile already enforces ASCII case-fold commutation. Flags
    # and json_string are controls; only the regex pattern describes data.
    if re.sub(
        r',\s*(?:flags\s*=\s*"[isu]*"|json_string\s*=\s*(?:true|false))\s*', "", tail
    ).strip():
        raise FrontendError("unparsed Regex macro named argument")
    result = (
        "Regex("
        + json.dumps(
            rewrite_regex(pattern, permutation, budget, entry="regex_macro"),
            ensure_ascii=False,
        )
        + tail
        + ")"
    )
    return result, end


def rewrite_grammar(source: str, permutation, budget: RewriteBudget) -> str:
    """Rewrite supported native data operands, retaining recursive rule links.

    Unknown macros, directives and metadata are rejected instead of guessing
    whether their quoted arguments are data or control labels. This is a
    bounded frontend, not a replacement for XGrammar's grammar validator.
    """
    source = budget.text(source, pattern=True)
    # Match vLLM 0.32.0's native grammar_is_likely_lark heuristic.
    is_lark = not any(
        "::=" in re.sub(r"(#|//).*$", "", line) for line in source.split("\n")
    )
    rule_names = set(
        re.findall(
            r"(?m)^\s*[!?]?([A-Za-z_][A-Za-z_0-9]*)\s*(?:\[[^\]\n]*\])?\s*(?:::?=|:)",
            source,
        )
    )
    out = []
    i = 0
    depth = 0
    while i < len(source):
        budget.visit(0)
        # Comments are metadata. Never inspect strings/macros inside comments.
        if source[i] == "#" or source.startswith("//", i):
            end = source.find("\n", i)
            if end < 0:
                end = len(source)
            out.append(source[i:end])
            i = end
            continue
        if source[i] == "'":
            raise FrontendError("single quoted grammar literal unsupported")
        if source[i].isalpha() or source[i] == "_":
            token = re.match(r"[A-Za-z_][A-Za-z_0-9]*", source[i:])
            if token:
                word = token.group()
                after = i + len(word)
                while after < len(source) and source[after].isspace():
                    after += 1
                if (
                    after < len(source)
                    and source[after] == "("
                    and word
                    not in rule_names
                    | {
                        "INT",
                        "WS",
                        "Regex",
                        "Substring",
                        "TagDispatch",
                        "Token",
                        "ExcludeToken",
                    }
                ):
                    raise FrontendError("unknown grammar macro semantics")
                if (
                    word in {"Token", "ExcludeToken"}
                    and after < len(source)
                    and source[after] == "("
                ):
                    end = _find_macro_end(source, after, budget)
                    if not re.fullmatch(
                        r"\s*\d+(?:\s*,\s*\d+)*\s*", source[after + 1 : end - 1]
                    ):
                        raise FrontendError("explicit token macro requires integer IDs")
                    numbers = re.findall(r"\d+", source[after + 1 : end - 1])
                    if any(len(v) > 10 or int(v) > 2_147_483_647 for v in numbers):
                        raise FrontendError(
                            "explicit token ID outside native integer range"
                        )
                    out.append(source[i:end])
                    i = end
                    continue
                if word != "Regex":
                    out.append(word)
                    i += len(word)
                    continue
        if (
            source.startswith("Regex", i)
            and (i == 0 or not source[i - 1].isalnum())
            and re.match(r"Regex\s*\(", source[i:])
        ):
            result, i = _rewrite_regex_macro(source, i, permutation, budget)
            out.append(result)
            continue
        c = source[i]
        if c == '"':
            value, end = _read_quoted_string(source, i)
            # Lark Unicode range endpoints are a set, not two literals.
            after = end
            while after < len(source) and source[after].isspace():
                after += 1
            if is_lark and source.startswith("..", after):
                rightpos = after + 2
                while source[rightpos].isspace():
                    rightpos += 1
                upper, newend = _read_quoted_string(source, rightpos)
                if len(value) != 1 or len(upper) != 1:
                    raise FrontendError("Lark range endpoints must be scalars")
                lo, hi = ord(value), ord(upper)
                if hi < lo:
                    raise FrontendError("Lark reversed range")
                budget.expand(hi - lo + 1)
                chars = _render_character_class(
                    (_map_codepoint(cp, permutation) for cp in range(lo, hi + 1))
                )
                out.append("/" + chars + "/")
                i = newend
                continue
            flag_i = is_lark and end < len(source) and source[end] == "i"
            if flag_i:
                if not value.isascii():
                    raise FrontendError("native Lark i requires ASCII")
            out.append(json.dumps(map_text(value, permutation), ensure_ascii=False))
            i = end
            continue
        if is_lark and c == "/":
            j = i + 1
            inside_class = False
            while j < len(source):
                if source[j] == "\\":
                    j += 2
                    continue
                if source[j] == "[":
                    inside_class = True
                elif source[j] == "]":
                    inside_class = False
                elif source[j] == "/" and not inside_class:
                    break
                j += 1
            if j >= len(source):
                raise FrontendError("unclosed Lark regex")
            pattern = rewrite_regex(
                source[i + 1 : j], permutation, budget, entry="regex_macro"
            )
            out.append("/" + pattern + "/")
            i = j + 1
            continue
        if not is_lark and c == "[":
            close = source.find("]", i)
            if close < 0:
                raise FrontendError("unclosed EBNF bracket")
            if re.fullmatch(
                r"\[(?:max_chars|max_tokens)\s*=\s*\d+\]", source[i : close + 1]
            ):
                amount = re.search(r"\d+", source[i : close + 1]).group()
                if len(amount) > 6 or int(amount) > budget.max_repeat:
                    raise FrontendError("rule budget resource limit")
                out.append(source[i : close + 1])
                i = close + 1
                continue
            if re.match(r"\[\w+\s*=", source[i : close + 1]):
                raise FrontendError("unknown rule metadata")
            part, i = _rewrite_character_class(
                source, i, permutation, budget, entry="regex_macro", dialect="ebnf"
            )
            out.append(part)
            continue
        if c == "(" or (is_lark and c == "["):
            depth += 1
            budget.visit(depth)
        elif c == ")" or (is_lark and c == "]"):
            depth -= 1
            if depth < 0:
                raise FrontendError("unmatched grammar group")
        if c == "{":
            repeat = re.match(r"\{\d+(?:,\d*)?\}", source[i:])
            if not repeat:
                raise FrontendError("unknown grammar brace semantics")
            if any(
                len(v) > 6 or int(v) > budget.max_repeat
                for v in repeat.group()[1:-1].split(",")
                if v
            ):
                raise FrontendError("grammar repetition resource limit")
            out.append(repeat.group())
            i += len(repeat.group())
            continue
        if is_lark and c == "~":
            repeat = re.match(r"~\d+(?:\.\.\d+)?", source[i:])
            if not repeat:
                raise FrontendError("unknown Lark repeat syntax")
            counts = repeat.group()[1:].split("..")
            if any(len(v) > 6 or int(v) > budget.max_repeat for v in counts):
                raise FrontendError("Lark repetition resource limit")
            if len(counts) == 2 and int(counts[0]) > int(counts[1]):
                raise FrontendError("reversed Lark repetition bounds")
            out.append(repeat.group())
            i += len(repeat.group())
            continue
        # Grammar identifiers, rule names, control keyword values, numeric IDs,
        # counts, lookahead operators and imported INT/WS syntax remain intact.
        out.append(c)
        i += 1
    if is_lark:
        directives = re.findall(r"(?m)^\s*%([A-Za-z_]+)", source)
        if any(value not in {"import", "ignore"} for value in directives):
            raise FrontendError("unknown Lark directive semantics")
        imports = re.findall(r"%import\s+([^\n]+)", source)
        if any(x.strip() not in {"common.INT", "common.WS"} for x in imports):
            raise FrontendError("unhandled Lark common import")
        if imports and any(permutation.table[b] != b for b in b"0123456789 \t\n\r\f"):
            raise FrontendError("imported INT/WS not invariant")
    if depth:
        raise FrontendError("unclosed grammar group")
    result = "".join(out)
    budget.text(result)
    return result


def rewrite_tag(value, permutation, budget: RewriteBudget):
    """Rewrite both native structural-tag envelopes with explicit field roles.

    A tag's delimiters are output bytes, not XML control syntax. They are mapped
    even when '<' and '>' exchange. JSON/regex/grammar children retain their own
    native semantic frontend. Unknown tag features fail closed.
    """
    from .scheme31_extended_json import rewrite_json_schema
    from .scheme31_frontend import load_json

    if not isinstance(value, dict):
        raise FrontendError("structural tag envelope must be an object")

    def exact(node, keys):
        if not isinstance(node, dict) or set(node) != set(keys):
            raise FrontendError("unknown structural tag fields")

    def fields(node, required, optional=()):
        if not set(required) <= node.keys() or node.keys() - set(required) - set(
            optional
        ):
            raise FrontendError("unknown structural tag fields")

    def map_strings(values):
        if not isinstance(values, list):
            raise FrontendError("tag string array required")
        return [map_text(item, permutation) for item in values]

    def keep_controls(node, result, *, booleans=(), bounds=()):
        # These are native parser controls, not output bytes. In particular,
        # stop_after_first/at_least_one retain tool_choice/parallel semantics.
        for key in booleans:
            if key in node:
                if type(node[key]) is not bool:
                    raise FrontendError("tag boolean control required")
                result[key] = node[key]
        for key in bounds:
            if key in node:
                value = node[key]
                if value is not None and (
                    type(value) is not int or not 0 <= value <= 2_147_483_647
                ):
                    raise FrontendError("tag integer control outside native range")
                result[key] = value
        return result

    def schema(node):
        if isinstance(node, str):
            node = load_json(node, budget)
        return rewrite_json_schema(node, permutation, budget)

    if "structures" in value:
        exact(value, {"structures", "triggers"})
        if not isinstance(value["structures"], list) or not isinstance(
            value["triggers"], list
        ):
            raise FrontendError("legacy tag arrays required")
        structures = []
        for item in value["structures"]:
            exact(item, {"begin", "schema", "end"})
            structures.append(
                {
                    "begin": map_text(item["begin"], permutation),
                    "schema": schema(item["schema"]),
                    "end": map_text(item["end"], permutation),
                }
            )
        return {
            "structures": structures,
            "triggers": [map_text(item, permutation) for item in value["triggers"]],
        }

    exact(value, {"type", "format"})
    if value["type"] != "structural_tag":
        raise FrontendError("unknown structural tag envelope")

    def format_node(node, depth):
        budget.visit(depth)
        if not isinstance(node, dict):
            raise FrontendError("tag format must be an object")
        kind = node.get("type")
        if not isinstance(kind, str):
            raise FrontendError("structural tag format type must be a string")
        if kind == "const_string":
            exact(node, {"type", "value"})
            return {"type": kind, "value": map_text(node["value"], permutation)}
        if kind == "json_schema":
            fields(
                node,
                {"type", "json_schema"},
                {"style", "any_order", "max_whitespace_cnt", "excludes"},
            )
            style = node.get("style", "json")
            if style not in {"json", "qwen_xml"}:
                raise FrontendError("unsupported native XML style")
            if style == "qwen_xml" and any(
                permutation.table[byte] != byte for byte in b"<parameter=></parameter>"
            ):
                # XGrammar emits these delimiters internally. Rewriting only
                # schema fields cannot rename them. The 132-byte subprofile
                # fixes '<' and '>'; the remaining wrapper bytes are already
                # fixed by the parent 134 policy. Never weaken the A/B gate.
                raise FrontendError("qwen_xml requires fixed native XML wrapper bytes")
            result = {"type": kind, "json_schema": schema(node["json_schema"])}
            if "style" in node:
                result["style"] = style
            if "excludes" in node:
                result["excludes"] = map_strings(node["excludes"])
            return keep_controls(
                node, result, booleans={"any_order"}, bounds={"max_whitespace_cnt"}
            )
        if kind == "regex":
            exact(node, {"type", "pattern"})
            return {
                "type": kind,
                "pattern": rewrite_regex(node["pattern"], permutation, budget),
            }
        if kind == "grammar":
            exact(node, {"type", "grammar"})
            return {
                "type": kind,
                "grammar": rewrite_grammar(node["grammar"], permutation, budget),
            }
        if kind == "tag":
            exact(node, {"type", "begin", "content", "end"})
            return {
                "type": kind,
                "begin": map_text(node["begin"], permutation),
                "content": format_node(node["content"], depth + 1),
                "end": (
                    map_strings(node["end"])
                    if isinstance(node["end"], list)
                    else map_text(node["end"], permutation)
                ),
            }
        if kind == "any_text":
            fields(node, {"type"}, {"excludes", "max_tokens", "max_chars"})
            result = {"type": kind}
            if "excludes" in node:
                result["excludes"] = map_strings(node["excludes"])
            return keep_controls(node, result, bounds={"max_tokens", "max_chars"})
        if kind == "triggered_tags":
            fields(
                node,
                {"type", "triggers", "tags"},
                {"excludes", "at_least_one", "stop_after_first"},
            )
            if not isinstance(node["tags"], list) or any(
                not isinstance(item, dict) or item.get("type") != "tag"
                for item in node["tags"]
            ):
                raise FrontendError("triggered tag array required")
            result = {
                "type": kind,
                "triggers": map_strings(node["triggers"]),
                "tags": [format_node(item, depth + 1) for item in node["tags"]],
            }
            if "excludes" in node:
                result["excludes"] = map_strings(node["excludes"])
            return keep_controls(
                node, result, booleans={"at_least_one", "stop_after_first"}
            )
        if kind in {"sequence", "or"}:
            exact(node, {"type", "elements"})
            if not isinstance(node["elements"], list):
                raise FrontendError("tag elements must be an array")
            return {
                "type": kind,
                "elements": [
                    format_node(child, depth + 1) for child in node["elements"]
                ],
            }
        if kind == "optional":
            exact(node, {"type", "content"})
            return {"type": kind, "content": format_node(node["content"], depth + 1)}
        raise FrontendError("unknown structural tag format semantics")

    return {"type": "structural_tag", "format": format_node(value["format"], 0)}

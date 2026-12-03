"""Actual HF Guidance A / mixed Guidance B full-mask coverage, including gaps.

The default run preserves native forcing. --no-forcing is an EXPLICIT paired
control experiment, not the production solution: it alters BOTH grammars via
Guidance's documented directive and separates lexical issues from callbacks.
No unproved-range admission gate or certificate is used.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from collections import Counter, defaultdict
from pathlib import Path

import llguidance.hf
from transformers import AutoTokenizer
from vllm.v1.structured_output.backend_guidance import serialize_guidance_grammar
from vllm.v1.structured_output.backend_types import StructuredOutputOptions

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_guidance_debug import compare_guidance_masks
from mixed_tokenizer.scheme31_guidance_frontend import rewrite_guidance_constraint
from mixed_tokenizer.scheme31_guidance_runtime import build_guidance_tokenizer

ROOT = Path(__file__).resolve().parents[1]


def extra_cases():
    rows = []

    def add(category, index, kind, specification, valid, invalid=(), note=""):
        rows.append(
            {
                "id": f"guidance_{category}_{index + 1:02d}",
                "category": category,
                "request": {kind: specification},
                "valid_outputs": list(valid),
                "invalid_outputs": list(invalid),
                "notes": note,
            }
        )

    for i in range(5):
        factor = (2, 3, 4, 8, 16)[i]
        add(
            "guidance_integer_multipleof",
            i,
            "json",
            {"type": "integer", "minimum": 0, "maximum": 128, "multipleOf": factor},
            [str(2 * factor)],
            [str(2 * factor + 1)],
        )
        decimal = (0.25, 0.5, 0.2, 0.1, 0.125)[i]
        add(
            "guidance_number_multipleof",
            i,
            "json",
            {"type": "number", "minimum": 0, "maximum": 2, "multipleOf": decimal},
            [f"{decimal * 2:.3f}", str(decimal)],
            ["0.137"],
        )
        add(
            "guidance_allof_numeric",
            i,
            "json",
            {
                "allOf": [
                    {"type": "integer", "minimum": i},
                    {"type": "integer", "maximum": i + 3},
                ]
            },
            [str(i + 1)],
            [str(i + 5)],
        )
        field = ("tool", "query", "revision", "output", "执行")[i]
        add(
            "guidance_allof_object",
            i,
            "json",
            {
                "allOf": [
                    {
                        "type": "object",
                        "properties": {field: {"type": "string"}},
                        "required": [field],
                    },
                    {"type": "object", "properties": {field: {"maxLength": 8}}},
                ]
            },
            [json.dumps({field: "go"}, ensure_ascii=False)],
            [json.dumps({field: "tool_name_too_long"})],
        )
        add(
            "guidance_pattern_length",
            i,
            "json",
            {
                "type": "string",
                "pattern": "^[a-z]+$",
                "minLength": i + 2,
                "maxLength": i + 8,
            },
            [json.dumps("g" * (i + 3))],
            ['"g"'],
        )
        add(
            "guidance_format_length",
            i,
            "json",
            {"type": "string", "format": "email", "minLength": 4, "maxLength": 12 + i},
            ['"a@b.io"'],
            ['"verylong@example.com"'],
        )
        uri = (
            "http://[v1.a]",
            "https://[vF.tool]",
            "ssh://[v2.agent]",
            "git://[vA.repo]",
            "http://[v0.x]",
        )[i]
        add(
            "guidance_format_uri_ipvfuture",
            i,
            "json",
            {"type": "string", "format": "uri"},
            [json.dumps(uri)],
            [json.dumps(uri.replace("[v", "[q"))],
            "Known implicit fixed-v language may not be invariant under the 134 profile.",
        )
        add(
            "guidance_json_pattern_ascii_shorthand",
            i,
            "json",
            {
                "type": "string",
                "pattern": (r"^\w+$", r"^\d+$", r"^[\w-]+$", r"^\D+$", r"^\W+$")[i],
            },
            [(r'"code"', r'"123"', r'"git-id"', r'"中文"', r'"中文!"')[i]],
            ['""'],
        )
        regex = (r"\w+", r"\d+", r"\s+", r"\p{Greek}+", r"\p{L}+")[i]
        text = ("code中文", "１２", "\u00a0", "αβ", "é中文")[i]
        add("guidance_unicode_predicates", i, "regex", regex, [text], ["!"])
        add(
            "guidance_unicode_casefold",
            i,
            "regex",
            ("(?i)k", "(?i)s", "(?i)g", "(?i)é", "(?i)α")[i],
            [("K", "ſ", "G", "É", "Α")[i]],
            ["!"],
        )
        literal = (
            "  hello",
            "    def fn",
            "<think>abc</think>",
            "cafe\u0301",
            "  git status",
        )[i]
        add(
            "guidance_default_forcing_callback",
            i,
            "regex",
            literal,
            [literal],
            [],
            "Tests actual HF canonical tokenization against the mixed segment callback.",
        )
        add(
            "guidance_lark_recursive",
            i,
            "grammar",
            'start: "[" (start | "' + ("g", "q", "code", "修复", "test")[i] + '")* "]"',
            ["[[" + ("g", "q", "code", "修复", "test")[i] + "]]"],
            ["[!"],
        )
        add(
            "guidance_lark_and_not",
            i,
            "grammar",
            f'start: ITEM\nITEM: /[a-z]{{1,{i + 3}}}/ & ~"bad"',
            ["go"],
            ["bad"],
        )
        add(
            "guidance_lark_inline_json",
            i,
            "grammar",
            'start: "result:" %json '
            + json.dumps(
                {
                    "type": "object",
                    "properties": {field: {"const": "go"}},
                    "required": [field],
                    "additionalProperties": False,
                },
                ensure_ascii=False,
            ),
            ["result:" + json.dumps({field: "go"}, ensure_ascii=False)],
            ["result:0"],
        )
        add(
            "guidance_lark_suffix",
            i,
            "grammar",
            'start: item\nitem[suffix="<end>", max_tokens='
            + str(i + 5)
            + "]: /[a-z]*/",
            ["go<end>"],
            ["go!"],
        )
        add(
            "guidance_lark_substring",
            i,
            "grammar",
            "start: %regex "
            + json.dumps(
                {"substring_chunks": ["git", " ", "status", "中文", str(i)]},
                ensure_ascii=False,
            ),
            ["git status", "中文"],
            ["gi"],
        )
        add(
            "guidance_lark_imports",
            i,
            "grammar",
            (
                "start: WORD\n%import common.WORD",
                "start: CNAME\n%import common.CNAME",
                "start: INT\n%import common.INT",
                "start: ESCAPED_STRING\n%import common.ESCAPED_STRING",
                "start: /./\n%ignore WS\n%import common.WS",
            )[i],
            [("git", "git_id", "123", '"go"', "中")[i]],
            ["!"],
        )
        add(
            "guidance_choice",
            i,
            "choice",
            ["go" + str(i), "执行" + str(i)],
            ["go" + str(i), "执行" + str(i)],
            ["other"],
        )
        add(
            "guidance_json_escape",
            i,
            "json",
            {"type": "string", "minLength": 1, "maxLength": i + 4},
            ['"g"', '"\\u0000"', '"\\u0067"', '"\\n"'],
            ["false"],
            "u-escape alternatives are compared as byte spellings; claimed valid_outputs are probes, actual native rejection is retained.",
        )
        tokens = ("<think>", "</think>", "<|im_start|>", "<|im_end|>", "<|endoftext|>")
        add(
            "guidance_named_special_tokens",
            i,
            "grammar",
            "start: " + tokens[i] + ' "go"',
            [tokens[i] + "go"],
            ["go"],
        )
        ids = (15, 16, 17, 18, 19)
        add(
            "guidance_numeric_tokens",
            i,
            "grammar",
            "start: <[" + str(ids[i]) + ']> "go"',
            [str(i) + "go"],
            ["go"],
        )
        leaves = ("git", "query", "code", "tool", "中文")
        add(
            "guidance_parametric_unique",
            i,
            "grammar",
            'start: perm::0\nperm::_: "" %if is_ones([0:2])\n | "'
            + leaves[i]
            + '" perm::set_bit(0) %if bit_clear(0)\n | "done" perm::set_bit(1) %if bit_clear(1)',
            [leaves[i] + "done", "done" + leaves[i]],
            [leaves[i] * 2],
        )
    return rows


def disable_forcing(serialized):
    """Paired diagnostic control; native JSON nodes use documented inline JSON."""
    if not serialized.lstrip().startswith("{"):
        return '%llguidance {"no_forcing":true}\n' + serialized
    document = json.loads(serialized)
    for grammar in document["grammars"]:
        source = grammar.get("lark_grammar")
        if source is None:
            source = "start: %json " + json.dumps(
                grammar.pop("json_schema"), ensure_ascii=False
            )
        grammar["lark_grammar"] = '%llguidance {"no_forcing":true}\n' + source
    return json.dumps(document, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-forcing", action="store_true")
    parser.add_argument("--only-extra", action="store_true")
    parser.add_argument("--tokenization-artifact", type=Path)
    args = parser.parse_args()
    mixed = MixedTokenizer.from_file(args.runtime)
    permutation = load_trusted_mapping(
        args.mapping,
        profile_id=mixed.profile_id,
        artifact_digest=mixed.artifact_digest,
        permutation_commitment=mixed.permutation_commitment,
    )
    hf = AutoTokenizer.from_pretrained(
        args.source, local_files_only=True, trust_remote_code=False
    )
    a_ti = llguidance.hf.from_tokenizer(hf, mixed.model_vocab_size)
    tokenization = (
        json.loads(args.tokenization_artifact.read_text())
        if args.tokenization_artifact
        else None
    )
    b_ti = build_guidance_tokenizer(mixed, mixed.model_vocab_size, tokenization)
    cases = (
        []
        if args.only_extra
        else json.loads((ROOT / "tests/data/scheme31_extended_cases.json").read_text())
    ) + extra_cases()
    rows = []
    for case in cases:
        kind, specification = next(iter(case["request"].items()))
        row = {
            key: case[key]
            for key in ("id", "category", "request", "valid_outputs", "invalid_outputs")
        }
        row["proof_range_gate"] = False
        try:
            original = serialize_guidance_grammar(
                StructuredOutputOptions[kind.upper()], specification
            )
        except Exception as error:  # noqa: BLE001 - report each native failure and continue coverage
            row.update(status="NATIVE_SERIALIZE_ERROR", error=str(error))
            rows.append(row)
            continue
        try:
            transformed = rewrite_guidance_constraint(kind, specification, permutation)
            rewritten = serialize_guidance_grammar(
                StructuredOutputOptions[kind.upper()], transformed
            )
        except Exception as error:  # noqa: BLE001 - report each native failure and continue coverage
            row.update(status="REWRITE_OR_MIXED_SERIALIZE_ERROR", error=str(error))
            rows.append(row)
            continue
        if args.no_forcing:
            original, rewritten = disable_forcing(original), disable_forcing(rewritten)
        outputs = case["valid_outputs"] + case["invalid_outputs"]
        paths = [
            hf.encode(value, add_special_tokens=False) + [a_ti.eos_token]
            for value in outputs
        ]
        try:
            result = compare_guidance_masks(
                a_ti, b_ti, original, rewritten, paths, max_prefixes=512
            )
            row.update(result)
        except Exception as error:  # noqa: BLE001 - report each native failure and continue coverage
            row.update(status="DIAGNOSTIC_EXCEPTION", error=str(error))
        rows.append(row)
        print(case["id"], row["status"], flush=True)
    categories = defaultdict(Counter)
    for row in rows:
        categories[row["category"]][row["status"]] += 1
    document = {
        "format": "scheme31-guidance-coverage-v1",
        "llguidance_version": importlib.metadata.version("llguidance"),
        "native_reference": "actual llguidance.hf.from_tokenizer(original AutoTokenizer)",
        "mapped_tokenizer": (
            "public RAW LLTokenizer plus bound mixed canonical HF callback"
            if tokenization
            else "legacy single-segment BPE experiment"
        ),
        "tokenization_artifact_digest": tokenization.get("sha256")
        if tokenization
        else None,
        "vocab_size": mixed.model_vocab_size,
        "profile_id": mixed.profile_id,
        "runtime_digest": mixed.artifact_digest,
        "paired_no_forcing_control": args.no_forcing,
        "production_default_forcing_unchanged": not args.no_forcing,
        "scope": "finite real full-mask prefix comparisons, not universal or compiled-product proof; valid_outputs are candidate paths and native rejections remain explicit",
        "case_count": len(rows),
        "categories": dict(categories),
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "prefixes": sum(row.get("prefixes", 0) for row in rows),
        "rows": rows,
        "source_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                ROOT / "src/mixed_tokenizer/scheme31_guidance_frontend.py",
                ROOT / "src/mixed_tokenizer/scheme31_guidance_debug.py",
                ROOT / "src/mixed_tokenizer/scheme31_guidance_runtime.py",
                ROOT / "src/mixed_tokenizer/scheme31_guidance_tokenization.py",
                ROOT / "src/mixed_tokenizer/scheme31_guidance_unicode.py",
                ROOT / "src/mixed_tokenizer/scheme31_guidance_formats.py",
                ROOT / "src/mixed_tokenizer/data/guidance_unicode_0_8_5.json.gz",
            )
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(document["status_counts"]), flush=True)


if __name__ == "__main__":
    main()

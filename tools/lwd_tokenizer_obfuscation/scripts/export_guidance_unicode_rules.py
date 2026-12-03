"""Export exact regex-syntax 0.8.5 tables used by llguidance 1.7.6.

Input is the official crate archive (its SHA-256 is pinned in Guidance's
Cargo.lock). No Python Unicode database or regular-expression property engine
participates. The output contains public rules only, never a private π table.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import re
import tarfile
from pathlib import Path

CRATE_SHA256 = "2b15c43186be67a4fd63bee50d0303afffcef381492ebe2c5d87f324e1b8815c"
CHAR = r"'((?:\\.|[^'\\])*)'"


def codepoint(value):
    value = re.sub(r"\\u\{([0-9a-fA-F]+)\}", lambda m: chr(int(m[1], 16)), value)
    return ord(ast.literal_eval("'" + value + "'"))


def export_rules(crate, output):
    raw = Path(crate).read_bytes()
    if hashlib.sha256(raw).hexdigest() != CRATE_SHA256:
        raise ValueError("regex-syntax crate differs from the Guidance lockfile")
    sources = {}
    with tarfile.open(crate) as archive:
        for item in archive.getmembers():
            if item.isfile() and "/src/unicode_tables/" in item.name:
                sources[Path(item.name).name] = archive.extractfile(item).read()
    tables = {}
    for name, raw in sources.items():
        if not name.endswith(".rs") or name in {
            "property_values.rs",
            "property_names.rs",
            "case_folding_simple.rs",
            "mod.rs",
        }:
            continue
        text = raw.decode()
        arrays = {}
        for symbol, body in re.findall(
            r"pub const (\w+):[^=]*=\s*&\[(.*?)\];", text, re.S
        ):
            pairs = re.findall(r"\(\s*" + CHAR + r"\s*,\s*" + CHAR + r"\s*\)", body)
            if pairs:
                arrays[symbol] = [[codepoint(a), codepoint(b)] for a, b in pairs]
        aliases = re.findall(r'\("([^"\n]+)",\s*(\w+)\)', text)
        tables[name[:-3]] = {
            alias: arrays[symbol] for alias, symbol in aliases if symbol in arrays
        }
        if not tables[name[:-3]]:
            tables[name[:-3]] = arrays
    values = {}
    for name, body in re.findall(
        r'\(\s*"([^"\n]+)",\s*&\[(.*?)\],?\s*\)',
        sources["property_values.rs"].decode(),
        re.S,
    ):
        values[name] = dict(re.findall(r'\("([^"\n]*)",\s*"([^"\n]*)"\)', body))
    folds = {}
    for original, body in re.findall(
        r"\(\s*" + CHAR + r"\s*,\s*&\[(.*?)\]\)",
        sources["case_folding_simple.rs"].decode(),
    ):
        folds[str(codepoint(original))] = [codepoint(v) for v in re.findall(CHAR, body)]
    document = {
        "format": "scheme31-guidance-unicode-v1",
        "llguidance_version": "1.7.6",
        "regex_syntax_version": "0.8.5",
        "unicode_version": "16.0.0",
        "crate_sha256": CRATE_SHA256,
        "source_sha256": {
            name: hashlib.sha256(raw).hexdigest()
            for name, raw in sorted(sources.items())
        },
        "tables": tables,
        "property_names": dict(
            re.findall(
                r'\("([^"\n]*)",\s*"([^"\n]*)"\)', sources["property_names.rs"].decode()
            )
        ),
        "property_values": values,
        "case_folds": folds,
    }
    if (
        len(folds) < 2500
        or len(tables["script"]) < 150
        or not values.get("General_Category")
    ):
        raise ValueError("incomplete native Unicode table extraction")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(
        gzip.compress(
            json.dumps(document, ensure_ascii=True, separators=(",", ":")).encode(),
            mtime=0,
        )
    )
    (output.parent / "LICENSE-UNICODE").write_bytes(sources["LICENSE-UNICODE"])
    return {
        "bytes": output.stat().st_size,
        "case_folds": len(folds),
        "families": len(tables),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_rules(args.crate, args.output)))

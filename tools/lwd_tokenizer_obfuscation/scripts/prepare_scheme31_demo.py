"""Build a scheme 3.1 deployment without enumerating future request schemas.

Default mappings use OS randomness. ``--test-cycle`` is an explicitly named
reproducible test fixture and is never a production random seed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixed_tokenizer.build import build_bundle
from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_config import verification_options
from mixed_tokenizer.scheme31_profiles import (
    EXTENDED_POLICY,
    generate_restricted_mapping,
    groups_for_policy,
)
from mixed_tokenizer.scheme31_rewriter import TrustedConstraintRewriter
from mixed_tokenizer.service import build_service_bundle

EXAMPLES = [
    ("infinite_fsm", "regex", "[gh]*j[gh]*"),
    (
        "agent_json",
        "json",
        {
            "enum": [
                {"tool": "grep", "arguments": {"query": "bug", "path": "src"}},
                {"tool": "read", "arguments": {"path": "README.md"}},
            ]
        },
    ),
    (
        "chinese_json",
        "json",
        {
            "const": {
                "工具": "检索",
                "参数": {"查询": "错误", "路径": "源码"},
            }
        },
    ),
    ("ascii_choice", "choice", ["high", "low"]),
]


def prepare(args):
    if not __debug__:
        raise RuntimeError("demo evidence requires assertions enabled")
    if args.legacy_static and args.policy == EXTENDED_POLICY:
        raise ValueError(
            "the 134-byte profile requires dynamic admission; "
            "use --policy jf_cjk to reproduce the legacy static demo"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    marker = args.output / "preparation.json"
    marker.write_bytes(canonical_json({"status": "RUNNING"}))
    if args.test_cycle:
        table = bytearray(range(256))
        for group in groups_for_policy(args.policy):
            for left, right in zip(group, group[1:] + group[:1], strict=True):
                table[left] = right
        permutation = BytePermutation(bytes(table))
    else:
        permutation = generate_restricted_mapping(args.policy)
    if getattr(args, "preserve_xml_delimiters", False):
        if args.policy != EXTENDED_POLICY:
            raise ValueError("XML delimiter preservation requires the 134-byte policy")
        # '<' and '>' form an independent two-byte group. Fixing both selects
        # a 132-movable-byte subgroup of the same proved policy; it never edits
        # an existing artifact or broadens the accepted mapping relation.
        table = bytearray(permutation.table)
        table[ord("<")], table[ord(">")] = ord("<"), ord(">")
        permutation = BytePermutation(bytes(table))
    bundle = build_bundle(
        args.source_dir, args.output / "tokenizer-build", permutation=permutation
    )
    runtime = MixedTokenizer.from_file(bundle.runtime_path)
    selected_verification = verification_options()
    if args.legacy_static:
        selected_verification.update(debug_ab_validation=True)
        if args.debug_full_validation:
            selected_verification.update(
                debug_full_validation=True, debug_ti_validation=True
            )
    elif args.debug_full_validation:
        raise ValueError(
            "debug is an online process option; use the trusted client debug switch"
        )
    options = {
        "policy": args.policy,
        "compiler_options": {
            "max_threads": args.compiler_threads,
            "cache_enabled": not args.disable_compiler_cache,
            "cache_limit_bytes": args.compiler_cache_mb * 1024 * 1024,
        },
        "validation_cache_capacity": args.validation_cache_capacity,
        "verification_options": selected_verification,
    }
    if selected_verification["debug_ab_validation"]:
        # Reference TI and paired compilers are diagnostics, not production
        # deployment prerequisites. Import/load them only after explicit opt-in.
        import xgrammar as xgr
        from transformers import AutoTokenizer

        from mixed_tokenizer.scheme31_registration import ConstraintRegistrar

        reference_tokenizer = AutoTokenizer.from_pretrained(
            args.native_model, local_files_only=True, trust_remote_code=False
        )
        reference_info = xgr.TokenizerInfo.from_huggingface(
            reference_tokenizer, vocab_size=runtime.model_vocab_size
        )
        registrar = ConstraintRegistrar(runtime, permutation, reference_info, **options)
    else:
        registrar = TrustedConstraintRewriter(runtime, permutation, **options)
    build_service_bundle(
        args.native_model, bundle.runtime_path, args.output / "service"
    )
    if not args.legacy_static:
        config_path = args.output / "service" / "scheme31-config.json"
        registrar.write_dynamic_config(
            config_path,
            args.output / "service" / "scheme31-admission.sqlite3",
            max_entries=args.admission_store_capacity,
        )
        report = {
            "status": "PREPARED_FOR_DEBUG_VERIFICATION"
            if selected_verification["debug_ab_validation"]
            else "PREPARED_FOR_ONLINE_REWRITE",
            "verification_options": selected_verification,
            "policy": args.policy,
            "deterministic_test_fixture": args.test_cycle,
            "profile_id": runtime.profile_id,
            "artifact_sha256": runtime.artifact_digest,
            "model_vocab_size": runtime.model_vocab_size,
            "real_vocab_entries": len(runtime.vocab_bytes),
            "offline_schema_compilations": 0,
            "pre_registered_schemas": 0,
            "runtime_directory": str((args.output / "service").resolve()),
            "admission_config": str(config_path.resolve()),
            "trained_27b_verified": False,
            "commit_created": False,
        }
        marker.write_bytes(canonical_json(report))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    cases = []
    evidence_dir = args.output / "trusted-compiled"
    evidence_dir.mkdir(mode=0o700)
    for name, kind, schema in EXAMPLES:
        registered = registrar.register(kind, schema)
        cases.append(
            {
                "name": name,
                "original": registered.original_request,
                "mixed": registered.mixed_request,
                "certificate": registered.registry_entry["certificate"],
            }
        )
        # These are trusted test oracles, stored outside the service directory.
        # Serialization is evidence only; runtime still compiles the mixed
        # schema natively and verifies its certified fingerprint.
        for side, compiled in (
            ("reference", registered.reference_compiled),
            ("mixed", registered.mixed_compiled),
        ):
            (evidence_dir / f"{name}.{side}.json").write_text(
                compiled.serialize_json(), encoding="utf-8"
            )
    registry_path = args.output / "service" / "scheme31-registry.json"
    registrar.write_registry(registry_path)
    (args.output / "trusted-cases.json").write_bytes(canonical_json(cases))
    report = {
        "status": "PREPARED_AND_CERTIFIED",
        "policy": args.policy,
        "deterministic_test_fixture": args.test_cycle,
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "model_vocab_size": runtime.model_vocab_size,
        "real_vocab_entries": len(runtime.vocab_bytes),
        "examples": [row["name"] for row in cases],
        "registry_bytes": registry_path.stat().st_size,
        "runtime_directory": str((args.output / "service").resolve()),
        "trained_27b_verified": False,
        "commit_created": False,
    }
    marker.write_bytes(canonical_json(report))
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--native-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", default=EXTENDED_POLICY)
    parser.add_argument("--test-cycle", action="store_true")
    parser.add_argument(
        "--preserve-xml-delimiters",
        action="store_true",
        help="build a fresh 132-byte subgroup profile for native Qwen XML tools",
    )
    parser.add_argument("--compiler-threads", type=int, default=8)
    parser.add_argument("--compiler-cache-mb", type=int, default=512)
    parser.add_argument("--disable-compiler-cache", action="store_true")
    parser.add_argument("--validation-cache-capacity", type=int, default=128)
    parser.add_argument("--admission-store-capacity", type=int, default=1024)
    parser.add_argument("--verified-cache-capacity", type=int, default=128)
    parser.add_argument("--debug-full-validation", action="store_true")
    parser.add_argument(
        "--legacy-static", action="store_true", help="reproduce the old static demo"
    )
    args = parser.parse_args()
    try:
        prepare(args)
    except Exception as error:
        marker = args.output / "preparation.json"
        if marker.exists():
            marker.write_bytes(
                canonical_json(
                    {
                        "status": "FAILED",
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
            )
        raise


if __name__ == "__main__":
    main()

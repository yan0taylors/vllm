"""Default trusted requests avoid proof work while retaining semantic bindings."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.deployment import file_digest
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY
from mixed_tokenizer.scheme31_rewriter import (
    TrustedConstraintRewriter,
    choice_as_native_grammar,
    load_constraint_handler,
    native_spec,
)
from mixed_tokenizer.scheme31_runtime import Scheme31DynamicRegistry


class RewriteOnlyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.config = self.directory / "constraints.json"
        self.database = self.directory / "unused.sqlite"
        self.source = self.directory / "source"
        self.source.mkdir()
        (self.source / "tokenizer.json").write_text("{}")
        table = bytearray(range(256))
        for first, second in ((ord("g"), ord("i")), (ord("G"), ord("I"))):
            table[first], table[second] = table[second], table[first]
        self.mapping = BytePermutation(bytes(table))
        profile = "11111111-1111-4111-8111-111111111111"
        self.runtime = SimpleNamespace(
            profile_id=profile,
            artifact_digest="a" * 64,
            model_vocab_size=257,
            permutation_commitment=self.mapping.commitment(profile),
            control_ids={"tokenizer_eos": [256], "generation_eos": [256]},
            source_files_sha256={
                "tokenizer.json": file_digest(self.source / "tokenizer.json")
            },
        )

    def rewriter(self, **options):
        return TrustedConstraintRewriter(
            self.runtime, self.mapping, policy=EXTENDED_POLICY, **options
        )

    def test_distinct_tokenizer_and_generation_eos_follow_native_union(self):
        from vllm.sampling_params import SamplingParams

        from mixed_tokenizer.scheme31_config import native_stop_ids

        roles = {"tokenizer_eos": [163585], "generation_eos": [163586]}
        native = SamplingParams()
        native.update_from_generation_config({"eos_token_id": 163586}, 163585)
        self.assertEqual(native_stop_ids(roles), sorted(native.all_stop_token_ids))
        self.runtime.control_ids = roles
        self.assertEqual(self.rewriter().native_stops, [163585, 163586])
        self.assertEqual(roles["tokenizer_eos"], [163585])
        self.assertEqual(roles["generation_eos"], [163586])

    def deploy(self, **options):
        self.rewriter(**options).write_dynamic_config(self.config, self.database)
        return Scheme31DynamicRegistry.from_file(self.config)

    def test_default_export_has_no_full_ti_digest_or_proof_database(self):
        registry = self.deploy()
        self.assertIsNone(registry.store)
        self.assertFalse(self.database.exists())
        document = load_json(self.config)
        self.assertEqual(document["format"], "scheme31-dynamic-v3")
        self.assertEqual(
            document["permutation_commitment"], self.runtime.permutation_commitment
        )
        self.assertNotIn("verification_options", document)
        for key in ("tokenizer_info_digest", "reference_tokenizer_info_digest"):
            self.assertIsNone(document[key])
        self.assertFalse(registry.verification_options["debug_ab_validation"])
        self.assertFalse(registry.verification_options["debug_ti_validation"])

    def test_default_loader_and_requests_do_not_import_any_proof_or_native_compiler(
        self,
    ):
        self.deploy()
        # A clean interpreter catches imports as well as actual calls. The
        # fixture runtime intentionally has no vocab_bytes: default rewriting
        # has no reason to ask for any token spelling at all.
        script = r"""
import builtins, json, sys
from pathlib import Path
from types import SimpleNamespace
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_rewriter import load_constraint_handler
original_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'xgrammar', 'transformers', 'vllm', 'torch'} or name.endswith(('scheme31_registration', 'scheme31_verified')):
        raise AssertionError('forbidden default import: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded
data = json.loads(sys.argv[1])
runtime = SimpleNamespace(**data['runtime'])
handler = load_constraint_handler(runtime, BytePermutation(bytes(data['table'])), Path(data['config']), source_dir=Path(data['source']))
result = handler.register('regex', '[gi]+', stop_token_ids=[256])
assert result.registry_entry is None and result.reference_compiled is None and result.mixed_compiled is None
assert result.mixed_request['regex']
assert handler.register('choice', ['gig', 'go']).mixed_request['grammar']
assert not Path(data['database']).exists()
"""
        payload = {
            "runtime": vars(self.runtime),
            "table": list(self.mapping.table),
            "config": str(self.config),
            "source": str(self.source),
            "database": str(self.database),
        }
        result = subprocess.run(
            [sys.executable, "-B", "-c", script, json.dumps(payload)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_lightweight_choice_formatter_matches_native_all_unicode_and_boundaries(
        self,
    ):
        from vllm.v1.structured_output.utils import choice_as_grammar

        # Pure Python string conversion accepts every code point, including
        # lone surrogate values. This verifies formatting only; the semantic
        # frontend still rejects invalid UTF-8 before request forwarding.
        every_code_point = "".join(map(chr, range(0x110000)))
        cases = [
            [every_code_point],
            [],
            [""],
            ['\\"\n\r\t\x00\x01\x7f', "g|i", "中文😀", "\u2028\u2029", "\\u1234"],
            [chr(value) for value in range(256)],
        ]
        for values in cases:
            self.assertEqual(
                choice_as_native_grammar(values), choice_as_grammar(values)
            )

    def test_six_native_entries_preserve_effective_entry_and_schema_order(self):
        from vllm.v1.structured_output.utils import choice_as_grammar

        handler = self.rewriter()
        cases = [
            ("regex", "[gi]*", "regex"),
            ("grammar", 'root ::= "gig"', "grammar"),
            (
                "json",
                {
                    "type": "object",
                    "properties": {"z": {"const": "gig"}, "a": {"type": "boolean"}},
                    "required": ["z", "a"],
                    "additionalProperties": False,
                },
                "json",
            ),
            ("json_object", True, "json"),
            ("choice", ["gig", "go"], "grammar"),
            (
                "structural_tag",
                {
                    "structures": [
                        {"begin": "<g>", "schema": {"const": "gig"}, "end": "</g>"}
                    ],
                    "triggers": ["<g>"],
                },
                "structural_tag",
            ),
        ]
        for kind, specification, effective in cases:
            with self.subTest(kind=kind):
                original = copy.deepcopy(specification)
                result = handler.register(kind, specification)
                self.assertEqual(set(result.mixed_request), {effective})
                self.assertEqual(specification, original)
                self.assertIsNone(result.registry_entry)
                if kind == "choice":
                    self.assertEqual(
                        result.mixed_request[effective],
                        choice_as_grammar(["igi", "io"]),
                    )
                if kind == "json_object":
                    self.assertEqual(
                        result.mixed_request[effective],
                        native_spec("json", {"type": "object"}),
                    )
                if kind == "json":
                    self.assertLess(
                        result.mixed_request[effective].index('"z"'),
                        result.mixed_request[effective].index('"a"'),
                    )

    def test_deterministic_semantic_rejections_and_invalid_stop_ids_remain(self):
        handler = self.rewriter()
        with self.assertRaises(ValueError):
            handler.register("regex", r"(g)\1")
        for invalid in (-1, 257, True, "256"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                handler.register("regex", "g", stop_token_ids=[invalid])

    def test_wrong_mapping_or_runtime_binding_rejects_before_request(self):
        registry = self.deploy()
        with self.assertRaises(ValueError):
            TrustedConstraintRewriter.from_registry(
                self.runtime, BytePermutation(bytes(range(256))), registry
            )
        for key, bad in (("artifact_digest", "b" * 64), ("model_vocab_size", 258)):
            runtime = SimpleNamespace(**(vars(self.runtime) | {key: bad}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                TrustedConstraintRewriter.from_registry(runtime, self.mapping, registry)

    def test_source_binding_is_kept_without_reference_hf_loading(self):
        self.deploy()
        (self.source / "tokenizer.json").write_text('{"different": true}')
        with self.assertRaisesRegex(ValueError, "original tokenizer"):
            load_constraint_handler(
                self.runtime, self.mapping, self.config, source_dir=self.source
            )

    def test_historical_ti_digest_is_retained_without_recomputing_snapshot(self):
        registry = self.deploy(
            tokenizer_info_digest="b" * 64,
        )
        with patch(
            "mixed_tokenizer.scheme31_verified.ValidatedTokenizer",
            side_effect=AssertionError("full scan"),
        ):
            handler = TrustedConstraintRewriter.from_registry(
                self.runtime, self.mapping, registry
            )
            self.assertEqual(handler._base_binding["tokenizer_info_digest"], "b" * 64)
        self.assertIsNone(registry.store)

    def test_debug_option_does_not_change_exported_artifact_identity(self):
        self.deploy()
        alternate = self.directory / "alternate.json"
        self.rewriter(
            verification_options={
                "debug_ti_validation": True,
                "debug_full_validation": False,
                "verified_cache_capacity": 128,
            }
        ).write_dynamic_config(alternate, self.database)
        self.assertEqual(self.config.read_bytes(), alternate.read_bytes())

    def test_same_artifact_default_and_local_ab_debug_never_open_or_write_store(self):
        from mixed_tokenizer.scheme31_certificate import build_raw_tokenizer_info
        from mixed_tokenizer.scheme31_registration import ConstraintRegistrar

        words = [bytes([value]) for value in range(256)] + [b"<eos>"]
        self.runtime.vocab_bytes = {
            token_id: self.mapping.apply(word) for token_id, word in enumerate(words)
        }
        reference = build_raw_tokenizer_info(
            words, vocab_size=257, stop_token_ids=[256]
        )
        self.deploy()
        before = self.config.read_bytes()
        with (
            patch(
                "mixed_tokenizer.scheme31_store.AdmissionStore.__init__",
                side_effect=AssertionError("no debug DB"),
            ),
            patch("transformers.AutoTokenizer.from_pretrained", return_value=object()),
            patch("xgrammar.TokenizerInfo.from_huggingface", return_value=reference),
        ):
            plain = load_constraint_handler(
                self.runtime, self.mapping, self.config, source_dir=self.source
            )
            debug = load_constraint_handler(
                self.runtime,
                self.mapping,
                self.config,
                source_dir=self.source,
                debug_ab_validation=True,
            )
            plain_result = plain.register("regex", "g")
            debug_result = debug.register("regex", "g")
        self.assertIsInstance(plain, TrustedConstraintRewriter)
        self.assertIsInstance(debug, ConstraintRegistrar)
        self.assertEqual(plain_result.mixed_request, debug_result.mixed_request)
        self.assertIsNotNone(debug_result.registry_entry["certificate"])
        self.assertIsNone(debug._store)
        self.assertEqual(self.config.read_bytes(), before)
        self.assertFalse(self.database.exists())

    def test_old_artifact_debug_flags_do_not_select_local_debug_or_open_db(self):
        self.deploy()
        document = load_json(self.config)
        document["verification_options"] = {
            "debug_ab_validation": True,
            "debug_ti_validation": True,
            "debug_full_validation": True,
            "verified_cache_capacity": 128,
        }
        self.config.write_bytes(canonical_json(document))
        with patch(
            "mixed_tokenizer.scheme31_store.AdmissionStore.__init__",
            side_effect=AssertionError("no legacy DB"),
        ):
            handler = load_constraint_handler(
                self.runtime, self.mapping, self.config, source_dir=self.source
            )
        self.assertIsInstance(handler, TrustedConstraintRewriter)
        self.assertFalse(self.database.exists())

    def test_ab_flag_cannot_silently_select_the_rewrite_only_implementation(self):
        with self.assertRaisesRegex(ValueError, "A/B debug"):
            self.rewriter(
                verification_options={
                    "debug_ab_validation": True,
                    "debug_full_validation": False,
                    "verified_cache_capacity": 128,
                }
            )

    def test_existing_registrar_loader_delegates_default_without_reference_info(self):
        from mixed_tokenizer.scheme31_registration import ConstraintRegistrar

        self.deploy()
        with patch(
            "mixed_tokenizer.scheme31_registration.ValidatedTokenizer",
            side_effect=AssertionError("full scan"),
        ):
            handler = ConstraintRegistrar.from_dynamic_config(
                self.runtime, self.mapping, None, self.config
            )
        self.assertIsInstance(handler, TrustedConstraintRewriter)

    def test_client_startup_selects_rewriter_without_requiring_a_store_asset(self):
        from mixed_tokenizer.client import TrustedInferenceClient

        self.deploy()
        context = SimpleNamespace(
            runtime=self.runtime,
            permutation=self.mapping,
            manifest={"assets": {"admission_config": "constraints.json"}},
            asset_path=lambda name: (
                self.config
                if name == "admission_config"
                else self.fail("unexpected asset")
            ),
        )
        with (
            patch(
                "mixed_tokenizer.scheme31_trusted_loader.load_trusted_runtime",
                return_value=context,
            ),
            patch.object(TrustedInferenceClient, "_initialize") as initialize,
        ):
            TrustedInferenceClient.from_startup(
                self.source, self.config, self.directory, enable_constraints=True
            )
        self.assertIsInstance(initialize.call_args.args[-1], TrustedConstraintRewriter)


if __name__ == "__main__":
    unittest.main()

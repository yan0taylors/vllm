"""Admission regressions at the cheapest level that still compiles native code.

The small vocabulary is deliberate: these tests catch registry/stop/byte-table
binding errors. The separate real service suite checks the complete model table.
No certificate or native XGrammar compiler is mocked.
"""

from __future__ import annotations

import copy
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import xgrammar as xgr

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_certificate import (
    build_raw_tokenizer_info,
    certify_compiled_pair,
    tokenizer_info_digest,
)
from mixed_tokenizer.scheme31_runtime import (
    COMPILER_OPTIONS,
    REGISTRY_ENV,
    Scheme31Registry,
    Scheme31Runtime,
)
from mixed_tokenizer.service import service_environment
from mixed_tokenizer.service_guard import validate_completion_request
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


class Scheme31AdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = "3b994b35-3d0d-422c-8654-f03e13719b60"
        cls.mixed = SimpleNamespace(
            profile_id=cls.profile,
            artifact_digest="a" * 64,
            model_vocab_size=5,
            vocab_bytes={0: b"a", 1: b"b", 2: b"<added>", 3: b"<eos>"},
            control_ids={"tokenizer_eos": [3]},
        )
        ti = build_raw_tokenizer_info(
            cls.mixed.vocab_bytes, vocab_size=5, stop_token_ids=[3]
        )
        compiler = xgr.GrammarCompiler(ti, **COMPILER_OPTIONS)
        cls.compiled = compiler.compile_regex("[ab]*")
        certificate = certify_compiled_pair(
            cls.compiled,
            cls.compiled,
            BytePermutation(bytes(range(256))),
            profile_id=cls.profile,
        )
        cls.document = {
            # This suite exercises the explicitly enabled legacy diagnostic
            # behavior; production-default regressions are in lightweight_runtime.
            "format": "scheme31-registry-v2",
            "verification_options": {
                "debug_ab_validation": True,
                "debug_ti_validation": True,
                "debug_full_validation": False,
                "verified_cache_capacity": 128,
            },
            "profile_id": cls.profile,
            "artifact_digest": cls.mixed.artifact_digest,
            "model_vocab_size": 5,
            "tokenizer_info_digest": tokenizer_info_digest(ti),
            "compiler_options": dict(COMPILER_OPTIONS),
            "disable_any_whitespace": False,
            "native_stop_token_ids": [3],
            "entries": [
                {
                    "request_type": "regex",
                    "grammar_spec": "[ab]*",
                    "stop_token_ids": [3],
                    "certificate": certificate,
                }
            ],
        }

    def runtime(self, document=None, **overrides):
        options = {
            "disable_any_whitespace": False,
            "num_speculative_tokens": 0,
        } | overrides
        return Scheme31Runtime(
            self.mixed,
            5,
            registry=Scheme31Registry(document or self.document),
            **options,
        )

    def test_raw_vocabulary_keeps_added_spelling_and_native_padding(self):
        runtime = self.runtime()
        self.assertEqual(
            runtime.tokenizer_info.decoded_vocab,
            [
                b"a",
                b"b",
                b"<added>",
                b"<eos>",
                b"",
            ],
        )
        self.assertEqual(runtime.tokenizer_info.stop_token_ids, [3])
        self.assertEqual(runtime.tokenizer_info.special_token_ids, [4])
        compiled = runtime.create_compiler().compile_regex("[ab]*")
        runtime.admit_compiled("regex", "[ab]*", compiled, {3})

    def test_registry_rejects_missing_profile_ti_options_and_stop_bindings(self):
        for field, value in (
            ("profile_id", "b0d0d753-fbee-40ae-952d-f022d80b3ef5"),
            ("artifact_digest", "b" * 64),
            ("tokenizer_info_digest", "b" * 64),
            ("model_vocab_size", 6),
            ("disable_any_whitespace", True),
            ("native_stop_token_ids", []),
            ("compiler_options", COMPILER_OPTIONS | {"max_threads": 0}),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.runtime(copy.deepcopy(self.document) | {field: value})
        runtime = self.runtime()
        for spec, stops in (("[ab]+", {3}), ("[ab]*", {2, 3}), ("[ab]*", {2})):
            with self.subTest(spec=spec, stops=stops), self.assertRaises(ValueError):
                runtime.admit_compiled("regex", spec, self.compiled, stops)
        with self.assertRaises(ValueError):
            self.runtime(num_speculative_tokens=1)

    def test_foreign_compiler_product_rejects_before_matcher_publication(self):
        runtime = self.runtime()
        other = xgr.GrammarCompiler(runtime.tokenizer_info, **COMPILER_OPTIONS)
        with self.assertRaises(ValueError):
            runtime.admit_compiled("regex", "[ab]*", other.compile_regex("a+"), {3})

    def test_empty_regex_remains_distinct_from_json_empty_string_value(self):
        runtime = self.runtime()
        compiler = xgr.GrammarCompiler(runtime.tokenizer_info, **COMPILER_OPTIONS)
        cases = [
            ("regex", "", compiler.compile_regex("")),
            ("json", '{"const": ""}', compiler.compile_json_schema('{"const": ""}')),
        ]
        document = copy.deepcopy(self.document)
        document["entries"] = []
        for kind, spec, compiled in cases:
            certificate = certify_compiled_pair(
                compiled,
                compiled,
                BytePermutation(bytes(range(256))),
                profile_id=self.profile,
            )
            document["entries"].append(
                {
                    "request_type": kind,
                    "grammar_spec": spec,
                    "stop_token_ids": [3],
                    "certificate": certificate,
                }
            )
        runtime = self.runtime(document)
        compiler = runtime.create_compiler()
        for kind, spec, compiled in cases:
            runtime.registry.validate_http_request({"structured_outputs": {kind: spec}})
            owned = (
                compiler.compile_regex(spec)
                if kind == "regex"
                else compiler.compile_json_schema(spec)
            )
            runtime.admit_compiled(kind, spec, owned, {3})
        empty = xgr.GrammarMatcher(cases[0][2], override_stop_tokens=[3])
        self.assertTrue(empty.is_completed())
        self.assertTrue(empty.accept_token(3))
        json_string = xgr.GrammarMatcher(cases[1][2], override_stop_tokens=[3])
        self.assertFalse(json_string.is_completed())
        self.assertTrue(json_string.accept_string('""'))
        self.assertTrue(json_string.is_completed())

    def test_empty_registry_and_malformed_compiler_options_are_rejected(self):
        for changes in (
            {"entries": []},
            {"compiler_options": []},
            {"compiler_options": None},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                Scheme31Registry(copy.deepcopy(self.document) | changes)

    def test_http_gate_preserves_t02_and_rejects_alias_or_uncertified_inputs(self):
        request = {
            "model": "mixed-tiny",
            "prompt": "mixed-input-v1:{}",
            "structured_outputs": {"regex": "[ab]*"},
        }
        registry = Scheme31Registry(self.document)
        validate_completion_request(request, registry=registry)
        with self.assertRaises(ValueError):
            validate_completion_request(request)
        for changes in (
            {"structured_outputs": {"regex": "[ab]+"}},
            {"structured_outputs": {"choice": ["a", "b"]}},
            {"structured_outputs": {"json": {"type": "string"}}},
            {"structured_outputs": {"json_object": True}},
            {"structured_outputs": {"regex": "[ab]*", "grammar": 'root ::= "a"'}},
            {"structured_outputs": None},
            {"stop_token_ids": [2]},
            {"allowed_token_ids": [0]},
            {"response_format": {"type": "json_object"}},
            {"prompt": "plaintext"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_completion_request(request | changes, registry=registry)

    def test_absent_registry_never_falls_back_to_carrier_tokenizer_info(self):
        tokenizer = SimpleNamespace(mixed=self.mixed)
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            MixedVllmTokenizer.init_xgrammar_backend(
                tokenizer,
                5,
                disable_any_whitespace=False,
                num_speculative_tokens=0,
            )

    def test_service_environment_uses_explicit_registry_and_clears_stale_one(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "registry.json"
            path.write_bytes(canonical_json(self.document))
            with patch.dict(os.environ, {REGISTRY_ENV: str(path)}):
                self.assertNotIn(REGISTRY_ENV, service_environment())
                self.assertEqual(
                    service_environment(scheme31_registry=path)[REGISTRY_ENV],
                    str(path.resolve()),
                )

    def test_native_vllm_backend_consumes_hook_and_rejects_unadmitted_schema(self):
        from vllm.v1.structured_output.backend_types import StructuredOutputOptions
        from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

        runtime = self.runtime()
        tokenizer = SimpleNamespace(
            init_xgrammar_backend=lambda *args, **kwargs: runtime
        )
        config = SimpleNamespace(
            structured_outputs_config=SimpleNamespace(disable_any_whitespace=False),
            model_config=None,
            speculative_config=None,
        )
        backend = XgrammarBackend(config, tokenizer, 5)
        grammar = backend.compile_grammar(StructuredOutputOptions.REGEX, "[ab]*", {3})
        mask = backend.allocate_token_bitmask(1)
        grammar.fill_bitmask(mask, 0)
        self.assertEqual(mask[0, 0].item() & 31, 11)
        self.assertTrue(grammar.accept_tokens("test", [0]))
        grammar.fill_bitmask(mask, 0)
        self.assertEqual(mask[0, 0].item() & 31, 11)
        with self.assertRaises(ValueError):
            backend.compile_grammar(StructuredOutputOptions.REGEX, "a+", {3})


if __name__ == "__main__":
    unittest.main()

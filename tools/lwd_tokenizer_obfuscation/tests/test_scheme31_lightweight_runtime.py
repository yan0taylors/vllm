"""Production defaults omit proof I/O but retain lifecycle and EOS bindings."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import xgrammar as xgr

from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_certificate import (
    build_raw_tokenizer_info,
    certify_compiled_pair,
    tokenizer_info_digest,
)
from mixed_tokenizer.scheme31_config import compiler_options, verification_options
from mixed_tokenizer.scheme31_runtime import (
    DEBUG_TI_ENV,
    Scheme31DynamicRegistry,
    Scheme31Registry,
    Scheme31Runtime,
)
from mixed_tokenizer.scheme31_tokenizer_info import validate_tokenizer_info_metadata


class LightweightRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mixed = SimpleNamespace(
            profile_id="3b994b35-3d0d-422c-8654-f03e13719b60",
            artifact_digest="a" * 64,
            permutation_commitment="c" * 64,
            model_vocab_size=5,
            vocab_bytes={0: b"a", 1: b"b", 2: b"<added>", 3: b"<eos>"},
            control_ids={"tokenizer_eos": [3]},
        )
        ti = build_raw_tokenizer_info(
            cls.mixed.vocab_bytes, vocab_size=5, stop_token_ids=[3]
        )
        compiled = xgr.GrammarCompiler(ti, **compiler_options()).compile_regex("[ab]*")
        cls.digest = tokenizer_info_digest(ti)
        cls.certificate = certify_compiled_pair(
            compiled,
            compiled,
            BytePermutation(bytes(range(256))),
            profile_id=cls.mixed.profile_id,
        )

    def document(self, **changes):
        return {
            "format": "scheme31-registry-v3",
            "profile_id": self.mixed.profile_id,
            "artifact_digest": self.mixed.artifact_digest,
            "permutation_commitment": self.mixed.permutation_commitment,
            "model_vocab_size": 5,
            "tokenizer_info_digest": None,
            "compiler_options": compiler_options(),
            "disable_any_whitespace": False,
            "native_stop_token_ids": [3],
            "entries": [],
        } | changes

    def runtime(self, document=None, *, service_mode=False):
        return Scheme31Runtime(
            self.mixed,
            5,
            disable_any_whitespace=False,
            num_speculative_tokens=0,
            registry=Scheme31Registry(
                document or self.document(), service_mode=service_mode
            ),
        )

    def test_default_compiles_new_and_hot_without_certificates_or_snapshots(self):
        with (
            patch(
                "mixed_tokenizer.scheme31_verified.ValidatedTokenizer",
                side_effect=AssertionError("TI snapshot"),
            ),
            patch(
                "mixed_tokenizer.scheme31_runtime.AdmissionStore",
                side_effect=AssertionError("store opened"),
            ),
            patch.object(
                Scheme31Registry,
                "entry",
                side_effect=AssertionError("certificate lookup"),
            ),
            patch.object(
                xgr.TokenizerInfo,
                "serialize_json",
                side_effect=AssertionError("serialized TI"),
            ),
        ):
            runtime = self.runtime()
            compiler = runtime.create_compiler()
            self.assertIs(type(compiler), xgr.GrammarCompiler)
            for spec in ("a+", "[ab]*", "a+"):
                runtime.registry.validate_http_request(
                    {"structured_outputs": {"regex": spec}}
                )
                self.assertIsNone(runtime.get_admitted_compiled("regex", spec, {3}))
                compiled = compiler.compile_regex(spec)
                runtime.admit_compiled("regex", spec, compiled, {3})
                matcher = xgr.GrammarMatcher(compiled, override_stop_tokens=[3])
                self.assertTrue(matcher.accept_token(0))
            # Hot native products still receive independent mutable matchers.
            a = xgr.GrammarMatcher(compiler.compile_regex("a+"))
            b = xgr.GrammarMatcher(compiler.compile_regex("a+"))
            self.assertTrue(a.accept_token(0))
            self.assertFalse(b.is_completed())
            self.assertEqual(runtime.compiled_cache_info()["size"], 0)

    def test_dynamic_default_does_not_open_or_require_store(self):
        with tempfile.TemporaryDirectory() as temporary:
            document = self.document()
            document.pop("entries")
            document.update(
                format="scheme31-dynamic-v3",
                reference_tokenizer_info_digest=None,
                policy="jf_cjk",
                xgrammar_version="0.2.8",
                validation_cache_capacity=8,
                admission_store=str(Path(temporary) / "missing.sqlite"),
                admission_store_capacity=8,
            )
            with patch(
                "mixed_tokenizer.scheme31_runtime.AdmissionStore",
                side_effect=AssertionError("store opened"),
            ):
                registry = Scheme31DynamicRegistry(document)
                self.assertIsNone(registry.store)
                self.assertFalse(registry.store_path.exists())
                registry.validate_http_request({"structured_outputs": {"regex": "a+"}})

    def test_deployment_bindings_remain_required(self):
        for key, value in (
            ("profile_id", "b0d0d753-fbee-40ae-952d-f022d80b3ef5"),
            ("artifact_digest", "b" * 64),
            ("permutation_commitment", "d" * 64),
            ("model_vocab_size", 6),
            ("disable_any_whitespace", True),
            ("native_stop_token_ids", []),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.runtime(self.document(**{key: value}))
        with (
            patch(
                "mixed_tokenizer.scheme31_config.importlib.metadata.version",
                return_value="0.2.9",
            ),
            self.assertRaisesRegex(ValueError, "0.2.8"),
        ):
            self.runtime()

    def test_invalid_request_shape_and_stop_context_still_reject(self):
        runtime = self.runtime()
        for kind, spec, stops in (
            ("choice", "a", {3}),
            ("regex", [], {3}),
            ("regex", "a+", {2}),
            ("regex", "a+", {5}),
        ):
            with (
                self.subTest(kind=kind, spec=spec, stops=stops),
                self.assertRaises(ValueError),
            ):
                runtime.get_admitted_compiled(kind, spec, stops)

    def test_four_fields_read_once_without_touching_vocab(self):
        values = {
            "vocab_type": xgr.VocabType.RAW,
            "vocab_size": 5,
            "add_prefix_space": False,
            "stop_token_ids": [3],
        }
        counts = dict.fromkeys(values, 0)

        class SmallInfo:
            def __getattr__(self, name):
                if name not in values:
                    raise AssertionError(f"unexpected TI field: {name}")
                counts[name] += 1
                return values[name]

        result = validate_tokenizer_info_metadata(SmallInfo(), **values)
        self.assertEqual(result.stop_token_ids, (3,))
        self.assertEqual(counts, dict.fromkeys(values, 1))

    def test_each_wrong_small_field_rejects_after_native_construction(self):
        expected = {
            "vocab_type": xgr.VocabType.RAW,
            "vocab_size": 5,
            "add_prefix_space": False,
            "stop_token_ids": [3],
        }
        for name, value in (
            ("vocab_type", xgr.VocabType.BYTE_LEVEL),
            ("vocab_size", 6),
            ("add_prefix_space", True),
            ("stop_token_ids", [2]),
        ):
            with (
                self.subTest(field=name),
                patch(
                    "mixed_tokenizer.scheme31_certificate.build_raw_tokenizer_info",
                    return_value=SimpleNamespace(**(expected | {name: value})),
                ),
                self.assertRaisesRegex(ValueError, name),
            ):
                self.runtime()

    def test_default_requests_reuse_metadata_instead_of_rereading_properties(self):
        runtime = self.runtime()
        with patch.object(
            xgr.TokenizerInfo,
            "stop_token_ids",
            new_callable=lambda: property(
                lambda self: (_ for _ in ()).throw(AssertionError("reread stops"))
            ),
        ):
            for _ in range(3):
                runtime.get_admitted_compiled("regex", "a+", {3})
                runtime.admit_compiled("regex", "a+", object(), {3})

    def debug_document(self, *, ti_debug=False, full_debug=False):
        return self.document(
            tokenizer_info_digest=self.digest,
            verification_options=verification_options(
                {
                    "debug_ab_validation": True,
                    "debug_ti_validation": ti_debug,
                    "debug_full_validation": full_debug,
                    "verified_cache_capacity": 128,
                }
            ),
            entries=[
                {
                    "request_type": "regex",
                    "grammar_spec": "[ab]*",
                    "stop_token_ids": [3],
                    "certificate": copy.deepcopy(self.certificate),
                }
            ],
        )

    def test_ab_debug_without_ti_debug_retains_admission_and_never_scans_ti(self):
        with patch(
            "mixed_tokenizer.scheme31_certificate._tokenizer",
            side_effect=AssertionError("full TI scan"),
        ):
            runtime = self.runtime(self.debug_document())
            compiled = runtime.create_compiler().compile_regex("[ab]*")
            runtime.admit_compiled("regex", "[ab]*", compiled, {3})
            self.assertIsNotNone(runtime.get_admitted_compiled("regex", "[ab]*", {3}))
            with self.assertRaises(ValueError):
                runtime.get_admitted_compiled("regex", "a+", {3})
            with self.assertRaises(ValueError):
                runtime.admit_compiled(
                    "regex",
                    "[ab]*",
                    xgr.GrammarCompiler(runtime.tokenizer_info).compile_regex("[ab]*"),
                    {3},
                )

    def test_ti_debug_is_independent_and_rejects_full_digest_mismatch(self):
        options = verification_options() | {"debug_ti_validation": True}
        runtime = self.runtime(
            self.document(
                tokenizer_info_digest=self.digest, verification_options=options
            )
        )
        self.assertIs(type(runtime.create_compiler()), xgr.GrammarCompiler)
        with self.assertRaisesRegex(ValueError, "certified table"):
            self.runtime(
                self.document(
                    tokenizer_info_digest="b" * 64, verification_options=options
                )
            )

    def test_missing_debug_digest_and_changed_certificate_binding_reject(self):
        with self.assertRaises(ValueError):
            self.runtime(self.debug_document() | {"tokenizer_info_digest": None})
        document = self.debug_document()
        document["tokenizer_info_digest"] = "b" * 64
        runtime = self.runtime(document)
        with self.assertRaisesRegex(ValueError, "different TokenizerInfo"):
            runtime.get_admitted_compiled("regex", "[ab]*", {3})

    def test_legacy_options_normalize_and_full_debug_conflicts_reject(self):
        legacy = {"debug_full_validation": False, "verified_cache_capacity": 128}
        self.assertEqual(verification_options(legacy), verification_options())
        full = verification_options(legacy | {"debug_full_validation": True})
        self.assertTrue(full["debug_ab_validation"])
        self.assertTrue(full["debug_ti_validation"])
        for change in ({"debug_ab_validation": False}, {"debug_ti_validation": False}):
            with self.assertRaises(ValueError):
                verification_options(legacy | {"debug_full_validation": True} | change)
        for change in (
            {"debug_ab_validation": 0},
            {"debug_ti_validation": "false"},
            {"unknown": True},
        ):
            with self.assertRaises(ValueError):
                verification_options(legacy | change)

    def test_service_ignores_artifact_debug_options_and_never_opens_proof_store(self):
        document = self.debug_document()
        document.pop("entries")
        document.update(
            format="scheme31-dynamic-v3",
            reference_tokenizer_info_digest=self.digest,
            policy="jf_cjk",
            xgrammar_version="0.2.8",
            validation_cache_capacity=8,
            admission_store="/nonexistent/diagnostic.sqlite",
            admission_store_capacity=8,
        )
        with (
            patch.dict(os.environ, {DEBUG_TI_ENV: "0"}),
            patch(
                "mixed_tokenizer.scheme31_runtime.AdmissionStore",
                side_effect=AssertionError("opened proof store"),
            ),
        ):
            registry = Scheme31DynamicRegistry(document, service_mode=True)
            self.assertIsNone(registry.store)
            self.assertFalse(registry.verification_options["debug_ab_validation"])
            self.assertFalse(registry.verification_options["debug_ti_validation"])
            self.assertNotIn("verification_options", registry.binding)
            registry.validate_http_request(
                {"structured_outputs": {"regex": "new-schema"}}
            )
            with patch(
                "mixed_tokenizer.scheme31_certificate._tokenizer",
                side_effect=AssertionError("full TI scan"),
            ):
                runtime = Scheme31Runtime(
                    self.mixed,
                    5,
                    disable_any_whitespace=False,
                    num_speculative_tokens=0,
                    registry=registry,
                )
                self.assertIs(type(runtime.create_compiler()), xgr.GrammarCompiler)
                self.assertIsNone(
                    runtime.get_admitted_compiled("regex", "new-schema", {3})
                )

    def test_service_ti_debug_requires_no_preexported_digest_or_new_artifact(self):
        document = self.document()
        with patch.dict(os.environ, {DEBUG_TI_ENV: "1"}):
            runtime = self.runtime(document, service_mode=True)
            self.assertTrue(runtime.verification_options["debug_ti_validation"])
            self.assertIs(type(runtime.create_compiler()), xgr.GrammarCompiler)
        with patch.dict(os.environ, {DEBUG_TI_ENV: "0"}):
            runtime = self.runtime(document, service_mode=True)
            self.assertFalse(runtime.verification_options["debug_ti_validation"])
        self.assertNotIn("verification_options", document)
        self.assertIsNone(document["tokenizer_info_digest"])

    def test_service_debug_detects_actual_bytes_mismatch_without_external_digest(self):
        wrong_info = build_raw_tokenizer_info(
            self.mixed.vocab_bytes | {0: b"wrong"}, vocab_size=5, stop_token_ids=[3]
        )
        with (
            patch.dict(os.environ, {DEBUG_TI_ENV: "1"}),
            patch(
                "mixed_tokenizer.scheme31_certificate.build_raw_tokenizer_info",
                return_value=wrong_info,
            ),
            self.assertRaisesRegex(ValueError, "bytes differ"),
        ):
            self.runtime(service_mode=True)

    def test_service_debug_detects_wrong_trie_contents_without_external_digest(self):
        reference = build_raw_tokenizer_info(
            self.mixed.vocab_bytes, vocab_size=5, stop_token_ids=[3]
        )
        serialized = json.loads(reference.serialize_json())
        # Native deserialize validates the range-vector length but accepts this
        # wrong value. The local independent debug reconstruction must catch it.
        serialized["trie_subtree_nodes_range"][0] = 0
        wrong = xgr.TokenizerInfo.deserialize_json(json.dumps(serialized))
        with (
            patch.dict(os.environ, {DEBUG_TI_ENV: "1"}),
            patch(
                "mixed_tokenizer.scheme31_certificate.build_raw_tokenizer_info",
                side_effect=[wrong, reference],
            ),
            self.assertRaisesRegex(ValueError, "local reconstruction"),
        ):
            self.runtime(service_mode=True)

    def test_invalid_local_ti_debug_switch_rejects(self):
        with (
            patch.dict(os.environ, {DEBUG_TI_ENV: "sometimes"}),
            self.assertRaisesRegex(ValueError, DEBUG_TI_ENV),
        ):
            self.runtime(service_mode=True)

    def test_portable_service_config_accepts_unused_relative_store_locator(self):
        document = self.document()
        document.pop("entries")
        document.update(
            format="scheme31-dynamic-v3",
            reference_tokenizer_info_digest=None,
            policy="jf_cjk",
            xgrammar_version="0.2.8",
            validation_cache_capacity=8,
            admission_store="admission.sqlite3",
            admission_store_capacity=8,
        )
        with patch(
            "mixed_tokenizer.scheme31_runtime.AdmissionStore",
            side_effect=AssertionError("opened unused DB"),
        ):
            registry = Scheme31DynamicRegistry(document, service_mode=True)
            self.assertIsNone(registry.store)
            registry.validate_http_request({"structured_outputs": {"regex": "a+"}})
        with self.assertRaisesRegex(ValueError, "absolute local path"):
            Scheme31DynamicRegistry(document)


if __name__ == "__main__":
    unittest.main()

"""Verify explicitly enabled A/B proof and the engine debug trust boundary.

Use real native compiler products. Instrument expensive verification entry
points to detect repeated work and unintended B/C checks, without wall-clock
thresholds or replacing the native compilation results.
"""

from __future__ import annotations

import copy
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_scheme31_registration as fixtures
import xgrammar as xgr

from mixed_tokenizer import scheme31_certificate as certificates
from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_certificate import (
    CertificateError,
    build_raw_tokenizer_info,
    certify_compiled_pair,
    verify_compiled_binding,
)
from mixed_tokenizer.scheme31_registration import ConstraintRegistrar
from mixed_tokenizer.scheme31_runtime import Scheme31Registry, Scheme31Runtime
from mixed_tokenizer.scheme31_schema import rewrite_constraint
from mixed_tokenizer.scheme31_verified import ValidatedPairContext, ValidatedTokenizer


class MinimalVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.RegistrationTests.setUpClass()
        cls.fixture = fixtures.RegistrationTests
        cls.profile = cls.fixture.runtime.profile_id

    def contexts(self, *, debug=False):
        reference = ValidatedTokenizer(self.fixture.info)
        mixed_info = build_raw_tokenizer_info(
            self.fixture.runtime.vocab_bytes,
            vocab_size=self.fixture.runtime.model_vocab_size,
            stop_token_ids=self.fixture.runtime.control_ids["tokenizer_eos"],
        )
        mixed = ValidatedTokenizer(mixed_info)
        pair = ValidatedPairContext(
            reference,
            mixed,
            self.fixture.mapping,
            profile_id=self.profile,
            debug_full_validation=debug,
        )
        compilers = [
            context.create_compiler(
                max_threads=8, cache_enabled=True, cache_limit_bytes=65536
            )
            for context in (reference, mixed)
        ]
        return reference, mixed, pair, compilers

    def compile_pair(self, compilers, regex="[gh]*j[gh]*"):
        return (
            compilers[0].compile_regex(regex),
            compilers[1].compile_regex(
                rewrite_constraint(
                    "regex", regex, self.fixture.mapping, policy="jf_cjk"
                )
            ),
        )

    def test_fixed_tokenizer_snapshots_are_not_repeated_for_new_schemas(self):
        with patch.object(
            certificates, "_tokenizer", wraps=certificates._tokenizer
        ) as snapshots:
            _, mixed, context, compilers = self.contexts()
            self.assertEqual(snapshots.call_count, 2)
            for regex in ("[gh]*j[gh]*", "[gh]*k[gh]*", "[gh]*j[gh]*"):
                pair = self.compile_pair(compilers, regex)
                certificate = context.certify(*pair)
                mixed.verify(pair[1], certificate, self.profile)
                self.assertEqual(snapshots.call_count, 2)
        # The optimized result has the same complete legacy certificate, not a
        # sampled or reduced-mask claim that merely runs faster.
        self.assertEqual(
            certificate,
            certify_compiled_pair(*pair, self.fixture.mapping, profile_id=self.profile),
        )

    def test_debug_repeats_full_validation_and_preserves_certificate(self):
        _, mixed, context, compilers = self.contexts(debug=True)
        pair = self.compile_pair(compilers)
        with patch.object(
            certificates, "_tokenizer", wraps=certificates._tokenizer
        ) as snapshots:
            certificate = context.certify(*pair)
            self.assertEqual(snapshots.call_count, 2)
            mixed.verify(pair[1], certificate, self.profile, debug_full_validation=True)
            self.assertEqual(snapshots.call_count, 3)
        self.assertEqual(
            certificate,
            certify_compiled_pair(*pair, self.fixture.mapping, profile_id=self.profile),
        )

    def test_foreign_context_and_unowned_compiled_products_cannot_use_snapshot(self):
        _, mixed, context, compilers = self.contexts()
        pair = self.compile_pair(compilers)
        certificate = context.certify(*pair)
        alternate = ValidatedTokenizer(mixed.tokenizer_info)
        foreign = alternate.create_compiler(
            max_threads=1, cache_enabled=False
        ).compile_regex(
            rewrite_constraint(
                "regex", "[gh]*j[gh]*", self.fixture.mapping, policy="jf_cjk"
            )
        )
        with self.assertRaises(CertificateError):
            mixed.verify(foreign, certificate, self.profile)
        unowned = xgr.CompiledGrammar.deserialize_json(
            pair[1].serialize_json(), mixed.tokenizer_info
        )
        with self.assertRaises(CertificateError):
            mixed.verify(unowned, certificate, self.profile)
        # Unowned products remain inspectable by the deliberately full legacy
        # function; absence of a provenance ticket is not mathematical failure.
        verify_compiled_binding(unowned, certificate, self.profile)

    def test_same_profile_and_vocab_width_do_not_authorize_different_tokenizer(self):
        _, mixed, context, compilers = self.contexts()
        pair = self.compile_pair(compilers)
        certificate = context.certify(*pair)
        words = dict(self.fixture.runtime.vocab_bytes)
        words[103], words[104] = words[104], words[103]
        other = ValidatedTokenizer(
            build_raw_tokenizer_info(
                words,
                vocab_size=self.fixture.runtime.model_vocab_size,
                stop_token_ids=[256],
            )
        )
        foreign = other.create_compiler(
            max_threads=1, cache_enabled=False
        ).compile_regex(
            rewrite_constraint(
                "regex", "[gh]*j[gh]*", self.fixture.mapping, policy="jf_cjk"
            )
        )
        with self.assertRaises(CertificateError):
            mixed.verify(foreign, certificate, self.profile)

    def test_context_captures_tokenizer_and_does_not_expose_mutable_owner_wrapper(self):
        original = build_raw_tokenizer_info(
            [b"g", b"h", b"<eos>"], vocab_size=3, stop_token_ids=[2]
        )
        other = build_raw_tokenizer_info(
            [b"x", b"y", b"<eos>"], vocab_size=3, stop_token_ids=[2]
        )
        context = ValidatedTokenizer(original)
        digest = context.digest
        original._init_handle(other._handle)
        exposed = context.tokenizer_info
        exposed._init_handle(other._handle)
        self.assertEqual(context.digest, digest)
        self.assertEqual(context.tokenizer_info.decoded_vocab, [b"g", b"h", b"<eos>"])
        compiled = context.create_compiler(
            max_threads=1, cache_enabled=False
        ).compile_regex("g")
        context.validate_origin(compiled)
        matcher = xgr.GrammarMatcher(compiled)
        self.assertTrue(matcher.accept_token(0))
        self.assertFalse(matcher.accept_token(1))

    def test_caller_handle_replacement_does_not_poison_owned_original(self):
        _, mixed, context, compilers = self.contexts()
        pair = self.compile_pair(compilers)
        certificate = context.certify(*pair)
        replacement = compilers[1].compile_regex("z*")
        exposed = copy.copy(pair[1])
        exposed._init_handle(replacement._handle)
        with self.assertRaises(CertificateError):
            mixed.verify(exposed, certificate, self.profile)
        mixed.verify(pair[1], certificate, self.profile)
        self.assertTrue(xgr.GrammarMatcher(pair[1]).accept_token(ord("j")))

    def test_explicit_full_verifier_rejects_wrong_actual_grammar_or_certificate(self):
        _, mixed, context, compilers = self.contexts()
        pair = self.compile_pair(compilers)
        certificate = context.certify(*pair)
        with self.assertRaises(CertificateError):
            mixed.verify(compilers[1].compile_regex("z*"), certificate, self.profile)
        modified = copy.deepcopy(certificate)
        modified["mixed_compiled_sha256"] = "0" * 64
        with self.assertRaises(CertificateError):
            mixed.verify(pair[1], modified, self.profile)

    def test_returned_certificate_lists_cannot_mutate_retained_tokenizer_facts(self):
        _, mixed, context, compilers = self.contexts()
        pair = self.compile_pair(compilers)
        certificate = context.certify(*pair)
        expected = copy.deepcopy(certificate)
        certificate["stop_token_ids"].clear()
        certificate["special_token_ids"].append(0)
        self.assertEqual(context.certify(*pair), expected)
        mixed.verify(pair[1], expected, self.profile)
        self.assertEqual(mixed.tokenizer_info.stop_token_ids, [256])

    def test_clearing_native_caches_preserves_existing_owned_artifacts(self):
        _, mixed, context, compilers = self.contexts()
        pair = self.compile_pair(compilers)
        certificate = context.certify(*pair)
        for compiler in compilers:
            compiler.clear_cache()
        # Evicting native construction caches must not revoke an independently
        # retained artifact or share any mutable Matcher state with a new one.
        mixed.verify(pair[1], certificate, self.profile)
        rebuilt = self.compile_pair(compilers)
        self.assertEqual(context.certify(*rebuilt), certificate)
        self.assertTrue(xgr.GrammarMatcher(pair[1]).accept_token(ord("j")))

    def test_known_native_trie_divergence_rejects_with_debug_disabled(self):
        table = bytearray(range(256))
        table[ord("g")], table[ord("h")] = table[ord("h")], table[ord("g")]
        permutation = BytePermutation(bytes(table))
        words = [b"a", b"ag", b"ahxag", b"<eos>"]
        contexts = [
            ValidatedTokenizer(
                build_raw_tokenizer_info(vocab, vocab_size=4, stop_token_ids=[3])
            )
            for vocab in (words, [permutation.apply(word) for word in words])
        ]
        context = ValidatedPairContext(
            *contexts,
            permutation,
            profile_id=self.profile,
            debug_full_validation=False,
        )
        pair = [
            ctx.create_compiler(max_threads=8, cache_enabled=True).compile_regex(regex)
            for ctx, regex in zip(contexts, ("ahxag", "agxah"), strict=True)
        ]
        with self.assertRaises(CertificateError):
            context.certify(*pair)


class MinimalRuntimeTests(unittest.TestCase):
    """Exercise actual admission evidence and cache ownership across requests."""

    @classmethod
    def setUpClass(cls):
        fixtures.RegistrationTests.setUpClass()
        cls.fixture = fixtures.RegistrationTests

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def deploy(self, *, debug=False, capacity=2, store_capacity=8):
        registrar = ConstraintRegistrar(
            self.fixture.runtime,
            self.fixture.mapping,
            self.fixture.info,
            policy="jf_cjk",
            verification_options={
                "debug_full_validation": debug,
                "verified_cache_capacity": capacity,
            },
        )
        config = self.directory / "dynamic.json"
        registrar.write_dynamic_config(
            config, self.directory / "admission.sqlite", max_entries=store_capacity
        )
        registry = Scheme31Registry.from_file(config)
        runtime = Scheme31Runtime(
            self.fixture.runtime,
            self.fixture.runtime.model_vocab_size,
            registry=registry,
            disable_any_whitespace=False,
            num_speculative_tokens=0,
        )
        return registrar, registry, runtime, runtime.create_compiler()

    def admit(self, deployment, regex="[gh]*j[gh]*"):
        registrar, _, runtime, compiler = deployment
        registration = registrar.register("regex", regex)
        spec = registration.mixed_request["regex"]
        compiled = compiler.compile_regex(spec)
        runtime.admit_compiled("regex", spec, compiled, {256})
        return spec, compiled, registration

    def test_default_online_new_and_repeated_schemas_never_resnapshot_vocabulary(self):
        deployment = self.deploy()
        _, _, runtime, _ = deployment
        self.assertFalse(runtime.verification_options["debug_full_validation"])
        with patch.object(
            certificates, "_tokenizer", wraps=certificates._tokenizer
        ) as snapshots:
            for regex in ("[gh]*j[gh]*", "[gh]*k[gh]*"):
                spec, _, _ = self.admit(deployment, regex)
                # Once the actual artifact is accepted, repeat requests retain
                # evidence checks but skip its complete serialization/proof.
                with patch.object(
                    certificates, "_compiled", wraps=certificates._compiled
                ) as full_artifacts:
                    self.assertIsNotNone(
                        runtime.get_admitted_compiled("regex", spec, {256})
                    )
                    self.assertEqual(full_artifacts.call_count, 0)
            self.assertEqual(snapshots.call_count, 0)
        self.assertEqual(runtime.compiled_cache_info()["hits"], 2)
        self.assertEqual(runtime.compiled_cache_info()["admissions"], 2)
        self.assertEqual(runtime.compiled_cache_info()["debug_verifications"], 0)

    def test_debug_rechecks_actual_artifacts_and_keeps_same_acceptance(self):
        deployment = self.deploy(debug=True)
        _, _, runtime, compiler = deployment
        with patch.object(
            certificates, "_tokenizer", wraps=certificates._tokenizer
        ) as snapshots:
            spec, _, registration = self.admit(deployment)
            self.assertEqual(snapshots.call_count, 3)
            self.assertIsNone(runtime.get_admitted_compiled("regex", spec, {256}))
            runtime.admit_compiled("regex", spec, compiler.compile_regex(spec), {256})
            self.assertEqual(snapshots.call_count, 4)
        self.assertEqual(
            registration.registry_entry["certificate"]["status"], "CERTIFIED"
        )
        self.assertEqual(runtime.compiled_cache_info()["debug_verifications"], 2)

    def test_default_engine_admission_never_serializes_or_compares_compiled_product(
        self,
    ):
        deployment = self.deploy()
        registrar, _, runtime, compiler = deployment
        # A/B remains mandatory and runs before the engine-only observation.
        registration = registrar.register("regex", "[gh]*j[gh]*")
        spec = registration.mixed_request["regex"]
        compiled = compiler.compile_regex(spec)
        with (
            patch.object(
                certificates, "_compiled", side_effect=AssertionError("B/C parsed")
            ),
            patch.object(
                certificates,
                "_validate_compiled_fingerprint",
                side_effect=AssertionError("B/C fingerprint compared"),
            ),
            patch.object(
                certificates, "_tokenizer", side_effect=AssertionError("TI repeated")
            ),
            patch.object(
                xgr.CompiledGrammar,
                "serialize_json",
                side_effect=AssertionError("C serialized"),
            ),
        ):
            runtime.admit_compiled("regex", spec, compiled, {256})
            self.assertIsNotNone(runtime.get_admitted_compiled("regex", spec, {256}))
        self.assertEqual(runtime.compiled_cache_info()["admissions"], 1)
        self.assertEqual(runtime.compiled_cache_info()["debug_verifications"], 0)

    def test_native_ab_mask_mismatch_alarms_and_never_reaches_http_or_publication(self):
        table = bytearray(range(256))
        table[ord("g")], table[ord("h")] = table[ord("h")], table[ord("g")]
        permutation = BytePermutation(bytes(table))
        words = [b"a", b"ag", b"ahxag", b"<eos>"]
        profile = self.fixture.runtime.profile_id
        runtime = SimpleNamespace(
            profile_id=profile,
            artifact_digest="a" * 64,
            model_vocab_size=4,
            permutation_commitment=permutation.commitment(profile),
            vocab_bytes={i: permutation.apply(word) for i, word in enumerate(words)},
            control_ids={"tokenizer_eos": [3], "generation_eos": [3]},
        )
        registrar = ConstraintRegistrar(
            runtime,
            permutation,
            build_raw_tokenizer_info(words, vocab_size=4, stop_token_ids=[3]),
            policy="jf_cjk",
        )
        config = self.directory / "native-bug.json"
        registrar.write_dynamic_config(config, self.directory / "native-bug.sqlite")
        registry = Scheme31Registry.from_file(config)
        client = TrustedInferenceClient.__new__(TrustedInferenceClient)
        client.constraint_registrar = registrar
        client.frontend = SimpleNamespace(prepare_text=Mock())
        # This real native vocabulary-order counterexample must still fail at
        # A/B while default B/C has been removed. It is not a mocked rejection.
        with (
            self.assertLogs(
                "mixed_tokenizer.scheme31_registration", level="ERROR"
            ) as alarms,
            patch("mixed_tokenizer.client.urllib.request.urlopen") as network,
            self.assertRaises(CertificateError) as failure,
        ):
            list(client.generate(text="unused", structured_outputs={"regex": "ahxag"}))
        network.assert_not_called()
        client.frontend.prepare_text.assert_not_called()
        self.assertEqual(registrar.cache_info()["certification_rejections"], 1)
        self.assertEqual(registrar.cache_info()["certifications"], 0)
        self.assertEqual(registrar.cache_info()["size"], 0)
        self.assertEqual(registry.store.cache_info()["size"], 0)
        self.assertEqual(len(alarms.records), 1)
        alarm = alarms.output[0]
        for field in (
            "SCHEME31_AB_VALIDATION_REJECTED",
            f"profile={profile}",
            "request_type=regex",
            f"reason={failure.exception.code}",
            "action=reject",
        ):
            self.assertIn(field, alarm)
        for private_text in ("ahxag", "agxah", "unused"):
            self.assertNotIn(private_text, alarm)
        self.assertIsNone(alarms.records[0].exc_info)

    def test_own_compiler_substitution_is_outside_default_contract_but_debug_detects(
        self,
    ):
        deployment = self.deploy()
        registrar, _, runtime, compiler = deployment
        registered = registrar.register("regex", "[gh]*j[gh]*")
        spec = registered.mixed_request["regex"]
        substituted = compiler.compile_regex("[gh]*k[gh]*")
        # Deliberately violate the declared assumption that the backend compiles
        # the admitted schema with the same program/options. Default admission
        # is not B/C attestation and must not be reported as detecting this case.
        runtime.admit_compiled("regex", spec, substituted, {256})
        self.assertEqual(runtime.compiled_cache_info()["debug_verifications"], 0)
        # Debug policy is a deployment identity, not a mutable online toggle.
        # Construct an actual full-debug lifecycle with its required snapshots.
        self.directory = self.directory / "full-debug"
        self.directory.mkdir()
        registrar, _, runtime, compiler = self.deploy(debug=True)
        registered = registrar.register("regex", "[gh]*j[gh]*")
        spec = registered.mixed_request["regex"]
        substituted = compiler.compile_regex("[gh]*k[gh]*")
        self.assertIsNone(runtime.get_admitted_compiled("regex", spec, {256}))
        with (
            patch.object(
                certificates,
                "_validate_compiled_fingerprint",
                wraps=certificates._validate_compiled_fingerprint,
            ) as compare,
            self.assertRaises(ValueError),
        ):
            runtime.admit_compiled("regex", spec, substituted, {256})
        compare.assert_called_once()

    def test_cached_artifact_never_bypasses_deleted_or_replaced_evidence(self):
        deployment = self.deploy()
        registrar, _, runtime, _ = deployment
        spec, compiled, registration = self.admit(deployment)
        self.assertIsNotNone(runtime.get_admitted_compiled("regex", spec, {256}))
        registrar.clear_cache(clear_published=True)
        with self.assertRaises(ValueError):
            runtime.get_admitted_compiled("regex", spec, {256})
        registrar.register("regex", "[gh]*j[gh]*")
        self.assertIsNotNone(runtime.get_admitted_compiled("regex", spec, {256}))
        # Simulate a trusted publisher replacing an entry. Even valid-shaped
        # replacement evidence cannot inherit the old product's validation.
        replacement = copy.deepcopy(registration.registry_entry)
        replacement["certificate"]["mixed_compiled_sha256"] = "0" * 64
        registrar._store.publish(replacement)
        with self.assertRaises(ValueError):
            runtime.get_admitted_compiled("regex", spec, {256})
        with self.assertRaises(ValueError):
            runtime.admit_compiled("regex", spec, compiled, {256})

    def test_cache_is_bounded_and_clear_requires_fresh_ingress_admission(self):
        deployment = self.deploy(capacity=1)
        _, _, runtime, _ = deployment
        first, first_compiled, _ = self.admit(deployment)
        second, _, _ = self.admit(deployment, "[gh]*k[gh]*")
        info = runtime.compiled_cache_info()
        self.assertEqual(info["size"], 1)
        self.assertEqual(info["evictions"], 1)
        self.assertIsNone(runtime.get_admitted_compiled("regex", first, {256}))
        self.assertIsNotNone(runtime.get_admitted_compiled("regex", second, {256}))
        runtime.clear_compiled_cache()
        self.assertEqual(runtime.compiled_cache_info()["size"], 0)
        self.assertIsNone(runtime.get_admitted_compiled("regex", second, {256}))
        runtime.admit_compiled("regex", first, first_compiled, {256})
        self.assertIsNotNone(runtime.get_admitted_compiled("regex", first, {256}))

    def test_published_evidence_eviction_invalidates_retained_runtime_cache(self):
        deployment = self.deploy(store_capacity=1)
        _, _, runtime, _ = deployment
        first, _, _ = self.admit(deployment)
        self.admit(deployment, "[gh]*k[gh]*")
        # Both ctx objects still fit in runtime cache, but first evidence no
        # longer exists. Runtime may not silently trust its cached certificate.
        self.assertEqual(runtime.compiled_cache_info()["size"], 2)
        with self.assertRaises(ValueError):
            runtime.get_admitted_compiled("regex", first, {256})

    def test_cached_wrappers_cannot_be_rebound_and_matchers_remain_independent(self):
        deployment = self.deploy()
        _, _, runtime, compiler = deployment
        spec, compiled, _ = self.admit(deployment)
        first = runtime.get_admitted_compiled("regex", spec, {256})
        first._init_handle(compiler.compile_regex("z*")._handle)
        compiled._init_handle(compiler.compile_regex("z*")._handle)
        second = runtime.get_admitted_compiled("regex", spec, {256})
        third = runtime.get_admitted_compiled("regex", spec, {256})
        left, right = xgr.GrammarMatcher(second), xgr.GrammarMatcher(third)
        self.assertFalse(right.accept_token(256))
        self.assertTrue(left.accept_token(ord("j")))
        self.assertTrue(left.accept_token(256))
        self.assertTrue(left.is_terminated())
        self.assertFalse(right.is_terminated())
        self.assertFalse(right.accept_token(256))

    def test_foreign_artifacts_reject_without_full_import_fallback(
        self,
    ):
        deployment = self.deploy()
        registrar, _, runtime, _ = deployment
        registration = registrar.register("regex", "[gh]*j[gh]*")
        spec = registration.mixed_request["regex"]
        with patch.object(
            certificates, "_tokenizer", wraps=certificates._tokenizer
        ) as snapshots:
            with self.assertRaises(ValueError):
                runtime.admit_compiled(
                    "regex", spec, registration.mixed_compiled, {256}
                )
            self.assertEqual(snapshots.call_count, 0)
        self.assertEqual(runtime.compiled_cache_info()["size"], 0)
        words = dict(self.fixture.runtime.vocab_bytes)
        words[103], words[104] = words[104], words[103]
        incorrect_ti = build_raw_tokenizer_info(
            words, vocab_size=258, stop_token_ids=[256]
        )
        incorrect = xgr.GrammarCompiler(incorrect_ti).compile_regex(spec)
        with self.assertRaises(ValueError):
            runtime.admit_compiled("regex", spec, incorrect, {256})

    def test_rebound_equivalent_artifact_rejects_without_import_fallback(self):
        deployment = self.deploy()
        registrar, _, runtime, compiler = deployment
        registered = registrar.register("regex", "[gh]*j[gh]*")
        spec = registered.mixed_request["regex"]
        owned = compiler.compile_regex(spec)
        imported = xgr.CompiledGrammar.deserialize_json(
            owned.serialize_json(), runtime.tokenizer_info
        )
        owned._init_handle(imported._handle)
        with self.assertRaises(CertificateError):
            runtime._validated_ti.validate_origin(owned)
        # Only engine-owned compiler results enter this path. Imported/rebound
        # products are rejected without silently restoring expensive B/C proof.
        with patch.object(
            certificates, "_tokenizer", wraps=certificates._tokenizer
        ) as snapshots:
            with self.assertRaises(ValueError):
                runtime.admit_compiled("regex", spec, owned, {256})
            self.assertEqual(snapshots.call_count, 0)
        self.assertEqual(runtime.compiled_cache_info()["size"], 0)
        self.assertIsNone(runtime.get_admitted_compiled("regex", spec, {256}))
        owned._init_handle(compiler.compile_regex("z*")._handle)
        with self.assertRaises(ValueError):
            runtime.admit_compiled("regex", spec, owned, {256})

    def test_concurrent_cache_reads_keep_independent_wrappers_after_cache_clear(self):
        deployment = self.deploy()
        _, _, runtime, compiler = deployment
        spec, _, _ = self.admit(deployment)
        with ThreadPoolExecutor(max_workers=4) as pool:
            products = list(
                pool.map(
                    lambda _: runtime.get_admitted_compiled("regex", spec, {256}),
                    range(12),
                )
            )
        self.assertEqual(len({id(product) for product in products}), 12)
        runtime.clear_compiled_cache()
        products[0]._init_handle(compiler.compile_regex("z*")._handle)
        for product in products[1:]:
            matcher = xgr.GrammarMatcher(product)
            self.assertTrue(matcher.accept_token(ord("j")))
            self.assertTrue(matcher.accept_token(256))
        self.assertEqual(runtime.compiled_cache_info()["size"], 0)

    def test_cached_products_remain_bound_to_profile_and_stop_context(self):
        deployment = self.deploy()
        registrar, _, runtime, _ = deployment
        spec, compiled, registration = self.admit(deployment)
        with self.assertRaises(ValueError):
            runtime.get_admitted_compiled("regex", spec, {103, 256})
        with self.assertRaises(ValueError):
            runtime.get_admitted_compiled("regex", spec, {103})
        for field, value in (
            ("profile_id", "22222222-2222-4222-8222-222222222222"),
            ("mixed_tokenizer_sha256", "b" * 64),
        ):
            replacement = copy.deepcopy(registration.registry_entry)
            certificate = replacement["certificate"]
            certificate[field] = value
            certificate.pop("certificate_sha256")
            certificate["certificate_sha256"] = certificates._digest(certificate)
            registrar._store.publish(replacement)
            # A valid checksum cannot authorize a different profile or TI. The
            # cheap evidence binding survives removal of actual-C verification.
            with self.subTest(field=field), self.assertRaises(ValueError):
                runtime.get_admitted_compiled("regex", spec, {256})
            with self.subTest(field=field), self.assertRaises(ValueError):
                runtime.admit_compiled("regex", spec, compiled, {256})


if __name__ == "__main__":
    unittest.main()

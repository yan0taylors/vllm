"""Exercise new-profile admission and unchanged default EngineCore trust flow."""

from __future__ import annotations

import copy
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import xgrammar as xgr
from mixed_tokenizer import scheme31_certificate as proof
from mixed_tokenizer import scheme31_product_compare as product
from mixed_tokenizer import scheme31_registration as registration
from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_profiles import groups_for_policy
from mixed_tokenizer.scheme31_runtime import Scheme31Registry, Scheme31Runtime


class ProductIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        table = bytearray(range(256))
        for group in groups_for_policy("jf_casefold_cjk134"):
            for source, target in zip(group, group[1:] + group[:1], strict=True):
                table[source] = target
        cls.permutation = BytePermutation(bytes(table))
        profile = "e7c1c015-9f93-4d32-9c5d-51242af3a496"
        original = [bytes([byte]) for byte in range(256)] + [b"<eos>"]
        cls.info = proof.build_raw_tokenizer_info(
            original, vocab_size=258, stop_token_ids=[256]
        )
        cls.tokenizer = SimpleNamespace(
            profile_id=profile,
            artifact_digest="a" * 64,
            model_vocab_size=258,
            permutation_commitment=cls.permutation.commitment(profile),
            vocab_bytes={
                i: cls.permutation.apply(word) for i, word in enumerate(original)
            },
            control_ids={"tokenizer_eos": [256], "generation_eos": [256]},
        )

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)

    def deploy(self, *, debug=False):
        registrar = registration.ConstraintRegistrar(
            self.tokenizer,
            self.permutation,
            self.info,
            policy="jf_casefold_cjk134",
            verification_options={
                "debug_full_validation": debug,
                "verified_cache_capacity": 4,
            },
        )
        config = self.path / "dynamic.json"
        registrar.write_dynamic_config(config, self.path / "admissions.sqlite")
        registry = Scheme31Registry.from_file(config)
        runtime = Scheme31Runtime(
            self.tokenizer,
            258,
            registry=registry,
            disable_any_whitespace=False,
            num_speculative_tokens=0,
        )
        return registrar, registry, runtime, runtime.create_compiler()

    @staticmethod
    def schema():
        return {
            "type": "object",
            "properties": {"goal": {"type": "string"}},
            "required": ["goal"],
            "additionalProperties": False,
        }

    def admit(self, deployment):
        registrar, _, runtime, compiler = deployment
        registered = registrar.register("json", self.schema())
        spec = registered.registry_entry["grammar_spec"]
        compiled = registration.compile_native(
            compiler, "json", spec, disable_any_whitespace=False
        )
        runtime.admit_compiled("json", spec, compiled, {256})
        return spec, compiled, registered

    def test_multirule_admission_native_options_and_cached_singleflight(self):
        registrar, registry, _, _ = self.deploy()
        self.assertEqual(registrar.compiler_options["max_threads"], 8)
        self.assertTrue(registrar.compiler_options["cache_enabled"])
        original_certify = product.ProductPairContext.certify
        with patch.object(
            product.ProductPairContext,
            "certify",
            autospec=True,
            side_effect=original_certify,
        ) as certify:
            with ThreadPoolExecutor(max_workers=4) as pool:
                rows = list(
                    pool.map(
                        lambda _: registrar.register("json", self.schema()), range(4)
                    )
                )
            self.assertEqual(certify.call_count, 1)
            repeated = registrar.register("json", self.schema())
            self.assertEqual(certify.call_count, 1)
        self.assertEqual(rows[0].registry_entry, repeated.registry_entry)
        cert = repeated.registry_entry["certificate"]
        self.assertEqual(cert["format"], product.PRODUCT_CERTIFICATE_FORMAT)
        self.assertGreater(cert["checks"]["rules"], 1)
        self.assertFalse(cert["runtime_proof"])
        registry.validate_http_request({"structured_outputs": repeated.mixed_request})

    def test_wrong_actual_B_rejects_without_publication_http_or_plaintext_alarm(self):
        registrar, registry, _, _ = self.deploy()
        original_compile = registration.compile_native

        def substitute(compiler, request_type, spec, **kwargs):
            if compiler is registrar.mixed_compiler:
                return compiler.compile_regex("PRIVATE_WRONG_PRODUCT")
            return original_compile(compiler, request_type, spec, **kwargs)

        client = TrustedInferenceClient.__new__(TrustedInferenceClient)
        client.constraint_registrar = registrar
        client.frontend = SimpleNamespace(prepare_text=Mock())
        with (
            patch.object(registration, "compile_native", side_effect=substitute),
            patch("mixed_tokenizer.client.urllib.request.urlopen") as network,
            self.assertLogs(
                "mixed_tokenizer.scheme31_registration", level="ERROR"
            ) as logs,
            self.assertRaises(proof.CertificateError),
        ):
            list(
                client.generate(
                    text="PRIVATE_PROMPT", structured_outputs={"json": self.schema()}
                )
            )
        network.assert_not_called()
        client.frontend.prepare_text.assert_not_called()
        self.assertEqual(registrar.cache_info()["certification_rejections"], 1)
        self.assertEqual(registrar.cache_info()["certifications"], 0)
        self.assertEqual(registry.store.cache_info()["size"], 0)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("SCHEME31_AB_VALIDATION_REJECTED", logs.output[0])
        for secret in ("PRIVATE_PROMPT", "PRIVATE_WRONG_PRODUCT", '"goal"'):
            self.assertNotIn(secret, logs.output[0])
        self.assertIsNone(logs.records[0].exc_info)

    def test_default_runtime_never_serializes_C_or_repeats_TI(self):
        deployment = self.deploy()
        registrar, _, runtime, compiler = deployment
        registered = registrar.register("json", self.schema())
        spec = registered.registry_entry["grammar_spec"]
        compiled = registration.compile_native(
            compiler, "json", spec, disable_any_whitespace=False
        )
        with (
            patch.object(
                xgr.CompiledGrammar,
                "serialize_json",
                side_effect=AssertionError("C serialized"),
            ),
            patch.object(
                proof, "_tokenizer", side_effect=AssertionError("TI repeated")
            ),
            patch.object(
                product,
                "verify_product_binding",
                side_effect=AssertionError("B/C checked"),
            ),
        ):
            runtime.admit_compiled("json", spec, compiled, {256})
            self.assertIsNotNone(runtime.get_admitted_compiled("json", spec, {256}))
        self.assertEqual(runtime.compiled_cache_info()["debug_verifications"], 0)

    def test_foreign_owner_rejects_without_slow_import_fallback(self):
        registrar, _, runtime, _ = self.deploy()
        registered = registrar.register("json", self.schema())
        spec = registered.registry_entry["grammar_spec"]
        with patch.object(
            product, "_read_product", side_effect=AssertionError("foreign import")
        ):
            with self.assertRaises(ValueError):
                runtime.admit_compiled("json", spec, registered.mixed_compiled, {256})
        self.assertEqual(runtime.compiled_cache_info()["size"], 0)

    def test_debug_repeats_TI_and_rejects_different_owned_C(self):
        deployment = self.deploy(debug=True)
        _, _, runtime, compiler = deployment
        with patch.object(proof, "_tokenizer", wraps=proof._tokenizer) as scans:
            spec, _, _ = self.admit(deployment)
            self.assertEqual(scans.call_count, 3)
        self.assertIsNone(runtime.get_admitted_compiled("json", spec, {256}))
        wrong = compiler.compile_json_schema({"type": "boolean"})
        with self.assertRaises(ValueError):
            runtime.admit_compiled("json", spec, wrong, {256})

    def test_cached_product_creates_independent_matchers_and_fresh_evidence(self):
        deployment = self.deploy()
        registrar, _, runtime, _ = deployment
        spec, _, registered = self.admit(deployment)
        first = runtime.get_admitted_compiled("json", spec, {256})
        second = runtime.get_admitted_compiled("json", spec, {256})
        left, right = xgr.GrammarMatcher(first), xgr.GrammarMatcher(second)
        output = self.permutation.apply(b'{"goal":"go"}')
        self.assertTrue(left.accept_string(output))
        self.assertTrue(left.is_completed())
        self.assertFalse(right.is_completed())
        self.assertTrue(right.accept_string(output))
        replacement = copy.deepcopy(registered.registry_entry)
        replacement["certificate"]["comparison_report_sha256"] = "0" * 64
        registrar._store.publish(replacement)
        with self.assertRaises(ValueError):
            runtime.get_admitted_compiled("json", spec, {256})


if __name__ == "__main__":
    unittest.main()

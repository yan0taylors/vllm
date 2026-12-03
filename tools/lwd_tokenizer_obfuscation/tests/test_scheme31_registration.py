"""Test registration with native compiler products, including publication gates."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_certificate import (
    CertificateError,
    build_raw_tokenizer_info,
)
from mixed_tokenizer.scheme31_profiles import groups_for_policy
from mixed_tokenizer.scheme31_registration import ConstraintRegistrar, native_spec
from mixed_tokenizer.scheme31_runtime import Scheme31Registry


class RegistrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        table = bytearray(range(256))
        for group in groups_for_policy("jf_cjk"):
            for source, target in zip(group, group[1:] + group[:1], strict=True):
                table[source] = target
        cls.mapping = BytePermutation(bytes(table))
        profile = "11111111-1111-4111-8111-111111111111"
        original = [bytes([byte]) for byte in range(256)] + [b"<eos>"]
        cls.info = build_raw_tokenizer_info(
            original, vocab_size=258, stop_token_ids=[256]
        )
        cls.runtime = SimpleNamespace(
            profile_id=profile,
            artifact_digest="a" * 64,
            model_vocab_size=258,
            permutation_commitment=cls.mapping.commitment(profile),
            vocab_bytes={i: cls.mapping.apply(word) for i, word in enumerate(original)},
            control_ids={"tokenizer_eos": [256], "generation_eos": [256]},
        )

    def registrar(self):
        return ConstraintRegistrar(
            self.runtime, self.mapping, self.info, policy="jf_cjk"
        )

    def test_complete_registration_publishes_only_mixed_request(self):
        registrar = self.registrar()
        registered = registrar.register("regex", "[gh]*j[gh]*")
        self.assertNotEqual(registered.original_request, registered.mixed_request)
        self.assertEqual(
            registered.registry_entry["certificate"]["status"], "CERTIFIED"
        )
        registry = Scheme31Registry(registrar.registry())
        registry.validate_http_request({"structured_outputs": registered.mixed_request})
        with self.assertRaises(ValueError):
            registry.validate_http_request(
                {"structured_outputs": registered.original_request}
            )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "registry.json"
            registrar.write_registry(path)
            self.assertNotIn("table_base64", path.read_text())
            with self.assertRaises(FileExistsError):
                registrar.write_registry(path)

    def test_failed_registration_never_creates_entry(self):
        registrar = self.registrar()
        with self.assertRaises(CertificateError):
            registrar.register("regex", "[gh]+")
        self.assertEqual(registrar.entries, [])
        with self.assertRaises(ValueError):
            registrar.registry()

    def test_exact_schema_order_is_preserved_in_native_spec(self):
        self.assertLess(
            native_spec("json", {"z": 1, "a": 2}).index('"z"'),
            native_spec("json", {"z": 1, "a": 2}).index('"a"'),
        )
        with self.assertRaises(ValueError):
            native_spec("json", {"const": float("nan")})
        with self.assertRaises(ValueError):
            native_spec("unknown", "x")

    def test_json_string_input_is_decoded_exactly_once(self):
        registrar = self.registrar()
        registered = registrar.register("json", '{"const": "high"}')
        self.assertEqual(registered.original_request["json"], '{"const": "high"}')
        Scheme31Registry(registrar.registry()).validate_http_request(
            {"structured_outputs": registered.mixed_request}
        )

    def test_wrong_private_mapping_rejected_before_compilation(self):
        with self.assertRaises(ValueError):
            ConstraintRegistrar(
                self.runtime,
                BytePermutation(bytes(range(256))),
                self.info,
                policy="jf_cjk",
            )


if __name__ == "__main__":
    unittest.main()

"""Trusted-client wire boundaries; native certification is tested separately.

HTTP is replaced only here to inspect the exact payload and prove that a failed
online admission prevents network submission. The real service suite covers the
same API using a real registrar, compiler, model, sampler and HTTP connection.
"""

from __future__ import annotations

import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.transport import bytes_to_carrier


class DynamicClientBoundaryTests(unittest.TestCase):
    def client(self):
        # Bypass asset loading so these tests exercise the wire contract alone.
        client = TrustedInferenceClient.__new__(TrustedInferenceClient)
        client.base_url = "http://127.0.0.1:8127"
        client.mapping = BytePermutation(bytes(range(256)))
        client.frontend = SimpleNamespace(prepare_text=Mock(return_value=object()))
        client.constraint_registrar = SimpleNamespace(
            register=Mock(
                return_value=SimpleNamespace(mixed_request={"regex": "mixed-only"})
            )
        )
        return client

    def test_original_schema_is_admitted_before_sending_only_mixed_schema(self):
        client = self.client()
        response = io.BytesIO(
            json.dumps({"choices": [{"text": bytes_to_carrier(b"ok")}]}).encode()
        )
        with (
            patch("mixed_tokenizer.client.serialize_envelope", return_value="envelope"),
            patch(
                "mixed_tokenizer.client.urllib.request.urlopen", return_value=response
            ) as network,
        ):
            self.assertEqual(
                list(
                    client.generate(
                        text="prompt",
                        structured_outputs={"regex": "original-private"},
                        stop_token_ids=[5],
                    )
                ),
                ["ok"],
            )
        client.constraint_registrar.register.assert_called_once_with(
            "regex", "original-private", stop_token_ids=[5]
        )
        body = json.loads(network.call_args.args[0].data)
        self.assertEqual(body["structured_outputs"], {"regex": "mixed-only"})
        self.assertEqual(body["stop_token_ids"], [5])
        self.assertNotIn("original-private", network.call_args.args[0].data.decode())

    def test_failed_or_ambiguous_admission_never_opens_http(self):
        client = self.client()
        client.constraint_registrar.register.side_effect = ValueError("not admitted")
        with patch("mixed_tokenizer.client.urllib.request.urlopen") as network:
            with self.assertRaisesRegex(ValueError, "not admitted"):
                list(client.generate(text="x", structured_outputs={"regex": "[gh]+"}))
            with self.assertRaisesRegex(ValueError, "not both"):
                list(
                    client.generate(
                        text="x",
                        structured_outputs={"regex": "x"},
                        mixed_structured_outputs={"regex": "y"},
                    )
                )
            network.assert_not_called()

    def test_missing_registrar_and_multiple_constraints_are_rejected(self):
        client = self.client()
        client.constraint_registrar = None
        for constraint in ({"regex": "x"}, {}, {"regex": "x", "json": {}}):
            with self.subTest(constraint=constraint), self.assertRaises(ValueError):
                list(client.generate(text="x", structured_outputs=constraint))

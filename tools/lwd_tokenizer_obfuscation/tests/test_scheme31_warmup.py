"""Test warmup transport/readiness gates; real service execution belongs to E2E.

The registrar uses actual native compilations. HTTP responses and the frontend
are isolated fixtures here, so these tests do not claim model inference proof.
"""

from __future__ import annotations

import importlib.util
import io
import json
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_scheme31_registration as fixtures

from mixed_tokenizer.codec import encode_bytes
from mixed_tokenizer.scheme31_registration import ConstraintRegistrar
from mixed_tokenizer.transport import bytes_to_carrier

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/warmup_scheme31.py"
SPEC = importlib.util.spec_from_file_location("scheme31_warmup", SCRIPT)
warmup_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(warmup_script)


class WarmupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.RegistrationTests.setUpClass()
        cls.fixture = fixtures.RegistrationTests

    def client(self):
        fixture = self.fixture
        registrar = ConstraintRegistrar(
            fixture.runtime, fixture.mapping, fixture.info, policy="jf_cjk"
        )
        envelope = {
            "format": "mixed-input-v1",
            "profile_id": fixture.runtime.profile_id,
            "artifact_sha256": fixture.runtime.artifact_digest,
            "segments": [{"kind": "ordinary", "bytes_b64": encode_bytes(b"0")}],
        }
        return SimpleNamespace(
            constraint_registrar=registrar,
            frontend=SimpleNamespace(prepare_text=lambda text: envelope),
            mapping=fixture.mapping,
            base_url="http://127.0.0.1:8127",
        )

    @staticmethod
    def document(text=b"0"):
        return {
            "choices": [{"text": bytes_to_carrier(text), "finish_reason": "length"}],
            "usage": {"completion_tokens": 1},
        }

    @staticmethod
    def response(document, status=200):
        response = io.BytesIO(json.dumps(document).encode("utf-8"))
        response.status = status
        return response

    def test_warmup_sends_certified_envelope_and_retains_registrar(self):
        client = self.client()
        with patch.object(
            warmup_script.urllib.request,
            "urlopen",
            side_effect=lambda *_args, **_kwargs: self.response(self.document()),
        ) as send:
            result = warmup_script.warmup(
                client, served_model_name="demo-qwen", timeout=9
            )
            warmup_script.warmup(client)
        self.assertEqual(result["status"], "READY")
        self.assertEqual(result["profile_id"], self.fixture.runtime.profile_id)
        self.assertGreaterEqual(result["request_elapsed_ms"], 0)
        request = send.call_args_list[0].args[0]
        body = json.loads(request.data)
        self.assertEqual(request.full_url, client.base_url + "/v1/completions")
        self.assertEqual(body["model"], "demo-qwen")
        self.assertTrue(body["prompt"].startswith("mixed-input-v1:"))
        self.assertEqual(body["structured_outputs"], {"regex": r"\x30"})
        self.assertEqual(body["max_tokens"], 1)
        self.assertFalse(body["stream"])
        self.assertFalse(body["skip_special_tokens"])
        self.assertEqual(send.call_args_list[0].kwargs["timeout"], 9)
        self.assertEqual(client.constraint_registrar.cache_info()["certifications"], 1)
        self.assertEqual(client.constraint_registrar.cache_info()["hits"], 1)

    def test_http_and_transport_failures_never_return_ready(self):
        for failure in (
            urllib.error.URLError("connection unavailable"),
            TimeoutError("deadline exceeded"),
        ):
            with (
                self.subTest(failure=type(failure).__name__),
                patch.object(
                    warmup_script.urllib.request, "urlopen", side_effect=failure
                ),
                self.assertRaises(type(failure)),
            ):
                warmup_script.warmup(self.client())
        with (
            patch.object(
                warmup_script.urllib.request,
                "urlopen",
                return_value=self.response(self.document(), status=503),
            ),
            self.assertRaises(RuntimeError),
        ):
            warmup_script.warmup(self.client())

    def test_malformed_or_incorrect_completion_never_returns_ready(self):
        cases = [
            [],
            {"error": "failure"},
            {"choices": [], "usage": {"completion_tokens": 1}},
            self.document(b""),
            self.document(b"1"),
            self.document() | {"usage": {"completion_tokens": 0}},
            self.document() | {"usage": {"completion_tokens": True}},
            self.document() | {"choices": [{"text": "0", "finish_reason": "length"}]},
            self.document() | {"choices": [{"text": "", "finish_reason": None}]},
        ]
        for index, document in enumerate(cases):
            with (
                self.subTest(case=index),
                patch.object(
                    warmup_script.urllib.request,
                    "urlopen",
                    return_value=self.response(document),
                ),
                self.assertRaises((ValueError, TypeError)),
            ):
                warmup_script.warmup(self.client())

    def test_missing_registrar_and_invalid_options_fail_before_http(self):
        client = self.client()
        with patch.object(warmup_script.urllib.request, "urlopen") as send:
            for timeout in (0, -1, float("inf"), float("nan"), True):
                with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                    warmup_script.warmup(client, timeout=timeout)
            with self.assertRaises(ValueError):
                warmup_script.warmup(client, served_model_name="")
            client.constraint_registrar = None
            with self.assertRaises(ValueError):
                warmup_script.warmup(client)
            send.assert_not_called()


if __name__ == "__main__":
    unittest.main()

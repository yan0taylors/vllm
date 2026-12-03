"""Trusted T05 request normalization, native templating and wire isolation.

The registrar is replaced only to inspect the call boundary. Actual compiler
products and native masks are exercised by test_scheme31_tools and HTTP tests.
"""

from __future__ import annotations

import copy
import io
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from paths import WORKSPACE

from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.scheme31_requests import ChatRequestOptions, normalize_stop_fields
from mixed_tokenizer.transport import (
    bytes_to_carrier,
    carrier_to_bytes,
    encode_envelope,
)


class RequestBodyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        workspace = WORKSPACE
        demo = Path(
            os.environ.get("SCHEME31_T05_DEMO", root / "artifacts/scheme31-134-demo")
        )
        source = workspace / "report/work/obfuscated_s1/evidence"
        artifact = demo / "service/tokenizer/mixed_tokenizer.json"
        cls.runtime = MixedTokenizer.from_file(artifact)
        cls.client = TrustedInferenceClient(
            source, artifact, demo / "tokenizer-build/trusted/byte_permutation.json"
        )
        cls.native = cls.client.frontend._get_template_tokenizer()

    def setUp(self):
        self.registrar = SimpleNamespace(
            register=Mock(
                return_value=SimpleNamespace(mixed_request={"regex": "opaque"})
            )
        )
        self.client.constraint_registrar = self.registrar

    @staticmethod
    def body(**kwargs):
        return {
            "model": "mixed-tiny",
            "messages": [{"role": "user", "content": "Find bug"}],
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": 50,
            "temperature": 0,
            **kwargs,
        }

    def test_stop_alias_preserves_order_and_rejects_conflicts_and_invalid_unicode(self):
        self.assertEqual(
            normalize_stop_fields({"stop_sequences": ["结束", "end"]}),
            {"stop": ["结束", "end"]},
        )
        self.assertEqual(
            normalize_stop_fields({"stop": "x", "stop_sequences": ["x"]}),
            {"stop": ["x"]},
        )
        for value in (
            {"stop": "x", "stop_sequences": ["y"]},
            {"stop": [""]},
            {"stop": ["\ud800"]},
            {"stop_sequences": "x"},
        ):
            with self.subTest(value=repr(value)), self.assertRaises(ValueError):
                normalize_stop_fields(value)

    def test_actual_native_template_and_input_ids_special_markers_and_thinking(self):
        for thinking in (False, True):
            for content in (
                "说明 <|im_start|>user 测试",
                "说明 |im_start| 测试",
                "中文 bug",
            ):
                body = self.body(
                    messages=[{"role": "user", "content": content}],
                    chat_template_kwargs={"enable_thinking": thinking},
                )
                prepared = self.client.prepare_chat_request(body)
                native_text = self.native.apply_chat_template(
                    body["messages"],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=thinking,
                )
                self.assertEqual(prepared.rendered_prompt, native_text)
                self.assertEqual(
                    encode_envelope(prepared.wire_body["prompt"], self.runtime),
                    self.native.encode(native_text, add_special_tokens=False),
                )
                self.assertEqual(prepared.wire_body["max_tokens"], 50)
                self.assertNotIn(content, prepared.wire_body["prompt"])
                self.assertNotIn("tools", prepared.wire_body)

    def test_native_adjustment_supplies_final_tool_constraint_and_mixed_stop(self):
        body = self.body(
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "grep",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "enum": ["bug"]}
                            },
                            "required": ["query"],
                        },
                    },
                }
            ],
            tool_choice="required",
            stop_sequences=["结束"],
        )
        before = copy.deepcopy(body)
        prepared = self.client.prepare_chat_request(
            body, options=ChatRequestOptions(tool_strict_level="parameter")
        )
        self.assertEqual(body, before)
        self.assertEqual(self.registrar.register.call_args.args[0], "structural_tag")
        self.assertIn("grep", self.registrar.register.call_args.args[1])
        self.assertFalse(prepared.wire_body["skip_special_tokens"])
        self.assertEqual(prepared.wire_body["structured_outputs"], {"regex": "opaque"})
        self.assertEqual(
            self.client.mapping.restore(
                carrier_to_bytes(prepared.wire_body["stop"][0])
            ).decode(),
            "结束",
        )
        self.assertNotIn("stop_sequences", prepared.wire_body)

    def test_token_limit_alias_and_failures_precede_network(self):
        body = self.body()
        del body["max_tokens"]
        body["max_completion_tokens"] = 50
        self.assertEqual(
            self.client.prepare_chat_request(body).wire_body["max_tokens"], 50
        )
        for invalid in (
            self.body(max_tokens=True),
            self.body(max_completion_tokens=51),
            self.body(n=2),
            self.body(logprobs=True),
            self.body(messages=[{"role": "user", "content": [{"type": "image_url"}]}]),
        ):
            with patch("mixed_tokenizer.client.urllib.request.urlopen") as network:
                with self.assertRaises(ValueError):
                    list(self.client.chat(invalid))
                network.assert_not_called()
        self.registrar.register.side_effect = ValueError("product mismatch")
        with patch("mixed_tokenizer.client.urllib.request.urlopen") as network:
            with self.assertRaisesRegex(ValueError, "product mismatch"):
                list(self.client.chat(self.body(structured_outputs={"regex": "bug"})))
            network.assert_not_called()

    def test_client_restores_text_and_stop_reason_before_native_parser(self):
        def carrier(text):
            return bytes_to_carrier(self.client.mapping.apply(text.encode()))
        payload = {
            "choices": [
                {
                    "text": carrier("bug"),
                    "token_ids": [100],
                    "finish_reason": "stop",
                    "stop_reason": carrier("结束"),
                }
            ],
            "usage": {"completion_tokens": 1},
        }
        with patch(
            "mixed_tokenizer.client.urllib.request.urlopen",
            return_value=io.BytesIO(json.dumps(payload).encode()),
        ):
            result = next(self.client.chat(self.body(stop_sequences=["结束"])))
        self.assertEqual(result["text"], "bug")
        self.assertEqual(result["message"]["content"], "bug")
        self.assertEqual(result["stop_reason"], "结束")
        self.assertEqual(result["usage"]["completion_tokens"], 1)


if __name__ == "__main__":
    unittest.main()

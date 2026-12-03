"""Ordinary requests must retain cloud BPE and avoid constraint work.

These are component regressions, not model-execution or startup integration
tests. They exercise the real trusted frontend, deployed mixed tokenizer and
native manager entry point; only the HTTP transport/output IDs are supplied.
The separate startup suite verifies which tokenizer/configuration is selected.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from paths import WORKSPACE

from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.deployment import build_tokenizer_deployment
from mixed_tokenizer.service_guard import validate_completion_request
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


class PlainRequestPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vllm.tokenizers.registry import get_tokenizer

        prototype = Path(__file__).resolve().parents[1]
        workspace = WORKSPACE
        source = Path(
            os.environ.get(
                "MIXED_TOKENIZER_SOURCE_DIR",
                workspace / "report/work/obfuscated_s1/evidence",
            )
        )
        bundle = Path(
            os.environ.get(
                "MIXED_TOKENIZER_TEST_BUNDLE",
                workspace / "prototype/artifacts/task01-review",
            )
        )
        cls.source = source
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        deployment = build_tokenizer_deployment(
            bundle / "runtime/mixed_tokenizer.json",
            Path(cls.temporary.name) / "tokenizer",
        )
        cls.facade = MixedVllmTokenizer(deployment)
        cls.native = get_tokenizer(str(source), tokenizer_mode="auto")
        cls.client = TrustedInferenceClient(
            source,
            bundle / "runtime/mixed_tokenizer.json",
            bundle / "trusted/byte_permutation.json",
        )

    def setUp(self):
        # An accidental constraint dispatch must fail even if an otherwise
        # valid registrar was configured for other requests on the service.
        self.registrar = SimpleNamespace(
            register=Mock(side_effect=AssertionError("unexpected grammar admission"))
        )
        self.client.constraint_registrar = self.registrar

    def test_plain_client_uses_cloud_bpe_and_restores_without_grammar(self):
        prompts = (
            "Fix bug in parser.py; return a short explanation.",
            "请修复中文解析。cafe\u0301\n第二行",
            "Explain <|im_start|> and the literal |im_start| marker.",
        )
        output_ids = self.native.encode("已修复 bug。", add_special_tokens=False)
        native_output = self.native.decode(output_ids, skip_special_tokens=False)
        mixed_output = self.facade.decode(output_ids, skip_special_tokens=False)
        for text in prompts:
            with self.subTest(text=text):
                expected_ids = self.native.encode(text, add_special_tokens=False)
                observed = []

                def respond(request, timeout):
                    body = json.loads(request.data)
                    validate_completion_request(body, registry=None)
                    self.assertNotIn("structured_outputs", body)
                    self.assertIsInstance(body["prompt"], str)
                    self.assertNotIn(text, body["prompt"])
                    observed.append(
                        self.facade.encode(body["prompt"], add_special_tokens=False)
                    )
                    return io.BytesIO(
                        json.dumps({"choices": [{"text": mixed_output}]}).encode()
                    )

                with (
                    patch(
                        "mixed_tokenizer.client.urllib.request.urlopen",
                        side_effect=respond,
                    ),
                    patch.object(
                        self.facade,
                        "init_xgrammar_backend",
                        side_effect=AssertionError("unexpected grammar backend"),
                    ) as backend,
                    patch.object(
                        self.client.frontend,
                        "_get_template_tokenizer",
                        side_effect=AssertionError("ordinary text used native BPE"),
                    ),
                ):
                    self.assertEqual(
                        list(self.client.generate(text=text)), [native_output]
                    )
                    backend.assert_not_called()
                self.assertEqual(observed, [expected_ids])
        self.registrar.register.assert_not_called()

    def test_plain_stream_restores_token_bytes_without_constraint_dispatch(self):
        output_ids = self.native.encode("修复中文 bug", add_special_tokens=False)
        lines = []
        for token_id in output_ids:
            text = self.facade.decode([token_id], skip_special_tokens=False)
            lines.append("data: " + json.dumps({"choices": [{"text": text}]}))
        payload = ("\n\n".join(lines) + "\n\ndata: [DONE]\n\n").encode()
        with patch(
            "mixed_tokenizer.client.urllib.request.urlopen",
            return_value=io.BytesIO(payload),
        ) as network:
            restored = "".join(
                self.client.generate(text="Explain the fix", stream=True)
            )
        self.assertEqual(
            restored, self.native.decode(output_ids, skip_special_tokens=False)
        )
        self.assertNotIn(
            "structured_outputs", json.loads(network.call_args.args[0].data)
        )
        self.registrar.register.assert_not_called()

    def test_native_auto_tokenizer_accepts_plaintext_without_mixed_path(self):
        from vllm.tokenizers.registry import get_tokenizer

        # No process environment is changed: native selection must work on its
        # own when the service leaves obfuscation disabled.
        with (
            patch.object(
                MixedVllmTokenizer,
                "from_pretrained",
                side_effect=AssertionError("native selection loaded mixed tokenizer"),
            ) as mixed_load,
            patch(
                "mixed_tokenizer.vllm_tokenizer.encode_envelope",
                side_effect=AssertionError("native request used mixed BPE"),
            ) as mixed_encode,
        ):
            native = get_tokenizer(str(self.source), tokenizer_mode="auto")
            self.assertNotIsInstance(native, MixedVllmTokenizer)
            self.assertEqual(
                native.encode("原生普通请求", add_special_tokens=False),
                self.native.encode("原生普通请求", add_special_tokens=False),
            )
            mixed_load.assert_not_called()
            mixed_encode.assert_not_called()


class PlainManagerDispatchTests(unittest.TestCase):
    def test_native_manager_skips_backend_and_compiler_for_unconstrained_request(self):
        from vllm.v1.structured_output import StructuredOutputManager

        # Isolate the actual dispatch method, without initializing a model or
        # tokenizer. Startup construction is covered by the integration suite.
        manager = object.__new__(StructuredOutputManager)
        manager.backend = None
        manager.executor = Mock()
        manager._create_grammar = Mock(
            side_effect=AssertionError("ordinary request compiled a grammar")
        )
        request = SimpleNamespace(structured_output_request=None)
        manager.grammar_init(request)
        self.assertIsNone(manager.backend)
        manager.executor.submit.assert_not_called()
        manager._create_grammar.assert_not_called()
        self.assertIsNone(request.structured_output_request)


if __name__ == "__main__":
    unittest.main()

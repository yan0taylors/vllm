"""Real mixed-client startup owns template-tokenizer construction and reuse."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jinja2
import tokenizers
import transformers
from transformers import AutoTokenizer

from mixed_tokenizer.build import construct_payload
from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.codec import canonical_json, digest_json, encode_bytes
from mixed_tokenizer.deployment import build_tokenizer_deployment, file_digest
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.runtime import MixedTokenizer

from paths import WORKSPACE
from mixed_tokenizer.scheme31_startup import STARTUP_FORMAT
from mixed_tokenizer.scheme31_trusted_loader import (
    register_trusted_mapping,
    runtime_binding,
)
from mixed_tokenizer.transport import encode_envelope


class ChatTokenizerStartupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(
            os.environ.get(
                "MIXED_TOKENIZER_SOURCE_DIR",
                WORKSPACE
                / "report/work/obfuscated_s1/evidence",
            )
        )
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        root = Path(cls.temporary.name)
        cls.private = root / "trusted"
        cls.private.mkdir()
        cls.bundle = root / "portable"
        cls.bundle.mkdir()
        cls.mapping_path = cls.private / "byte_permutation.json"
        table = bytearray(range(256))
        table[ord("g")], table[ord("h")] = ord("h"), ord("g")
        cls.mapping = BytePermutation(bytes(table))
        payload = construct_payload(
            cls.source, cls.mapping, "94dceff8-455c-43e4-8337-bfc978e39459"
        )
        document = {"payload": payload, "sha256": digest_json(payload)}
        cls.runtime = MixedTokenizer(document)
        cls.artifact = root / "mixed_tokenizer.json"
        cls.artifact.write_bytes(canonical_json(document))
        cls.mapping_path.write_bytes(
            canonical_json(
                {
                    "format": "trusted-byte-permutation-v1",
                    "profile_id": cls.runtime.profile_id,
                    "artifact_sha256": cls.runtime.artifact_digest,
                    "table_base64": encode_bytes(cls.mapping.table),
                }
            )
        )
        build_tokenizer_deployment(cls.artifact, cls.bundle / "tokenizer")
        cls.manifest = cls.bundle / "startup.json"
        cls.manifest.write_bytes(
            canonical_json(
                {
                    "format": STARTUP_FORMAT,
                    "binding": runtime_binding(cls.runtime),
                    "effective_config": {},
                    "capabilities": {
                        key: False
                        for key in (
                            "native_text",
                            "structured_outputs",
                            "reasoning",
                            "multimodal",
                            "control_queries",
                        )
                    },
                    "assets": {"tokenizer": "tokenizer"},
                    "files_sha256": {
                        str(path.relative_to(cls.bundle)): file_digest(path)
                        for path in (cls.bundle / "tokenizer").iterdir()
                    },
                }
            )
        )
        register_trusted_mapping(cls.private, cls.runtime, cls.mapping_path)
        cls.native = AutoTokenizer.from_pretrained(cls.source, local_files_only=True)
        cls.messages = [{"role": "user", "content": "检查 bug 并修复 gh <|im_start|>"}]

    def client(self):
        return TrustedInferenceClient(self.source, self.artifact, self.mapping_path)

    def test_constructor_prebuilds_once_without_dummy_render_or_bpe(self):
        with (
            patch(
                "transformers.PreTrainedTokenizerFast",
                wraps=transformers.PreTrainedTokenizerFast,
            ) as construct,
            patch.object(
                TrustedFrontend, "render_chat", side_effect=AssertionError("dummy chat")
            ),
            patch.object(
                TrustedFrontend,
                "render_native_chat",
                side_effect=AssertionError("dummy native chat"),
            ),
            patch.object(
                tokenizers.Tokenizer,
                "encode",
                side_effect=AssertionError("startup BPE"),
            ),
        ):
            client = self.client()
            prepared = client.frontend._template_tokenizer
            self.assertIsNotNone(prepared)
            client.frontend.prepare_chat_tokenizer()
            client.frontend.prepare_chat_tokenizer()
            self.assertIs(client.frontend._template_tokenizer, prepared)
            self.assertEqual(construct.call_count, 1)

    def test_first_and_later_chats_reuse_startup_object_and_preserve_native_ids(self):
        client = self.client()
        expected = self.native.apply_chat_template(
            self.messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        expected_ids = self.native.encode(expected, add_special_tokens=False)
        prepared = client.frontend._template_tokenizer
        with patch.object(
            tokenizers.Tokenizer,
            "from_str",
            side_effect=AssertionError("request rebuilt tokenizer"),
        ):
            for _ in range(2):
                self.assertEqual(client.frontend.render_chat(self.messages), expected)
                envelope = client.frontend.prepare_chat(self.messages)
                self.assertEqual(
                    encode_envelope(serialize_envelope(envelope), client.runtime),
                    expected_ids,
                )
                self.assertIs(client.frontend._template_tokenizer, prepared)

    def test_two_sessions_own_distinct_tokenizers_and_reuse_each(self):
        with patch(
            "transformers.PreTrainedTokenizerFast",
            wraps=transformers.PreTrainedTokenizerFast,
        ) as construct:
            first, second = self.client(), self.client()
            self.assertIsNot(
                first.frontend._template_tokenizer, second.frontend._template_tokenizer
            )
            first.frontend.prepare_chat_tokenizer()
            second.frontend.prepare_chat_tokenizer()
            self.assertEqual(construct.call_count, 2)

    def test_portable_from_startup_also_prebuilds_before_first_chat(self):
        client = TrustedInferenceClient.from_startup(
            self.source, self.manifest, self.private
        )
        self.assertIsNotNone(client.frontend._template_tokenizer)
        self.assertIsNone(client.constraint_registrar)
        with patch.object(
            tokenizers.Tokenizer,
            "from_str",
            side_effect=AssertionError("first chat rebuilt tokenizer"),
        ):
            self.assertEqual(
                client.frontend.render_chat(self.messages),
                self.native.apply_chat_template(
                    self.messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                ),
            )

    def test_version_mismatch_rejects_client_startup(self):
        import importlib

        # Transformers can replace its lazy module while native suites import
        # additional backends. Patch the actual module the frontend imports.
        for module in (importlib.import_module("transformers"), jinja2):
            with (
                self.subTest(module=module.__name__),
                patch.object(module, "__version__", "unsupported"),
                self.assertRaisesRegex(RuntimeError, "chat frontend requires"),
            ):
                self.client()

    def test_standalone_frontend_stays_lazy_and_native_loading_is_unchanged(self):
        frontend = TrustedFrontend(
            self.source,
            self.mapping,
            profile_id=self.runtime.profile_id,
            artifact_digest=self.runtime.artifact_digest,
            permutation_commitment=self.runtime.permutation_commitment,
        )
        self.assertIsNone(frontend._template_tokenizer)
        frontend.prepare_text("ordinary text")
        self.assertIsNone(frontend._template_tokenizer)
        with patch.object(
            TrustedFrontend,
            "prepare_chat_tokenizer",
            side_effect=AssertionError("native invoked mixed startup"),
        ):
            native = AutoTokenizer.from_pretrained(self.source, local_files_only=True)
            self.assertEqual(
                native.apply_chat_template(
                    self.messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                ),
                self.native.apply_chat_template(
                    self.messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                ),
            )


if __name__ == "__main__":
    unittest.main()

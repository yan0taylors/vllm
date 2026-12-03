"""One trusted deployment store routes bound ID and text-gate records."""

from __future__ import annotations

import copy
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_scheme31_native_reasoning as native_fixtures
import test_scheme31_text_reasoning as text_fixtures
from vllm.parser.response_template import ResponseTemplateReasoningParser
from vllm.reasoning.muse_glimmer_reasoning_parser import MuseGlimmerReasoningParser

from mixed_tokenizer.codec import canonical_json, digest_json
from mixed_tokenizer.scheme31_detokenizer import TEXT_CONFIG_ENV
from mixed_tokenizer.scheme31_native_reasoning import (
    MAX_CONTEXT_BYTES,
    MAX_TEXT_CONTEXT_BYTES,
    NATIVE_REASONING_CONFIG_ENV,
    STORE_FORMAT,
    MixedNativeReasoningParser,
    NativeControlError,
    _deployment_context,
    load_native_reasoning_context,
    publish_native_reasoning_context,
)
from mixed_tokenizer.scheme31_text_reasoning import build_text_reasoning_context


class ReasoningStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse the real ByteLevel artifact fixture without inheriting and
        # rerunning its separate controller-algorithm regression suite.
        fixture = text_fixtures.TextReasoningTests
        fixture.setUpClass()
        cls.addClassCleanup(fixture.doClassCleanups)
        cls.facade = fixture.facade
        cls.runtime = fixture.runtime
        cls.original = fixture.original
        cls.pi = fixture.pi
        cls.config = fixture.config

    def test_real_text_context_directory_factory_binds_muse_and_hf(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            contexts = directory / "contexts"
            records = []
            for name, kwargs, expected in (
                ("muse_glimmer", None, MuseGlimmerReasoningParser),
                (
                    "hf",
                    {
                        "response_template": (
                            text_fixtures.TextReasoningTests.literal_template()
                        )
                    },
                    ResponseTemplateReasoningParser,
                ),
            ):
                record = build_text_reasoning_context(
                    self.runtime,
                    self.original,
                    name,
                    self.pi,
                    parser_kwargs=kwargs,
                )
                context_id = publish_native_reasoning_context(record, contexts)
                records.append((record, context_id, expected))
            manifest = directory / "store.json"
            manifest.write_bytes(
                canonical_json(
                    {
                        "format": STORE_FORMAT,
                        "default_context_id": records[0][1],
                        "contexts_dir": str(contexts),
                    }
                )
            )
            with patch.dict(
                os.environ,
                {
                    NATIVE_REASONING_CONFIG_ENV: str(manifest),
                    TEXT_CONFIG_ENV: str(self.config),
                },
            ):
                for record, context_id, expected in records:
                    actual = MixedNativeReasoningParser(
                        self.facade, context_id=context_id
                    )
                    self.assertIsInstance(actual, expected)
                    self.assertEqual(actual.mixed_control_context_id, context_id)
                    second = MixedNativeReasoningParser(
                        self.facade, context_id=context_id
                    )
                    self.assertIsNot(actual, second)
                    self.assertEqual(
                        load_native_reasoning_context(
                            contexts, context_id, self.runtime
                        ),
                        record,
                    )
                bad_runtime = SimpleNamespace(
                    profile_id="different",
                    artifact_digest=self.runtime.artifact_digest,
                    model_vocab_size=self.runtime.model_vocab_size,
                )
                with self.assertRaisesRegex(NativeControlError, "BINDING_MISMATCH"):
                    load_native_reasoning_context(contexts, records[0][1], bad_runtime)
                with self.assertRaisesRegex(
                    NativeControlError, "UNBOUND_CONTROL_REQUEST_OPTIONS"
                ):
                    MixedNativeReasoningParser(self.facade, prompt="PRIVATE_TEXT")

    def test_separate_format_size_limits_and_unknown_format(self):
        text = {
            "format": "scheme31-text-reasoning-v1",
            "bounded_fixture": "x" * (MAX_CONTEXT_BYTES + 1),
        }
        self.assertEqual(_deployment_context(text), text)
        native = {**text, "format": "scheme31-native-reasoning-context-v1"}
        with self.assertRaisesRegex(NativeControlError, "TOO_LARGE"):
            _deployment_context(native)
        text["bounded_fixture"] = "x" * MAX_TEXT_CONTEXT_BYTES
        with self.assertRaisesRegex(NativeControlError, "TOO_LARGE"):
            _deployment_context(text)
        with self.assertRaisesRegex(
            NativeControlError, "UNKNOWN_CONTROL_CONTEXT_FORMAT"
        ):
            _deployment_context({"format": "arbitrary-bytecode"})

    def test_manifest_strictness_and_record_digest_rejection(self):
        fixture = native_fixtures.NativeReasoningTests()
        _, _, record, runtime, _ = fixture.build("qwen3")
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            bad = copy.deepcopy(record)
            bad["profile_id"] = "changed"
            with self.assertRaisesRegex(NativeControlError, "DIGEST_MISMATCH"):
                publish_native_reasoning_context(bad, directory)
            manifest = directory / "store.json"
            manifest.write_bytes(
                canonical_json(
                    {
                        "format": STORE_FORMAT,
                        "default_context_id": record["context_id"],
                        "contexts": {record["context_id"]: record},
                        "untrusted_payload": "PRIVATE_TEXT",
                    }
                )
            )
            with patch.dict(os.environ, {NATIVE_REASONING_CONFIG_ENV: str(manifest)}):
                with self.assertRaisesRegex(
                    NativeControlError, "INVALID_CONTROL_STORE"
                ):
                    MixedNativeReasoningParser(SimpleNamespace(mixed=runtime))
            # Digest integrity cannot authorize a new format or dynamic import.
            bad = {"format": "arbitrary", "module": "PRIVATE_TEXT"}
            bad["context_id"] = digest_json(bad)
            with self.assertRaisesRegex(
                NativeControlError, "UNKNOWN_CONTROL_CONTEXT_FORMAT"
            ):
                publish_native_reasoning_context(bad, directory)


if __name__ == "__main__":
    unittest.main()

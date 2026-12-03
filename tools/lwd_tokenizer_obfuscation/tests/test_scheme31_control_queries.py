"""Finite worker-side protocol replay: real native replacement IDs, no inverse."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mixed_tokenizer.codec import canonical_json, digest_json
from mixed_tokenizer.scheme31_control_queries import (
    CONTROL_CONFIG_ENV,
    MISSING,
    build_control_query_config,
    lookup_control_query,
    publish_control_queries,
)
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

from paths import WORKSPACE


class ControlQueriesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        root = WORKSPACE
        cls.original = AutoTokenizer.from_pretrained(
            root / "report/work/obfuscated_s1/evidence", local_files_only=True
        )
        cls.facade = MixedVllmTokenizer(
            Path(__file__).resolve().parents[1]
            / "artifacts/scheme31-t05-demo/service/tokenizer"
        )
        cls.runtime = cls.facade.mixed

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "controls.json"
        self.record = build_control_query_config(
            self.runtime,
            self.original,
            encode_queries=[("<0.0 seconds>", False), ("<1.5 seconds>", False)],
            token_queries=["<|image_pad|>", "<|video_pad|>"],
        )
        publish_control_queries(self.runtime, self.record, self.path)
        env = patch.dict(os.environ, {CONTROL_CONFIG_ENV: str(self.path)})
        env.start()
        self.addCleanup(env.stop)

    def test_native_video_replacements_match_even_zero_retained_frame(self):
        from vllm.model_executor.models.qwen3_vl import Qwen3VLMultiModalProcessor

        controls = {
            key: self.original.convert_tokens_to_ids(token)
            for key, token in (
                ("vision_start_token_id", "<|vision_start|>"),
                ("vision_end_token_id", "<|vision_end|>"),
                ("video_token_id", "<|video_pad|>"),
            )
        }
        for counts in ([1, 4], [0, 2]):
            for select in (False, True):
                params = dict(
                    timestamps=[0.0, 1.5],
                    tokens_per_frame=counts,
                    select_token_id=select,
                    **controls,
                )
                reference = Qwen3VLMultiModalProcessor.get_video_repl(
                    tokenizer=self.original, **params
                )
                actual = Qwen3VLMultiModalProcessor.get_video_repl(
                    tokenizer=self.facade, **params
                )
                self.assertEqual(reference.full, actual.full)
                if select:
                    self.assertEqual(
                        reference.is_embed(reference.full).tolist(),
                        actual.is_embed(actual.full).tolist(),
                    )

    def test_sparse_aliases_preserve_mixed_vocabulary_enumeration(self):
        vocab = self.facade.get_vocab()
        self.assertIn("<|image_pad|>", vocab)
        self.assertNotIn("<|image_pad|>", list(vocab))
        self.assertEqual(
            vocab["<|image_pad|>"], self.original.convert_tokens_to_ids("<|image_pad|>")
        )
        self.assertEqual(
            self.facade.convert_tokens_to_ids(["<|image_pad|>", "<|video_pad|>"]),
            self.original.convert_tokens_to_ids(["<|image_pad|>", "<|video_pad|>"]),
        )
        serialized = self.path.read_text()
        self.assertNotIn("seconds", serialized)
        self.assertNotIn("<|image_pad|>", serialized)

    def test_unknown_text_and_different_encode_flags_stay_rejected(self):
        for text in ("unexported prompt", "<2.0 seconds>"):
            with self.assertRaises(ValueError):
                self.facade.encode(text, add_special_tokens=False)
        with self.assertRaises(ValueError):
            self.facade.encode("<0.0 seconds>", add_special_tokens=True)
        with self.assertRaises(ValueError):
            self.facade.encode(
                "<0.0 seconds>", add_special_tokens=False, truncation=True
            )

    def test_add_only_update_is_visible_without_reloading_tokenizer(self):
        self.facade.encode("<0.0 seconds>", add_special_tokens=False)
        addition = build_control_query_config(
            self.runtime, self.original, encode_queries=[("<2.0 seconds>", False)]
        )
        publish_control_queries(self.runtime, addition, self.path)
        for text in ("<0.0 seconds>", "<2.0 seconds>"):
            self.assertEqual(
                self.facade.encode(text, add_special_tokens=False),
                self.original.encode(text, add_special_tokens=False),
            )
        # Cloud reload also rejects external replacement/removal, even if an
        # operator recomputes the integrity checksum.
        record = json.loads(self.path.read_text())
        record["queries"].pop(next(iter(record["queries"])))
        record["sha256"] = digest_json(
            {k: v for k, v in record.items() if k != "sha256"}
        )
        self.path.write_bytes(canonical_json(record))
        with self.assertRaisesRegex(ValueError, "removal/change"):
            self.facade.encode("<0.0 seconds>", add_special_tokens=False)

    def test_wrong_artifact_binding_is_rejected(self):
        record = dict(self.record, artifact_sha256="0" * 64)
        record["sha256"] = digest_json(
            {k: v for k, v in record.items() if k != "sha256"}
        )
        self.path.write_bytes(canonical_json(record))
        with self.assertRaisesRegex(ValueError, "differ"):
            self.facade.encode("<0.0 seconds>", add_special_tokens=False)

    def test_unconfigured_service_has_no_protocol_encoding(self):
        with patch.dict(os.environ, {CONTROL_CONFIG_ENV: ""}):
            self.assertIs(lookup_control_query(self.facade, "encode", "x"), MISSING)
            with self.assertRaises(ValueError):
                self.facade.encode("<0.0 seconds>", add_special_tokens=False)


if __name__ == "__main__":
    unittest.main()

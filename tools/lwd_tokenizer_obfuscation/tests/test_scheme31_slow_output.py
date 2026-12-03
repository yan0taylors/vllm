"""Small observable regressions for native slow output selection and stops."""

from __future__ import annotations

import copy
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.detokenizer import SlowIncrementalDetokenizer

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_detokenizer import (
    TEXT_CONFIG_ENV,
    TEXT_POLICY,
    _load_context,
    _MixedTextDetokenizer,
    build_text_config,
)
from mixed_tokenizer.transport import bytes_to_carrier, carrier_to_bytes


class SlowOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pi = BytePermutation(bytes(range(256)))
        raw = {tid: bytes([tid]) for tid in range(256)} | {
            256: b"[BOS]",
            257: b"[EOS]",
            258: b"<open>",
            259: b"reserved",
        }
        profile = "30cb5763-d4eb-4774-9b08-9a710223e09a"
        cls.runtime = SimpleNamespace(
            profile_id=profile,
            artifact_digest="a" * 64,
            permutation_commitment=cls.pi.commitment(profile),
            source_files_sha256={"tiktoken.model": "b" * 64},
            bpe_options={"ignore_merges": True, "rank_kind": "token_rank"},
            vocab_bytes=raw,
            token_bytes=raw.__getitem__,
            real_token_count=len(raw),
            model_vocab_size=len(raw),
            added_ids={256, 257, 258, 259},
            special_ids={256, 257},
        )
        cls.native = SimpleNamespace(
            all_special_ids=[256, 257],
            get_added_vocab=lambda: {"[BOS]": 256, "[EOS]": 257, "<open>": 258},
        )
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)

    def config(self):
        with patch(
            "mixed_tokenizer.scheme31_tiktoken_source.load_bound_native_tokenizer",
            return_value=self.native,
        ):
            return build_text_config(
                self.runtime, self.pi, source_dir=Path("bound-source")
            )

    def context(self, config):
        path = Path(self.temp.name) / "text.json"
        path.write_bytes(canonical_json(config))
        return _load_context(SimpleNamespace(mixed=self.runtime), path)

    def request(self, *, skip=False, stop=(), minimum=0):
        return EngineCoreRequest(
            request_id="slow-output",
            external_req_id="slow-output",
            prompt_token_ids=[],
            mm_features=None,
            sampling_params=SamplingParams(
                max_tokens=50,
                skip_special_tokens=skip,
                spaces_between_special_tokens=True,
                stop=[bytes_to_carrier(text.encode()) for text in stop],
                min_tokens=minimum,
            ),
            pooling_params=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )

    def test_native_three_sets_are_exported_separately(self):
        config = self.config()
        self.assertEqual(
            config["native_output"],
            {
                "kind": "slow-bytelevel",
                "added_vocab_ids": [256, 257, 258],
                "special_token_ids": [256, 257],
            },
        )
        self.assertEqual(len(self.runtime.added_ids), 4)

    def test_actual_slow_delegate_inserts_native_added_word_spaces(self):
        decoder = _MixedTextDetokenizer(self.context(self.config()), self.request())
        self.assertIsInstance(decoder._native, SlowIncrementalDetokenizer)
        decoder.update([ord("a"), 256, 258, 259], False)
        self.assertEqual(
            carrier_to_bytes(decoder.get_next_output_text(True, False)).decode(),
            "a [BOS] <open> reserved",
        )

    def test_skip_special_keeps_non_special_added_and_native_stop(self):
        decoder = _MixedTextDetokenizer(
            self.context(self.config()), self.request(skip=True, stop=[" <open>"])
        )
        matched = decoder.update([ord("a"), 256, 258, 259], False)
        self.assertEqual(carrier_to_bytes(matched).decode(), " <open>")
        self.assertEqual(decoder.output_token_ids, [ord("a"), 256, 258])
        self.assertEqual(
            carrier_to_bytes(decoder.get_next_output_text(True, False)).decode(), "a"
        )

    def test_missing_source_or_slow_metadata_cannot_silently_use_fast(self):
        with self.assertRaisesRegex(ValueError, "requires its trusted source"):
            build_text_config(self.runtime, self.pi)
        config = self.config()
        del config["native_output"]
        with self.assertRaisesRegex(
            ValueError, "requires bound native decoder metadata"
        ):
            self.context(config)

    def test_wrong_added_or_skip_set_rejected(self):
        for field, value in [
            ("added_vocab_ids", [123456]),
            ("special_token_ids", [256]),
        ]:
            config = self.config()
            config["native_output"][field] = value
            with self.assertRaisesRegex(ValueError, "differs from tokenizer"):
                self.context(config)

    def test_auxiliary_tiktoken_file_does_not_change_hf_output_mode(self):
        from vllm.v1.engine.detokenizer import FastIncrementalDetokenizer

        hf_runtime = SimpleNamespace(
            **{
                **vars(self.runtime),
                "bpe_options": {"ignore_merges": False, "rank_kind": "merge_order"},
            }
        )
        with patch(
            "mixed_tokenizer.scheme31_tiktoken_source.load_bound_native_tokenizer",
            side_effect=AssertionError("HF must not execute a tiktoken source loader"),
        ) as loader:
            config = build_text_config(hf_runtime, self.pi)
            self.assertNotIn("native_output", config)
            loader.assert_not_called()
        path = Path(self.temp.name) / "hf-aux.json"
        path.write_bytes(canonical_json(config))
        context = _load_context(SimpleNamespace(mixed=hf_runtime), path)
        decoder = _MixedTextDetokenizer(context, self.request())
        self.assertIsInstance(decoder._native, FastIncrementalDetokenizer)

    def guard(self, config):
        from mixed_tokenizer.service_guard import TextStopBinding

        path = Path(self.temp.name) / "guard-text.json"
        path.write_bytes(canonical_json(config))
        registry = SimpleNamespace(
            profile_id=self.runtime.profile_id,
            artifact_digest=self.runtime.artifact_digest,
            binding={"policy": TEXT_POLICY},
        )
        with patch.dict(os.environ, {TEXT_CONFIG_ENV: str(path)}):
            return TextStopBinding.from_environment(registry)

    def test_exported_slow_config_is_shared_by_guard_and_output_loader(self):
        config = self.config()
        context = self.context(config)
        binding = self.guard(config)
        self.assertEqual(binding.profile_id, self.runtime.profile_id)
        self.assertEqual(binding.artifact_digest, self.runtime.artifact_digest)
        self.assertEqual(binding.sigma, context.sigma)

    def test_unknown_or_malformed_output_metadata_rejected_by_both_consumers(self):
        malformed = [
            {"extra": True},
            {"native_output": None},
            {"native_output": {"kind": "fast-bytelevel"}},
            {
                "native_output": {
                    "kind": "slow-bytelevel",
                    "added_vocab_ids": [],
                    "special_token_ids": [],
                    "extra": True,
                }
            },
            {
                "native_output": {
                    "kind": "unknown",
                    "added_vocab_ids": [],
                    "special_token_ids": [],
                }
            },
        ]
        for field in ("added_vocab_ids", "special_token_ids"):
            for value in ([True], [-1], [256, 256], [256.0], "256", None):
                output = copy.deepcopy(self.config()["native_output"])
                output[field] = value
                malformed.append({"native_output": output})
        for index, changes in enumerate(malformed):
            config = self.config()
            config.update(changes)
            with (
                self.subTest(case=index, consumer="loader"),
                self.assertRaises(ValueError),
            ):
                self.context(config)
            with (
                self.subTest(case=index, consumer="guard"),
                self.assertRaises(ValueError),
            ):
                self.guard(config)


if __name__ == "__main__":
    unittest.main()

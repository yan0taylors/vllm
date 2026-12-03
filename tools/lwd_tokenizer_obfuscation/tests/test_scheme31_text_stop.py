"""Native output/stop equivalence, using preset IDs rather than model sampling.

The full pinned Qwen vocabulary is used, including partial-byte ID 1624. These
tests do not claim real MTP/NPU execution: multi-ID updates exercise the exact
native detokenizer boundary that receives committed speculative output IDs.
"""

from __future__ import annotations

import copy
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from paths import WORKSPACE

from mixed_tokenizer import scheme31_detokenizer as output_adapter
from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.frontend import TrustedOutputDecoder
from mixed_tokenizer.scheme31_detokenizer import (
    TEXT_CONFIG_ENV,
    build_text_config,
    init_incremental_detokenizer,
    replacement_coordinates,
)
from mixed_tokenizer.transport import INPUT_PREFIX, bytes_to_carrier, carrier_to_bytes
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


class Scheme31TextStopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import transformers
        from vllm.sampling_params import SamplingParams
        from vllm.v1.engine import EngineCoreRequest
        from vllm.v1.engine.detokenizer import (
            FastIncrementalDetokenizer,
            IncrementalDetokenizer,
        )

        cls.SamplingParams = SamplingParams
        cls.EngineCoreRequest = EngineCoreRequest
        cls.Native = FastIncrementalDetokenizer
        cls.Factory = IncrementalDetokenizer
        root = WORKSPACE
        source = Path(
            os.environ.get(
                "MIXED_TOKENIZER_SOURCE_DIR",
                root / "report/work/obfuscated_s1/evidence",
            )
        )
        bundle = Path(
            os.environ.get(
                "SCHEME31_TEXT_DEMO",
                Path(__file__).resolve().parents[1] / "artifacts/scheme31-134-demo",
            )
        )
        cls.original = transformers.AutoTokenizer.from_pretrained(
            source, local_files_only=True
        )
        cls.facade = MixedVllmTokenizer(bundle / "service/tokenizer")
        cls.runtime = cls.facade.mixed
        cls.pi = load_trusted_mapping(
            bundle / "tokenizer-build/trusted/byte_permutation.json",
            profile_id=cls.runtime.profile_id,
            artifact_digest=cls.runtime.artifact_digest,
            permutation_commitment=cls.runtime.permutation_commitment,
        )
        cls.byte_ids = {
            cls.pi.restore(raw)[0]: tid
            for tid, raw in cls.runtime.vocab_bytes.items()
            if len(raw) == 1
        }
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.config = build_text_config(cls.runtime, cls.pi)
        cls.config_path = Path(cls.temp.name) / "text.json"
        cls.config_path.write_bytes(canonical_json(cls.config))

    def setUp(self):
        self.env = patch.dict(os.environ, {TEXT_CONFIG_ENV: str(self.config_path)})
        self.env.start()
        self.addCleanup(self.env.stop)

    def request(
        self, *, stops=(), skip=True, spaces=True, include=False, minimum=0, prompt=()
    ):
        return self.EngineCoreRequest(
            request_id="text-stop",
            external_req_id="text-stop",
            prompt_token_ids=list(prompt),
            mm_features=None,
            sampling_params=self.SamplingParams(
                temperature=0,
                max_tokens=50,
                min_tokens=minimum,
                stop=list(stops),
                skip_special_tokens=skip,
                spaces_between_special_tokens=spaces,
                include_stop_str_in_output=include,
            ),
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )

    def pair(self, **kwargs):
        request = self.request(**kwargs)
        mixed_request = copy.copy(request)
        mixed_request.sampling_params = copy.copy(request.sampling_params)
        mixed_request.sampling_params.stop = [
            bytes_to_carrier(self.pi.apply(s.encode()))
            for s in request.sampling_params.stop
        ]
        a = self.Factory.from_new_request(self.original, request)
        b = self.Factory.from_new_request(self.facade, mixed_request)
        self.assertIsInstance(a, self.Native)
        self.assertIsInstance(b._native, self.Native)
        self.assertEqual(request.sampling_params.stop, list(kwargs.get("stops", ())))
        self.assertEqual(
            mixed_request.sampling_params.stop,
            [
                bytes_to_carrier(self.pi.apply(s.encode()))
                for s in request.sampling_params.stop
            ],
        )
        return a, b

    def byte_sequence(self, raw):
        return [self.byte_ids[value] for value in raw]

    def compare(self, ids, *, width=1, stop_terminated=False, **kwargs):
        a, b = self.pair(**kwargs)
        decoder = TrustedOutputDecoder(self.pi)
        native_text = restored = ""
        matched = None
        for begin in range(0, len(ids), width):
            chunk = ids[begin : begin + width]
            final_chunk = begin + width >= len(ids)
            original_stop = a.update(chunk, stop_terminated and final_chunk)
            mixed_stop = b.update(chunk, stop_terminated and final_chunk)
            restored_stop = (
                None
                if mixed_stop is None
                else self.pi.restore(carrier_to_bytes(mixed_stop)).decode()
            )
            self.assertEqual(restored_stop, original_stop)
            matched = original_stop
            finished = final_chunk or original_stop is not None
            native_text += a.get_next_output_text(finished, delta=True)
            restored += decoder.feed_bytes(
                carrier_to_bytes(b.get_next_output_text(finished, delta=True))
            )
            self.assertEqual(restored, native_text)
            self.assertEqual(b.output_token_ids, a.output_token_ids)
            cumulative = self.pi.restore(
                carrier_to_bytes(b.get_next_output_text(finished, delta=False))
            ).decode()
            self.assertEqual(cumulative, a.get_next_output_text(finished, delta=False))
            if original_stop is not None:
                break
        restored += decoder.finish()
        self.assertEqual(restored, native_text)
        return native_text, list(a.output_token_ids), matched

    def test_all_448_replacement_coordinate_assignments(self):
        leads = [0xE1, 0xE2, 0xE3, 0xEA, 0xEB, 0xEC, 0xEE, 0xEF]
        count = 0
        for lead in leads:
            for first in range(0xB8, 0xC0):
                for second in range(0xB8, 0xC0):
                    if first == second:
                        continue
                    sigma, inverse = replacement_coordinates([lead, first, second])
                    self.assertEqual(
                        bytes([lead, first, second]).translate(sigma), b"\xef\xbf\xbd"
                    )
                    self.assertEqual(
                        bytes(range(256)).translate(sigma).translate(inverse),
                        bytes(range(256)),
                    )
                    self.assertEqual({sigma[value] for value in leads}, set(leads))
                    self.assertEqual(
                        {sigma[value] for value in range(0xB8, 0xC0)},
                        set(range(0xB8, 0xC0)),
                    )
                    count += 1
        self.assertEqual(count, 448)

    def test_native_utf8_frames_prompt_priming_and_added_tokens(self):
        inputs = [
            self.byte_sequence("Aé中😀�Z".encode()),
            self.byte_sequence(bytes.fromhex("c0afeda080f4908080ff6162")),
            self.byte_sequence(self.pi.restore(b"\xef\xbf\xbd") + b"Z"),
            [1624, self.byte_ids[0xA9]],
            self.byte_sequence(b"a\xe4\xb8"),
            [tid for tid in sorted(self.runtime.added_ids) for _ in range(2)],
        ]
        for skip in (False, True):
            for spaces in (False, True):
                for prompt in ([], [1624], [self.byte_ids[0xE4]], [248045, 248046]):
                    for ids in inputs:
                        for width in (1, 3, len(ids)):
                            with self.subTest(
                                skip=skip,
                                spaces=spaces,
                                prompt=prompt,
                                ids=ids[:3],
                                width=width,
                            ):
                                self.compare(
                                    ids,
                                    width=width,
                                    skip=skip,
                                    spaces=spaces,
                                    prompt=prompt,
                                )

    def test_space_stop_obeys_real_id_1624_native_delay(self):
        a, b = self.pair(stops=[" "])
        self.assertEqual(self.pi.restore(self.runtime.token_bytes(1624)), b" \xc3")
        self.assertIsNone(a.update([1624], False))
        self.assertIsNone(b.update([1624], False))
        self.assertEqual(a.get_next_output_text(False, True), "")
        self.assertEqual(b.get_next_output_text(False, True), "")
        end = [self.byte_ids[0xA9], self.byte_ids[ord("Z")]]
        self.assertEqual(a.update(end, False), " ")
        stop = b.update(end, False)
        self.assertEqual(self.pi.restore(carrier_to_bytes(stop)).decode(), " ")
        self.assertEqual(a.output_token_ids, [1624, self.byte_ids[0xA9]])
        self.assertEqual(b.output_token_ids, a.output_token_ids)

    def test_text_stops_unicode_overlap_list_ties_and_batch_trim(self):
        samples = [
            ("abcSTOPtail", ["STOP"]),
            ("甲结束乙", ["结束"]),
            ("x😀tail", ["😀"]),
            ("x�tail", ["�"]),
            ("zabcTAIL", ["bc", "abc"]),
            ("zabcTAIL", ["abc", "bc"]),
            ("xabcdefTAIL", ["abcdef", "bc"]),
        ]
        for text, stops in samples:
            ids = self.byte_sequence(text.encode())
            for include in (False, True):
                for minimum in (0, 2, len(ids)):
                    for width in (1, 3, len(ids)):
                        with self.subTest(
                            text=text, include=include, minimum=minimum, width=width
                        ):
                            self.compare(
                                ids,
                                stops=stops,
                                include=include,
                                minimum=minimum,
                                width=width,
                            )
        text, kept, matched = self.compare(
            self.original.encode("prefixSTOPsuffix", add_special_tokens=False),
            stops=["STOP"],
            width=100,
        )
        self.assertEqual(text, "prefix")
        self.assertEqual(matched, "STOP")
        self.assertTrue(kept)

    def test_length_50_partial_unicode_is_not_flushed_to_replacement(self):
        ids = [self.byte_ids[ord("a")]] * 49 + [self.byte_ids[0xE4]]
        text, kept, matched = self.compare(ids, width=50)
        self.assertEqual(len(kept), 50)
        self.assertEqual(text, "a" * 49)
        self.assertIsNone(matched)

    def test_stop_inside_one_token_retains_that_id_but_trims_its_text(self):
        ids = self.original.encode("hello", add_special_tokens=False)
        self.assertEqual(len(ids), 1)
        text, kept, matched = self.compare(ids, stops=["ll"])
        self.assertEqual(text, "he")
        self.assertEqual(kept, ids)
        self.assertEqual(matched, "ll")

    def test_numeric_stop_and_skipped_special_native_semantics(self):
        ids = self.byte_sequence("中文".encode()) + [248046]
        for include in (False, True):
            for skip in (False, True):
                self.compare(
                    ids,
                    width=len(ids),
                    include=include,
                    skip=skip,
                    stop_terminated=True,
                )

    def test_empty_stops_native_unchanged_and_request_streams_independent(self):
        a1, b1 = self.pair(stops=[])
        a2, b2 = self.pair(stops=[])
        self.assertIsNot(b1._native.stream, b2._native.stream)
        self.assertIs(b1._context, b2._context)
        a1.update([self.byte_ids[0xE4]], False)
        b1.update([self.byte_ids[0xE4]], False)
        a2.update([self.byte_ids[ord("Z")]], False)
        b2.update([self.byte_ids[ord("Z")]], False)
        self.assertEqual(a1.get_next_output_text(True, True), "")
        self.assertEqual(b1.get_next_output_text(True, True), "")
        self.assertEqual(
            self.pi.restore(
                carrier_to_bytes(b2.get_next_output_text(True, True))
            ).decode(),
            a2.get_next_output_text(True, True),
        )

    def test_bound_configuration_and_padding_fail_closed(self):
        self.assertEqual(
            set(self.config),
            {
                "format",
                "policy",
                "profile_id",
                "artifact_sha256",
                "permutation_commitment",
                "replacement_image",
            },
        )
        for field, replacement in (
            ("policy", "jf_cjk"),
            ("artifact_sha256", "0" * 64),
            ("profile_id", "wrong"),
            ("permutation_commitment", "0" * 64),
            ("replacement_image", [True, 191, 189]),
            ("replacement_image", [239, 191, 191]),
        ):
            config = {**self.config, field: replacement}
            path = Path(self.temp.name) / "bad.json"
            path.write_bytes(canonical_json(config))
            fresh = SimpleNamespace(
                mixed=self.runtime,
                _text_detokenizer_cache=None,
                _text_detokenizer_lock=threading.Lock(),
            )
            with (
                patch.dict(os.environ, {TEXT_CONFIG_ENV: str(path)}),
                self.assertRaises(ValueError),
            ):
                init_incremental_detokenizer(fresh, self.request())
        _, active = self.pair()
        padding = next(
            tid
            for tid in range(self.runtime.model_vocab_size)
            if tid not in self.runtime.vocab_bytes
        )
        with self.assertRaisesRegex(ValueError, "unassigned"):
            active.update([padding], False)

    def test_unconfigured_hook_preserves_legacy_and_profile_cannot_hot_swap(self):
        fresh = SimpleNamespace(
            _text_detokenizer_cache=None, _text_detokenizer_lock=threading.Lock()
        )
        with patch.dict(os.environ, {TEXT_CONFIG_ENV: ""}):
            self.assertIsNone(init_incremental_detokenizer(fresh, self.request()))
        self.pair()
        with (
            patch.dict(os.environ, {TEXT_CONFIG_ENV: ""}),
            self.assertRaisesRegex(ValueError, "changed"),
        ):
            init_incremental_detokenizer(self.facade, self.request())
        with (
            patch.dict(
                os.environ, {TEXT_CONFIG_ENV: str(Path(self.temp.name) / "other.json")}
            ),
            self.assertRaisesRegex(ValueError, "changed"),
        ):
            init_incremental_detokenizer(self.facade, self.request())

    def test_enabled_tokenizer_prebuilds_view_and_requests_reuse_it(self):
        """The full vocabulary work finishes before the first request exists."""
        with patch.object(
            output_adapter, "_load_context", wraps=output_adapter._load_context
        ) as build:
            facade = MixedVllmTokenizer(self.facade.deployment_directory)
            context = facade._text_detokenizer_cache
            self.assertIsNotNone(context)
            self.assertEqual(build.call_count, 1)
            first = self.Factory.from_new_request(facade, self.request())
            second = self.Factory.from_new_request(facade, self.request())
            self.assertEqual(build.call_count, 1)
            self.assertIs(first._context, context)
            self.assertIs(second._context, context)
            self.assertIsNot(first._native.stream, second._native.stream)
            ids = self.original.encode("ready", add_special_tokens=False)
            first.update(ids, False)
            self.assertEqual(first.output_token_ids, ids)
            self.assertEqual(second.output_token_ids, [])

    def test_enabled_tokenizer_rejects_output_binding_during_construction(self):
        """A bad output artifact fails startup rather than the first request."""
        path = Path(self.temp.name) / "wrong-startup-text.json"
        path.write_bytes(canonical_json({**self.config, "profile_id": "wrong"}))
        with (
            patch.dict(os.environ, {TEXT_CONFIG_ENV: str(path)}),
            self.assertRaisesRegex(ValueError, "differs from the tokenizer"),
        ):
            MixedVllmTokenizer(self.facade.deployment_directory)

    def test_unconfigured_mixed_tokenizer_does_not_build_output_view(self):
        """Legacy mixed carrier loading does not invent a text configuration."""
        with (
            patch.dict(os.environ, {TEXT_CONFIG_ENV: ""}),
            patch.object(
                output_adapter,
                "_load_context",
                side_effect=AssertionError("unexpected output prebuild"),
            ),
        ):
            facade = MixedVllmTokenizer(self.facade.deployment_directory)
            self.assertIsNone(facade._text_detokenizer_cache)
            self.assertIsNone(init_incremental_detokenizer(facade, self.request()))

    def test_native_tokenizer_reuses_decoder_without_mixed_prebuild(self):
        """A native service never consults the mixed view, even with a stale env."""
        with patch.object(
            output_adapter,
            "prepare_output_context",
            side_effect=AssertionError("native decoder entered mixed prebuild"),
        ):
            first = self.Factory.from_new_request(self.original, self.request())
            second = self.Factory.from_new_request(self.original, self.request())
        self.assertIsInstance(first, self.Native)
        self.assertIs(first.tokenizer, self.original._tokenizer)
        self.assertIs(second.tokenizer, self.original._tokenizer)
        self.assertIsNot(first.stream, second.stream)

    def test_guard_accepts_only_bound_mixed_stop_lists(self):
        from mixed_tokenizer.service_guard import (
            TextStopBinding,
            validate_completion_request,
        )

        registry = SimpleNamespace(
            profile_id=self.runtime.profile_id,
            artifact_digest=self.runtime.artifact_digest,
            binding={"policy": "jf_casefold_cjk134"},
        )
        binding = TextStopBinding.from_environment(registry)
        prompt = INPUT_PREFIX + canonical_json(
            {
                "format": "mixed-input-v1",
                "profile_id": self.runtime.profile_id,
                "artifact_sha256": self.runtime.artifact_digest,
                "segments": [],
            }
        ).decode("ascii")
        request = {
            "model": "mixed-tiny",
            "prompt": prompt,
            "max_tokens": 50,
            "stop": [bytes_to_carrier(self.pi.apply("结束".encode()))],
        }
        validate_completion_request(
            request, registry=registry, text_stop_binding=binding
        )
        for invalid in ("结束", ["结束"], [""], [None], [bytes_to_carrier(b"\xff")]):
            with self.subTest(stop=invalid), self.assertRaises((TypeError, ValueError)):
                validate_completion_request(
                    request | {"stop": invalid},
                    registry=registry,
                    text_stop_binding=binding,
                )
        with self.assertRaises(ValueError):
            validate_completion_request(request, registry=registry)
        with self.assertRaises(ValueError):
            validate_completion_request(
                request | {"stop_sequences": ["结束"]},
                registry=registry,
                text_stop_binding=binding,
            )

    def test_guard_binding_is_required_and_cannot_cross_profiles(self):
        from mixed_tokenizer.service_guard import TextStopBinding

        with self.assertRaisesRegex(ValueError, "bound tokenizer"):
            TextStopBinding.from_environment(None)
        registry = SimpleNamespace(
            profile_id=self.runtime.profile_id,
            artifact_digest="0" * 64,
            binding={"policy": "jf_casefold_cjk134"},
        )
        with self.assertRaisesRegex(ValueError, "differs"):
            TextStopBinding.from_environment(registry)
        registry.artifact_digest = self.runtime.artifact_digest
        binding = TextStopBinding.from_environment(registry)
        wrong = INPUT_PREFIX + canonical_json(
            {
                "format": "mixed-input-v1",
                "profile_id": self.runtime.profile_id,
                "artifact_sha256": "0" * 64,
                "segments": [],
            }
        ).decode("ascii")
        with self.assertRaisesRegex(ValueError, "profile"):
            binding.validate([bytes_to_carrier(b"x")], [wrong])
        with patch.dict(os.environ, {TEXT_CONFIG_ENV: ""}):
            self.assertIsNone(TextStopBinding.from_environment(None))


if __name__ == "__main__":
    unittest.main()

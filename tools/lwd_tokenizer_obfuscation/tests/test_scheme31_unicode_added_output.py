"""Native output parity for Unicode added tokens, without a model download.

The synthetic byte vocabulary includes DeepSeek-style visible markers. Tests
exercise the existing vLLM FastIncrementalDetokenizer, including its consecutive
added-token shortcut; the cloud output context never receives the private pi.
"""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tokenizers import AddedToken, Tokenizer, decoders, models
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.detokenizer import FastIncrementalDetokenizer

from mixed_tokenizer.bytelevel import BYTE_TO_CARRIER
from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_detokenizer import (
    _load_context,
    _MixedTextDetokenizer,
    build_text_config,
)
from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY, groups_for_policy
from mixed_tokenizer.transport import bytes_to_carrier, carrier_to_bytes


class UnicodeAddedOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        table = bytearray(range(256))
        for group in groups_for_policy(EXTENDED_POLICY):
            if group == b"<>":
                continue
            for index, value in enumerate(group):
                table[value] = group[(index + 1) % len(group)]
        cls.pi = BytePermutation(bytes(table))
        cls.markers = [
            "<｜User｜>",
            "<｜Assistant｜>",
            "<｜end▁of▁sentence｜>",
            "｜DSML｜",
            "<think>",
            "</think>",
            "<普通 标记>",
        ]
        cls.special_ids = {256, 257, 258, 260, 261}
        native = Tokenizer(
            models.WordLevel(
                {BYTE_TO_CARRIER[value]: value for value in range(256)},
                unk_token=None,
            )
        )
        native.decoder = decoders.ByteLevel()
        native.add_tokens(
            [
                AddedToken(text, normalized=False, special=256 + i in cls.special_ids)
                for i, text in enumerate(cls.markers)
            ]
        )
        cls.original = SimpleNamespace(_tokenizer=native)
        original_bytes = {value: bytes([value]) for value in range(256)} | {
            256 + index: marker.encode() for index, marker in enumerate(cls.markers)
        }
        raw_by_id = {tid: cls.pi.apply(raw) for tid, raw in original_bytes.items()}
        profile = "2b25798b-5a7a-4bd5-96fa-25eb6d1b89a4"
        runtime = SimpleNamespace(
            profile_id=profile,
            artifact_digest="a" * 64,
            permutation_commitment=cls.pi.commitment(profile),
            vocab_bytes=raw_by_id,
            real_token_count=len(raw_by_id),
            model_vocab_size=len(raw_by_id) + 1,
            added_ids=set(range(256, 256 + len(cls.markers))),
            special_ids=cls.special_ids,
            token_bytes=raw_by_id.__getitem__,
        )
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        path = Path(cls.temp.name) / "native_text.json"
        path.write_bytes(canonical_json(build_text_config(runtime, cls.pi)))
        cls.context = _load_context(SimpleNamespace(mixed=runtime), path)
        cls.runtime = runtime

    def request(self, *, skip, spaces, stop=(), include=False, minimum=0, prompt=()):
        return EngineCoreRequest(
            request_id="unicode-added",
            external_req_id="unicode-added",
            prompt_token_ids=list(prompt),
            mm_features=None,
            sampling_params=SamplingParams(
                temperature=0,
                max_tokens=50,
                skip_special_tokens=skip,
                spaces_between_special_tokens=spaces,
                stop=list(stop),
                include_stop_str_in_output=include,
                min_tokens=minimum,
            ),
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )

    def compare(self, ids, *, width=1, **kwargs):
        request = self.request(**kwargs)
        mixed_request = copy.copy(request)
        mixed_request.sampling_params = copy.copy(request.sampling_params)
        mixed_request.sampling_params.stop = [
            bytes_to_carrier(self.pi.apply(text.encode()))
            for text in request.sampling_params.stop
        ]
        original = FastIncrementalDetokenizer(self.original, request)
        mixed = _MixedTextDetokenizer(self.context, mixed_request)
        native_text = restored = ""
        for start in range(0, len(ids), width):
            chunk = ids[start : start + width]
            a_stop = original.update(chunk, False)
            b_stop = mixed.update(chunk, False)
            if b_stop is not None:
                b_stop = self.pi.restore(carrier_to_bytes(b_stop)).decode()
            self.assertEqual(b_stop, a_stop)
            finished = start + width >= len(ids) or a_stop is not None
            native_text += original.get_next_output_text(finished, True)
            restored += self.pi.restore(
                carrier_to_bytes(mixed.get_next_output_text(finished, True))
            ).decode()
            self.assertEqual(restored, native_text)
            self.assertEqual(mixed.output_token_ids, original.output_token_ids)
            self.assertEqual(
                self.pi.restore(
                    carrier_to_bytes(mixed.get_next_output_text(finished, False))
                ).decode(),
                original.get_next_output_text(finished, False),
            )
            if a_stop is not None:
                break
        return native_text, original.output_token_ids

    def test_bytelevel_carriers_and_visible_added_cache_are_distinct(self):
        backend = self.context.tokenizer._tokenizer
        for tid in self.runtime.added_ids:
            raw = self.runtime.token_bytes(tid).translate(self.context.sigma)
            self.assertEqual(backend.added_token_ids[tid], raw.decode())
            self.assertEqual(
                backend.id_to_token(tid),
                "".join(BYTE_TO_CARRIER[value] for value in raw),
            )
        self.assertNotEqual(backend.id_to_token(256), backend.added_token_ids[256])

    def test_consecutive_markers_and_normal_boundaries_all_native_options(self):
        samples = [
            [256, 257, 259, 258, 260, 261, 262],
            list("中文".encode()) + [256, 257] + list("é 😀".encode()),
            [256, ord("x"), 257, 259, ord(" "), 258],
            [0xE4, 0xB8, 256, 257, ord("z")],
            [256, 257] + list(b"tail\xe4\xb8"),
        ]
        for skip in (False, True):
            for spaces in (False, True):
                for ids in samples:
                    for prompt in ([], [256, 257], [0xE4, 0xB8]):
                        for width in (1, 3, len(ids)):
                            with self.subTest(
                                skip=skip,
                                spaces=spaces,
                                ids=ids[:5],
                                prompt=prompt,
                                width=width,
                            ):
                                self.compare(
                                    ids,
                                    width=width,
                                    skip=skip,
                                    spaces=spaces,
                                    prompt=prompt,
                                )

    def test_unicode_stop_inside_and_across_added_tokens_preserves_selected_ids(self):
        ids = [ord("x"), 256, 257, 259, 258, ord("z")]
        for skip in (False, True):
            for spaces in (False, True):
                for stops in (["User"], ["｜><｜"], ["｜DSML｜"], ["z"]):
                    for include in (False, True):
                        for minimum in (0, 3):
                            for width in (1, 3, len(ids)):
                                with self.subTest(
                                    skip=skip,
                                    spaces=spaces,
                                    stops=stops,
                                    include=include,
                                    minimum=minimum,
                                    width=width,
                                ):
                                    self.compare(
                                        ids,
                                        width=width,
                                        skip=skip,
                                        spaces=spaces,
                                        stop=stops,
                                        include=include,
                                        minimum=minimum,
                                    )

    def test_unassigned_padding_id_remains_rejected(self):
        request = self.request(skip=False, spaces=False)
        mixed = _MixedTextDetokenizer(self.context, request)
        with self.assertRaisesRegex(ValueError, "unassigned token ID"):
            mixed.update([self.runtime.model_vocab_size - 1], False)


if __name__ == "__main__":
    unittest.main()

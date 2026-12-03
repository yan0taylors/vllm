"""Repeated request modes never repeat the native tokenizer/parser export."""

from __future__ import annotations

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import test_scheme31_native_reasoning as fixtures

from mixed_tokenizer.scheme31_native_reasoning import NativeControlError
from mixed_tokenizer.scheme31_reasoning_publisher import TrustedNativeReasoningPublisher


class ReasoningPublisherTests(unittest.TestCase):
    def setUp(self):
        _, _, self.context, self.runtime, self.tokenizer = (
            fixtures.NativeReasoningTests().build("qwen3")
        )
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def test_concurrent_same_mode_build_once_and_new_mode_builds_again(self):
        publisher = TrustedNativeReasoningPublisher(
            self.runtime, self.tokenizer, "qwen3", self.temp.name
        )
        mode = {"chat_template_kwargs": {"enable_thinking": True}}
        with ThreadPoolExecutor(max_workers=4) as executor:
            ids = list(
                executor.map(lambda _: publisher(self.tokenizer, mode), range(20))
            )
        self.assertEqual(len(set(ids)), 1)
        self.assertEqual(
            publisher.cache_info(),
            {"size": 1, "capacity": 32, "builds": 1, "hits": 19, "evictions": 0},
        )
        second = publisher(
            self.tokenizer, {"chat_template_kwargs": {"enable_thinking": False}}
        )
        self.assertNotEqual(second, ids[0])
        self.assertEqual(publisher.cache_info()["builds"], 2)

    def test_bounded_eviction_rebuild_and_tokenizer_binding(self):
        publisher = TrustedNativeReasoningPublisher(
            self.runtime, self.tokenizer, "qwen3", self.temp.name, capacity=1
        )
        first_mode = {"chat_template_kwargs": {"enable_thinking": True}}
        first = publisher(self.tokenizer, first_mode)
        publisher(self.tokenizer, {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(publisher(self.tokenizer, first_mode), first)
        self.assertEqual(publisher.cache_info()["evictions"], 2)
        self.assertEqual(publisher.cache_info()["size"], 1)
        with self.assertRaisesRegex(NativeControlError, "BINDING_CHANGED"):
            publisher(object(), first_mode)
        self.runtime.profile_id = "changed"
        with self.assertRaisesRegex(NativeControlError, "BINDING_CHANGED"):
            publisher(self.tokenizer, first_mode)

    def test_failed_export_never_caches_and_text_dispatch_reuses_once(self):
        publisher = TrustedNativeReasoningPublisher(
            self.runtime, self.tokenizer, "qwen3", self.temp.name
        )
        with patch(
            "mixed_tokenizer.scheme31_reasoning_publisher.build_native_reasoning_context",
            side_effect=NativeControlError("INVALID_MODE"),
        ) as build:
            for _ in range(2):
                with self.assertRaisesRegex(NativeControlError, "INVALID_MODE"):
                    publisher(self.tokenizer, {})
            self.assertEqual(build.call_count, 2)
        self.assertEqual(publisher.cache_info()["size"], 0)
        publisher = TrustedNativeReasoningPublisher(
            self.runtime, self.tokenizer, "hf", self.temp.name, permutation=object()
        )
        with patch(
            "mixed_tokenizer.scheme31_text_reasoning.build_text_reasoning_context",
            return_value=self.context,
        ) as build:
            a = publisher(self.tokenizer, {})
            self.assertEqual(a, publisher(self.tokenizer, {}))
            self.assertEqual(build.call_count, 1)
        with self.assertRaisesRegex(NativeControlError, "MAPPING_REQUIRED"):
            TrustedNativeReasoningPublisher(
                self.runtime, self.tokenizer, "hf", self.temp.name
            )


if __name__ == "__main__":
    unittest.main()

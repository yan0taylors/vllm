"""Native text gate replay with the real Qwen ByteLevel vocabulary.

These are controller/decoder tests, not Muse/HF model-forward validation.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vllm.parser.chat_parsing.response_parser import ResponseParser
from vllm.parser.response_template import ResponseTemplateReasoningParser
from vllm.reasoning.muse_glimmer_reasoning_parser import MuseGlimmerReasoningParser

from paths import WORKSPACE

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json, digest_json
from mixed_tokenizer.scheme31_detokenizer import TEXT_CONFIG_ENV, build_text_config
from mixed_tokenizer.scheme31_native_reasoning import NativeControlError
from mixed_tokenizer.scheme31_protocol_regex import ProtocolRegexUnsupported
from mixed_tokenizer.scheme31_text_reasoning import (
    _compiler,
    build_text_reasoning_context,
    create_text_reasoner,
    validate_text_reasoning_context,
)
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


class TextReasoningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import transformers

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
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.config = Path(cls.temp.name) / "text.json"
        cls.config.write_bytes(canonical_json(build_text_config(cls.runtime, cls.pi)))

    def setUp(self):
        env = patch.dict(os.environ, {TEXT_CONFIG_ENV: str(self.config)})
        env.start()
        self.addCleanup(env.stop)

    def pair(self, name, kwargs=None):
        native = (
            MuseGlimmerReasoningParser
            if name == "muse_glimmer"
            else ResponseTemplateReasoningParser
        )
        reference = native(self.original, **(kwargs or {}))
        context = build_text_reasoning_context(
            self.runtime,
            self.original,
            name,
            self.pi,
            parser_kwargs=kwargs,
        )
        actual = create_text_reasoner(self.facade, json.loads(json.dumps(context)))
        self.assertIsInstance(actual, native)
        for marker in ("reasoning_start_str", "reasoning_end_str"):
            original = getattr(reference, marker)
            mapped = getattr(actual, marker)
            if original is None:
                self.assertIsNone(mapped)
            else:
                self.assertEqual(
                    self.original.encode(original, add_special_tokens=False),
                    self.facade.encode(mapped, add_special_tokens=False),
                )
        return reference, actual, context

    def compare_prefixes(self, reference, actual, text):
        ids = self.original.encode(text, add_special_tokens=False)
        for length in range(len(ids) + 1):
            prefix = ids[:length]
            with self.subTest(prefix=length):
                self.assertEqual(
                    reference.is_reasoning_end(prefix), actual.is_reasoning_end(prefix)
                )
                for width in (0, 1, 3, length):
                    delta = prefix[-width:] if width else []
                    self.assertEqual(
                        reference.is_reasoning_end_streaming(prefix, delta),
                        actual.is_reasoning_end_streaming(prefix, delta),
                    )

    def test_muse_whitespace_chinese_tool_echo_and_last_turn(self):
        reference, actual, context = self.pair("muse_glimmer")
        for text in (
            "",
            "<|start|>assistant to=self<|message|>中文思考",
            "<|start|>assistant\u00a0to=self<|message|><atem:invoke x>只是引用<|eom|>",
            "<|start|>assistant to=self<|message|>中文<|eom|>"
            "to=grep<|message|><atem:function_calls>",
            "<|start|>assistant to=self<|message|>中文 "
            "to=grep<|message|><atem:invoke name=x>",
            "to=grep<|message|><atem:invoke name=x><|eot|>"
            "<|start|>assistant to=self<|message|>新回合",
            "<|start|>assistant to=user<|message|><atem:invoke x>",
            "<|start|>assistant to=grep\u2003<|message|><atem:invoke x>",
        ):
            self.compare_prefixes(reference, actual, text)
        self.assertNotIn("pattern", context["gate"]["regexes"]["channel"])
        self.assertEqual(actual.extract_content_ids([1, 2]), [])

    @staticmethod
    def literal_template():
        return {
            "start_anchor": "<|im_start|>assistant",
            "fields": {
                "thinking": {"open": "<think>", "close": ["</think>", "</think>end"]},
                "content": {},
                "tool_calls": {"open": "<tool>", "close": "</tool>", "content": "json"},
            },
        }

    def test_hf_literal_anchors_multi_id_starts_and_ends(self):
        kwargs = {"response_template": self.literal_template()}
        reference, actual, _ = self.pair("hf", kwargs)
        for text in (
            "<|im_start|>assistant<think>中文</think>答案",
            "<|im_start|>assistant<think>中文</think>end答案",
            "<|im_start|>assistant<tool>{bad}</tool><think>后续",
            "<|im_start|>assistant<think>未结束",
            "<|im_start|>assistant<think>旧</think><|im_start|>assistant<think>新",
        ):
            self.compare_prefixes(reference, actual, text)

    def test_hf_regex_anchors_unicode_properties_and_whitespace(self):
        template = {
            "start_anchor_pattern": r"assistant\s*:",
            "fields": {
                "thinking": {
                    "open_pattern": r"思考\p{Zs}*\[",
                    "close_pattern": r"\]\s*结束",
                },
                "content": {},
            },
        }
        reference, actual, _ = self.pair("hf", {"response_template": template})
        for text in (
            "assistant\u2003:思考\u00a0[中文]\u0085结束结果",
            "assistant:思考[中文",
            "assistant:答案",
        ):
            self.compare_prefixes(reference, actual, text)

    def test_hf_repeated_thinking_and_disabled_mode(self):
        template = self.literal_template()
        template["fields"]["thinking"]["repeats"] = True
        reference, actual, _ = self.pair("hf", {"response_template": template})
        self.compare_prefixes(
            reference,
            actual,
            "<|im_start|>assistant<think>a</think><think>b</think>正文",
        )
        reference, actual, _ = self.pair(
            "hf",
            {
                "response_template": self.literal_template(),
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        self.compare_prefixes(reference, actual, "<|im_start|>assistant正文")

    def test_invalid_tool_body_changes_close_kind_but_not_gate(self):
        reference, actual, _ = self.pair(
            "hf", {"response_template": self.literal_template()}
        )
        text = "<|im_start|>assistant<tool>{bad}</tool>x"
        native = ResponseParser(reference.response_template, prefix=text)
        self.assertTrue(
            any(event["type"] == "region_malformed" for event in native.initial_events)
        )
        ids = self.original.encode(text, add_special_tokens=False)
        mixed = ResponseParser(
            actual.response_template, prefix=actual.model_tokenizer.decode(ids)
        )
        self.assertTrue(
            any(event["type"] == "region_close" for event in mixed.initial_events)
        )
        self.compare_prefixes(reference, actual, text)

    def test_output_parsing_remains_trusted_and_binding_rejects(self):
        _, actual, context = self.pair("muse_glimmer")
        with self.assertRaises(NotImplementedError):
            actual.extract_reasoning("text", None)
        changed = copy.deepcopy(context)
        changed["profile_id"] = "wrong"
        changed["context_id"] = digest_json(
            {k: v for k, v in changed.items() if k != "context_id"}
        )
        with self.assertRaises(NativeControlError):
            create_text_reasoner(self.facade, changed)
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(NativeControlError):
                create_text_reasoner(self.facade, context)

    def test_native_decode_partial_bytes_and_nested_metadata_rejects(self):
        _, actual, context = self.pair("muse_glimmer")
        byte_ids = {
            self.pi.restore(raw)[0]: tid
            for tid, raw in self.runtime.vocab_bytes.items()
            if len(raw) == 1
        }
        sequences = [[1624], [byte_ids[0xFF]], [byte_ids[b] for b in b"\xed\xa0\x80"]]
        for ids in sequences:
            source = self.original.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            self.assertEqual(
                _compiler(self.pi.table).map_text(source),
                actual.model_tokenizer.decode(ids),
            )
        for bad_gate in (None, {}, {"regexes": None, "literals": {}}):
            changed = copy.deepcopy(context)
            changed["gate"] = bad_gate
            changed["context_id"] = digest_json(
                {k: v for k, v in changed.items() if k != "context_id"}
            )
            with self.assertRaises(NativeControlError):
                validate_text_reasoning_context(changed, self.runtime)

    def test_hf_unproved_regex_and_non_bytelevel_fail_closed(self):
        template = self.literal_template()
        template["fields"]["thinking"] = {"open_pattern": "(?i)think", "close": "end"}
        with self.assertRaises(ProtocolRegexUnsupported):
            build_text_reasoning_context(
                self.runtime,
                self.original,
                "hf",
                self.pi,
                parser_kwargs={"response_template": template},
            )
        with self.assertRaises(NativeControlError):
            build_text_reasoning_context(
                self.runtime, object(), "muse_glimmer", self.pi
            )


if __name__ == "__main__":
    unittest.main()

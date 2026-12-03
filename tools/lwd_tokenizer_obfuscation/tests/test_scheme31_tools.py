"""Native tool request semantics and real XML A/B product admission."""

from __future__ import annotations

import copy
import json
import unittest
from types import SimpleNamespace

import numpy as np
import xgrammar as xgr
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_certificate import build_raw_tokenizer_info
from mixed_tokenizer.scheme31_profiles import EXTENDED_POLICY, groups_for_policy
from mixed_tokenizer.scheme31_registration import ConstraintRegistrar
from mixed_tokenizer.scheme31_schema import UnsupportedConstraint, rewrite_constraint
from mixed_tokenizer.scheme31_tools import adjust_tool_request


class ToolsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        table = bytearray(range(256))
        for group in groups_for_policy(EXTENDED_POLICY):
            for left, right in zip(group, group[1:] + group[:1], strict=True):
                table[left] = right
        cls.old_mapping = BytePermutation(bytes(table))
        table[60], table[62] = 60, 62
        cls.mapping = BytePermutation(bytes(table))
        cls.markers = {
            "<think>": 256,
            "</think>": 257,
            "<tool_call>": 258,
            "</tool_call>": 259,
            "<|im_start|>": 260,
            "<|im_end|>": 261,
        }
        words = (
            [bytes([i]) for i in range(256)]
            + [s.encode() for s in cls.markers]
            + [b"<eos>"]
        )
        cls.original = SimpleNamespace(get_vocab=lambda: dict(cls.markers))
        profile = "12940131-c727-44e1-8957-2c327331579f"
        cls.runtime = SimpleNamespace(
            profile_id=profile,
            artifact_digest="d" * 64,
            permutation_commitment=cls.mapping.commitment(profile),
            model_vocab_size=len(words),
            vocab_bytes={i: cls.mapping.apply(word) for i, word in enumerate(words)},
            control_ids={"tokenizer_eos": [262], "generation_eos": [262]},
        )
        cls.registrar = ConstraintRegistrar(
            cls.runtime,
            cls.mapping,
            build_raw_tokenizer_info(
                words, vocab_size=len(words), stop_token_ids=[262]
            ),
            policy=EXTENDED_POLICY,
        )

    def request(self, choice="required", *, strict=True, parallel=True, **kwargs):
        function = {
            "name": "grep",
            "description": "Search code",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "enum": ["bug", "fix"]}},
                "required": ["query"],
                "additionalProperties": False,
            },
        }
        if strict is not None:
            function["strict"] = strict
        return ChatCompletionRequest(
            model="mixed-tiny",
            messages=[{"role": "user", "content": "Find bug"}],
            tools=[{"type": "function", "function": function}],
            tool_choice=choice,
            parallel_tool_calls=parallel,
            chat_template_kwargs={"enable_thinking": False},
            **kwargs,
        )

    @staticmethod
    def tag(request):
        return json.loads(request.structured_outputs.structural_tag)

    def token_ids(self, output):
        # Added-token events and ordinary bytes cover both control-ID dispatch
        # and text spans without relying on a mock matcher or snapshot oracle.
        ids = []
        while output:
            found = next(
                (marker for marker in self.markers if output.startswith(marker)), None
            )
            if found is not None:
                ids.append(self.markers[found])
                output = output[len(found) :]
            else:
                ids.extend(output[0].encode())
                output = output[1:]
        return ids

    def test_actual_native_auto_required_named_products_and_every_witness_mask(self):
        output = (
            "<tool_call>\n<function=grep>\n"
            "<parameter=query>bug</parameter>\n</function>\n</tool_call>"
        )
        for choice in (
            "auto",
            "required",
            {"type": "function", "function": {"name": "grep"}},
        ):
            with self.subTest(choice=choice):
                adjusted, _ = adjust_tool_request(self.request(choice), self.original)
                original = self.tag(adjusted)
                admitted = self.registrar.register("structural_tag", original)
                self.assertEqual(
                    admitted.registry_entry["certificate"]["status"],
                    "COMPILED_PRODUCT_MATCH",
                )
                self.assertFalse(
                    admitted.registry_entry["certificate"]["runtime_proof"]
                )
                left = xgr.GrammarMatcher(admitted.reference_compiled)
                right = xgr.GrammarMatcher(admitted.mixed_compiled)
                for token_id in self.token_ids(output) + [262]:
                    mask_a, mask_b = (
                        xgr.allocate_token_bitmask(1, 263) for _ in range(2)
                    )
                    left.fill_next_token_bitmask(mask_a)
                    right.fill_next_token_bitmask(mask_b)
                    np.testing.assert_array_equal(mask_a.numpy(), mask_b.numpy())
                    self.assertTrue(
                        int(mask_a[0, token_id // 32]) & (1 << (token_id % 32))
                    )
                    self.assertTrue(left.accept_token(token_id))
                    self.assertTrue(right.accept_token(token_id))
                self.assertTrue(left.is_terminated())
                self.assertTrue(right.is_terminated())
                for invalid in (
                    output.replace("=grep>", "=wrong>"),
                    output.replace(">bug<", ">bad<"),
                ):
                    self.assertFalse(
                        xgr.GrammarMatcher(admitted.reference_compiled).accept_string(
                            invalid
                        )
                    )
                    self.assertFalse(
                        xgr.GrammarMatcher(admitted.mixed_compiled).accept_string(
                            self.mapping.apply(invalid.encode())
                        )
                    )

    def test_native_auto_strict_policy_is_explicit_and_none_has_no_tools_schema(self):
        request = self.request("auto", strict=None)
        before = request.model_dump()
        unchanged, _ = adjust_tool_request(
            request, self.original, tool_strict_level="auto"
        )
        self.assertIsNone(unchanged.extract_structured_outputs())
        constrained, _ = adjust_tool_request(
            request, self.original, tool_strict_level="parameter"
        )
        self.assertIsNotNone(constrained.structured_outputs.structural_tag)
        self.assertEqual(request.model_dump(), before)
        no_tools, _ = adjust_tool_request(self.request("none"), self.original)
        self.assertIsNone(no_tools.extract_structured_outputs())
        self.assertTrue(no_tools.skip_special_tokens)
        with_reasoner, _ = adjust_tool_request(
            self.request("none"), self.original, reasoning_parser="qwen3"
        )
        self.assertFalse(with_reasoner.skip_special_tokens)

    def test_xml_unbounded_chinese_string_integer_and_nested_json_arguments(self):
        request = self.request()
        request.tools[0].function.parameters = {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 3},
                "options": {
                    "type": "object",
                    "properties": {"case_sensitive": {"type": "boolean"}},
                    "required": ["case_sensitive"],
                    "additionalProperties": False,
                },
            },
            "required": ["query", "limit", "options"],
            "additionalProperties": False,
        }
        adjusted, _ = adjust_tool_request(request, self.original)
        admitted = self.registrar.register("structural_tag", self.tag(adjusted))
        output = (
            "<tool_call>\n<function=grep>\n"
            "<parameter=query>修复 bug</parameter>\n"
            "<parameter=limit>2</parameter>\n"
            '<parameter=options>{"case_sensitive":true}</parameter>\n'
            "</function>\n</tool_call>"
        )
        for compiled, text in (
            (admitted.reference_compiled, output),
            (admitted.mixed_compiled, self.mapping.apply(output.encode())),
        ):
            matcher = xgr.GrammarMatcher(compiled)
            self.assertTrue(matcher.accept_string(text))
            self.assertTrue(matcher.is_completed())
        left = xgr.GrammarMatcher(admitted.reference_compiled)
        right = xgr.GrammarMatcher(admitted.mixed_compiled)
        for token_id in self.token_ids(output) + [262]:
            masks = [xgr.allocate_token_bitmask(1, 263) for _ in range(2)]
            left.fill_next_token_bitmask(masks[0])
            right.fill_next_token_bitmask(masks[1])
            np.testing.assert_array_equal(masks[0].numpy(), masks[1].numpy())
            self.assertTrue(int(masks[0][0, token_id // 32]) & (1 << (token_id % 32)))
            self.assertTrue(left.accept_token(token_id))
            self.assertTrue(right.accept_token(token_id))

    def test_parallel_false_and_auto_output_schema_keep_native_precedence(self):
        adjusted, _ = adjust_tool_request(self.request(parallel=False), self.original)
        self.assertTrue(self.tag(adjusted)["format"]["stop_after_first"])
        self.assertTrue(self.tag(adjusted)["format"]["at_least_one"])
        adjusted, _ = adjust_tool_request(
            self.request("auto", structured_outputs={"json": {"type": "boolean"}}),
            self.original,
        )
        self.assertEqual(self.tag(adjusted)["format"]["type"], "or")
        admitted = self.registrar.register("structural_tag", self.tag(adjusted))
        self.assertEqual(
            admitted.registry_entry["certificate"]["status"], "COMPILED_PRODUCT_MATCH"
        )

    def test_134_xml_wrapper_mismatch_rejected_before_native_product_checks(self):
        adjusted, _ = adjust_tool_request(self.request(), self.original)
        with self.assertRaisesRegex(UnsupportedConstraint, "fixed native XML wrapper"):
            rewrite_constraint(
                "structural_tag",
                self.tag(adjusted),
                self.old_mapping,
                policy=EXTENDED_POLICY,
            )

    def test_text_exclusions_bounds_and_end_alternatives_are_not_dropped(self):
        original = {
            "type": "structural_tag",
            "format": {
                "type": "tag",
                "begin": "go:",
                "content": {
                    "type": "any_text",
                    "excludes": ["bug"],
                    "max_chars": 4,
                    "max_tokens": None,
                },
                "end": ["end", "stop"],
            },
        }
        mixed = rewrite_constraint(
            "structural_tag", original, self.mapping, policy=EXTENDED_POLICY
        )
        self.assertEqual(
            mixed["format"]["end"],
            [self.mapping.apply(value.encode()).decode() for value in ["end", "stop"]],
        )
        self.assertEqual(mixed["format"]["content"]["max_chars"], 4)
        self.assertEqual(
            mixed["format"]["content"]["excludes"],
            [self.mapping.apply(b"bug").decode()],
        )
        for key, value in (("max_chars", True), ("max_tokens", -1), ("unknown", 1)):
            invalid = copy.deepcopy(original)
            invalid["format"]["content"][key] = value
            with self.subTest(key=key), self.assertRaises(UnsupportedConstraint):
                rewrite_constraint(
                    "structural_tag", invalid, self.mapping, policy=EXTENDED_POLICY
                )

    def test_original_parser_restores_xml_function_and_arguments(self):
        adjusted, parser = adjust_tool_request(
            self.request(), self.original, reasoning_parser="qwen3"
        )
        reasoning, content, calls = parser.parse(
            "<tool_call>\n<function=grep>\n<parameter=query>bug</parameter>\n</function>\n</tool_call>",
            adjusted,
            enable_auto_tools=True,
        )
        self.assertIsNone(reasoning)
        self.assertFalse(content)
        self.assertEqual(calls[0].name, "grep")
        self.assertEqual(json.loads(calls[0].arguments), {"query": "bug"})

    def test_unknown_xml_style_and_mixed_frontend_reject(self):
        original = {
            "type": "structural_tag",
            "format": {
                "type": "json_schema",
                "json_schema": {},
                "style": "minimax_xml",
            },
        }
        with self.assertRaises(UnsupportedConstraint):
            rewrite_constraint(
                "structural_tag", original, self.mapping, policy=EXTENDED_POLICY
            )
        with self.assertRaises(ValueError):
            adjust_tool_request(self.request(), SimpleNamespace(mixed=self.runtime))


if __name__ == "__main__":
    unittest.main()

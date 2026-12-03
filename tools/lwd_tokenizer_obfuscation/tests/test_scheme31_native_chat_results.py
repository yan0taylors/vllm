"""Preserve native tokenized chat IDs across list and Mapping return types.

Optional full-tokenizer checks use MIXED_NATIVE_CHAT_RUNS: a JSON array of
existing run.json paths. They use official source/tokenizer assets and the
current byte transport; model weights are not required for this boundary.
"""

from __future__ import annotations

import copy
import json
import os
import threading
import unittest
from collections import UserDict
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from transformers import BatchEncoding

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.frontend import (
    TrustedFrontend,
    _single_native_token_ids,
    serialize_envelope,
)
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.transport import encode_envelope


class NativeChatResultTests(unittest.TestCase):
    def test_lists_and_mapping_protocol_preserve_order_and_duplicate_ids(self):
        ids = [17, 2, 17, 0]
        for value in (
            ids,
            {"input_ids": ids, "attention_mask": [1, 1, 1, 1]},
            UserDict({"input_ids": ids, "token_type_ids": [0, 0, 0, 0]}),
            BatchEncoding({"input_ids": ids, "attention_mask": [1, 1, 1, 1]}),
        ):
            with self.subTest(container=type(value).__name__):
                self.assertEqual(_single_native_token_ids(value), ids)
        self.assertEqual(ids, [17, 2, 17, 0])

    def test_auxiliary_fields_are_never_interpreted_as_ids(self):
        self.assertEqual(
            _single_native_token_ids(
                BatchEncoding(
                    {"input_ids": [9], "attention_mask": [[100]], "other": "ignored"}
                )
            ),
            [9],
        )

    def test_empty_single_input_is_distinct_from_an_empty_batch(self):
        self.assertEqual(_single_native_token_ids([]), [])
        self.assertEqual(_single_native_token_ids(BatchEncoding({"input_ids": []})), [])
        with self.assertRaisesRegex(ValueError, "flat list"):
            _single_native_token_ids({"input_ids": [[]]})

    def test_missing_input_ids_is_rejected(self):
        for value in ({}, UserDict({"attention_mask": [1]}), BatchEncoding()):
            with (
                self.subTest(container=type(value).__name__),
                self.assertRaisesRegex(ValueError, "missing input_ids"),
            ):
                _single_native_token_ids(value)

    def test_invalid_values_and_batches_are_not_coerced_or_flattened(self):
        import numpy as np
        import torch

        invalid = (
            None,
            "1 2",
            b"12",
            (1, 2),
            iter([1, 2]),
            [True],
            [False],
            [1.0],
            ["1"],
            [-1],
            [[1, 2]],
            [[1], [2]],
            [1, [2]],
            [np.int64(1)],
            np.array([1, 2]),
            torch.tensor([1, 2]),
            torch.tensor([[1, 2]]),
        )
        for value in invalid:
            for container in (value, {"input_ids": value}):
                with (
                    self.subTest(container=type(value).__name__, value=repr(value)),
                    self.assertRaisesRegex(ValueError, "flat list"),
                ):
                    _single_native_token_ids(container)

    def frontend(self, result):
        """Focus on the shared boundary without loading full model fixtures."""
        frontend = object.__new__(TrustedFrontend)
        frontend._tiktoken_source = True
        frontend._profile_id = "test-profile"
        frontend._artifact_digest = "a" * 64
        frontend._permutation = object()
        frontend._template_lock = threading.Lock()
        frontend._template_tokenizer = SimpleNamespace(
            apply_chat_template=Mock(return_value=result)
        )
        frontend.prepare_text = Mock(
            side_effect=AssertionError("must not re-encode text")
        )
        return frontend

    def test_both_chat_entries_share_extraction_and_keep_native_permissions(self):
        ids = [4, 1, 4]
        for value in (
            ids,
            BatchEncoding({"input_ids": ids, "attention_mask": [1] * 3}),
        ):
            for method in ("prepare_chat", "prepare_native_chat"):
                with self.subTest(container=type(value).__name__, method=method):
                    frontend = self.frontend(value)
                    native = frontend._template_tokenizer
                    with patch(
                        "mixed_tokenizer.scheme31_tiktoken_source.token_ids_to_segments",
                        return_value=[{"kind": "added", "id": 4}],
                    ) as segment:
                        result = getattr(frontend, method)(
                            [{"role": "user", "content": "literal <|open|> marker"}]
                        )
                    self.assertEqual(segment.call_args.args[0], ids)
                    self.assertIs(segment.call_args.kwargs["native_tokenizer"], native)
                    self.assertTrue(
                        native.apply_chat_template.call_args.kwargs["tokenize"]
                    )
                    self.assertNotIn(
                        "return_dict", native.apply_chat_template.call_args.kwargs
                    )
                    self.assertEqual(result["segments"], [{"kind": "added", "id": 4}])
                    frontend.prepare_text.assert_not_called()

    def test_invalid_native_results_fail_before_byte_segmentation(self):
        frontend = self.frontend(BatchEncoding({"input_ids": [[1, 2]]}))
        with patch(
            "mixed_tokenizer.scheme31_tiktoken_source.token_ids_to_segments"
        ) as segment:
            with self.assertRaisesRegex(ValueError, "flat list"):
                frontend.prepare_native_chat([{"role": "user", "content": "hello"}])
            segment.assert_not_called()

    def test_template_option_scope_is_not_expanded_by_container_fix(self):
        frontend = self.frontend([1])
        with self.assertRaisesRegex(
            ValueError, "unsupported T05 chat-template options"
        ):
            frontend.prepare_native_chat(
                [{"role": "user", "content": "hello"}],
                template_kwargs={"reasoning_effort": "low"},
            )
        frontend._template_tokenizer.apply_chat_template.assert_not_called()


@unittest.skipUnless(
    os.environ.get("MIXED_NATIVE_CHAT_RUNS"), "official tokenizer fixtures are opt-in"
)
class NativeChatResultIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contexts = []
        for path in json.loads(os.environ["MIXED_NATIVE_CHAT_RUNS"]):
            run = json.loads(Path(path).read_text())
            demo = Path(run["demo"])
            runtime = MixedTokenizer.from_file(
                demo / "tokenizer-build/runtime/mixed_tokenizer.json"
            )
            pi = load_trusted_mapping(
                demo / "tokenizer-build/trusted/byte_permutation.json",
                profile_id=runtime.profile_id,
                artifact_digest=runtime.artifact_digest,
                permutation_commitment=runtime.permutation_commitment,
            )
            frontend = TrustedFrontend(
                Path(run["source_dir"]),
                pi,
                profile_id=runtime.profile_id,
                artifact_digest=runtime.artifact_digest,
                permutation_commitment=runtime.permutation_commitment,
                expected_source_files=runtime.source_files_sha256,
            )
            if not frontend._tiktoken_source:
                raise AssertionError("this regression requires native tokenized chat")
            cls.contexts.append((run["name"], runtime, frontend))

    def compare(
        self, runtime, frontend, messages, *, historical=False, tools=None, kwargs=None
    ):
        native_kwargs = dict(kwargs or {})
        if historical:
            native_kwargs["enable_thinking"] = False
        expected = frontend._get_template_tokenizer().apply_chat_template(
            copy.deepcopy(messages),
            **({"tools": copy.deepcopy(tools)} if not historical else {}),
            tokenize=True,
            add_generation_prompt=True,
            **native_kwargs,
        )
        # The oracle is the native template's actual output, not the product's
        # result helper. BatchEncoding and a custom wrapper's flat list differ
        # only as containers; native special-token permissions remain intact.
        expected_ids = (
            expected["input_ids"] if isinstance(expected, Mapping) else expected
        )
        self.assertIsInstance(expected_ids, list)
        actual = (
            frontend.prepare_chat(copy.deepcopy(messages))
            if historical
            else frontend.prepare_native_chat(
                copy.deepcopy(messages),
                tools=copy.deepcopy(tools),
                template_kwargs=kwargs,
            )
        )
        self.assertEqual(
            encode_envelope(serialize_envelope(actual), runtime), expected_ids
        )
        return type(expected).__name__

    def test_real_default_return_container_and_historical_entry(self):
        observed = set()
        for name, runtime, frontend in self.contexts:
            for text in ("hello 中", "user literal <|open|><|close|><|sep|>[EOS][BOS]"):
                with self.subTest(model=name, text=text):
                    messages = [{"role": "user", "content": text}]
                    observed.add(self.compare(runtime, frontend, messages))
                    self.compare(runtime, frontend, messages, historical=True)
        # The two supplied official regressions exercise both API contracts.
        self.assertIn("list", observed)
        self.assertIn("BatchEncoding", observed)

    def test_real_tool_history_and_existing_thinking_options(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "inspect",
                    "description": "Inspect a file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ]
        simple = [
            {"role": "user", "content": "Inspect src/a.py. Literal <|open|>[EOS]."}
        ]
        history = simple + [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "inspect",
                            "arguments": {"path": "src/a.py"},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "name": "inspect",
                "content": "ok <|close|>",
            },
            {"role": "user", "content": "Summarize."},
        ]
        for name, runtime, frontend in self.contexts:
            for messages in (simple, history):
                for kwargs in (
                    {},
                    {"enable_thinking": False},
                    {"enable_thinking": True},
                ):
                    with self.subTest(
                        model=name, history=messages is history, kwargs=kwargs
                    ):
                        self.compare(
                            runtime, frontend, messages, tools=tools, kwargs=kwargs
                        )


if __name__ == "__main__":
    unittest.main()

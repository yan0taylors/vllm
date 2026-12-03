"""Edge chat ingress boundaries: rendering, stop conversion, text restoration.

The trusted frontend and the native text view are replaced with in-memory
stubs so these tests check the edge contract alone: plaintext chats become
envelope prompts, plaintext stops become carrier stops, and carrier output
text is restored inside the edge process. Real end-to-end evidence continues
to come from the HTTP validation scripts against a running edge service.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mixed_tokenizer.frontend import INPUT_FORMAT, serialize_envelope
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.scheme31_backend_route import (
    BINDING_ENV,
    SOURCE_DIR_ENV,
    TRUSTED_ROOT_ENV,
)
from mixed_tokenizer.scheme31_edge_chat import (
    _EdgeRestoringDetokenizer,
    edge_chat_environment,
    edge_incremental_detokenizer,
    initialize_edge_chat,
    render_edge_chat,
    reset_edge_chat,
)
from mixed_tokenizer.transport import bytes_to_carrier

PROFILE = "0f1e2d3c-4b5a-4968-8a7b-6c5d4e3f2a1b"
DIGEST = "ab" * 32
ENVELOPE = {
    "format": INPUT_FORMAT,
    "profile_id": PROFILE,
    "artifact_sha256": DIGEST,
    "segments": [{"kind": "ordinary", "bytes_b64": "eA=="}],
}
MESSAGES = [
    {"role": "system", "content": "brief"},
    {"role": "user", "content": "你好"},
]


def _frontend(**overrides):
    frontend = SimpleNamespace(
        _tiktoken_source=False,
        render_native_chat=Mock(return_value="rendered prompt"),
        prepare_text=Mock(return_value=ENVELOPE),
        prepare_native_chat=Mock(return_value=ENVELOPE),
        prepare_chat_tokenizer=Mock(),
    )
    for key, value in overrides.items():
        setattr(frontend, key, value)
    return frontend


def _params(**overrides):
    params = SimpleNamespace(
        chat_template=None,
        return_assistant_tokens_mask=False,
        chat_template_kwargs={},
    )
    params.__dict__.update(overrides)
    return params


class EdgeEnvironmentTests(unittest.TestCase):
    """The edge triple gates every hook; half-configured edges fail loudly."""

    def setUp(self):
        reset_edge_chat()

    tearDown = setUp

    def test_no_environment_is_not_an_edge(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(edge_chat_environment())

    def test_manifest_only_keeps_the_centralized_service(self):
        with patch.dict(os.environ, {BINDING_ENV: "manifest.json"}, clear=True):
            self.assertIsNone(edge_chat_environment())

    def test_source_dir_only_keeps_the_test_runner(self):
        with patch.dict(os.environ, {SOURCE_DIR_ENV: "source"}, clear=True):
            self.assertIsNone(edge_chat_environment())

    def test_trusted_root_declares_edge_intent(self):
        for environment in (
            {BINDING_ENV: "manifest.json", TRUSTED_ROOT_ENV: "root"},
            {TRUSTED_ROOT_ENV: "root"},
            {TRUSTED_ROOT_ENV: "root", SOURCE_DIR_ENV: "source"},
        ):
            with (
                self.subTest(environment=sorted(environment)),
                patch.dict(os.environ, environment, clear=True),
                self.assertRaises(ValueError),
            ):
                edge_chat_environment()

    def test_complete_triple_is_returned(self):
        environment = {
            BINDING_ENV: "manifest.json",
            TRUSTED_ROOT_ENV: "root",
            SOURCE_DIR_ENV: "source",
        }
        with patch.dict(os.environ, environment, clear=True):
            self.assertEqual(
                edge_chat_environment(), ("manifest.json", "root", "source")
            )


class EdgeChatStateTests(unittest.TestCase):
    """One frontend per process lifecycle, prebuilt at session startup."""

    def setUp(self):
        reset_edge_chat()

    tearDown = setUp

    def test_frontend_is_built_once_with_bound_runtime_and_prewarmed(self):
        permutation = BytePermutation(bytes(range(256)))
        context = SimpleNamespace(
            runtime=SimpleNamespace(
                profile_id=PROFILE,
                artifact_digest=DIGEST,
                permutation_commitment=DIGEST,
                source_files_sha256=None,
            ),
            permutation=permutation,
        )
        environment = {
            BINDING_ENV: "manifest.json",
            TRUSTED_ROOT_ENV: "root",
            SOURCE_DIR_ENV: "source",
        }
        frontend = Mock()
        with (
            patch.dict(os.environ, environment, clear=True),
            patch(
                "mixed_tokenizer.scheme31_trusted_loader.load_trusted_runtime",
                return_value=context,
            ) as loader,
            patch(
                "mixed_tokenizer.frontend.TrustedFrontend", return_value=frontend
            ) as frontend_cls,
            patch(
                "mixed_tokenizer.scheme31_trusted_loader.validate_runtime_mapping"
            ) as validate,
        ):
            self.assertIs(initialize_edge_chat(), frontend)
            self.assertIs(initialize_edge_chat(), frontend)
        loader.assert_called_once_with("manifest.json", "root")
        validate.assert_called_once_with(context.runtime, permutation)
        frontend_cls.assert_called_once_with(
            Path("source"),
            permutation,
            profile_id=PROFILE,
            artifact_digest=DIGEST,
            permutation_commitment=DIGEST,
            expected_source_files=None,
        )
        frontend.prepare_chat_tokenizer.assert_called_once_with()

    def test_manifest_only_environment_returns_none_without_loading(self):
        with (
            patch.dict(os.environ, {BINDING_ENV: "manifest.json"}, clear=True),
            patch(
                "mixed_tokenizer.scheme31_trusted_loader.load_trusted_runtime"
            ) as loader,
        ):
            self.assertIsNone(initialize_edge_chat())
        loader.assert_not_called()


class RenderEdgeChatTests(unittest.TestCase):
    def setUp(self):
        reset_edge_chat()

    tearDown = setUp

    def test_non_edge_deployment_is_not_rendered(self):
        with patch(
            "mixed_tokenizer.scheme31_edge_chat.initialize_edge_chat",
            return_value=None,
        ):
            self.assertIsNone(render_edge_chat(MESSAGES, _params()))

    def test_plaintext_chat_becomes_envelope_prompt_with_original_messages(self):
        frontend = _frontend()
        with patch(
            "mixed_tokenizer.scheme31_edge_chat.initialize_edge_chat",
            return_value=frontend,
        ):
            conversation, prompt = render_edge_chat(MESSAGES, _params())
        frontend.render_native_chat.assert_called_once_with(
            MESSAGES, tools=None, template_kwargs=None
        )
        frontend.prepare_text.assert_called_once_with("rendered prompt")
        self.assertEqual(conversation, MESSAGES)
        self.assertIsNot(conversation, MESSAGES)
        self.assertEqual(set(prompt), {"prompt"})
        self.assertEqual(prompt["prompt"], serialize_envelope(ENVELOPE))
        self.assertTrue(prompt["prompt"].startswith(INPUT_FORMAT + ":"))

    def test_tools_and_template_options_reach_the_trusted_renderer(self):
        frontend = _frontend()
        tools = [{"type": "function", "function": {"name": "f"}}]
        params = _params(
            chat_template_kwargs={
                "tools": tools,
                "tokenize": False,
                "enable_thinking": True,
            }
        )
        with patch(
            "mixed_tokenizer.scheme31_edge_chat.initialize_edge_chat",
            return_value=frontend,
        ):
            render_edge_chat(MESSAGES, params)
        frontend.render_native_chat.assert_called_once_with(
            MESSAGES, tools=tools, template_kwargs={"enable_thinking": True}
        )

    def test_protocol_keys_riding_in_merged_kwargs_are_dropped(self):
        frontend = _frontend()
        params = _params(
            chat_template_kwargs={
                "add_generation_prompt": None,
                "continue_final_message": None,
                "documents": None,
                "reasoning_effort": None,
                "chat_template": None,
                "return_dict": False,
                "tokenize": False,
                "enable_thinking": True,
            }
        )
        with patch(
            "mixed_tokenizer.scheme31_edge_chat.initialize_edge_chat",
            return_value=frontend,
        ):
            render_edge_chat(MESSAGES, params)
        frontend.render_native_chat.assert_called_once_with(
            MESSAGES, tools=None, template_kwargs={"enable_thinking": True}
        )

    def test_unknown_template_options_are_forwarded_to_the_frontend(self):
        # The strict whitelist lives in TrustedFrontend.render_native_chat;
        # the ingress must forward unknown keys instead of silently dropping
        # them so the frontend rejects them with its own error.
        frontend = _frontend()
        params = _params(chat_template_kwargs={"custom_option": 1})
        with patch(
            "mixed_tokenizer.scheme31_edge_chat.initialize_edge_chat",
            return_value=frontend,
        ):
            render_edge_chat(MESSAGES, params)
        frontend.render_native_chat.assert_called_once_with(
            MESSAGES, tools=None, template_kwargs={"custom_option": 1}
        )

    def test_tiktoken_source_uses_the_native_tokenized_render(self):
        frontend = _frontend(_tiktoken_source=True)
        with patch(
            "mixed_tokenizer.scheme31_edge_chat.initialize_edge_chat",
            return_value=frontend,
        ):
            _, prompt = render_edge_chat(MESSAGES, _params())
        frontend.prepare_native_chat.assert_called_once_with(
            MESSAGES, tools=None, template_kwargs=None
        )
        frontend.render_native_chat.assert_not_called()
        frontend.prepare_text.assert_not_called()
        self.assertEqual(prompt["prompt"], serialize_envelope(ENVELOPE))

    def test_custom_templates_and_assistant_masks_are_rejected(self):
        for params in (
            _params(chat_template="{% for m in messages %}"),
            _params(return_assistant_tokens_mask=True),
        ):
            with (
                self.subTest(params=params.__dict__),
                patch(
                    "mixed_tokenizer.scheme31_edge_chat.initialize_edge_chat",
                    return_value=_frontend(),
                ),
                self.assertRaises(ValueError),
            ):
                render_edge_chat(MESSAGES, params)


class EdgeDetokenizerTests(unittest.TestCase):
    """Plaintext stops become carrier stops before the native text view."""

    def setUp(self):
        reset_edge_chat()
        self.permutation = BytePermutation(bytes(range(256)))
        self.state = SimpleNamespace(
            process_id=os.getpid(),
            manifest_path="manifest.json",
            frontend=Mock(),
            permutation=self.permutation,
        )

    tearDown = setUp

    def _detokenizer(self, request, context=SimpleNamespace()):
        with (
            patch(
                "mixed_tokenizer.scheme31_edge_chat._edge_chat_state",
                return_value=self.state,
            ),
            patch(
                "mixed_tokenizer.scheme31_detokenizer.prepare_output_context",
                return_value=context,
            ) as prepare,
            patch(
                "mixed_tokenizer.scheme31_detokenizer._MixedTextDetokenizer"
            ) as delegate_cls,
        ):
            result = edge_incremental_detokenizer(SimpleNamespace(), request)
            return result, prepare, delegate_cls

    def test_non_edge_deployment_keeps_the_carrier_path(self):
        with (
            patch(
                "mixed_tokenizer.scheme31_edge_chat._edge_chat_state",
                return_value=None,
            ),
            patch(
                "mixed_tokenizer.scheme31_detokenizer.prepare_output_context"
            ) as prepare,
        ):
            self.assertIsNone(
                edge_incremental_detokenizer(SimpleNamespace(), SimpleNamespace())
            )
        prepare.assert_not_called()

    def test_missing_text_configuration_is_an_error_not_a_fallback(self):
        request = SimpleNamespace(sampling_params=SimpleNamespace(stop=None))
        with (
            patch(
                "mixed_tokenizer.scheme31_edge_chat._edge_chat_state",
                return_value=self.state,
            ),
            patch(
                "mixed_tokenizer.scheme31_detokenizer.prepare_output_context",
                return_value=None,
            ),
            self.assertRaises(ValueError),
        ):
            edge_incremental_detokenizer(SimpleNamespace(), request)

    def test_plaintext_stop_is_replaced_by_its_carrier_spelling(self):
        carrier_stop = bytes_to_carrier(b"zz")
        request = SimpleNamespace(
            sampling_params=SimpleNamespace(stop=["END", carrier_stop])
        )
        result, _, delegate_cls = self._detokenizer(request)
        self.assertIsInstance(result, _EdgeRestoringDetokenizer)
        internal = delegate_cls.call_args.args[1]
        self.assertEqual(
            internal.sampling_params.stop,
            [bytes_to_carrier(b"END"), carrier_stop],
        )
        self.assertEqual(request.sampling_params.stop, ["END", carrier_stop])

    def test_string_and_absent_stops_follow_the_native_shapes(self):
        request = SimpleNamespace(sampling_params=SimpleNamespace(stop="END"))
        _, _, delegate_cls = self._detokenizer(request)
        self.assertEqual(
            delegate_cls.call_args.args[1].sampling_params.stop,
            [bytes_to_carrier(b"END")],
        )
        none_request = SimpleNamespace(sampling_params=SimpleNamespace(stop=None))
        _, _, delegate_cls = self._detokenizer(none_request)
        self.assertIs(delegate_cls.call_args.args[1], none_request)


class RestoringDetokenizerTests(unittest.TestCase):
    def setUp(self):
        self.permutation = BytePermutation(bytes(range(256)))

    def _wrapper(self, delegate):
        return _EdgeRestoringDetokenizer(delegate, self.permutation)

    def test_update_restores_a_matched_carrier_stop(self):
        delegate = SimpleNamespace(
            update=Mock(return_value=bytes_to_carrier(b"END")),
            get_next_output_text=Mock(),
        )
        wrapper = self._wrapper(delegate)
        self.assertEqual(wrapper.update([9], False), "END")
        delegate.update.assert_called_once_with([9], False)

    def test_update_passes_through_a_stop_free_delta(self):
        delegate = SimpleNamespace(
            update=Mock(return_value=None), get_next_output_text=Mock()
        )
        self.assertIsNone(self._wrapper(delegate).update([7], False))

    def test_delta_stream_restores_text_incrementally(self):
        chunks = [bytes_to_carrier(b"he"), bytes_to_carrier(b"llo"), ""]
        delegate = SimpleNamespace(
            update=Mock(return_value=None),
            get_next_output_text=Mock(side_effect=chunks),
            output_token_ids=[5, 6],
            num_output_tokens=Mock(return_value=2),
        )
        wrapper = self._wrapper(delegate)
        self.assertEqual(wrapper.get_next_output_text(False, True), "he")
        self.assertEqual(wrapper.get_next_output_text(False, True), "llo")
        self.assertEqual(wrapper.get_next_output_text(True, True), "")
        self.assertEqual(wrapper.output_token_ids, [5, 6])
        self.assertEqual(wrapper.num_output_tokens(), 2)

    def test_delta_stream_holds_a_split_unicode_character(self):
        raw = "你".encode()
        chunks = [
            bytes_to_carrier(raw[:2]),
            bytes_to_carrier(raw[2:]),
        ]
        delegate = SimpleNamespace(
            update=Mock(return_value=None),
            get_next_output_text=Mock(side_effect=chunks),
        )
        wrapper = self._wrapper(delegate)
        self.assertEqual(wrapper.get_next_output_text(False, True), "")
        self.assertEqual(wrapper.get_next_output_text(True, True), "你")

    def test_full_text_is_restored_without_stream_state(self):
        delegate = SimpleNamespace(
            update=Mock(return_value=None),
            get_next_output_text=Mock(return_value=bytes_to_carrier(b"hello")),
        )
        wrapper = self._wrapper(delegate)
        self.assertEqual(wrapper.get_next_output_text(True, False), "hello")
        self.assertEqual(wrapper.get_next_output_text(True, False), "hello")


if __name__ == "__main__":
    unittest.main()

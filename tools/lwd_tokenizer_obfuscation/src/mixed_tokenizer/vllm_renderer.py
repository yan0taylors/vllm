"""Small renderer extension: preserve native processing, reject ID bypasses."""

from vllm.renderers.base import BaseRenderer

try:
    from vllm.renderers.chat_utils import ChatTemplateResolutionError
except ImportError:
    # Pre-v0.32 vLLM keeps the chat-template error with the entrypoint utils.
    from vllm.entrypoints.chat_utils import ChatTemplateResolutionError

try:
    from vllm.utils.async_utils import make_async
except ImportError:
    # Pre-split vLLM keeps make_async in the utils package itself.
    from vllm.utils import make_async

from .transport import INPUT_PREFIX


class MixedRenderer(BaseRenderer):
    """Use vLLM's normal text tokenization and process_for_engine paths.

    The trusted frontend supplies an envelope through the standard completion
    text field. Raw ID/embedding inputs would bypass the interface being tested
    and are deliberately unavailable in this demo mode. A process that also
    exports the trusted mapping and the original tokenizer source (the LWD
    edge) renders plaintext chats in-process instead; every other deployment
    keeps rejecting chat rendering exactly as before.
    """

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        from .scheme31_edge_chat import initialize_edge_chat

        # Fail fast at startup when a half-configured edge cannot render.
        initialize_edge_chat()
        # Native template rendering stays off the serving event loop, matching
        # the executor offload vLLM uses for its own tokenizer work.
        self._render_messages_async = make_async(
            self.render_messages, executor=self._executor
        )

    def render_prompt(self, prompt):
        if not isinstance(prompt, dict) or set(prompt) != {"prompt"}:
            raise ValueError("mixed mode accepts only an envelope text prompt")
        if not isinstance(prompt["prompt"], str) or not prompt["prompt"].startswith(
            INPUT_PREFIX
        ):
            raise ValueError("mixed mode requires a mixed-input-v1 envelope")
        return prompt

    async def _render_prompt_async(self, prompt):
        return self.render_prompt(prompt)

    def render_messages(self, messages, params):
        from .scheme31_edge_chat import render_edge_chat

        rendered = render_edge_chat(messages, params)
        if rendered is not None:
            return rendered
        raise ChatTemplateResolutionError(
            "render chat in the trusted frontend and submit its envelope as a completion"
        )

    async def render_messages_async(self, messages, params):
        return await self._render_messages_async(messages, params)

"""Trusted adaptation of text/chat request bodies to mixed-only completions.

Original messages, tools, schema and stop strings live here. The native model
frontend prepares and rewrites its effective constraint; A/B admission is an
optional debug check. The service receives an envelope, mixed constraint, numeric options
and mixed stop strings. This is not a new cloud-side plaintext chat endpoint.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

from .frontend import serialize_envelope
from .transport import bytes_to_carrier


@dataclass(frozen=True)
class ChatRequestOptions:
    """Use the same explicit parser configuration as the native baseline."""

    tool_parser: str = "qwen3_xml"
    tool_strict_level: str = "auto"
    reasoning_parser: str | None = None


@dataclass
class PreparedChatRequest:
    """Only ``wire_body`` may cross into the inference-service boundary."""

    wire_body: dict
    native_request: object
    native_parser: object
    rendered_prompt: str


def normalize_stop_fields(body: dict) -> dict:
    """Treat stop_sequences as an explicit trusted-input alias for native stop.

    No inference API silently ignores the unknown alias, and stop strings are
    never converted into independent stop token IDs. Conflicting aliases are
    rejected, while equivalent aliases are accepted without reordering them.
    """
    value = copy.deepcopy(body)
    if "stop_sequences" in value:
        alias = value.pop("stop_sequences")
        if not isinstance(alias, list) or any(not isinstance(s, str) for s in alias):
            raise ValueError("stop_sequences must be a string array")
        if "stop" in value:
            native = value["stop"]
            native = [native] if isinstance(native, str) else native
            if native != alias:
                raise ValueError("conflicting stop and stop_sequences")
        value["stop"] = alias
    stops = value.get("stop")
    if stops is None:
        return value
    stops = [stops] if isinstance(stops, str) else stops
    if not isinstance(stops, list) or any(
        not isinstance(s, str) or not s for s in stops
    ):
        raise ValueError("stop strings must be nonempty Unicode strings")
    try:
        for text in stops:
            text.encode("utf-8", errors="strict")
    except UnicodeError:
        raise ValueError("stop strings must contain Unicode scalars") from None
    value["stop"] = stops
    return value


def mixed_stop_strings(stops, permutation) -> list[str]:
    """Produce the existing byte-carrier wire spelling, never plaintext stop."""
    return [bytes_to_carrier(permutation.apply(text.encode())) for text in stops or []]


_SAMPLING_FIELDS = {
    "max_tokens",
    "min_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "ignore_eos",
    "stop_token_ids",
    "include_stop_str_in_output",
    "skip_special_tokens",
    "spaces_between_special_tokens",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
}
_CHAT_FIELDS = _SAMPLING_FIELDS | {
    "model",
    "messages",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "chat_template_kwargs",
    "structured_outputs",
    "response_format",
    "max_completion_tokens",
    "stream",
    "stop",
    "stop_sequences",
    "n",
}


def prepare_chat_body(client, body: dict, options: ChatRequestOptions | None = None):
    """Run the native tool request frontend before rewriting its final schema."""
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    from .scheme31_tools import adjust_tool_request

    if not isinstance(body, dict) or set(body) - _CHAT_FIELDS:
        raise ValueError("unsupported T05 chat request fields")
    value = normalize_stop_fields(body)
    # Reject media before Pydantic turns iterable content blocks into lazy
    # validators. This adapter deliberately handles native text/tool chats.
    messages = value.get("messages")
    if (
        not isinstance(messages, list)
        or not messages
        or any(
            not isinstance(message, dict)
            or (
                message.get("content") is not None
                and not isinstance(message["content"], str)
            )
            for message in messages
        )
    ):
        raise ValueError("T05 requires text/tool chat messages")
    if value.get("n", 1) != 1:
        raise ValueError("the trusted T05 chat adapter supports one completion")
    for field in ("max_tokens", "max_completion_tokens"):
        if field in value and (type(value[field]) is not int or value[field] < 1):
            raise ValueError("token limit must be a positive integer")
    if (
        "max_tokens" in value
        and "max_completion_tokens" in value
        and value["max_tokens"] != value["max_completion_tokens"]
    ):
        raise ValueError("conflicting output token limits")
    options = options or ChatRequestOptions()
    try:
        request = ChatCompletionRequest.model_validate(value)
    except (ValueError, TypeError):
        # Pydantic diagnostics embed original messages and tool definitions.
        raise ValueError("invalid trusted chat request") from None
    native_tokenizer = client.frontend._get_template_tokenizer()
    request, parser = adjust_tool_request(
        request,
        native_tokenizer,
        tool_parser=options.tool_parser,
        tool_strict_level=options.tool_strict_level,
        reasoning_parser=options.reasoning_parser,
    )
    try:
        rendered = client.frontend.render_native_chat(
            request.messages,
            tools=[tool.model_dump(exclude_none=True) for tool in request.tools]
            if request.tools
            else None,
            template_kwargs=request.chat_template_kwargs,
        )
    except (ValueError, TypeError):
        # Template validation must not reflect user text in diagnostics.
        raise ValueError("unsupported native text/tool chat template input") from None
    if getattr(client.frontend, "_tiktoken_source", False):
        # Native custom renderers can assign different special-token permissions
        # to content and structural spans. The flat rendered string loses that
        # distinction, so use their tokenize=True result for this input route.
        envelope = client.frontend.prepare_native_chat(
            request.messages,
            tools=[tool.model_dump(exclude_none=True) for tool in request.tools]
            if request.tools
            else None,
            template_kwargs=request.chat_template_kwargs,
        )
    else:
        envelope = client.frontend.prepare_text(rendered)
    wire = {
        "model": value["model"],
        "prompt": serialize_envelope(envelope),
        "stream": bool(request.stream),
        "return_token_ids": True,
        "skip_special_tokens": request.skip_special_tokens,
    }
    wire.update(
        {
            key: getattr(request, key)
            for key in _SAMPLING_FIELDS - {"max_tokens"}
            if getattr(request, key, None) is not None
        }
    )
    wire["max_tokens"] = value.get("max_completion_tokens", value.get("max_tokens", 50))
    if request.stop:
        stops = [request.stop] if isinstance(request.stop, str) else request.stop
        wire["stop"] = mixed_stop_strings(stops, client.mapping)
    constraint = request.extract_structured_outputs()
    if constraint is not None:
        effective = {
            key: getattr(constraint, key)
            for key in (
                "json",
                "regex",
                "choice",
                "grammar",
                "json_object",
                "structural_tag",
            )
            if getattr(constraint, key) is not None
            and getattr(constraint, key) is not False
        }
        if len(effective) != 1 or client.constraint_registrar is None:
            raise ValueError("one native effective constraint and registrar required")
        kind, spec = next(iter(effective.items()))
        admitted = client.constraint_registrar.register(
            kind, spec, stop_token_ids=value.get("stop_token_ids") or ()
        )
        wire["structured_outputs"] = admitted.mixed_request
        if getattr(admitted, "route", None) is not None:
            from .scheme31_backend_router import merge_backend_route

            wire["vllm_xargs"] = merge_backend_route(
                wire.get("vllm_xargs"), admitted.route
            )
    return PreparedChatRequest(wire, request, parser, rendered)

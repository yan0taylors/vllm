"""Trusted native tool-request adjustment before mixed constraint admission."""

from __future__ import annotations

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.parser_manager import ParserManager
from vllm.utils.mistral import is_mistral_tokenizer, is_mistral_tool_parser


def adjust_tool_request(
    request: ChatCompletionRequest,
    tokenizer,
    *,
    tool_parser: str = "qwen3_xml",
    tool_strict_level: str = "parameter",
    reasoning_parser: str | None = None,
):
    """Return (adjusted request, request-local native output parser).

    Run only with the original tokenizer at the trusted frontend. Native vLLM
    owns tool_choice/parallel/strict/output-format precedence. Admit the final
    adjusted constraint through the ordinary Scheme 3.1 A/B registrar; never
    forward original tools to the cloud to rebuild another constraint there.

    ``parameter`` is an explicit caller policy, not vLLM's default ``auto``.
    Passing ``auto`` preserves the native behavior, including no structural tag
    when tool_choice=auto and none of the functions request strict validation.
    Restore output before calling the returned parser's parse/parse_delta.
    """
    if not isinstance(request, ChatCompletionRequest):
        raise TypeError("native ChatCompletionRequest required")
    if getattr(tokenizer, "mixed", None) is not None:
        raise ValueError("tool adjustment requires the trusted original tokenizer")
    parser_cls = ParserManager.get_parser(
        tool_parser_name=tool_parser,
        reasoning_parser_name=reasoning_parser,
        enable_auto_tools=True,
        tool_strict_level=tool_strict_level,
        tokenizer=tokenizer,
    )
    if parser_cls is None:
        raise ValueError("native tool parser is unavailable")
    adjusted = request.model_copy(deep=True)
    parser = parser_cls(
        tokenizer,
        adjusted.tools,
        chat_template_kwargs=adjusted.chat_template_kwargs or {},
    )
    # Mirror OnlineRenderer's gate. Unconditionally adjusting a no-tools/no-
    # reasoner request would force skip_special_tokens=False through the Qwen
    # tool adapter even though native vLLM leaves the user's setting untouched.
    tool_cls = parser_cls.tool_parser_cls
    mistral_grammar = (
        tool_cls is not None
        and is_mistral_tool_parser(tool_cls)
        and is_mistral_tokenizer(tokenizer)
        and tokenizer.supports_grammar
    )
    should_adjust = (
        parser_cls.always_adjust_request
        or parser_cls.reasoning_parser_cls is not None
        or adjusted.tool_choice != "none"
        or mistral_grammar
    )
    return (parser.adjust_request(adjusted) if should_adjust else adjusted), parser

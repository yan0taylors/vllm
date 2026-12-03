"""Trusted plaintext chat ingress for the mixed edge frontend process.

The LWD edge deployment runs the mixed tokenizer service with the private
mapping and the original tokenizer source available in-process. This module
turns that deployment into the trusted ingress the deployment guide already
reserves for the online client: plaintext OpenAI chat messages end here, the
bound native template renders locally, and only the mixed envelope continues
through the normal mixed tokenizer path. Output text returns as the public
byte carrier, so the same module restores it back to plaintext inside the
edge process. The inference service itself still never sees plaintext, and
deployments without the trusted environment keep the envelope-only behavior.
"""

from __future__ import annotations

import copy
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

from .frontend import TrustedOutputDecoder, serialize_envelope
from .permutation import BytePermutation
from .scheme31_backend_route import BINDING_ENV, SOURCE_DIR_ENV, TRUSTED_ROOT_ENV
from .transport import CARRIER_BASE, bytes_to_carrier, carrier_to_bytes

logger = logging.getLogger("vllm.mixed_tokenizer")

_LOCK = threading.RLock()
_EDGE_CHAT: "_EdgeChatState | None" = None


@dataclass
class _EdgeChatState:
    """Trusted chat frontend, built once per edge frontend process."""

    process_id: int
    manifest_path: str
    frontend: object
    permutation: BytePermutation


def reset_edge_chat() -> None:
    """Drop the cached frontend; tests and new service lifecycles only."""
    global _EDGE_CHAT
    with _LOCK:
        _EDGE_CHAT = None


def edge_chat_environment() -> tuple[str, str, str] | None:
    """Return the trusted edge triple, or None outside an edge deployment.

    The trusted mapping root is the edge intent signal: only a deployment
    that terminates plaintext locally exports it. The startup manifest alone
    (the centralized mixed service and the cloud engine) is not an edge, and
    neither is a process that only carries the source directory (the test
    runner exports it for asset checks). With the intent declared, the
    complete triple is required: a half-configured edge must fail loudly
    instead of silently losing plaintext rendering or stop semantics.
    """
    manifest = os.environ.get(BINDING_ENV)
    trusted_root = os.environ.get(TRUSTED_ROOT_ENV)
    source_dir = os.environ.get(SOURCE_DIR_ENV)
    if not trusted_root:
        return None
    if not (manifest and source_dir):
        raise ValueError(
            "mixed edge chat requires the startup manifest, trusted root "
            "and source directory together"
        )
    return manifest, trusted_root, source_dir


def _edge_chat_state() -> _EdgeChatState | None:
    global _EDGE_CHAT
    with _LOCK:
        environment = edge_chat_environment()
        if environment is None:
            return None
        manifest_path = environment[0]
        if (
            _EDGE_CHAT is not None
            and _EDGE_CHAT.process_id == os.getpid()
            and _EDGE_CHAT.manifest_path == manifest_path
        ):
            return _EDGE_CHAT
        from .frontend import TrustedFrontend
        from .scheme31_trusted_loader import (
            load_trusted_runtime,
            validate_runtime_mapping,
        )

        manifest, trusted_root, source_dir = environment
        context = load_trusted_runtime(manifest, trusted_root)
        runtime = context.runtime
        validate_runtime_mapping(runtime, context.permutation)
        frontend = TrustedFrontend(
            Path(source_dir),
            context.permutation,
            profile_id=runtime.profile_id,
            artifact_digest=runtime.artifact_digest,
            permutation_commitment=runtime.permutation_commitment,
            expected_source_files=runtime.source_files_sha256,
        )
        # Session startup owns the one-time native template-tokenizer cost;
        # the first chat request must only render its template.
        frontend.prepare_chat_tokenizer()
        _EDGE_CHAT = _EdgeChatState(
            os.getpid(), manifest_path, frontend, context.permutation
        )
        logger.info(
            "mixed edge chat frontend ready profile=%s artifact=%s",
            runtime.profile_id,
            runtime.artifact_digest,
        )
        return _EDGE_CHAT


def initialize_edge_chat():
    """Build (or reuse) the trusted chat frontend; None outside the edge."""
    state = _edge_chat_state()
    return None if state is None else state.frontend


PROTOCOL_TEMPLATE_KEYS = frozenset(
    {
        "add_generation_prompt",
        "continue_final_message",
        "documents",
        "reasoning_effort",
        "chat_template",
        "return_dict",
        "tokenize",
    }
)
"""vLLM chat-protocol keys that ride along in merged template kwargs.

``ChatCompletionRequest.build_chat_params`` always merges these into the
template kwargs (mostly as None) and the native Jinja call ignores them.
``render_native_chat`` keeps its strict whitelist, so the edge ingress
drops exactly these protocol keys and forwards only template options.
``reasoning_effort`` is folded into ``enable_thinking`` by vLLM itself
before the merge, so dropping it loses no behavior.
"""


def render_edge_chat(messages, params):
    """Render a plaintext chat natively, or None outside an edge deployment.

    The messages and their template options stay in this trusted process:
    the bound native template renders here and only the resulting mixed
    envelope becomes the completion prompt, exactly as with the trusted CLI
    client. The returned conversation keeps the original messages because
    this adapter accepts text-only chats whose content is already a string.
    """
    frontend = initialize_edge_chat()
    if frontend is None:
        return None
    if getattr(params, "chat_template", None):
        raise ValueError("mixed edge chat renders its bound template only")
    if getattr(params, "return_assistant_tokens_mask", False):
        raise ValueError("mixed edge chat does not support assistant token masks")
    kwargs = dict(getattr(params, "chat_template_kwargs", None) or {})
    tools = kwargs.pop("tools", None)
    kwargs = {
        key: value for key, value in kwargs.items() if key not in PROTOCOL_TEMPLATE_KEYS
    }
    if getattr(frontend, "_tiktoken_source", False):
        # Native custom renderers assign different special-token permissions
        # to content and structural spans; use their tokenized result.
        envelope = frontend.prepare_native_chat(
            messages, tools=tools, template_kwargs=kwargs or None
        )
    else:
        rendered = frontend.render_native_chat(
            messages, tools=tools, template_kwargs=kwargs or None
        )
        envelope = frontend.prepare_text(rendered)
    return list(messages), {"prompt": serialize_envelope(envelope)}


def _carrier_stop(value: str, permutation: BytePermutation) -> str:
    """Carrier spelling for one stop, keeping an already-mixed stop."""
    if all(CARRIER_BASE <= ord(char) < CARRIER_BASE + 256 for char in value):
        return value
    try:
        raw = value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("stop strings must contain Unicode scalars") from None
    return bytes_to_carrier(permutation.apply(raw))


def edge_incremental_detokenizer(facade, request):
    """Wrap the native text view so the edge frontend sees plaintext again.

    The delegate keeps every native stop, buffering and offset behavior in
    the text-output coordinates. This wrapper converts plaintext request
    stops into the mixed carrier first, then restores the carrier output
    text back to plaintext through the private permutation before the text
    reaches vLLM's parsers and the HTTP response. Returns None outside an
    edge deployment so the carrier path is unchanged there.
    """
    state = _edge_chat_state()
    if state is None:
        return None
    from .scheme31_detokenizer import _MixedTextDetokenizer, prepare_output_context

    context = prepare_output_context(facade)
    if context is None:
        raise ValueError(
            "mixed edge chat requires the bound native text output configuration"
        )
    params = getattr(request, "sampling_params", None)
    stop = getattr(params, "stop", None)
    if stop is None:
        return _EdgeRestoringDetokenizer(
            _MixedTextDetokenizer(context, request), state.permutation
        )
    stops = [stop] if isinstance(stop, str) else list(stop)
    internal = copy.copy(request)
    internal.sampling_params = copy.copy(request.sampling_params)
    internal.sampling_params.stop = [
        _carrier_stop(value, state.permutation) for value in stops
    ]
    return _EdgeRestoringDetokenizer(
        _MixedTextDetokenizer(context, internal), state.permutation
    )


class _EdgeRestoringDetokenizer:
    """Carrier-to-plaintext adapter around the native per-request state.

    Token IDs, stopping and usage stay owned by the native delegate. Only
    the text crossing into the frontend is translated back: delta calls feed
    one incremental UTF-8 restoration, full-text calls decode once. A delta
    stream never splits the mixed carrier, so both paths agree.
    """

    def __init__(self, delegate, permutation: BytePermutation) -> None:
        self._delegate = delegate
        self._permutation = permutation
        self._decoder = TrustedOutputDecoder(permutation)

    @property
    def output_token_ids(self):
        return self._delegate.output_token_ids

    def num_output_tokens(self):
        return self._delegate.num_output_tokens()

    def update(self, new_token_ids, stop_terminated):
        matched = self._delegate.update(new_token_ids, stop_terminated)
        if matched is None:
            return None
        return self._restore(matched)

    def get_next_output_text(self, finished, delta):
        text = self._delegate.get_next_output_text(finished, delta)
        raw = carrier_to_bytes(text)
        if delta:
            return self._decoder.feed_bytes(raw, final=finished)
        return self._restore_bytes(raw)

    def _restore(self, carrier: str) -> str:
        return self._restore_bytes(carrier_to_bytes(carrier))

    def _restore_bytes(self, raw: bytes) -> str:
        decoder = TrustedOutputDecoder(self._permutation)
        return decoder.feed_bytes(raw, final=True)

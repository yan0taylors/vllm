"""Request capability gate installed through vLLM's --middleware interface."""

import os
from dataclasses import dataclass
from pathlib import Path

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from .codec import load_json, parse_json, require_keys, require_sha256
from .runtime import validate_profile_id
from .scheme31_detokenizer import (
    TEXT_CONFIG_ENV,
    TEXT_CONFIG_FORMAT,
    TEXT_POLICY,
    parse_text_config,
    replacement_coordinates,
)
from .scheme31_runtime import Scheme31Registry, registry_from_environment
from .transport import INPUT_PREFIX, MAX_INPUT_BYTES, carrier_to_bytes


@dataclass(frozen=True)
class TextStopBinding:
    """Startup-bound metadata for the output adapter, without a private map."""

    profile_id: str
    artifact_digest: str
    sigma: bytes

    @classmethod
    def from_environment(cls, registry):
        path = os.environ.get(TEXT_CONFIG_ENV)
        if not path:
            return None
        # Ordinary mixed requests also need native output/stop semantics. Bind
        # those assets directly to the startup tokenizer instead of constructing
        # a grammar registry just to detokenize an unconstrained request.
        startup_binding = None
        if registry is None:
            from .scheme31_startup import BINDING_ENV, STARTUP_FORMAT

            startup = os.environ.get(BINDING_ENV)
            if not startup:
                raise ValueError("native text output requires a bound tokenizer")
            manifest = load_json(Path(startup))
            if manifest.get("format") != STARTUP_FORMAT:
                raise ValueError("invalid startup tokenizer binding")
            startup_binding = manifest["binding"]
        config = parse_text_config(load_json(Path(path)))
        validate_profile_id(config["profile_id"])
        require_sha256(config["artifact_sha256"], "text artifact")
        require_sha256(config["permutation_commitment"], "text permutation commitment")
        if (
            config["format"] != TEXT_CONFIG_FORMAT
            or config["policy"] != TEXT_POLICY
            or (
                registry is not None
                and (
                    config["profile_id"] != registry.profile_id
                    or config["artifact_sha256"] != registry.artifact_digest
                    or getattr(registry, "binding", {}).get("policy") != TEXT_POLICY
                )
            )
            or (
                startup_binding is not None
                and any(
                    config[key] != startup_binding[key]
                    for key in (
                        "profile_id",
                        "artifact_sha256",
                        "permutation_commitment",
                    )
                )
            )
        ):
            raise ValueError("native text configuration differs from service registry")
        sigma, _ = replacement_coordinates(config["replacement_image"])
        return cls(config["profile_id"], config["artifact_sha256"], sigma)

    def validate(self, stops, prompts) -> None:
        # The trusted ingress always sends a list of mixed byte carriers. A
        # plaintext stop or malformed UTF-8 would apply different semantics.
        if not isinstance(stops, list) or not stops:
            raise ValueError("text stop must be a nonempty mixed carrier list")
        for value in stops:
            data = carrier_to_bytes(value)
            if not data:
                raise ValueError("empty text stop is unsupported")
            data.translate(self.sigma).decode("utf-8")
        for prompt in prompts:
            payload = require_keys(
                parse_json(prompt[len(INPUT_PREFIX) :].encode("ascii")),
                {"format", "profile_id", "artifact_sha256", "segments"},
                "input envelope",
            )
            if (
                payload["format"] != "mixed-input-v1"
                or payload["profile_id"] != self.profile_id
                or payload["artifact_sha256"] != self.artifact_digest
            ):
                raise ValueError("text stop and input profile differ")


def validate_completion_request(
    body: object,
    *,
    registry: Scheme31Registry | None = None,
    text_stop_binding: TextStopBinding | None = None,
) -> None:
    """Reject features whose original string semantics are not adapted yet."""
    if not isinstance(body, dict):
        raise ValueError("request must be a JSON object")  # noqa: TRY004 -- malformed HTTP payload
    from .scheme31_backend_route import validate_http_backend_route

    routed = validate_http_backend_route(body)
    supported = {
        "model",
        "prompt",
        "max_tokens",
        "min_tokens",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "stream",
        "stream_options",
        "return_token_ids",
        "stop_token_ids",
        "ignore_eos",
        "skip_special_tokens",
        "spaces_between_special_tokens",
        "include_stop_str_in_output",
        "n",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "stop",
        "echo",
        "logprobs",
        "allowed_token_ids",
    }
    if registry is not None or routed:
        supported.add("structured_outputs")
    if routed:
        supported.add("vllm_xargs")
    if body.keys() - supported:
        raise ValueError("request contains options outside the T02 capability set")
    prompts = body.get("prompt")
    prompts = prompts if isinstance(prompts, list) else [prompts]
    if not prompts or any(
        not isinstance(p, str) or not p.startswith(INPUT_PREFIX) for p in prompts
    ):
        raise ValueError(
            "prompt must contain mixed envelopes, not raw text or token IDs"
        )
    if body.get("stop") not in (None, [], ""):
        if text_stop_binding is None:
            raise ValueError("text stop requires the bound native output adapter")
        text_stop_binding.validate(body["stop"], prompts)
    if body.get("echo"):
        raise ValueError("echo of the transport envelope is unsupported")
    if body.get("logprobs") is not None:
        raise ValueError("logprob text rendering is not yet adapted")
    if "structured_outputs" in body:
        if routed:
            # Route validation checked only wire/profile binding. Native
            # SamplingParams validates syntax with the selected backend later.
            return
        if registry is None:
            raise ValueError(
                "structured output requires a bound constraint configuration"
            )
        registry.validate_http_request(body)


class MixedRequestGuard(BaseHTTPMiddleware):
    """Leave successful requests to the unmodified native completion handler."""

    def __init__(self, app):
        super().__init__(app)
        self.registry = registry_from_environment()
        # A configured but unbound adapter fails at startup; do not discover a
        # mismatched profile after the first request has already been sampled.
        self.text_stop_binding = TextStopBinding.from_environment(self.registry)
        # An edge deployment also serves plaintext chats rendered in-process.
        from .scheme31_edge_chat import edge_chat_environment

        self._edge_paths = (
            {"/v1/chat/completions"} if edge_chat_environment() is not None else set()
        )

    async def dispatch(self, request, call_next):
        if request.method != "POST":
            return await call_next(request)
        allowed = {"/v1/completions", "/tokenize"} | self._edge_paths
        if request.url.path not in allowed:
            return JSONResponse(
                {"error": {"message": "endpoint is outside T02 capabilities"}},
                status_code=400,
            )
        if request.url.path in self._edge_paths:
            # Plaintext chat bodies are validated and rendered by the trusted
            # edge frontend; never inspect or reject them as envelopes here.
            return await call_next(request)
        try:
            raw = await request.body()
            if len(raw) > 2 * MAX_INPUT_BYTES:
                raise ValueError("request body exceeds the demo size limit")
            body = await request.json()
            if request.url.path == "/v1/completions":
                validate_completion_request(
                    body,
                    registry=self.registry,
                    text_stop_binding=self.text_stop_binding,
                )
            else:
                if (
                    not isinstance(body, dict)
                    or body.keys()
                    - {"model", "prompt", "add_special_tokens", "return_token_strs"}
                    or not isinstance(body.get("prompt"), str)
                    or not body["prompt"].startswith(INPUT_PREFIX)
                ):
                    raise ValueError("tokenize endpoint requires an envelope prompt")
        except (ValueError, TypeError):
            # Never echo a rejected plaintext body into errors or logs.
            return JSONResponse(
                {"error": {"message": "invalid or unsupported mixed-mode request"}},
                status_code=400,
            )
        return await call_next(request)

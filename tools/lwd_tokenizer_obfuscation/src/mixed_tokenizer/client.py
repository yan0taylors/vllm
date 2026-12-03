"""Trusted local demo client: raw text in, restored text out, no prompt-ID bypass."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from .build import load_trusted_mapping
from .codec import canonical_json
from .frontend import TrustedFrontend, TrustedOutputDecoder, serialize_envelope
from .runtime import MixedTokenizer
from .transport import carrier_to_bytes


class TrustedInferenceClient:
    """Keep template rendering and the inverse map outside the vLLM data path."""

    def __init__(
        self,
        source_dir: Path,
        artifact: Path,
        trusted_map: Path,
        base_url: str = "http://127.0.0.1:8127",
        *,
        constraint_registrar=None,
    ):
        runtime = MixedTokenizer.from_file(artifact)
        mapping = load_trusted_mapping(
            trusted_map,
            profile_id=runtime.profile_id,
            artifact_digest=runtime.artifact_digest,
            permutation_commitment=runtime.permutation_commitment,
        )
        self._initialize(source_dir, runtime, mapping, base_url, constraint_registrar)

    @classmethod
    def from_startup(
        cls,
        source_dir: Path,
        startup_manifest: Path,
        trusted_root: Path,
        base_url: str = "http://127.0.0.1:8127",
        *,
        enable_constraints: bool = False,
        debug_ab_validation: bool = False,
    ):
        """Select the private mapping by public binding, never by a caller's guess.

        Constraint setup is explicit because a service capable of structured
        output may also receive ordinary requests. The latter must not create
        a compiler/registrar merely to load a tokenizer and inverse map.
        """
        from .scheme31_trusted_loader import load_trusted_runtime

        context = load_trusted_runtime(startup_manifest, trusted_root)
        registrar = None
        if enable_constraints and "constraint_backends" in context.manifest:
            from .scheme31_backend_router import TrustedBackendRouter

            registrar = TrustedBackendRouter.from_context(
                context, Path(source_dir), debug_ab_validation=debug_ab_validation
            )
        elif enable_constraints:
            from .scheme31_rewriter import load_constraint_handler

            # Default constraints need only the semantic rewriter. Original
            # HF TI loading, dual compilation and evidence are explicit debug.
            registrar = load_constraint_handler(
                context.runtime,
                context.permutation,
                context.asset_path("admission_config"),
                source_dir=Path(source_dir),
                debug_ab_validation=debug_ab_validation,
                admission_store=(
                    context.asset_path("admission_store")
                    if "admission_store" in context.manifest["assets"]
                    else None
                ),
            )
        client = cls.__new__(cls)
        client._initialize(
            source_dir, context.runtime, context.permutation, base_url, registrar
        )
        return client

    def _initialize(self, source_dir, runtime, mapping, base_url, constraint_registrar):
        from .scheme31_trusted_loader import runtime_binding, validate_runtime_mapping

        validate_runtime_mapping(runtime, mapping)
        self.runtime = runtime
        self.mapping = mapping
        self.frontend = TrustedFrontend(
            source_dir,
            self.mapping,
            profile_id=runtime.profile_id,
            artifact_digest=runtime.artifact_digest,
            permutation_commitment=runtime.permutation_commitment,
            expected_source_files=runtime.source_files_sha256,
        )
        self.base_url = base_url.rstrip("/")
        # The registrar belongs to the trusted caller. Its original schema and
        # vocabulary never become part of the HTTP request sent to vLLM.
        if constraint_registrar is not None:
            if runtime_binding(constraint_registrar.runtime) != runtime_binding(
                runtime
            ):
                raise ValueError("constraint registrar and prompt profile differ")
            validate_runtime_mapping(runtime, constraint_registrar.permutation)
        self.constraint_registrar = constraint_registrar
        # Session setup owns the one-time native template-tokenizer cost and
        # version check. A first chat request should only render its template;
        # standalone/native tokenizers keep their existing loading behavior.
        self.frontend.prepare_chat_tokenizer()

    def prepare_chat_request(self, body: dict, *, options=None):
        """Render a native text/tool chat and rewrite its effective constraint.

        Original chat fields stay in this trusted process. The returned
        ``wire_body`` is ready for the existing mixed completion endpoint.
        """
        from .scheme31_requests import prepare_chat_body

        return prepare_chat_body(self, body, options)

    def chat(self, body: dict, *, options=None):
        """Yield restored native parser results for one chat completion.

        This small client adapter is not an OpenAI HTTP gateway. For streaming,
        each item carries a native DeltaMessage; otherwise it carries the final
        assistant message. Token IDs, stopping and usage remain server-owned.
        The service must enable the T05 native text-output configuration.
        """
        prepared = self.prepare_chat_request(body, options=options)
        wire = prepared.wire_body
        request = urllib.request.Request(
            self.base_url + "/v1/completions",
            data=canonical_json(wire),
            headers={"Content-Type": "application/json"},
        )
        decoder = TrustedOutputDecoder(self.mapping)

        def restore_stop(reason):
            if not isinstance(reason, str):
                return reason
            return self.mapping.restore(carrier_to_bytes(reason)).decode("utf-8")

        def parse_choice(choice, *, final, streaming):
            text = decoder.feed_bytes(carrier_to_bytes(choice["text"]), final=final)
            ids = choice.get("token_ids") or []
            prompt_ids = choice.get("prompt_token_ids")
            parser = prepared.native_parser
            if streaming:
                parsed = parser.parse_delta(
                    text,
                    ids,
                    prepared.native_request,
                    prompt_token_ids=prompt_ids,
                    finished=final,
                )
                result = {
                    "delta": parsed.model_dump(exclude_none=True) if parsed else {}
                }
            else:
                if prompt_ids is not None:
                    parser.set_prompt_token_ids(prompt_ids)
                reasoning, content, calls = parser.parse(
                    text,
                    prepared.native_request,
                    enable_auto_tools=True,
                    model_output_token_ids=ids,
                )
                result = {
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "reasoning": reasoning,
                        "tool_calls": [call.model_dump() for call in calls]
                        if calls
                        else None,
                    }
                }
            result.update(
                text=text,
                token_ids=ids,
                prompt_token_ids=prompt_ids,
                finish_reason=choice.get("finish_reason"),
                stop_reason=restore_stop(choice.get("stop_reason")),
            )
            return result

        with urllib.request.urlopen(request, timeout=120) as response:
            if not wire["stream"]:
                payload = json.load(response)
                result = parse_choice(
                    payload["choices"][0], final=True, streaming=False
                )
                result["usage"] = payload.get("usage")
                yield result
                return
            done = False
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    done = True
                    break
                payload = json.loads(line[6:])
                if "error" in payload:
                    raise RuntimeError("inference service returned a streaming error")
                if payload.get("choices"):
                    choice = payload["choices"][0]
                    yield parse_choice(
                        choice,
                        final=choice.get("finish_reason") is not None,
                        streaming=True,
                    )
            if not done:
                raise RuntimeError(
                    "inference stream ended before its completion marker"
                )

    def generate(
        self,
        *,
        text: str | None = None,
        messages: list[dict] | None = None,
        max_tokens: int = 16,
        stream: bool = False,
        mixed_structured_outputs: dict[str, str] | None = None,
        structured_outputs: dict[str, object] | None = None,
        stop_token_ids: list[int] | None = None,
    ):
        """Yield trusted restored text chunks from the native completion API.

        Chat is rendered here with thinking disabled; the runtime receives only
        the resulting envelope. Original text is never supplied as the server
        prompt, and the client never computes ordinary BPE token IDs.
        """
        if (text is None) == (messages is None):
            raise ValueError("supply exactly one of text or messages")
        route = None
        if structured_outputs is not None:
            if mixed_structured_outputs is not None:
                raise ValueError("supply original or mixed constraints, not both")
            if (
                self.constraint_registrar is None
                or not isinstance(structured_outputs, dict)
                or len(structured_outputs) != 1
            ):
                raise ValueError(
                    "one original constraint and online registrar required"
                )
            kind, specification = next(iter(structured_outputs.items()))
            # Routing validates the original schema before backend-specific
            # rewriting. A/B diagnostics remain an explicit local debug option.
            admitted = self.constraint_registrar.register(
                kind, specification, stop_token_ids=stop_token_ids or ()
            )
            mixed_structured_outputs = admitted.mixed_request
            route = getattr(admitted, "route", None)
        elif mixed_structured_outputs is not None:
            from .scheme31_backend_router import TrustedBackendRouter

            if isinstance(self.constraint_registrar, TrustedBackendRouter):
                # An already selected route may carry an independently prepared
                # mixed request. Never infer a new backend from mixed syntax.
                route = self.constraint_registrar.current_route()
        envelope = (
            self.frontend.prepare_text(text)
            if messages is None
            else self.frontend.prepare_chat(messages)
        )
        body = {
            "model": "mixed-tiny",
            "prompt": serialize_envelope(envelope),
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": stream,
            "skip_special_tokens": False,
        }
        if mixed_structured_outputs is not None:
            # The trusted registration step supplies the effective, mixed
            # native request. Do not byte-substitute JSON or regex syntax here.
            body["structured_outputs"] = mixed_structured_outputs
            if route is not None:
                from .scheme31_backend_router import merge_backend_route

                body["vllm_xargs"] = merge_backend_route(body.get("vllm_xargs"), route)
        if stop_token_ids is not None:
            body["stop_token_ids"] = stop_token_ids
        request = urllib.request.Request(
            self.base_url + "/v1/completions",
            data=canonical_json(body),
            headers={"Content-Type": "application/json"},
        )
        decoder = TrustedOutputDecoder(self.mapping)
        with urllib.request.urlopen(request, timeout=120) as response:
            if not stream:
                carrier = json.load(response)["choices"][0]["text"]
                yield decoder.feed_bytes(carrier_to_bytes(carrier), final=True)
                return
            done = False
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    done = True
                    break
                chunk = json.loads(line[6:])
                if "error" in chunk:
                    raise RuntimeError("inference service returned a streaming error")
                if chunk.get("choices"):
                    carrier = chunk["choices"][0]["text"]
                    yield decoder.feed_bytes(carrier_to_bytes(carrier))
            if not done:
                raise RuntimeError(
                    "inference stream ended before its completion marker"
                )
            yield decoder.finish()


def _body_needs_constraints(body) -> bool:
    """Select constraint initialization without treating plain text as a schema."""
    if not isinstance(body, dict):
        return False
    response_format = body.get("response_format")
    format_constraint = (
        isinstance(response_format, dict)
        and response_format.get("type", "text") != "text"
    )
    tool_constraint = bool(body.get("tools")) and body.get("tool_choice") != "none"
    return bool(body.get("structured_outputs")) or format_constraint or tool_constraint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument(
        "--artifact", type=Path, help="legacy explicit tokenizer binding"
    )
    parser.add_argument("--trusted-map", type=Path, help="legacy explicit private map")
    parser.add_argument(
        "--startup-manifest", type=Path, help="portable startup manifest"
    )
    parser.add_argument(
        "--trusted-root", type=Path, help="trusted-only binding index directory"
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8127")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text")
    inputs.add_argument(
        "--request-file", type=Path, help="trusted T05 text/tool chat JSON body"
    )
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--scheme31-config", type=Path)
    parser.add_argument(
        "--debug-ab-validation",
        action="store_true",
        help="trusted-process-only A/B diagnostics; no artifact changes or cloud certificate",
    )
    parser.add_argument("--tool-parser", default="qwen3_xml")
    parser.add_argument(
        "--tool-strict-level", default="auto", choices=["auto", "function", "parameter"]
    )
    parser.add_argument("--reasoning-parser", choices=["qwen3"])
    parser.add_argument(
        "--constraint-file", type=Path, help="trusted JSON file with one constraint"
    )
    args = parser.parse_args()
    automatic = args.startup_manifest is not None or args.trusted_root is not None
    if automatic:
        if args.startup_manifest is None or args.trusted_root is None:
            parser.error(
                "--startup-manifest and --trusted-root must be supplied together"
            )
        if args.artifact or args.trusted_map or args.scheme31_config:
            parser.error(
                "startup lookup cannot be combined with legacy explicit artifact/map/config"
            )
    elif args.artifact is None or args.trusted_map is None:
        parser.error(
            "supply --startup-manifest/--trusted-root or --artifact/--trusted-map"
        )
    if args.request_file is not None and (
        args.constraint_file is not None or args.chat
    ):
        parser.error("--request-file supplies its own messages and constraints")
    if (
        not automatic
        and args.request_file is None
        and ((args.scheme31_config is None) != (args.constraint_file is None))
    ):
        parser.error(
            "--scheme31-config and --constraint-file must be supplied together"
        )
    registrar = None
    constraint = None
    from .codec import parse_json

    body = parse_json(args.request_file.read_bytes()) if args.request_file else None
    if args.constraint_file is not None:
        constraint = parse_json(args.constraint_file.read_bytes())
    if not automatic and args.scheme31_config is not None:
        from .scheme31_rewriter import load_constraint_handler

        runtime = MixedTokenizer.from_file(args.artifact)
        mapping = load_trusted_mapping(
            args.trusted_map,
            profile_id=runtime.profile_id,
            artifact_digest=runtime.artifact_digest,
            permutation_commitment=runtime.permutation_commitment,
        )
        registrar = load_constraint_handler(
            runtime,
            mapping,
            args.scheme31_config,
            source_dir=args.source_dir,
            debug_ab_validation=args.debug_ab_validation,
        )
    if automatic:
        # Inspect only whether a constraint may be requested; its semantics are
        # still decided by native request handling and the existing registrar.
        needs_constraints = constraint is not None or _body_needs_constraints(body)
        client = TrustedInferenceClient.from_startup(
            args.source_dir,
            args.startup_manifest,
            args.trusted_root,
            args.base_url,
            enable_constraints=needs_constraints,
            debug_ab_validation=args.debug_ab_validation,
        )
    else:
        client = TrustedInferenceClient(
            args.source_dir,
            args.artifact,
            args.trusted_map,
            args.base_url,
            constraint_registrar=registrar,
        )
    if args.request_file is not None:
        from .scheme31_requests import ChatRequestOptions

        options = ChatRequestOptions(
            tool_parser=args.tool_parser,
            tool_strict_level=args.tool_strict_level,
            reasoning_parser=args.reasoning_parser,
        )
        for event in client.chat(body, options=options):
            print(json.dumps(event, ensure_ascii=False), flush=True)
        return
    prompt = (
        {"messages": [{"role": "user", "content": args.text}]}
        if args.chat
        else {"text": args.text}
    )
    for chunk in client.generate(
        **prompt,
        max_tokens=args.max_tokens,
        stream=args.stream,
        structured_outputs=constraint,
    ):
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    main()

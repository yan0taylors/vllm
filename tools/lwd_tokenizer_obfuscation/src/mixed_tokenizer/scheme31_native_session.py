"""Model-neutral trusted chat ingress using vLLM's own renderer and processor.

The old HTTP text-envelope client remains available. This entry deliberately
accepts native processed IDs, including ordinary IDs, because a multimodal
processor may expand placeholders and replace text before the model sees it.
The inference process receives only a bound processed-input packet, admitted
mixed constraints, numeric sampling options and a reasoning-context reference.
It never needs the original chat template, media URL text or prompt spelling.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
from dataclasses import dataclass
from pathlib import Path

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.utils.api_utils import get_max_tokens
from vllm.renderers.inputs.preprocess import extract_prompt_len
from vllm.sampling_params import StructuredOutputsParams

from .codec import canonical_json
from .deployment import file_digest
from .scheme31_requests import mixed_stop_strings, normalize_stop_fields


@dataclass(frozen=True)
class PreparedNativeGeneration:
    """Cloud-facing values; no original request or rendered prompt is retained."""

    processed_input: bytes
    sampling_params: object
    reasoning_ended: bool | None
    reasoning_parser_kwargs: dict | None


def _tokenizer_semantics(tokenizer) -> bytes:
    """Snapshot the loaded HF byte/token rules without logging their contents.

    Native CachedTokenizer subclasses preserve the backend interface. Comparing
    its actual serialization catches mutations that name/path or vocabulary-size
    checks miss, including changed merges with an otherwise identical vocabulary.
    Padding/truncation are per-call working state, not persistent token rules.
    """
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        backend = getattr(tokenizer, "_tokenizer", None)
    try:
        if backend is None or not callable(getattr(backend, "to_str", None)):
            from .scheme31_tiktoken_source import native_tiktoken_snapshot

            # The slow native tokenizer has an Encoding rather than an HF
            # backend JSON. Compare its actual byte ranks, regex and specials.
            value = native_tiktoken_snapshot(tokenizer)
        else:
            value = json.loads(backend.to_str())
            value.pop("padding", None)
            value.pop("truncation", None)
        controls = {
            name: getattr(tokenizer, name, None)
            for name in (
                "bos_token_id",
                "eos_token_id",
                "pad_token_id",
                "unk_token_id",
                "sep_token_id",
                "cls_token_id",
                "mask_token_id",
                "all_special_ids",
                "all_special_tokens",
                "add_bos_token",
                "add_eos_token",
                "add_prefix_space",
                "split_special_tokens",
            )
        }
        snapshot = {
            "backend": value,
            # Cached HF wrappers retain these separately from the Rust backend;
            # a stale cached view can affect parser/control decisions as well.
            "vocabulary": tokenizer.get_vocab(),
            "controls": controls,
        }
        return hashlib.sha256(canonical_json(snapshot)).digest()
    except (AttributeError, TypeError, ValueError, OverflowError):
        raise ValueError(
            "native tokenizer binding interface has no available semantic snapshot"
        ) from None


def _validate_native_tokenizer(online_renderer, runtime, source_tokenizer=None):
    """Bind the real renderer tokenizer once, before any request is rendered.

    HF may legitimately reconstruct different backend JSON from tokenizer.json.
    A fresh *native* load from hash-bound source files is therefore the reference,
    rather than comparing loaded JSON directly with the on-disk JSON. Never use
    cached_tokenizer_from_config here: that may return the very mutated object
    whose independent binding is being checked.
    """
    from vllm.tokenizers import get_tokenizer

    base_renderer = getattr(online_renderer, "renderer", None)
    get_loaded = getattr(base_renderer, "get_tokenizer", None)
    if not callable(get_loaded):
        raise ValueError("native renderer must expose its loaded tokenizer")
    tokenizer = get_loaded()
    # Fail before a fresh reference load if its semantics cannot be inspected.
    actual = _tokenizer_semantics(tokenizer)
    location = source_tokenizer or getattr(tokenizer, "name_or_path", None)
    if not location:
        raise ValueError("bound native tokenizer source directory is required")
    source = Path(location)
    if "scheme31-source.json" in runtime.source_files_sha256:
        from .reference import validate_source_file_binding

        # Config-driven source profiles also bind optional HF loader inputs.
        # source_tokenizer identifies the original trusted snapshot even when
        # a tiny surrogate model supplies the serving weights/configuration.
        validate_source_file_binding(source, runtime.source_files_sha256)
    expected_files = {
        name: digest
        for name, digest in runtime.source_files_sha256.items()
        if name.startswith("tokenizer")
    }
    if not expected_files:
        raise ValueError("bound native tokenizer source checksums are required")
    try:
        for name, expected in expected_files.items():
            if Path(name).name != name or file_digest(source / name) != expected:
                raise ValueError("native tokenizer source differs from mixed artifact")
    except OSError:
        raise ValueError(
            "bound native tokenizer source files are unavailable"
        ) from None
    model = online_renderer.model_config
    # The artifact's bound rank semantics distinguish tiktoken from HF BPE;
    # an auxiliary tiktoken.model file alone does not change native loading.
    tiktoken_source = runtime.bpe_options["rank_kind"] == "token_rank"
    if getattr(model, "trust_remote_code", False) and not tiktoken_source:
        raise ValueError(
            "custom native tokenizer implementations require a binding adapter"
        )
    try:
        if tiktoken_source:
            from .scheme31_tiktoken_source import load_bound_native_tokenizer

            reference = load_bound_native_tokenizer(source, runtime.source_files_sha256)
        else:
            reference = get_tokenizer(
                source,
                tokenizer_mode=getattr(model, "tokenizer_mode", "auto"),
                runner_type=getattr(model, "runner_type", "generate"),
                revision=getattr(model, "tokenizer_revision", None),
                trust_remote_code=False,
                local_files_only=True,
            )
    except (ValueError, OSError, TypeError):
        raise ValueError(
            "bound native tokenizer reference could not be loaded"
        ) from None
    expected = _tokenizer_semantics(reference)
    if not hmac.compare_digest(actual, expected):
        raise ValueError("loaded native tokenizer semantics differ from bound source")
    # The native thread pool executes private deep copies. Its pickle contract
    # exposes the immutable source object used for those copies; check that too,
    # rather than trusting only a public backend attribute on the outer wrapper.
    from vllm.tokenizers.hf import ThreadSafeHFTokenizerMixin

    if isinstance(tokenizer, ThreadSafeHFTokenizerMixin):
        reduction = tokenizer.__reduce__()
        try:
            pool_source = reduction[1][0]
        except (TypeError, IndexError):
            raise ValueError(
                "native tokenizer pool has no supported source binding"
            ) from None
        if not hmac.compare_digest(_tokenizer_semantics(pool_source), expected):
            raise ValueError("native tokenizer pool differs from bound source")
    return tokenizer


def _validate_session_bindings(
    online_renderer, codec, registrar, permutation, runtime, source_tokenizer=None
):
    """Reject independently assembled components before exposing a session."""
    from .scheme31_trusted_loader import runtime_binding, validate_runtime_mapping

    validate_runtime_mapping(runtime, permutation)
    expected = runtime_binding(runtime)
    binding = getattr(codec, "binding", None)
    if any(
        getattr(binding, field, None) != expected[key]
        for field, key in (
            ("profile_id", "profile_id"),
            ("artifact_sha256", "artifact_sha256"),
            ("vocab_size", "model_vocab_size"),
        )
    ):
        raise ValueError("processed input codec differs from trusted runtime binding")
    if registrar is not None:
        registered_runtime = getattr(registrar, "runtime", None)
        if (
            registered_runtime is None
            or runtime_binding(registered_runtime) != expected
        ):
            raise ValueError(
                "constraint registrar differs from trusted runtime binding"
            )
        validate_runtime_mapping(runtime, getattr(registrar, "permutation", None))
    return _validate_native_tokenizer(online_renderer, runtime, source_tokenizer)


class TrustedNativeSession:
    """Reuse a configured native OnlineRenderer for every supported model.

    ``online_renderer`` owns model/template/parser selection and native media
    policy. ``reasoning_context`` is a trusted callback publishing immutable
    model/control configuration; it returns only a cloud-side context ID. No
    model name or six-marker Qwen table is embedded in this interface.
    """

    def __init__(
        self,
        online_renderer,
        codec,
        registrar,
        permutation,
        *,
        runtime,
        source_tokenizer=None,
        reasoning_context=None,
        default_sampling_params=None,
        native_text_output=False,
    ):
        # All expensive source/backend checks happen once at construction. A
        # session owns this fixed binding; do not mutate its tokenizer or replace
        # its registrar/mapping while it is serving requests.
        self.tokenizer = _validate_session_bindings(
            online_renderer, codec, registrar, permutation, runtime, source_tokenizer
        )
        self.runtime = runtime
        self.renderer = online_renderer
        self.codec = codec
        self.registrar = registrar
        self.permutation = permutation
        self.reasoning_context = reasoning_context
        self.default_sampling_params = dict(default_sampling_params or {})
        self.native_text_output = native_text_output

    @classmethod
    def from_startup(
        cls,
        online_renderer,
        codec,
        registrar=None,
        *,
        startup_manifest,
        trusted_root,
        source_tokenizer=None,
        debug_ab_validation=False,
        **options,
    ):
        """Resolve the private map from a manifest binding, never a cloud path.

        ``trusted_root`` is a local trusted-only registry. Its private location
        and mapping file are not added to the portable startup manifest.
        """
        from .scheme31_trusted_loader import load_trusted_runtime

        context = load_trusted_runtime(startup_manifest, trusted_root)
        if registrar is None and "constraint_backends" in context.manifest:
            from .scheme31_backend_router import TrustedBackendRouter

            tokenizer = online_renderer.renderer.get_tokenizer()
            location = source_tokenizer or getattr(tokenizer, "name_or_path", None)
            if not location:
                raise ValueError("bound native tokenizer source directory is required")
            registrar = TrustedBackendRouter.from_context(
                context,
                Path(location),
                debug_ab_validation=debug_ab_validation,
                native_tokenizer=tokenizer,
                model_config=online_renderer.model_config,
            )
        return cls(
            online_renderer,
            codec,
            registrar,
            context.permutation,
            runtime=context.runtime,
            source_tokenizer=source_tokenizer,
            **options,
        )

    async def prepare_chat(self, body: dict) -> PreparedNativeGeneration:
        """Run native chat/media preparation exactly once in the trusted process.

        This stage still limits n/beam/logprobs/echo to the previously reviewed
        execution shape. Their decision analysis is a separate design-only
        deliverable; accepting native fields here must not silently enable them.
        """
        value = normalize_stop_fields(body)
        if (
            value.get("n", 1) != 1
            or value.get("use_beam_search")
            or value.get("echo")
            or value.get("logprobs")
            or value.get("top_logprobs")
            or value.get("prompt_logprobs") is not None
        ):
            raise ValueError("candidate/output extensions are design-only in T05b")
        # These fields are not harmless presentation options: bad_words is
        # tokenized by InputProcessor, and free extra arguments can contain
        # original text or alter the engine input. Keep their future ID-based
        # adaptation explicit instead of leaking them through SamplingParams.
        if any(
            value.get(field)
            for field in (
                "bad_words",
                "vllm_xargs",
                "kv_transfer_params",
                "ec_transfer_params",
            )
        ):
            raise ValueError("unadapted native text/extra arguments are not supported")
        try:
            # Native Pydantic content iterators are consumed by the native
            # renderer. Do not deepcopy a validated request or hand-render MM.
            request = ChatCompletionRequest.model_validate(copy.deepcopy(value))
        except (ValueError, TypeError):
            raise ValueError("invalid native chat input") from None
        result = await self.renderer.render_chat(request, skip_mm_cache=True)
        if isinstance(result, ErrorResponse):
            raise ValueError("native chat preprocessing rejected the request")
        _, inputs = result
        if len(inputs) != 1:
            raise ValueError("one native processed chat input required")
        native_input = inputs[0]
        decoder = (
            native_input["decoder_prompt"]
            if native_input["type"] == "enc_dec"
            else native_input
        )
        prompt_ids = decoder["prompt_token_ids"]
        kwargs = self.renderer.effective_chat_template_kwargs(request)
        parser_cls = self.renderer.parser
        parser = (
            parser_cls(
                self.renderer.renderer.tokenizer,
                request.tools,
                model_config=self.renderer.model_config,
                chat_template_kwargs=kwargs,
            )
            if parser_cls is not None
            else None
        )
        # Mirror OpenAIServingChat: some native tool grammars include thinking,
        # while other requests ask the reasoner to decide from prompt IDs.
        reasoning_ended = request.resolve_reasoning_ended(parser, prompt_ids)
        context_kwargs = None
        if parser is not None and parser.reasoning_parser is not None:
            if self.reasoning_context is None:
                raise ValueError(
                    "native reasoning requires a published control context"
                )
            context_id = self.reasoning_context(
                self.renderer.renderer.tokenizer, {"chat_template_kwargs": kwargs}
            )
            context_kwargs = {"context_id": context_id}
        # Match OpenAIServingChat, including a model-specific output ceiling.
        # A fixed demo fallback (for example 50) would change native token IDs
        # by terminating otherwise-valid generations early.
        model_config = self.renderer.model_config
        override = (
            self.default_sampling_params.get("max_tokens")
            if model_config.generation_config not in ("auto", "vllm")
            else getattr(model_config, "override_generation_config", {}).get(
                "max_new_tokens"
            )
        )
        maximum = get_max_tokens(
            model_config.max_model_len,
            request.max_completion_tokens
            if request.max_completion_tokens is not None
            else request.max_tokens,
            extract_prompt_len(model_config, native_input),
            self.default_sampling_params,
            override,
            truncate_prompt_tokens=request.truncate_prompt_tokens,
        )
        params = request.to_sampling_params(maximum, self.default_sampling_params)
        effective = params.structured_outputs
        if effective is not None:
            entries = [
                (kind, getattr(effective, kind))
                for kind in (
                    "json",
                    "regex",
                    "choice",
                    "grammar",
                    "json_object",
                    "structural_tag",
                )
                if getattr(effective, kind, None) not in (None, False)
            ]
            if len(entries) != 1 or self.registrar is None:
                raise ValueError(
                    "one effective native constraint and registrar required"
                )
            kind, specification = entries[0]
            admitted = self.registrar.register(
                kind, specification, stop_token_ids=params.stop_token_ids
            )
            params.structured_outputs = StructuredOutputsParams(
                **admitted.mixed_request
            )
            if getattr(admitted, "route", None) is not None:
                from .scheme31_backend_router import merge_backend_route

                params.extra_args = merge_backend_route(
                    params.extra_args, admitted.route
                )
        if params.stop:
            if not self.native_text_output:
                raise ValueError("text stops require the bound mixed output decoder")
            params.stop = mixed_stop_strings(params.stop, self.permutation)
        # With no text-dependent stopping, ordinary output rendering can stay
        # entirely at the trusted consumer. This does not change sampled IDs.
        params.detokenize = bool(self.native_text_output)
        packet = self.codec.export_native(native_input)
        return PreparedNativeGeneration(packet, params, reasoning_ended, context_kwargs)

    async def generate(self, engine, body: dict, request_id: str):
        """Submit admitted data to an independently constructed mixed engine."""
        prepared = await self.prepare_chat(body)
        native_input = self.codec.decode(prepared.processed_input)
        async for output in engine.generate(
            native_input,
            prepared.sampling_params,
            request_id,
            reasoning_ended=prepared.reasoning_ended,
            reasoning_parser_kwargs=prepared.reasoning_parser_kwargs,
        ):
            yield output

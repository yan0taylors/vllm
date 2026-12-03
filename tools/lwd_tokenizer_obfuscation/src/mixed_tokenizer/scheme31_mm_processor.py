"""Native processor export and a cloud-side budget/profiling factory.

Only the trusted builder runs media processing. The runtime factory supplies
the same processed dummy tensors to native encoder profiling, and refuses raw
media requests. It does not replace model forwards or bypass encoder budgets.
"""

from __future__ import annotations

import copy
import hashlib
import os
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import msgspec
from vllm.multimodal.encoder_budget import get_mm_max_toks_per_item
from vllm.multimodal.processing.context import BaseProcessingInfo

from .codec import canonical_json, load_json, require_keys
from .scheme31_multimodal import ProcessedInputBinding, ProcessedInputCodec

MM_MANIFEST_ENV = "MIXED_TOKENIZER_MM_MANIFEST"
_FORMAT = "scheme31-native-mm-processor-v3"
_LEGACY_FORMAT = "scheme31-native-mm-processor-v2"


def _mm_config_digest(ctx, *, legacy=False):
    """Bind exported content, not unrelated service resource settings.

    Version 2 used the full MM configuration. Keep its exact validation for
    existing reviewed assets, while new version 3 allows cache/IPC changes to
    reuse identical dummy tensors. Dtype is explicit because native processor
    postprocessing casts floating dummy tensors to model_config.dtype.
    """
    from .scheme31_startup_inputs import semantic_mm_options

    value = (
        asdict(ctx.get_mm_config())
        if legacy
        else {
            "processor_options": semantic_mm_options(ctx.get_mm_config()),
            "dtype": str(getattr(ctx.model_config, "dtype", None)),
        }
    )
    return hashlib.sha256(canonical_json(value)).hexdigest()


def model_config_digest(config) -> str:
    """Bind semantic HF configuration, excluding its local filesystem spelling."""

    def stable(value):
        if isinstance(value, dict):
            return {
                key: stable(item)
                for key, item in value.items()
                if key != "_name_or_path"
            }
        if isinstance(value, (list, tuple)):
            return [stable(item) for item in value]
        return value

    value = config.to_dict() if hasattr(config, "to_dict") else config
    return hashlib.sha256(canonical_json(stable(value))).hexdigest()


@contextmanager
def _detached_processor_cache(processor):
    """Freeze self-contained artifacts: a cached item is a hole, not a payload.

    v0.32 dummy generation passes cache=None on each call; the LWD (pre-v0.32)
    line only has a processor-level cache, so identical dummy data processed a
    second time (e.g. the combined warmup after the per-modality exports) is a
    cache hit and comes back as a None mm_kwargs hole. Detach the cache while
    generating dummies so exported items always carry their full tensors.
    """
    cache = getattr(processor, "cache", None)
    if cache is None:
        yield
        return
    processor.cache = None
    try:
        yield
    finally:
        processor.cache = cache


def _native_dummy_mm_inputs(processor, mm_counts):
    """Generate the native profiling dummy inputs for one combined request.

    v0.32 exposes get_dummy_mm_inputs on the processor itself. The LWD
    (pre-v0.32) line exposes the identical operation on MULTIMODAL_REGISTRY:
    same max_model_len padding, same limit_per_prompt dummy options, and the
    same timing-disabled processor apply.
    """
    try:
        return processor.get_dummy_mm_inputs(mm_counts)
    except AttributeError:
        from vllm.multimodal import MULTIMODAL_REGISTRY

        with _detached_processor_cache(processor):
            return MULTIMODAL_REGISTRY.get_dummy_mm_inputs(
                processor.info.ctx.model_config,
                mm_counts=mm_counts,
                processor=processor,
            )


def export_processor_manifest(processor, binding, directory: Path) -> Path:
    """Freeze native max-size processed dummy inputs, one item per modality.

    Export at the actual deployment's max_model_len and multimodal options.
    A changed limit or processor configuration requires a new manifest. The
    original processor determines modalities and tensor field definitions.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    info = processor.info
    if (
        model_config_digest(info.ctx.model_config.hf_config)
        != binding.model_config_sha256
    ):
        raise ValueError("processor configuration differs from the bound model")
    if info.ctx.model_config.max_model_len != binding.max_prompt_tokens:
        raise ValueError("processor sequence limit differs from the bound limit")
    codec = ProcessedInputCodec(binding)
    limits = dict(info.allowed_mm_limits)
    supported = dict(info.supported_mm_limits)
    active = {
        modality: 1
        for modality in supported
        if limits.get(modality, 0) > 0 or info.ctx.get_mm_config().enable_mm_embeds
    }
    # Preserve the exact native budget policy. Some processors return analytic
    # maxima that are larger than one profiling dummy's token count; deriving
    # budgets from that dummy alone could silently under-allocate encoder cache.
    try:
        max_tokens = dict(get_mm_max_toks_per_item(processor, active, cache=None))
    except TypeError:
        # Pre-v0.32 (LWD line) signature: (model_config, mm_registry,
        # processor, mm_counts). Same budget policy, cache handled internally.
        from vllm.multimodal import MULTIMODAL_REGISTRY

        with _detached_processor_cache(processor):
            max_tokens = dict(
                get_mm_max_toks_per_item(
                    info.ctx.model_config,
                    MULTIMODAL_REGISTRY,
                    processor,
                    active,
                )
            )
    dummy = {}
    for index, modality in enumerate(supported):
        # Even embedding-only modalities need encoder-cache capacity. Native
        # budget policy decides whether the actual encoder tower runs.
        if (
            limits.get(modality, 0) <= 0
            and not info.ctx.get_mm_config().enable_mm_embeds
        ):
            continue
        native = _native_dummy_mm_inputs(processor, {modality: 1})
        exported = codec.export_native(native, profiling_dummy=True)
        filename = f"dummy-{index}.bin"
        (directory / filename).write_bytes(exported)
        dummy[modality] = {
            "file": filename,
            "sha256": hashlib.sha256(exported).hexdigest(),
        }
        positions = native["mm_placeholders"].get(modality, [])
        if len(positions) != 1:
            raise ValueError("native dummy must expose exactly one modality item")
    if not dummy:
        raise ValueError("native processor has no enabled multimodal items")
    # Renderer warm-up asks for all enabled modalities together. Export that
    # exact native result as well; concatenating per-modality tensors or guessed
    # placeholder positions would change the processor's semantics.
    warmup = None
    warmup_counts = {key: 1 for key, count in limits.items() if count > 0}
    if len(warmup_counts) > 1:
        exported = codec.export_native(
            _native_dummy_mm_inputs(processor, warmup_counts),
            profiling_dummy=True,
        )
        filename = "dummy-warmup.bin"
        (directory / filename).write_bytes(exported)
        warmup = {
            "counts": warmup_counts,
            "file": filename,
            "sha256": hashlib.sha256(exported).hexdigest(),
        }
    manifest = {
        "format": _FORMAT,
        "binding": msgspec.to_builtins(binding),
        "supported_limits": supported,
        "allowed_limits": limits,
        "max_tokens_per_item": max_tokens,
        "skip_prompt_length_check": bool(info.skip_prompt_length_check),
        "dummy": dummy,
        "warmup_dummy": warmup,
        "mm_config_sha256": _mm_config_digest(info.ctx),
        "native_processor_class": (
            f"{type(processor).__module__}.{type(processor).__qualname__}"
        ),
    }
    path = directory / "manifest.json"
    path.write_bytes(canonical_json(manifest))
    return path


class _ProcessedInfo(BaseProcessingInfo):
    def __init__(self, ctx, manifest):
        super().__init__(ctx)
        self.manifest = manifest

    def get_supported_mm_limits(self):
        return dict(self.manifest["supported_limits"])

    @property
    def skip_prompt_length_check(self):
        return self.manifest["skip_prompt_length_check"]

    def get_mm_max_tokens_per_item(self, seq_len, mm_counts):
        if seq_len != self.ctx.model_config.max_model_len:
            raise ValueError("multimodal budget sequence limit changed")
        values = self.manifest["max_tokens_per_item"]
        if set(mm_counts) - set(values):
            raise ValueError("unexported multimodal budget requested")
        return {modality: values[modality] for modality in mm_counts}

    def get_hf_processor(self, **kwargs):
        raise ValueError(
            "cloud processed-input mode cannot create a raw media processor"
        )


class _ProfilingRequest:
    """Marker for the LWD-line (pre-v0.32) registry call chain.

    That line builds dummy inputs via processor.dummy_inputs followed by
    processor.apply; both steps must resolve to the exported native dummy
    instead of raw media processing.
    """

    __slots__ = ("seq_len", "mm_counts")

    def __init__(self, seq_len, mm_counts):
        self.seq_len = seq_len
        self.mm_counts = dict(mm_counts)


class _ProcessedDummyInputs:
    """Registry adapter for the LWD (pre-v0.32) line; v0.32 never consults it."""

    def __init__(self, processor):
        self.processor = processor

    def get_dummy_processor_inputs(self, seq_len, mm_counts, mm_options):
        # Dummy option overrides cannot alter the frozen exported tensors.
        del mm_options
        return _ProfilingRequest(seq_len, mm_counts)


class _ProcessedProcessor:
    """Provide trusted native dummy inputs; all online preprocessing is denied."""

    requires_tokenizer = False
    # The renderer reads processor.cache when clearing caches; frozen dummy
    # artifacts are self-contained, so this processor has no cache.
    cache = None

    def __init__(self, info, path, codec):
        self.info, self.path, self.codec = info, path, codec
        self._dummy = {}
        self._warmup = None

        def load(item):
            filename = item["file"]
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ValueError("invalid multimodal dummy filename")
            raw = (path.parent / filename).read_bytes()
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError("multimodal dummy checksum mismatch")
            # Checksum-bound frozen profiling dummy: the native over-budget
            # artifact may exceed the request sequence limit (see _check_ids).
            return codec.decode(raw, enforce_limit=False)

        for modality, item in info.manifest["dummy"].items():
            self._dummy[modality] = load(item)
        if info.manifest["warmup_dummy"] is not None:
            self._warmup = load(info.manifest["warmup_dummy"])

    def _check_profiling_window(self, value, bound):
        # The native export was produced at full context. A smaller profiling
        # window must not truncate an encoder item's tensor/placeholder.
        if len(value["prompt_token_ids"]) > self.info.ctx.model_config.max_model_len:
            # Over-budget native dummy: the native registry never truncates it
            # and native profiling consumes its tensors regardless of the
            # window (only mm_kwargs reach the encoder), so serve it as-is.
            return
        positions = [
            item for items in value["mm_placeholders"].values() for item in items
        ]
        if any(position.offset + position.length > bound for position in positions):
            raise ValueError("exported multimodal dummy exceeds profiling window")

    def get_dummy_mm_inputs(self, mm_counts, *, cache=None, scheduler_config=None):
        # Native MultiModalBudget profiles one modality/item and batches copies
        # itself. Renderer warm-up uses the separately exported combined input.
        selected = [modality for modality, count in mm_counts.items() if count]
        warmup = self.info.manifest["warmup_dummy"]
        if warmup is not None and dict(mm_counts) == warmup["counts"]:
            value = copy.deepcopy(self._warmup)
        elif (
            len(selected) == 1
            and mm_counts[selected[0]] == 1
            and selected[0] in self._dummy
        ):
            value = copy.deepcopy(self._dummy[selected[0]])
        else:
            raise ValueError("profiling request has no exported native dummy")
        if scheduler_config is not None and scheduler_config.enable_chunked_prefill:
            self._check_profiling_window(
                value,
                min(
                    self.info.ctx.model_config.max_model_len,
                    scheduler_config.max_num_batched_tokens,
                ),
            )
        return value

    @property
    def dummy_inputs(self):
        # The LWD (pre-v0.32) line drives profiling through this attribute
        # instead of calling get_dummy_mm_inputs on the processor directly.
        return _ProcessedDummyInputs(self)

    def _serve_profiling_request(self, request):
        value = self.get_dummy_mm_inputs(request.mm_counts)
        # The LWD-line registry already clamped seq_len to the profiling window.
        self._check_profiling_window(
            value, min(self.info.ctx.model_config.max_model_len, request.seq_len)
        )
        return value

    def apply(self, *args, **kwargs):
        request = args[0] if args else kwargs.get("inputs")
        if isinstance(request, _ProfilingRequest):
            return self._serve_profiling_request(request)
        raise ValueError("submit a bound processed EngineInput, not raw media")

    def __call__(self, *args, **kwargs):
        return self.apply(*args, **kwargs)


def factory_from_environment(ctx, facade):
    """Optional tokenizer hook used by the pinned native registry factory.

    Returning None retains the native factory when the feature is not enabled.
    The environment is a startup deployment setting, never request metadata.
    """
    selected = os.environ.get(MM_MANIFEST_ENV)
    if not selected:
        return None
    path = Path(selected).resolve()
    manifest = require_keys(
        load_json(path),
        {
            "format",
            "binding",
            "supported_limits",
            "allowed_limits",
            "max_tokens_per_item",
            "skip_prompt_length_check",
            "dummy",
            "warmup_dummy",
            "mm_config_sha256",
            "native_processor_class",
        },
        "multimodal processor manifest",
    )
    if manifest["format"] not in {_FORMAT, _LEGACY_FORMAT}:
        raise ValueError("unknown multimodal processor manifest")
    binding = msgspec.convert(manifest["binding"], ProcessedInputBinding, strict=True)
    runtime = facade.mixed
    if (
        binding.profile_id != runtime.profile_id
        or binding.artifact_sha256 != runtime.artifact_digest
        or binding.vocab_size != runtime.model_vocab_size
        or binding.max_prompt_tokens != ctx.model_config.max_model_len
        or binding.model_config_sha256
        != model_config_digest(ctx.model_config.hf_config)
        or manifest["mm_config_sha256"]
        != _mm_config_digest(ctx, legacy=manifest["format"] == _LEGACY_FORMAT)
    ):
        raise ValueError("multimodal processor manifest differs from the deployment")
    if type(manifest["skip_prompt_length_check"]) is not bool:
        raise ValueError("invalid multimodal length policy")
    for modality, limit in manifest["supported_limits"].items():
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("invalid supported multimodal limit")
        actual = ctx.get_mm_config().get_limit_per_prompt(modality)
        actual = actual if limit is None else min(actual, limit)
        if manifest["allowed_limits"].get(modality) != actual:
            raise ValueError("multimodal item limits changed after export")
    for count in manifest["max_tokens_per_item"].values():
        if type(count) is not int or not 0 <= count <= 2**31 - 1:
            raise ValueError("invalid multimodal token budget")
    codec = ProcessedInputCodec(binding)

    def make_info(context):
        return _ProcessedInfo(context, manifest)

    return SimpleNamespace(
        info=make_info,
        dummy_inputs=lambda info: None,
        processor=lambda info, _dummy, **_: _ProcessedProcessor(info, path, codec),
        # The LWD (pre-v0.32) line passes cache= when building the processor;
        # frozen dummy exports need no processor cache, so it is ignored.
        build_processor=lambda context, **_: _ProcessedProcessor(
            make_info(context), path, codec
        ),
    )

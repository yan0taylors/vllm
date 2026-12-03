"""Bound, non-pickle transport of native, already processed vLLM inputs.

This is a separate trusted-processor API. Ordinary text requests still use the
mixed BPE envelope. Here the native processor has already chosen final IDs and
expanded media placeholders; repeating that work in the cloud is incorrect.
"""

from __future__ import annotations

import math
import re
import struct
from collections.abc import Mapping

import msgspec
import torch
from vllm.multimodal.inputs import MultiModalKwargsItems, PlaceholderRange
from vllm.v1.serial_utils import CUSTOM_TYPE_RAW_VIEW, MsgpackDecoder, MsgpackEncoder

from .codec import require_sha256
from .runtime import validate_profile_id

_MAGIC = b"SCHEME31-PROCESSED-1\n"
_NAME = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")
_DTYPES = {
    name: getattr(torch, name)
    for name in (
        "bool",
        "uint8",
        "int8",
        "int16",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    )
}


class ProcessedInputBinding(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Expected deployment identity, supplied locally rather than by a request."""

    profile_id: str
    artifact_sha256: str
    model_config_sha256: str
    processor_sha256: str
    vocab_size: int
    max_prompt_tokens: int
    max_payload_bytes: int = 1024 * 1024 * 1024

    def __post_init__(self):
        validate_profile_id(self.profile_id)
        for value in (
            self.artifact_sha256,
            self.model_config_sha256,
            self.processor_sha256,
        ):
            require_sha256(value, "processed input binding")
        for value in (self.vocab_size, self.max_prompt_tokens, self.max_payload_bytes):
            if type(value) is not int or value <= 0:
                raise ValueError("processed input limits must be positive integers")


class _InputNode(msgspec.Struct, forbid_unknown_fields=True):
    type: str
    prompt_token_ids: list[int] | None = None
    encoder_prompt_token_ids: list[int] | None = None
    mm_kwargs: MultiModalKwargsItems | None = None
    mm_hashes: dict[str, list[str]] | None = None
    mm_placeholders: dict[str, list[PlaceholderRange]] | None = None
    encoder: _InputNode | None = None
    decoder: _InputNode | None = None


class _Envelope(msgspec.Struct, forbid_unknown_fields=True):
    binding: ProcessedInputBinding
    input: _InputNode


def _check_ids(ids, binding, *, enforce_limit=True):
    if not isinstance(ids, list):
        raise ValueError("invalid processed token sequence")
    # The native profiling dummy can legitimately exceed the deployment's
    # sequence limit: native profiling over-provisions encoder memory for
    # max-size items even when no valid request could fit one. Only the
    # request transport path enforces the sequence limit.
    if enforce_limit and len(ids) > binding.max_prompt_tokens:
        raise ValueError("invalid processed token sequence")
    if any(type(tid) is not int or not 0 <= tid < binding.vocab_size for tid in ids):
        raise ValueError("processed token ID is out of range")


def _tensor_size(dtype, shape, limit):
    if dtype not in _DTYPES or not isinstance(shape, (tuple, list)) or len(shape) > 8:
        raise ValueError("unsupported processed tensor dtype or rank")
    if any(type(size) is not int or size < 0 or size > limit for size in shape):
        raise ValueError("invalid processed tensor shape")
    nbytes = math.prod(shape) * _DTYPES[dtype].itemsize
    if nbytes > limit:
        raise ValueError("processed tensor exceeds the payload limit")
    return nbytes


def _check_nested_data(value, limit, depth=0):
    if depth > 16:
        raise ValueError("processed tensor nesting exceeds the limit")
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or value.layout != torch.strided:
            raise ValueError("processed transport requires dense CPU tensors")
        _tensor_size(str(value.dtype).removeprefix("torch."), value.shape, limit)
    elif type(value) in (int, float):
        if not math.isfinite(value):
            raise ValueError("non-finite multimodal metadata")
    elif isinstance(value, (list, tuple)):
        if len(value) > limit:
            raise ValueError("processed tensor list exceeds the limit")
        for item in value:
            _check_nested_data(item, limit, depth + 1)
    else:
        # None refers to another engine's cache and is not a portable payload.
        raise ValueError("processed multimodal data must be present numeric tensors")


def _validate_node(node, binding, depth=0, *, enforce_limit=True):
    if depth > 1:
        raise ValueError("nested encoder-decoder inputs are unsupported")
    if node.type == "enc_dec":
        if (
            node.encoder is None
            or node.decoder is None
            or any(
                value is not None
                for value in (
                    node.prompt_token_ids,
                    node.encoder_prompt_token_ids,
                    node.mm_kwargs,
                    node.mm_hashes,
                    node.mm_placeholders,
                )
            )
        ):
            raise ValueError("invalid encoder-decoder processed input")
        _validate_node(node.encoder, binding, depth + 1, enforce_limit=enforce_limit)
        _validate_node(node.decoder, binding, depth + 1, enforce_limit=enforce_limit)
        if (
            node.encoder.type == "multimodal"
            and node.encoder.encoder_prompt_token_ids is None
        ):
            raise ValueError("native multimodal encoder IDs are required")
        return
    if (
        node.type not in {"token", "multimodal"}
        or node.encoder is not None
        or node.decoder is not None
    ):
        raise ValueError("unsupported processed input type")
    _check_ids(node.prompt_token_ids, binding, enforce_limit=enforce_limit)
    if node.encoder_prompt_token_ids is not None:
        if node.type != "multimodal":
            raise ValueError("encoder IDs require native multimodal input")
        _check_ids(
            node.encoder_prompt_token_ids, binding, enforce_limit=enforce_limit
        )
    if node.type == "token":
        if any(
            value is not None
            for value in (node.mm_kwargs, node.mm_hashes, node.mm_placeholders)
        ):
            raise ValueError("text token input cannot carry multimodal fields")
        return
    if node.mm_kwargs is None or node.mm_hashes is None or node.mm_placeholders is None:
        raise ValueError("complete native multimodal fields are required")
    for mapping in (node.mm_kwargs, node.mm_hashes, node.mm_placeholders):
        if any(not isinstance(key, str) or not _NAME.fullmatch(key) for key in mapping):
            raise ValueError("invalid multimodal metadata name")
    # Native dummy builders retain empty hash entries for disabled modalities
    # (e.g. video=[] while only image kwargs/placeholders are present). Compare
    # nonempty item sets; retaining these empty native entries is lossless.
    modalities = {key for key, items in node.mm_kwargs.items() if items}
    if (
        not modalities
        or modalities != {key for key, items in node.mm_hashes.items() if items}
        or modalities != {key for key, items in node.mm_placeholders.items() if items}
    ):
        raise ValueError("multimodal fields have different modality sets")
    ranges = []
    # EncDec placeholders refer to the encoder sequence, not decoder IDs.
    positions_ids = node.encoder_prompt_token_ids or node.prompt_token_ids
    for modality in modalities:
        if not isinstance(modality, str) or not _NAME.fullmatch(modality):
            raise ValueError("invalid multimodal metadata name")
        items, hashes, positions = (
            node.mm_kwargs[modality],
            node.mm_hashes[modality],
            node.mm_placeholders[modality],
        )
        if not items or len(items) != len(hashes) or len(items) != len(positions):
            raise ValueError("multimodal item, hash and placeholder counts differ")
        for item, digest, position in zip(items, hashes, positions, strict=True):
            if (
                item is None
                or not isinstance(digest, str)
                or not _NAME.fullmatch(digest)
            ):
                raise ValueError("missing multimodal item or invalid cache identity")
            if (
                type(position.offset) is not int
                or type(position.length) is not int
                or position.offset < 0
                or position.length <= 0
            ):
                raise ValueError("invalid multimodal placeholder range")
            end = position.offset + position.length
            if end > len(positions_ids):
                raise ValueError("multimodal placeholder exceeds prompt IDs")
            ranges.append((position.offset, end))
            if position.is_embed is not None:
                mask = position.is_embed
                if (
                    mask.device.type != "cpu"
                    or mask.dtype != torch.bool
                    or tuple(mask.shape) != (position.length,)
                ):
                    raise ValueError("invalid multimodal embedding-position mask")
            for key, elem in item.items():
                if not isinstance(key, str) or not _NAME.fullmatch(key):
                    raise ValueError("invalid multimodal tensor field name")
                _check_nested_data(elem.data, binding.max_payload_bytes)
    ranges.sort()
    if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
        raise ValueError("multimodal placeholders overlap")


def _to_node(value):
    if not isinstance(value, Mapping):
        raise ValueError("native processed input must be a mapping")
    kind = value.get("type")
    if kind == "enc_dec":
        if set(value) != {"type", "encoder_prompt", "decoder_prompt"}:
            raise ValueError("unexpected encoder-decoder input fields")
        return _InputNode(
            kind,
            encoder=_to_node(value["encoder_prompt"]),
            decoder=_to_node(value["decoder_prompt"]),
        )
    allowed = {
        "type",
        "prompt_token_ids",
        "encoder_prompt_token_ids",
        "mm_kwargs",
        "mm_hashes",
        "mm_placeholders",
    }
    if set(value) - allowed:
        raise ValueError("processed input contains text or unsupported metadata")
    fields = dict(value)
    if "mm_kwargs" in fields:
        fields["mm_kwargs"] = MultiModalKwargsItems(fields["mm_kwargs"])
    return _InputNode(**fields)


def _from_node(node):
    if node.type == "enc_dec":
        return {
            "type": "enc_dec",
            "encoder_prompt": _from_node(node.encoder),
            "decoder_prompt": _from_node(node.decoder),
        }
    result = {"type": node.type, "prompt_token_ids": node.prompt_token_ids}
    for field in (
        "encoder_prompt_token_ids",
        "mm_kwargs",
        "mm_hashes",
        "mm_placeholders",
    ):
        value = getattr(node, field)
        if value is not None:
            result[field] = value
    return result


def strip_native_prompt_text(value):
    """Trusted export only: remove optional original text and arrival metadata."""
    result = dict(value)
    result.pop("arrival_time", None)
    result.pop("prompt", None)
    if result.get("type") == "enc_dec":
        result["encoder_prompt"] = strip_native_prompt_text(result["encoder_prompt"])
        result["decoder_prompt"] = strip_native_prompt_text(result["decoder_prompt"])
    else:
        result.pop("encoder_prompt", None)
    return result


class _SafeEncoder(MsgpackEncoder):
    def enc_hook(self, obj):
        # Never allow the native optional pickle fallback, even if an unrelated
        # application set VLLM_ALLOW_INSECURE_SERIALIZATION in its environment.
        from vllm.multimodal.inputs import MultiModalKwargsItem

        if not isinstance(
            obj, (torch.Tensor, MultiModalKwargsItems, MultiModalKwargsItem, slice)
        ):
            raise TypeError("unsupported processed transport object")
        return super().enc_hook(obj)


class _SafeDecoder(MsgpackDecoder):
    def __init__(self, limit):
        self.limit = limit
        self.decoded_tensor_bytes = 0
        super().__init__(_Envelope, share_mem=False)

    def ext_hook(self, code, data):
        if code != CUSTOM_TYPE_RAW_VIEW:
            raise ValueError("only raw numeric buffers are permitted")
        return data

    def _decode_tensor(self, value):
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ValueError("invalid processed tensor descriptor")
        dtype, shape, data = value
        nbytes = _tensor_size(dtype, shape, self.limit)
        self.decoded_tensor_bytes += nbytes
        if self.decoded_tensor_bytes > self.limit:
            raise ValueError("decoded tensors exceed the aggregate payload limit")
        if type(data) is int:
            if not 1 <= data < len(self.aux_buffers):
                raise ValueError("invalid tensor buffer index")
            buffer = self.aux_buffers[data]
        elif isinstance(data, (bytes, bytearray, memoryview)):
            buffer = data
        else:
            raise ValueError("unsupported tensor transport descriptor")
        if memoryview(buffer).nbytes != nbytes:
            raise ValueError("tensor buffer size differs from dtype and shape")
        return super()._decode_tensor(value)

    def _decode_mm_field_elem(self, value):
        if not isinstance(value, dict) or set(value) != {"data", "field"}:
            raise ValueError("invalid multimodal field descriptor")
        field = value["field"]
        if not isinstance(field, (list, tuple)) or len(field) != 2:
            raise ValueError("invalid multimodal field factory")
        name, kwargs = field
        allowed = {
            "batched": {"keep_on_cpu"},
            "shared": {"keep_on_cpu", "batch_size"},
            "flat": {"keep_on_cpu", "slices", "dim"},
        }
        if (
            name not in allowed
            or not isinstance(kwargs, dict)
            or set(kwargs) != allowed[name]
        ):
            raise ValueError("unsupported multimodal field factory")
        if type(kwargs["keep_on_cpu"]) is not bool:
            raise ValueError("invalid multimodal field device metadata")
        if name == "shared" and (
            type(kwargs["batch_size"]) is not int
            or not 0 < kwargs["batch_size"] <= self.limit
        ):
            raise ValueError("invalid shared multimodal field size")
        if name == "flat":
            if type(kwargs["dim"]) is not int or not 0 <= kwargs["dim"] < 8:
                raise ValueError("invalid flat multimodal field dimension")
            self._validate_slices(kwargs["slices"])
        return super()._decode_mm_field_elem(value)

    def _validate_slices(self, value, depth=0):
        if depth > 8 or not isinstance(value, (list, tuple)) or not value:
            raise ValueError("invalid multimodal slicing metadata")
        if all(item is None or type(item) is int for item in value):
            if (
                len(value) != 3
                or value[2] == 0
                or any(item is not None and abs(item) > self.limit for item in value)
            ):
                raise ValueError("invalid multimodal slice bounds")
        else:
            for item in value:
                self._validate_slices(item, depth + 1)


class ProcessedInputCodec:
    """Serialize final native inputs; decoding never invokes a tokenizer."""

    def __init__(self, binding: ProcessedInputBinding):
        self.binding = binding

    def encode(self, engine_input, *, enforce_limit=True) -> bytes:
        node = _to_node(engine_input)
        _validate_node(node, self.binding, enforce_limit=enforce_limit)
        buffers = _SafeEncoder().encode(_Envelope(self.binding, node))
        if len(buffers) > 4096:
            raise ValueError("too many processed tensor buffers")
        header = _MAGIC + struct.pack(">I", len(buffers))
        lengths = b"".join(struct.pack(">Q", memoryview(buf).nbytes) for buf in buffers)
        size = (
            len(header) + len(lengths) + sum(memoryview(buf).nbytes for buf in buffers)
        )
        if size > self.binding.max_payload_bytes:
            raise ValueError("processed payload exceeds the bound limit")
        return header + lengths + b"".join(bytes(buf) for buf in buffers)

    def decode(self, payload: bytes, *, enforce_limit=True):
        if (
            not isinstance(payload, bytes)
            or len(payload) > self.binding.max_payload_bytes
            or not payload.startswith(_MAGIC)
        ):
            raise ValueError("invalid processed input envelope")
        position = len(_MAGIC)
        if len(payload) < position + 4:
            raise ValueError("truncated processed input header")
        count = struct.unpack_from(">I", payload, position)[0]
        position += 4
        if not 1 <= count <= 4096 or len(payload) < position + count * 8:
            raise ValueError("invalid processed buffer table")
        lengths = struct.unpack_from(f">{count}Q", payload, position)
        position += count * 8
        if position + sum(lengths) != len(payload):
            raise ValueError("processed buffer table does not match the payload")
        buffers = []
        view = memoryview(payload)
        for size in lengths:
            buffers.append(view[position : position + size])
            position += size
        envelope = _SafeDecoder(self.binding.max_payload_bytes).decode(buffers)
        if envelope.binding != self.binding:
            raise ValueError("processed input belongs to another deployment")
        _validate_node(envelope.input, self.binding, enforce_limit=enforce_limit)
        return _from_node(envelope.input)

    def export_native(self, engine_input, *, profiling_dummy=False) -> bytes:
        return self.encode(
            strip_native_prompt_text(engine_input),
            enforce_limit=not profiling_dummy,
        )

    def export_prompt(self, renderer, parsed_prompt, tokenization_params=None) -> bytes:
        """Run the actual trusted native renderer including its MM processor."""
        params = tokenization_params or renderer.default_cmpl_tok_params
        (engine_input,) = renderer.render_cmpl([parsed_prompt], params)
        return self.export_native(engine_input)

    def add_request(self, engine, payload, params, request_id):
        """Use the native LLMEngine/InputProcessor entry, not TokensPrompt."""
        return engine.add_request(request_id, self.decode(payload), params)

    async def generate(self, engine, payload, params, request_id):
        """AsyncLLM handles EngineInput directly and preserves native sampling."""
        async for output in engine.generate(self.decode(payload), params, request_id):
            yield output

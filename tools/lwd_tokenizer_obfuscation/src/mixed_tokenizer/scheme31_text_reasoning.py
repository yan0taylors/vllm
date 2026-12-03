"""Bound native text-driven reasoning gates, without cloud plaintext decoding.

Only sampling-related gate decisions run here. Trusted output rendering keeps
the original native parser; these cloud instances deliberately reject output
extraction. Current decoding equivalence is restricted to the T05 ByteLevel
contract, not arbitrary model tokenizers or arbitrary HF regex configurations.
"""

from __future__ import annotations

import copy
import json
import os
from functools import lru_cache
from pathlib import Path

from vllm.parser.chat_parsing.response_templates import (
    ResponseTemplate,
    ResponseTemplateField,
)
from vllm.parser.response_template import ResponseTemplateReasoningParser
from vllm.reasoning import muse_glimmer_reasoning_parser as muse
from vllm.reasoning.abs_reasoning_parsers import ReasoningParser

from .codec import canonical_json, digest_json, load_json, parse_json
from .permutation import BytePermutation
from .scheme31_detokenizer import (
    TEXT_CONFIG_ENV,
    _load_context,
    build_text_config,
    replacement_coordinates,
)
from .scheme31_native_reasoning import (
    NativeControlError,
    _marker_envelope,
    native_control_fingerprint,
)
from .scheme31_protocol_regex import ProtocolRegexCompiler, load_protocol_regex

TEXT_REASONING_FORMAT = "scheme31-text-reasoning-v1"
MAX_TEXT_CONTEXT_BYTES = 16 * 1024 * 1024


def _fail(code):
    raise NativeControlError(code)


@lru_cache(maxsize=4)
def _compiler(table):
    # Trusted-only cache. Cloud creation never receives or invokes this table.
    return ProtocolRegexCompiler(BytePermutation(table))


def _export_regex(compiled, compiler):
    if compiled is None:
        return None
    return compiler.compile(compiled.pattern, compiled.flags)


def _export_literals(values, compiler):
    return None if values is None else [compiler.map_text(value) for value in values]


def _export_template(template, compiler):
    fields = []
    for name, field in template.fields.items():
        fields.append(
            {
                "name": name,
                "open_re": _export_regex(field.open_re, compiler),
                "open_literals": _export_literals(field.open_literals, compiler),
                "open_literal_can_extend": field.open_literal_can_extend,
                "close_re": _export_regex(field.close_re, compiler),
                "close_literals": _export_literals(field.close_literals, compiler),
                "close_literal_can_extend": field.close_literal_can_extend,
                "repeats": field.repeats,
                "optional": field.optional,
            }
        )
    return {
        "fields": fields,
        "implicit": template.implicit,
        "start_anchor_re": _export_regex(template.start_anchor_re, compiler),
        "start_anchor_literals": _export_literals(
            template.start_anchor_literals, compiler
        ),
    }


def _load_template(value):
    fields = {}
    for item in value["fields"]:
        # Gate projection only: native _reasoning_has_ended treats close and
        # malformed identically. Both reset ResponseParser to the same implicit
        # state; its watchlist does not depend on parsed values or transforms.
        field = ResponseTemplateField(
            name=item["name"],
            open_re=None
            if item["open_re"] is None
            else load_protocol_regex(item["open_re"]),
            open_literals=item["open_literals"],
            open_literal_can_extend=item["open_literal_can_extend"],
            close_re=None
            if item["close_re"] is None
            else load_protocol_regex(item["close_re"]),
            close_literals=item["close_literals"],
            close_literal_can_extend=item["close_literal_can_extend"],
            content="text",
            content_args={},
            repeats=item["repeats"],
            join=None,
            optional=item["optional"],
            transform=None,
            transform_each=False,
        )
        fields[field.name] = field
    return ResponseTemplate(
        defaults={},
        fields=fields,
        start_anchor_re=load_protocol_regex(value["start_anchor_re"]),
        implicit=value["implicit"],
        start_anchor_literals=value["start_anchor_literals"],
    )


def build_text_reasoning_context(
    runtime,
    original_tokenizer,
    parser_name,
    permutation,
    *,
    parser_kwargs=None,
    marker_envelope_factory=None,
):
    """Trusted export of native gate configuration, never original patterns."""
    if parser_name not in {"muse_glimmer", "hf"}:
        _fail("UNKNOWN_TEXT_REASONER")
    supplied = parser_kwargs or {}
    if not isinstance(supplied, dict) or supplied.keys() - {
        "response_template",
        "chat_template_kwargs",
    }:
        _fail("UNSUPPORTED_TEXT_REASONER_KWARGS")
    try:
        decoder = original_tokenizer._tokenizer.decoder
        decoder_state = json.loads(decoder.__getstate__())
    except (AttributeError, TypeError, ValueError):
        _fail("TEXT_REASONER_REQUIRES_BYTELEVEL")
    if decoder_state.get("type") != "ByteLevel":
        _fail("TEXT_REASONER_REQUIRES_BYTELEVEL")
    if parser_name == "muse_glimmer" and getattr(
        original_tokenizer, "clean_up_tokenization_spaces", False
    ):
        _fail("MUSE_TEXT_CLEANUP_NOT_SUPPORTED")
    text_config = build_text_config(runtime, permutation)
    compiler = _compiler(permutation.table)
    native_cls = (
        muse.MuseGlimmerReasoningParser
        if parser_name == "muse_glimmer"
        else ResponseTemplateReasoningParser
    )
    try:
        reference = native_cls(original_tokenizer, **copy.deepcopy(supplied))
    except (TypeError, ValueError):
        _fail("INVALID_NATIVE_TEXT_REASONER_CONFIGURATION")
    startup = {}
    for name in ("reasoning_start_str", "reasoning_end_str"):
        marker = getattr(reference, name)
        ids = (
            list(original_tokenizer.encode(marker, add_special_tokens=False))
            if marker
            else []
        )
        startup[name] = _marker_envelope(runtime, marker, ids, marker_envelope_factory)
    if parser_name == "muse_glimmer":
        gate = {
            "regexes": {
                "channel": _export_regex(muse._CHANNEL_HEADER_RE, compiler),
                "closed": _export_regex(muse._STRIP_REASONING_RE, compiler),
                "open": _export_regex(muse._STRIP_OPEN_REASONING_RE, compiler),
            },
            "literals": {
                key: compiler.map_text(value)
                for key, value in {
                    "assistant": muse._ASSISTANT_TURN_OPEN,
                    "function": muse._FUNCTION_CALLS_OPEN,
                    "invoke": "<atem:invoke",
                    "self": "self",
                    "user": "user",
                }.items()
            },
        }
    else:
        gate = {
            "template": _export_template(reference.response_template, compiler),
            "thinking_disabled": reference._thinking_disabled,
            "reasoning_end_ids": reference._reasoning_end_ids,
        }
    result = {
        "format": TEXT_REASONING_FORMAT,
        "parser_name": parser_name,
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "model_vocab_size": runtime.model_vocab_size,
        "native_source_sha256": native_control_fingerprint(),
        "text_config_sha256": digest_json(text_config),
        "decoder_contract": "t05-bytelevel-mu-v1",
        "startup": startup,
        "gate": gate,
    }
    if len(canonical_json(result)) > MAX_TEXT_CONTEXT_BYTES:
        _fail("TEXT_REASONER_CONTEXT_TOO_LARGE")
    result["context_id"] = digest_json(result)
    return result


def _validate_text_reasoning_context(context, runtime):
    raw = canonical_json(context)
    if len(raw) > MAX_TEXT_CONTEXT_BYTES:
        _fail("TEXT_REASONER_CONTEXT_TOO_LARGE")
    value = parse_json(raw)
    expected = {
        "format",
        "parser_name",
        "profile_id",
        "artifact_sha256",
        "model_vocab_size",
        "native_source_sha256",
        "text_config_sha256",
        "decoder_contract",
        "startup",
        "gate",
        "context_id",
    }
    if not isinstance(value, dict) or value.keys() != expected:
        _fail("INVALID_TEXT_REASONER_CONTEXT")
    context_id = value.pop("context_id")
    if context_id != digest_json(value):
        _fail("TEXT_REASONER_CONTEXT_DIGEST_MISMATCH")
    if (
        value["format"] != TEXT_REASONING_FORMAT
        or value["parser_name"] not in {"hf", "muse_glimmer"}
        or value["profile_id"] != runtime.profile_id
        or value["artifact_sha256"] != runtime.artifact_digest
        or value["model_vocab_size"] != runtime.model_vocab_size
        or value["native_source_sha256"] != native_control_fingerprint()
        or value["decoder_contract"] != "t05-bytelevel-mu-v1"
    ):
        _fail("TEXT_REASONER_BINDING_MISMATCH")
    if value["startup"].keys() != {"reasoning_start_str", "reasoning_end_str"}:
        _fail("INVALID_TEXT_STARTUP_MARKERS")
    for marker in value["startup"].values():
        if marker is not None and not isinstance(marker, str):
            _fail("INVALID_TEXT_STARTUP_MARKERS")
    if value["parser_name"] == "hf":
        gate = value["gate"]
        if not isinstance(gate, dict) or gate.keys() != {
            "template",
            "thinking_disabled",
            "reasoning_end_ids",
        }:
            _fail("INVALID_HF_GATE_FIELDS")
        template = gate["template"]
        if not isinstance(template, dict) or template.keys() != {
            "fields",
            "implicit",
            "start_anchor_re",
            "start_anchor_literals",
        }:
            _fail("INVALID_HF_TEMPLATE_FIELDS")
        _validate_regex(template["start_anchor_re"], optional=False)
        _validate_literals(template["start_anchor_literals"])
        if (
            not isinstance(template["fields"], list)
            or not 1 <= len(template["fields"]) <= 3
        ):
            _fail("INVALID_HF_TEMPLATE_FIELDS")
        names = set()
        for field in template["fields"]:
            if not isinstance(field, dict) or field.keys() != {
                "name",
                "open_re",
                "open_literals",
                "open_literal_can_extend",
                "close_re",
                "close_literals",
                "close_literal_can_extend",
                "repeats",
                "optional",
            }:
                _fail("INVALID_HF_FIELD")
            name = field["name"]
            if name not in {"thinking", "content", "tool_calls"} or name in names:
                _fail("INVALID_HF_FIELD_NAME")
            names.add(name)
            for key in (
                "open_literal_can_extend",
                "close_literal_can_extend",
                "repeats",
                "optional",
            ):
                if type(field[key]) is not bool:
                    _fail("INVALID_HF_FIELD_CONTROL")
            for side in ("open", "close"):
                _validate_regex(field[side + "_re"])
                _validate_literals(field[side + "_literals"])
        if template["implicit"] is not None and template["implicit"] not in names:
            _fail("INVALID_HF_IMPLICIT_FIELD")
        ids = value["gate"]["reasoning_end_ids"]
        if ids is not None:
            if not isinstance(ids, list) or not ids:
                _fail("INVALID_TEXT_END_ID_LIST")
            for sequence in ids:
                if (
                    not isinstance(sequence, list)
                    or not sequence
                    or any(
                        type(tid) is not int or tid not in runtime.vocab_bytes
                        for tid in sequence
                    )
                ):
                    _fail("TEXT_END_ID_OUT_OF_RANGE")
        if type(value["gate"]["thinking_disabled"]) is not bool:
            _fail("INVALID_TEXT_THINKING_MODE")
    else:
        gate = value["gate"]
        if not isinstance(gate, dict) or gate.keys() != {"regexes", "literals"}:
            _fail("INVALID_MUSE_GATE_FIELDS")
        if not isinstance(gate["regexes"], dict) or gate["regexes"].keys() != {
            "channel",
            "closed",
            "open",
        }:
            _fail("INVALID_MUSE_REGEX_FIELDS")
        for item in gate["regexes"].values():
            _validate_regex(item, optional=False)
        literals = gate["literals"]
        if not isinstance(literals, dict) or literals.keys() != {
            "assistant",
            "function",
            "invoke",
            "self",
            "user",
        }:
            _fail("INVALID_MUSE_LITERAL_FIELDS")
        if any(not isinstance(item, str) or not item for item in literals.values()):
            _fail("INVALID_MUSE_LITERAL")
    value["context_id"] = context_id
    return value


def _validate_regex(value, *, optional=True):
    if value is None and optional:
        return
    load_protocol_regex(value)


def _validate_literals(value):
    if value is not None and (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item for item in value)
    ):
        _fail("INVALID_TEXT_LITERAL_LIST")


def validate_text_reasoning_context(context, runtime):
    """Validate nested trusted metadata with stable, non-plaintext failures."""
    try:
        return _validate_text_reasoning_context(context, runtime)
    except NativeControlError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
        _fail("INVALID_TEXT_REASONER_CONTEXT")


class _NativeOutputDecodeView:
    def __init__(self, context):
        self._context = context

    def decode(self, ids, *, skip_special_tokens=False, **kwargs):
        ids = list(ids)
        if any(
            type(tid) is not int or tid not in self._context.valid_ids for tid in ids
        ):
            _fail("TEXT_GATE_UNASSIGNED_TOKEN_ID")
        if kwargs.get("clean_up_tokenization_spaces", False):
            _fail("TEXT_GATE_CLEANUP_NOT_SUPPORTED")
        return self._context.tokenizer._tokenizer.decode(
            ids, skip_special_tokens=skip_special_tokens
        )


class _GateOnlyMixin:
    @property
    def reasoning_start_str(self):
        return self._mixed_startup["reasoning_start_str"]

    @property
    def reasoning_end_str(self):
        return self._mixed_startup["reasoning_end_str"]

    def extract_reasoning(self, *args, **kwargs):
        raise NotImplementedError("native output parsing belongs to the trusted side")

    def extract_reasoning_streaming(self, *args, **kwargs):
        raise NotImplementedError("native output parsing belongs to the trusted side")


class _MixedHF(_GateOnlyMixin, ResponseTemplateReasoningParser):
    pass


class _MixedMuse(_GateOnlyMixin, muse.MuseGlimmerReasoningParser):
    def _tool_channel_remainder(self, text):
        # Same operation order as the pinned native controller. Every literal
        # and predicate uses mu coordinates; spans and concatenation commute.
        anchor = self._literals["assistant"]
        index = text.rfind(anchor)
        scoped = text[index + len(anchor) :] if index != -1 else text
        scoped = self._regexes["closed"].sub("", scoped)
        scoped = self._regexes["open"].sub("", scoped)
        for match in self._regexes["channel"].finditer(scoped):
            if match.group("recipient") not in (
                self._literals["self"],
                self._literals["user"],
            ):
                return scoped[match.start() :]
        return ""

    def is_reasoning_end(self, input_ids):
        try:
            text = self.model_tokenizer.decode(input_ids)
        except Exception:
            return False
        remainder = self._tool_channel_remainder(text)
        return (
            self._literals["function"] in remainder
            or self._literals["invoke"] in remainder
        )

    def get_streaming_fallback_content(self, *args, **kwargs):
        raise NotImplementedError("native output parsing belongs to the trusted side")


def create_text_reasoner(facade, context):
    """Reconstruct an independent gate from trusted bound configuration."""
    runtime = getattr(facade, "mixed", None)
    if runtime is None:
        _fail("MIXED_TOKENIZER_REQUIRED")
    value = validate_text_reasoning_context(context, runtime)
    configured = os.environ.get(TEXT_CONFIG_ENV)
    if not configured:
        _fail("TEXT_REASONER_OUTPUT_CONFIG_REQUIRED")
    path = Path(configured).resolve()
    config = load_json(path)
    if digest_json(config) != value["text_config_sha256"]:
        _fail("TEXT_REASONER_OUTPUT_CONFIG_MISMATCH")
    sigma, _ = replacement_coordinates(config["replacement_image"])
    with facade._text_detokenizer_lock:
        output = facade._text_detokenizer_cache
        if output is None:
            output = _load_context(facade, path)
            facade._text_detokenizer_cache = output
        elif output.path != path or output.sigma != sigma:
            _fail("TEXT_REASONER_OUTPUT_CONFIG_CHANGED")
    cls = _MixedMuse if value["parser_name"] == "muse_glimmer" else _MixedHF
    result = cls.__new__(cls)
    ReasoningParser.__init__(result, _NativeOutputDecodeView(output))
    result._mixed_startup = value["startup"]
    result.mixed_control_context_id = value["context_id"]
    gate = value["gate"]
    if value["parser_name"] == "muse_glimmer":
        result._literals = gate["literals"]
        result._regexes = {
            key: load_protocol_regex(item) for key, item in gate["regexes"].items()
        }
    else:
        result.response_template = _load_template(gate["template"])
        result._thinking_disabled = gate["thinking_disabled"]
        result._reasoning_end_ids = gate["reasoning_end_ids"]
    return result

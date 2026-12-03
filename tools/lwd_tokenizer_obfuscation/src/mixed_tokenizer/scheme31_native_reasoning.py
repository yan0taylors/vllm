"""Replay bounded native reasoner control queries without a plaintext tokenizer.

Construction and reference validation belong to the trusted process. The cloud
reuses the fixed native class and its ID decisions; it receives only queried
protocol entries, not a general encoding/decoding capability. Text-driven gates
are dispatched separately and never fall back to plaintext decoding here.
"""

from __future__ import annotations

import copy
import importlib
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path

from vllm.reasoning import (
    _REASONING_PARSERS_TO_REGISTER,
    ReasoningParser,
    ReasoningParserManager,
)

from mixed_tokenizer.codec import (
    canonical_json,
    digest_json,
    encode_bytes,
    parse_json,
    require_sha256,
)
from mixed_tokenizer.frontend import INPUT_FORMAT, serialize_envelope
from mixed_tokenizer.transport import encode_envelope

CONTEXT_FORMAT = "scheme31-native-reasoning-context-v1"
STORE_FORMAT = "scheme31-native-reasoning-store-v1"
NATIVE_REASONING_CONFIG_ENV = "MIXED_TOKENIZER_NATIVE_REASONING_CONFIG"
NATIVE_REASONING_PARSER_NAME = "scheme31_native"
TEXT_GATE_NAMES = frozenset({"muse_glimmer", "hf"})
MAX_CONTEXT_BYTES = 256 * 1024
# Text-gate records contain compiled protocol-regex bytecode. This is a
# separate deployment format, not permission to expand sparse ID contexts.
MAX_TEXT_CONTEXT_BYTES = 16 * 1024 * 1024
TEXT_CONTEXT_FORMAT = "scheme31-text-reasoning-v1"
MAX_CONTROL_ENTRIES = 2048
_STRUCTURAL_TOKEN = re.compile(r"<[^<>\s]+>")
_MISSING = object()
_MODE_STRINGS = frozenset(
    {
        "",
        "none",
        "no_think",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
        "enabled",
        "disabled",
    }
)


class NativeControlError(ValueError):
    """Stable errors deliberately omit user text and query arguments."""


def _fail(code):
    raise NativeControlError(code)


@lru_cache(maxsize=1)
def native_control_fingerprint() -> str:
    """Bind replay semantics to the pinned registry and its local source tree."""
    import hashlib

    import vllm

    root = Path(vllm.__file__).parent
    files = [root / "config/reasoning.py", root / "utils/mistral.py"]
    for directory in ("reasoning", "parser"):
        files.extend((root / directory).rglob("*.py"))
    return digest_json(
        {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(set(files))
        }
    )


def _native_class(name):
    # Never import a module named by a request or unpickle an exported object.
    if not isinstance(name, str) or name not in _REASONING_PARSERS_TO_REGISTER:
        _fail("UNKNOWN_NATIVE_REASONER")
    if name in TEXT_GATE_NAMES:
        _fail("TEXT_GATE_REQUIRED")
    filename, class_name = _REASONING_PARSERS_TO_REGISTER[name]
    return getattr(importlib.import_module("vllm.reasoning." + filename), class_name)


def _safe_json(value):
    try:
        raw = canonical_json(value)
    except (TypeError, ValueError):
        _fail("NON_JSON_CONTROL_METADATA")
    if len(raw) > MAX_CONTEXT_BYTES:
        _fail("CONTROL_METADATA_TOO_LARGE")
    return parse_json(raw)


def _check_mode_value(value, mapping=False):
    """Do not export arbitrary text through otherwise loosely typed mode kwargs."""
    if mapping:
        for item in value["entries"].values():
            if item["present"]:
                _check_mode_value(item["value"], item["mapping"])
    elif not (
        value is None
        or type(value) in (bool, int, float)
        or isinstance(value, str)
        and value in _MODE_STRINGS
    ):
        _fail("UNSUPPORTED_CONTROL_MODE_VALUE")


class _RecordingDict(dict):
    """Record explicit metadata reads, retaining absent versus present keys."""

    def __init__(self, source):
        super().__init__()
        self.source = source
        self.reads = {}

    def __bool__(self):
        return bool(self.source)

    def __len__(self):
        return len(self.source)

    def __contains__(self, key):
        self._record(key)
        return key in self.source

    def _record(self, key):
        if not isinstance(key, str):
            _fail("UNSUPPORTED_METADATA_QUERY")
        if key not in self.reads:
            value = self.source.get(key, _MISSING)
            self.reads[key] = (
                _RecordingDict(value) if isinstance(value, dict) else value
            )
        return self.reads[key]

    def get(self, key, default=None):
        value = self._record(key)
        return default if value is _MISSING else value

    def __getitem__(self, key):
        value = self._record(key)
        if value is _MISSING:
            raise KeyError(key)
        return value

    def export(self):
        return {
            "truth": bool(self.source),
            "entries": {
                key: {
                    "present": value is not _MISSING,
                    "value": value.export()
                    if isinstance(value, _RecordingDict)
                    else None
                    if value is _MISSING
                    else _safe_json(value),
                    "mapping": isinstance(value, _RecordingDict),
                }
                for key, value in self.reads.items()
            },
        }


class _ReplayDict(dict):
    def __init__(self, specification):
        super().__init__()
        self.specification = specification

    def __bool__(self):
        return self.specification["truth"]

    def _entry(self, key):
        if key not in self.specification["entries"]:
            _fail("UNRECORDED_METADATA_QUERY")
        return self.specification["entries"][key]

    def __contains__(self, key):
        return self._entry(key)["present"]

    def __getitem__(self, key):
        item = self._entry(key)
        if not item["present"]:
            raise KeyError(key)
        return _ReplayDict(item["value"]) if item["mapping"] else item["value"]

    def get(self, key, default=None):
        return self[key] if key in self else default


class _RecordingTemplate(str):
    def __new__(cls, value):
        result = super().__new__(cls, value)
        result.queries = {}
        return result

    def __contains__(self, value):
        result = super().__contains__(value)
        self.queries[value] = result
        return result


class _ReplayTemplate(str):
    def __new__(cls, queries):
        # Only native substring predicates consume this property. Its contents
        # are deliberately not a copy of the original chat template.
        result = super().__new__(cls, "[control-template-query-view]")
        result.queries = queries
        return result

    def __contains__(self, value):
        if value not in self.queries:
            _fail("UNRECORDED_TEMPLATE_QUERY")
        return self.queries[value]


class _RecordingVocabulary(dict):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.queries = {}
        self.iterated = False

    def _record(self, key):
        if not isinstance(key, str):
            _fail("UNSUPPORTED_VOCAB_QUERY")
        self.queries[key] = self.source.get(key)
        return self.source.get(key)

    def get(self, key, default=None):
        value = self._record(key)
        return default if value is None else value

    def __getitem__(self, key):
        value = self._record(key)
        if value is None:
            raise KeyError(key)
        return value

    def __contains__(self, key):
        return self._record(key) is not None

    def __iter__(self):
        # HYv4 detects its first structural marker by regex. Keep the trusted
        # scan exact; export only structural entries, in the same order.
        self.iterated = True
        return iter(self.source)

    def export(self):
        iteration = (
            [key for key in self.source if _STRUCTURAL_TOKEN.fullmatch(key)]
            if self.iterated
            else []
        )
        for key in iteration:
            self._record(key)
        if len(self.queries) > MAX_CONTROL_ENTRIES:
            _fail("TOO_MANY_CONTROL_VOCAB_ENTRIES")
        return {"queries": self.queries.copy(), "iteration": iteration}


class _ReplayVocabulary(dict):
    def __init__(self, specification):
        super().__init__()
        self.specification = specification

    def _query(self, key):
        if key not in self.specification["queries"]:
            _fail("UNRECORDED_VOCAB_QUERY")
        return self.specification["queries"][key]

    def __contains__(self, key):
        return self._query(key) is not None

    def get(self, key, default=None):
        value = self._query(key)
        return default if value is None else value

    def __getitem__(self, key):
        value = self._query(key)
        if value is None:
            raise KeyError(key)
        return value

    def __iter__(self):
        return iter(self.specification["iteration"])


def _call_key(args, kwargs):
    return canonical_json([args, kwargs]).decode("ascii")


class RecordingControlTokenizer:
    """Trusted-only proxy. Retain no reference to this object on the cloud."""

    def __init__(self, tokenizer):
        self.original = tokenizer
        self.vocabulary = _RecordingVocabulary(tokenizer.get_vocab())
        self.calls = {"encode": {}, "convert_tokens_to_ids": {}}
        self.metadata = {}

    def get_vocab(self):
        return self.vocabulary

    def _call(self, method, args, kwargs):
        value = getattr(self.original, method)(*args, **kwargs)
        self.calls[method][_call_key(args, kwargs)] = _safe_json(value)
        return value

    def encode(self, *args, **kwargs):
        return self._call("encode", args, kwargs)

    def convert_tokens_to_ids(self, *args, **kwargs):
        return self._call("convert_tokens_to_ids", args, kwargs)

    def decode(self, *args, **kwargs):
        _fail("TEXT_GATE_REQUIRED")

    def __getattr__(self, name):
        if name in self.metadata:
            value = self.metadata[name]
        else:
            value = getattr(self.original, name, _MISSING)
            if name == "init_kwargs" and isinstance(value, dict):
                value = _RecordingDict(value)
            elif name == "chat_template" and isinstance(value, str):
                value = _RecordingTemplate(value)
            elif value is not _MISSING:
                value = _safe_json(value)
            self.metadata[name] = value
        if value is _MISSING:
            raise AttributeError(name)
        return value

    def export(self):
        metadata = {}
        for key, value in self.metadata.items():
            kind = (
                "missing"
                if value is _MISSING
                else "mapping"
                if isinstance(value, _RecordingDict)
                else "template_queries"
                if isinstance(value, _RecordingTemplate)
                else "json"
            )
            metadata[key] = {
                "kind": kind,
                "value": value.export()
                if kind == "mapping"
                else value.queries
                if kind == "template_queries"
                else None
                if kind == "missing"
                else value,
            }
        return {
            "vocab": self.vocabulary.export(),
            "calls": copy.deepcopy(self.calls),
            "metadata": metadata,
        }


class SparseControlTokenizer:
    """Finite protocol-query replay; arbitrary text encode/decode is forbidden."""

    def __init__(self, specification):
        self.specification = copy.deepcopy(specification)
        self.vocabulary = _ReplayVocabulary(self.specification["vocab"])

    def get_vocab(self):
        return self.vocabulary

    def _call(self, method, args, kwargs):
        key = _call_key(args, kwargs)
        if key not in self.specification["calls"][method]:
            _fail("UNRECORDED_CONTROL_ENCODING")
        return copy.deepcopy(self.specification["calls"][method][key])

    def encode(self, *args, **kwargs):
        return self._call("encode", args, kwargs)

    def convert_tokens_to_ids(self, *args, **kwargs):
        return self._call("convert_tokens_to_ids", args, kwargs)

    def decode(self, *args, **kwargs):
        _fail("CLOUD_PLAINTEXT_DECODE_FORBIDDEN")

    def __getattr__(self, name):
        item = self.specification["metadata"].get(name)
        if item is None:
            _fail("UNRECORDED_TOKENIZER_ATTRIBUTE")
        if item["kind"] == "missing":
            raise AttributeError(name)
        if item["kind"] == "mapping":
            return _ReplayDict(item["value"])
        if item["kind"] == "template_queries":
            return _ReplayTemplate(item["value"])
        return copy.deepcopy(item["value"])


class _MistralIdentity:
    """Preserve native tokenizer-type dispatch without exporting that tokenizer."""

    IS_MISTRAL_TOKENIZER = True

    @property
    def __class__(self):
        from vllm.tokenizers.mistral import MistralTokenizer

        return MistralTokenizer


class _RecordingMistral(_MistralIdentity, RecordingControlTokenizer):
    pass


class _SparseMistral(_MistralIdentity, SparseControlTokenizer):
    pass


def _marker_envelope(runtime, marker, ids, factory):
    if not marker:
        return None
    if factory is not None:
        envelope = factory(marker)
        encoded = (
            serialize_envelope(envelope) if isinstance(envelope, dict) else envelope
        )
    else:
        encoded = serialize_envelope(
            {
                "format": INPUT_FORMAT,
                "profile_id": runtime.profile_id,
                "artifact_sha256": runtime.artifact_digest,
                "segments": [
                    {"kind": "added", "id": tid}
                    if tid in runtime.added_ids
                    else {
                        "kind": "ordinary",
                        "bytes_b64": encode_bytes(runtime.token_bytes(tid)),
                    }
                    for tid in ids
                ],
            }
        )
    if encode_envelope(encoded, runtime) != ids:
        _fail("CONTROL_MARKER_ENVELOPE_ID_MISMATCH")
    return encoded


def build_native_reasoning_context(
    runtime,
    original_tokenizer,
    parser_name,
    *,
    parser_kwargs=None,
    marker_envelope_factory=None,
):
    """Initialize the real native controller and export only queried protocol data.

    Mode kwargs are per-request configuration, not messages/tools/model config.
    Only actually accessed nested template keys are retained. The caller keeps
    the original parser for trusted output extraction and passes this context's
    digest to the cloud independently of original request text.
    """
    native = _native_class(parser_name)
    supplied = parser_kwargs or {}
    if supplied.keys() - {"chat_template_kwargs", "reasoning_effort"}:
        _fail("UNSUPPORTED_CONTROL_KWARGS")
    kwargs = dict(supplied)
    if isinstance(kwargs.get("chat_template_kwargs"), dict):
        kwargs["chat_template_kwargs"] = _RecordingDict(kwargs["chat_template_kwargs"])
    from vllm.utils.mistral import is_mistral_tokenizer

    mistral = is_mistral_tokenizer(original_tokenizer)
    recorder = (_RecordingMistral if mistral else RecordingControlTokenizer)(
        original_tokenizer
    )
    parser = native(recorder, **kwargs)
    # Empty control queries capture late protocol lookup (e.g. Inkling), without
    # feeding any prompt or output text into the export procedure.
    parser.is_reasoning_end([])
    parser.is_reasoning_end_streaming([], [])
    markers = {}
    for name in ("reasoning_start_str", "reasoning_end_str"):
        marker = getattr(parser, name)
        ids = (
            original_tokenizer.encode(marker, add_special_tokens=False)
            if marker
            else []
        )
        markers[name] = _marker_envelope(
            runtime, marker, list(ids), marker_envelope_factory
        )
    exported_kwargs = {}
    for key, value in kwargs.items():
        exported_kwargs[key] = {
            "mapping": isinstance(value, _RecordingDict),
            "value": value.export()
            if isinstance(value, _RecordingDict)
            else _safe_json(value),
        }
        _check_mode_value(
            exported_kwargs[key]["value"], exported_kwargs[key]["mapping"]
        )
    payload = {
        "format": CONTEXT_FORMAT,
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "model_vocab_size": runtime.model_vocab_size,
        "native_source_sha256": native_control_fingerprint(),
        "parser_name": parser_name,
        "mistral_tokenizer": mistral,
        "kwargs": exported_kwargs,
        "tokenizer": recorder.export(),
        "startup": markers,
    }
    payload = _safe_json(payload)
    payload["context_id"] = digest_json(payload)
    return payload


def validate_native_reasoning_context(context, runtime):
    value = _safe_json(context)
    expected = {
        "format",
        "profile_id",
        "artifact_sha256",
        "model_vocab_size",
        "native_source_sha256",
        "parser_name",
        "mistral_tokenizer",
        "kwargs",
        "tokenizer",
        "startup",
        "context_id",
    }
    if not isinstance(value, dict) or value.keys() != expected:
        _fail("INVALID_CONTROL_CONTEXT_FIELDS")
    digest = value.pop("context_id", None)
    if digest != digest_json(value):
        _fail("CONTROL_CONTEXT_DIGEST_MISMATCH")
    if (
        value.get("format") != CONTEXT_FORMAT
        or value.get("profile_id") != runtime.profile_id
        or value.get("artifact_sha256") != runtime.artifact_digest
        or value.get("model_vocab_size") != runtime.model_vocab_size
        or value.get("native_source_sha256") != native_control_fingerprint()
    ):
        _fail("CONTROL_CONTEXT_BINDING_MISMATCH")
    _native_class(value.get("parser_name"))
    if type(value["mistral_tokenizer"]) is not bool:
        _fail("INVALID_CONTROL_TOKENIZER_TYPE")
    if not isinstance(value["kwargs"], dict) or value["kwargs"].keys() - {
        "chat_template_kwargs",
        "reasoning_effort",
    }:
        _fail("UNSUPPORTED_CONTROL_KWARGS")
    for item in value["kwargs"].values():
        _check_mode_value(item["value"], item["mapping"])
    if len(value["tokenizer"]["vocab"]["queries"]) > MAX_CONTROL_ENTRIES:
        _fail("TOO_MANY_CONTROL_VOCAB_ENTRIES")
    ids = list(value["tokenizer"]["vocab"]["queries"].values())
    for calls in value["tokenizer"]["calls"].values():
        if len(calls) > MAX_CONTROL_ENTRIES:
            _fail("TOO_MANY_CONTROL_ENCODINGS")
        for result in calls.values():
            ids.extend(result if isinstance(result, list) else [result])
    if any(
        tid is not None
        and (type(tid) is not int or not 0 <= tid < runtime.model_vocab_size)
        for tid in ids
    ):
        _fail("CONTROL_ID_OUT_OF_RANGE")
    try:
        for tid in set(ids) - {None}:
            runtime.token_bytes(tid)
    except (KeyError, ValueError, IndexError):
        _fail("UNASSIGNED_CONTROL_ID")
    value["context_id"] = digest
    return value


class _StartupEnvelopeMixin:
    @property
    def reasoning_start_str(self):
        return self._mixed_startup["reasoning_start_str"]

    @property
    def reasoning_end_str(self):
        return self._mixed_startup["reasoning_end_str"]


@lru_cache(maxsize=64)
def _replay_class(parser_name):
    return type(
        "MixedControl" + _native_class(parser_name).__name__,
        (_StartupEnvelopeMixin, _native_class(parser_name)),
        {"__module__": __name__},
    )


def create_native_reasoner(facade, context):
    """Create an independent native instance without exposing the cloud facade."""
    runtime = getattr(facade, "mixed", None)
    if runtime is None:
        _fail("MIXED_TOKENIZER_REQUIRED")
    if isinstance(context, dict) and context.get("format") == TEXT_CONTEXT_FORMAT:
        from mixed_tokenizer.scheme31_text_reasoning import create_text_reasoner

        return create_text_reasoner(facade, context)
    value = validate_native_reasoning_context(context, runtime)
    cls = _replay_class(value["parser_name"])
    result = cls.__new__(cls)
    result._mixed_startup = value["startup"]
    kwargs = {
        key: _ReplayDict(item["value"]) if item["mapping"] else item["value"]
        for key, item in value["kwargs"].items()
    }
    sparse_cls = (
        _SparseMistral if value["mistral_tokenizer"] else SparseControlTokenizer
    )
    cls.__init__(result, sparse_cls(value["tokenizer"]), **kwargs)
    result.mixed_control_context_id = value["context_id"]
    return result


@lru_cache(maxsize=16)
def _read_store(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        _fail("CONTROL_STORE_TOO_LARGE")
    value = parse_json(raw)
    if (
        not isinstance(value, dict)
        or value.get("format") != STORE_FORMAT
        or value.keys()
        not in (
            {"format", "default_context_id", "contexts"},
            {"format", "default_context_id", "contexts_dir"},
        )
    ):
        _fail("INVALID_CONTROL_STORE")
    require_sha256(value["default_context_id"], "default control context reference")
    if "contexts" in value:
        if not isinstance(value["contexts"], dict) or len(value["contexts"]) > 128:
            _fail("INVALID_CONTROL_STORE")
        for key in value["contexts"]:
            require_sha256(key, "control context reference")
    elif not isinstance(value["contexts_dir"], str) or not value["contexts_dir"]:
        _fail("INVALID_CONTROL_STORE")
    return value


def _deployment_context(context):
    """Bound one trusted record by its format before publishing or dispatch.

    Callers install these records through a trusted deployment channel; this
    is not a general regex-bytecode upload or sandbox for untrusted programs.
    Runtime/tokenizer binding is checked again when the record is loaded.
    """
    if not isinstance(context, dict):
        _fail("INVALID_CONTROL_CONTEXT_FIELDS")
    format_name = context.get("format")
    if format_name == CONTEXT_FORMAT:
        return _safe_json(context)
    if format_name != TEXT_CONTEXT_FORMAT:
        _fail("UNKNOWN_CONTROL_CONTEXT_FORMAT")
    raw = canonical_json(context)
    if len(raw) > MAX_TEXT_CONTEXT_BYTES:
        _fail("TEXT_REASONER_CONTEXT_TOO_LARGE")
    return parse_json(raw)


def _validate_deployment_context(context, runtime):
    context = _deployment_context(context)
    if context["format"] == TEXT_CONTEXT_FORMAT:
        from mixed_tokenizer.scheme31_text_reasoning import (
            validate_text_reasoning_context,
        )

        return validate_text_reasoning_context(context, runtime)
    return validate_native_reasoning_context(context, runtime)


def publish_native_reasoning_context(context, directory) -> str:
    """Atomically publish a trusted ID/text context; never replace an existing key."""
    value = _deployment_context(context)
    context_id = value.pop("context_id", None)
    if context_id != digest_json(value):
        _fail("CONTROL_CONTEXT_DIGEST_MISMATCH")
    value["context_id"] = context_id
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (context_id + ".json")
    raw = canonical_json(value)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError:
            if target.read_bytes() != raw:
                _fail("CONTROL_CONTEXT_PUBLICATION_CONFLICT")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return context_id


@lru_cache(maxsize=128)
def _read_context(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_TEXT_CONTEXT_BYTES + 1)
    if len(raw) > MAX_TEXT_CONTEXT_BYTES:
        _fail("CONTROL_METADATA_TOO_LARGE")
    return _deployment_context(parse_json(raw))


def load_native_reasoning_context(directory, context_id, runtime):
    """Load an immutable by-digest context and verify its tokenizer binding."""
    require_sha256(context_id, "control context reference")
    path = Path(directory).resolve() / (context_id + ".json")
    try:
        context = _read_context(str(path))
    except FileNotFoundError:
        _fail("UNKNOWN_CONTROL_CONTEXT")
    if context.get("context_id") != context_id:
        _fail("CONTROL_CONTEXT_REFERENCE_MISMATCH")
    return _validate_deployment_context(context, runtime)


@ReasoningParserManager.register_module(NATIVE_REASONING_PARSER_NAME)
class MixedNativeReasoningParser(ReasoningParser):
    """Factory registered through the normal vLLM reasoner plugin interface."""

    def __new__(cls, tokenizer, *, context_id=None, native_context=None, **kwargs):
        if kwargs:
            _fail("UNBOUND_CONTROL_REQUEST_OPTIONS")
        if native_context is None:
            path = os.environ.get(NATIVE_REASONING_CONFIG_ENV)
            if not path:
                _fail("CONTROL_STORE_REQUIRED")
            store = _read_store(str(Path(path).resolve()))
            context_id = context_id or store.get("default_context_id")
            if "contexts_dir" in store:
                native_context = load_native_reasoning_context(
                    store["contexts_dir"], context_id, tokenizer.mixed
                )
            else:
                native_context = store.get("contexts", {}).get(context_id)
            if native_context is None:
                _fail("UNKNOWN_CONTROL_CONTEXT")
        if context_id is not None and native_context.get("context_id") != context_id:
            _fail("CONTROL_CONTEXT_REFERENCE_MISMATCH")
        return create_native_reasoner(tokenizer, native_context)

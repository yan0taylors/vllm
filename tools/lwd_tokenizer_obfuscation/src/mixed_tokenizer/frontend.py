"""Trusted native preprocessing and output restoration for byte-BPE profiles.

This module must stay outside the inference service.  It holds original text,
the original tokenizer configuration and the byte permutation.  It never runs
the original BPE model or computes ordinary prompt token IDs.

Supported added tokens have single_word, lstrip and rstrip false. Normalized
added tokens are also supported under identity normalization, retaining both
native matching passes. The native pre-tokenizer must finish with ByteLevel.
Other operations require an adapter, not a best-effort approximation.
"""

from __future__ import annotations

import codecs
import hmac
import re
import threading
from collections.abc import Mapping
from pathlib import Path

from .bytelevel import decode_vocab_spelling
from .codec import (
    canonical_json,
    decode_bytes,
    encode_bytes,
    require_keys,
    require_sha256,
)
from .permutation import BytePermutation
from .reference import is_identity_normalizer, load_reference
from .runtime import validate_profile_id

INPUT_FORMAT = "mixed-input-v1"
INPUT_PREFIX = INPUT_FORMAT + ":"
TOKENIZERS_VERSION = "0.23.2"
TRANSFORMERS_VERSION = "5.19.0"
JINJA_VERSION = "3.1.6"


def _single_native_token_ids(result: object) -> list[int]:
    """Read a native single-input result without changing tokenization.

    Native wrappers can return a flat ID list or a Mapping such as Hugging
    Face BatchEncoding. Read only input_ids: iterating a Mapping would send
    its field names to the byte encoder. A shared result adapter also works
    when a custom wrapper does not implement the return_dict=False option.

    These entry points request no tensors or batches. Reject such results
    instead of flattening them, which could silently join distinct inputs or
    discard native special-token permissions. Empty single-input lists are
    valid, and ID order and repetitions are retained exactly.
    """
    if isinstance(result, Mapping):
        if "input_ids" not in result:
            raise ValueError("native tokenized result is missing input_ids")
        result = result["input_ids"]
    if not isinstance(result, list) or any(
        type(token_id) is not int or token_id < 0 for token_id in result
    ):
        raise ValueError("native tokenized result requires a flat list of integer IDs")
    return result


def _literal_added_pattern(
    entries: list[dict], *, identity_normalizer: bool = False
) -> tuple[re.Pattern, dict[str, int]]:
    """Special/non-special added entries share the same extraction layer.

    Python re is used only for escaped Unicode literals, never for the model's
    Unicode pre-tokenization regex.  Descending literal length gives the same
    leftmost-longest selection as tokenizers' AddedVocabulary matching trie.
    No whitespace is consumed and no word boundary is required in this fixed
    domain.  Repeated equivalent spellings are rejected rather than re-ranked.
    """
    by_text: dict[str, int] = {}
    ids: set[int] = set()
    for entry in entries:
        if (entry.get("normalized") is not False and not identity_normalizer) or any(
            entry.get(flag) is not False for flag in ("single_word", "lstrip", "rstrip")
        ):
            raise ValueError("unsupported added-token matching flags")
        content, token_id = entry["content"], entry["id"]
        if (
            not isinstance(content, str)
            or not content
            or type(token_id) is not int
            or token_id < 0
            or type(entry.get("special")) is not bool
            or content in by_text
            or token_id in ids
        ):
            raise ValueError("unsupported added-token entry")
        by_text[content] = token_id
        ids.add(token_id)
    if not by_text:
        raise ValueError("fixed frontend requires its added-token vocabulary")
    ordered = sorted(by_text, key=lambda text: (-len(text), text))
    return re.compile("|".join(re.escape(text) for text in ordered)), by_text


def serialize_envelope(envelope: dict) -> str:
    """Serialize the explicit service input, never a plaintext prompt.

    The prefix prevents accidental interpretation as an ordinary JSON prompt.
    The service remains responsible for binding the request to its loaded
    artifact and enforcing its resource limits and added-ID allowlist.
    """
    value = require_keys(
        envelope, {"format", "profile_id", "artifact_sha256", "segments"}, "mixed input"
    )
    if value["format"] != INPUT_FORMAT:
        raise ValueError("unsupported mixed input format")
    validate_profile_id(value["profile_id"])
    require_sha256(value["artifact_sha256"], "input artifact digest")
    if not isinstance(value["segments"], list):
        raise ValueError("mixed input segments must be a list")  # noqa: TRY004 -- JSON protocol validation
    for segment in value["segments"]:
        if not isinstance(segment, dict):
            raise ValueError("invalid mixed input segment")  # noqa: TRY004 -- JSON protocol validation
        if segment.get("kind") == "ordinary":
            require_keys(segment, {"kind", "bytes_b64"}, "ordinary segment")
            if not decode_bytes(segment["bytes_b64"]):
                raise ValueError("ordinary segment must not be empty")
        elif segment.get("kind") == "added":
            require_keys(segment, {"kind", "id"}, "added segment")
            if type(segment["id"]) is not int or segment["id"] < 0:
                raise ValueError("invalid added ID")
        else:
            raise ValueError("unknown mixed input segment kind")
    return INPUT_PREFIX + canonical_json(value).decode("ascii")


class TrustedFrontend:
    """Prepare canonical mixed byte segments without ordinary BPE inference.

    Plain text and text-only chat are separate entry points. Historical chat
    keeps thinking disabled. T05's explicit native-chat entry additionally
    supports tools and the enable_thinking template option; media remain out
    of scope. Both render the original verified Jinja template locally.

    The result preserves IDs, not pre-normalization text or offset mappings.
    NFC is intentionally applied exactly where the original tokenizer does it.
    """

    def __init__(
        self,
        source_dir: Path,
        permutation: BytePermutation,
        *,
        profile_id: str,
        artifact_digest: str,
        permutation_commitment: str,
        expected_source_files: dict | None = None,
    ) -> None:
        import tokenizers

        if tokenizers.__version__ != TOKENIZERS_VERSION:
            raise RuntimeError("trusted frontend requires tokenizers==0.23.2")
        if not isinstance(permutation, BytePermutation):
            raise TypeError("trusted frontend requires a BytePermutation")
        validate_profile_id(profile_id)
        require_sha256(artifact_digest, "input artifact digest")
        require_sha256(permutation_commitment, "permutation commitment")
        if not hmac.compare_digest(
            permutation.commitment(profile_id), permutation_commitment
        ):
            raise ValueError("frontend permutation/profile binding mismatch")

        reference = load_reference(Path(source_dir))
        manifest_source = (Path(source_dir) / "scheme31-source.json").is_file()
        if manifest_source and expected_source_files is None:
            raise ValueError("configured frontend requires bound source checksums")
        if (
            expected_source_files is not None
            and dict(expected_source_files) != reference.source_binding["files_sha256"]
        ):
            raise ValueError("frontend source differs from mixed tokenizer binding")
        config = reference.tokenizer_config
        self._native_tokenizer_mode = reference.native_tokenizer_mode
        self._source_dir = Path(source_dir)
        self._uses_source_manifest = manifest_source
        self._source_binding = reference.source_binding
        self._config = config
        self._permutation = permutation
        self._profile_id = profile_id
        self._artifact_digest = artifact_digest
        self._template_tokenizer = None
        self._template_lock = threading.Lock()
        self._tiktoken_source = reference.tokenizer["model"]["type"] == "Tiktoken"
        if self._tiktoken_source:
            from .scheme31_tiktoken_source import load_bound_native_tokenizer

            # The native custom tokenizer has no public pre-segmentation API.
            # Keep its exact encode/chat policy trusted, then transport mixed
            # ordinary token pieces for cloud BPE to re-encode at unchanged IDs.
            self._template_tokenizer = load_bound_native_tokenizer(
                self._source_dir, reference.source_binding["files_sha256"]
            )
            return
        if config.get("split_special_tokens", False) is not False:
            raise ValueError("split_special_tokens is outside the fixed frontend")
        tokenizer_data = reference.tokenizer
        # This trusted path executes the original native normalizer; unlike
        # Guidance's cloud callback it need not reimplement that operation.
        if (
            tokenizer_data["truncation"] is not None
            or tokenizer_data["padding"] is not None
        ):
            raise ValueError("implicit truncation/padding is unsupported")
        from .reference import is_id_preserving_postprocessor

        postprocessor = tokenizer_data.get("post_processor")
        if not is_id_preserving_postprocessor(postprocessor):
            raise ValueError("postprocessor changes require a new adapter")
        if (tokenizer_data.get("decoder") or {}).get("type") != "ByteLevel":
            raise ValueError("trusted byte frontend requires a ByteLevel decoder")
        tail = tokenizer_data.get("pre_tokenizer")
        while isinstance(tail, dict) and tail.get("type") == "Sequence":
            operations = tail.get("pretokenizers", [])
            tail = operations[-1] if operations else None
        if not isinstance(tail, dict) or tail.get("type") != "ByteLevel":
            raise ValueError("trusted pre-tokenizer must output ByteLevel carriers")

        # Build from the already verified in-memory snapshot, not a second
        # unverified file read.  Retain only native preprocessing components;
        # text preparation has no reference to a native model.encode/tokenize.
        native = tokenizers.Tokenizer.from_str(
            canonical_json(tokenizer_data).decode("ascii")
        )
        self._normalizer = native.normalizer
        self._pre_tokenizer = native.pre_tokenizer
        entries = tokenizer_data["added_tokens"]
        identity = is_identity_normalizer(tokenizer_data["normalizer"])
        # Native added-vocabulary matching has two passes. Even under identity
        # normalization their priority can differ for overlapping literals.
        raw_entries = [e for e in entries if not e["normalized"]]
        normalized_entries = [e for e in entries if e["normalized"]]
        if normalized_entries and not identity:
            raise ValueError("normalized added tokens require an identity normalizer")
        self._added_pattern, self._added_by_text = _literal_added_pattern(raw_entries)
        self._normalized_added = (
            _literal_added_pattern(normalized_entries, identity_normalizer=True)
            if normalized_entries
            else None
        )
        self._tokenizer_json = canonical_json(tokenizer_data).decode("ascii")

    def _ordinary_segments(self, text: str) -> list[dict]:
        if not text:
            return []
        normalized = self._normalizer.normalize_str(text) if self._normalizer else text
        if self._normalized_added:
            pattern, ids = self._normalized_added
            result, cursor = [], 0
            for match in pattern.finditer(normalized):
                result.extend(
                    self._pretokenized_segments(normalized[cursor : match.start()])
                )
                result.append({"kind": "added", "id": ids[match.group()]})
                cursor = match.end()
            result.extend(self._pretokenized_segments(normalized[cursor:]))
            return result
        return self._pretokenized_segments(normalized)

    def _pretokenized_segments(self, normalized: str) -> list[dict]:
        """Reuse the complete native sequence, including multiple Split steps."""
        result = []
        # Original Rust regex and ByteLevel components execute here.  Only the
        # resulting carrier spellings are inverted; ordinary text is not fed
        # to decode_vocab_spelling directly.
        for spelling, _offsets in self._pre_tokenizer.pre_tokenize_str(normalized):
            raw = decode_vocab_spelling(spelling)
            result.append(
                {
                    "kind": "ordinary",
                    "bytes_b64": encode_bytes(self._permutation.apply(raw)),
                }
            )
        return result

    def prepare_text(self, text: str) -> dict:
        """Extract added events, then normalize/pre-tokenize ordinary spans."""
        if not isinstance(text, str):
            raise TypeError("trusted text input must be a string")
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(
                "trusted text must contain valid Unicode scalars"
            ) from None
        if self._tiktoken_source:
            # Use the same no-added-BOS call shape as native text tokenization.
            return self._prepare_native_ids(
                self._get_template_tokenizer().encode(text, add_special_tokens=False)
            )
        segments = []
        cursor = 0
        for match in self._added_pattern.finditer(text):
            segments.extend(self._ordinary_segments(text[cursor : match.start()]))
            segments.append({"kind": "added", "id": self._added_by_text[match.group()]})
            cursor = match.end()
        segments.extend(self._ordinary_segments(text[cursor:]))
        return {
            "format": INPUT_FORMAT,
            "profile_id": self._profile_id,
            "artifact_sha256": self._artifact_digest,
            "segments": segments,
        }

    def _prepare_native_ids(self, token_ids) -> dict:
        """Keep native IDs and permissions across both text and chat callers."""
        from .scheme31_tiktoken_source import token_ids_to_segments

        token_ids = _single_native_token_ids(token_ids)
        return {
            "format": INPUT_FORMAT,
            "profile_id": self._profile_id,
            "artifact_sha256": self._artifact_digest,
            "segments": token_ids_to_segments(
                token_ids,
                native_tokenizer=self._get_template_tokenizer(),
                permutation=self._permutation,
            ),
        }

    def prepare_chat_tokenizer(self) -> None:
        """Build and retain the native template tokenizer during session startup.

        This loads only the existing verified tokenizer/template configuration;
        it does not render a dummy prompt, run BPE, or alter template options.
        Repeated calls reuse the same session object under the existing lock.
        Standalone frontends may omit this call and retain lazy initialization.
        """
        self._get_template_tokenizer()

    def _get_template_tokenizer(self):
        # Standard mixed clients call prepare_chat_tokenizer at startup. The
        # lazy fallback remains available to standalone text-only frontends.
        # The tokenizer is used only for tokenize=False template rendering.
        with self._template_lock:
            if self._template_tokenizer is None:
                import jinja2
                import tokenizers
                import transformers

                if (
                    transformers.__version__ != TRANSFORMERS_VERSION
                    or jinja2.__version__ != JINJA_VERSION
                ):
                    raise RuntimeError(
                        "chat frontend requires transformers==5.19.0 and Jinja2==3.1.6"
                    )
                if self._uses_source_manifest:
                    # Use the same registry/factory as the native service.
                    # For example deepseek_v4 supplies Python rendering, not
                    # Jinja. No model-name/template dispatch is duplicated here.
                    from vllm.tokenizers import get_tokenizer

                    native = get_tokenizer(
                        str(self._source_dir),
                        tokenizer_mode=self._native_tokenizer_mode,
                        trust_remote_code=False,
                        local_files_only=True,
                    )
                    if (
                        load_reference(self._source_dir).source_binding
                        != self._source_binding
                    ):
                        raise ValueError(
                            "native tokenizer source changed during startup"
                        )
                    self._template_tokenizer = native
                    return native
                backend = tokenizers.Tokenizer.from_str(self._tokenizer_json)
                # The generic fast-tokenizer template method uses these
                # verified special-token/template fields. It never needs to
                # infer a remote tokenizer class or load model weights.
                self._template_tokenizer = transformers.PreTrainedTokenizerFast(
                    tokenizer_object=backend,
                    chat_template=self._config.get("chat_template"),
                    bos_token=self._config.get("bos_token"),
                    eos_token=self._config.get("eos_token"),
                    pad_token=self._config.get("pad_token"),
                    clean_up_tokenization_spaces=False,
                    model_max_length=self._config.get("model_max_length", 512),
                )
            return self._template_tokenizer

    def render_chat(self, messages: list[dict]) -> str:
        """Trusted-only rendered text; never send this value to the service."""
        if not isinstance(messages, list) or not messages:
            raise ValueError("chat requires a nonempty message list")
        has_user = False
        for index, message in enumerate(messages):
            require_keys(message, {"role", "content"}, "text-only chat message")
            if message["role"] not in ("system", "user", "assistant") or not isinstance(
                message["content"], str
            ):
                raise ValueError(
                    "only text system/user/assistant messages are supported"
                )
            if message["role"] == "system" and index != 0:
                raise ValueError("system message must be first")
            has_user |= message["role"] == "user"
            try:
                message["content"].encode("utf-8")
            except UnicodeEncodeError:
                raise ValueError(
                    "chat content must contain valid Unicode scalars"
                ) from None
        if not has_user:
            raise ValueError("chat requires a user message")
        return self._get_template_tokenizer().apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def prepare_chat(self, messages: list[dict]) -> dict:
        if self._tiktoken_source:
            # Rendering to a string would erase the native distinction between
            # structural specials and identical literals in user/tool content.
            return self._prepare_native_ids(
                self._get_template_tokenizer().apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        return self.prepare_text(self.render_chat(messages))

    def render_native_chat(
        self, messages, *, tools=None, template_kwargs=None, tokenize=False
    ):
        """Render a validated T05 text/tool conversation at the trusted boundary.

        Unlike the historical ``render_chat`` convenience method, this entry
        preserves the template's native thinking default and explicit kwargs.
        Tool arguments in OpenAI history are JSON strings; vLLM's chat frontend
        parses them before templating, so perform the same conversion here.
        Added-token spellings in content are deliberately left intact: escaping
        them would change the model's input IDs compared with native rendering.
        """
        import copy
        import json

        messages = copy.deepcopy(messages)
        if not isinstance(messages, list) or not messages:
            raise ValueError("chat requires a nonempty message list")
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in {
                "system",
                "developer",
                "user",
                "assistant",
                "tool",
            }:
                raise ValueError("unsupported text/tool message")
            content = message.get("content")
            if content is not None and not isinstance(content, str):
                raise ValueError("T05 supports text content, not media blocks")
            for call in message.get("tool_calls") or []:
                function = call.get("function")
                if not isinstance(function, dict):
                    raise ValueError("only function tool history is supported")  # noqa: TRY004 -- JSON request validation
                if isinstance(function.get("arguments"), str):
                    try:
                        function["arguments"] = json.loads(function["arguments"])
                    except (ValueError, RecursionError):
                        raise ValueError("invalid historical tool arguments") from None
                if not isinstance(function.get("arguments"), dict):
                    raise ValueError("tool arguments must be an object")  # noqa: TRY004 -- JSON request validation
        kwargs = dict(template_kwargs or {})
        unsupported = sorted(set(kwargs) - {"enable_thinking"})
        bad_type = (
            "enable_thinking" in kwargs and type(kwargs["enable_thinking"]) is not bool
        )
        if unsupported or bad_type:
            # Key names and value types only: never reflect template values,
            # which may carry user content, back into diagnostics.
            parts = [f"unsupported keys {unsupported}"] if unsupported else []
            if bad_type:
                parts.append(
                    "enable_thinking must be a bool, got "
                    f"{type(kwargs['enable_thinking']).__name__}"
                )
            raise ValueError(
                "unsupported T05 chat-template options: " + "; ".join(parts)
            )
        return self._get_template_tokenizer().apply_chat_template(
            messages,
            tools=tools,
            tokenize=tokenize,
            add_generation_prompt=True,
            **kwargs,
        )

    def prepare_native_chat(self, messages, *, tools=None, template_kwargs=None):
        """Preserve tokenized native chat permissions on custom pipelines."""
        if self._tiktoken_source:
            ids = self.render_native_chat(
                messages, tools=tools, template_kwargs=template_kwargs, tokenize=True
            )
            return self._prepare_native_ids(ids)
        return self.prepare_text(
            self.render_native_chat(
                messages, tools=tools, template_kwargs=template_kwargs
            )
        )


class TrustedOutputDecoder:
    """Invert mixed bytes before stateful UTF-8 decoding at the trusted client.

    The default replacement behavior matches the fixed tokenizer's full byte
    decoder.  Never decode each token/frame independently: a Unicode character
    may span multiple token IDs and transport frames.  Control/stop events are
    handled by the caller and are not inferred from text spellings here.
    """

    def __init__(
        self, permutation: BytePermutation, *, errors: str = "replace"
    ) -> None:
        if not isinstance(permutation, BytePermutation):
            raise TypeError("output restoration requires a BytePermutation")
        if errors not in ("replace", "strict"):
            raise ValueError("unsupported UTF-8 error policy")
        self._permutation = permutation
        self._errors = errors
        self.reset()

    def reset(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors=self._errors)
        self._finished = False

    def feed_bytes(self, mixed_bytes: bytes, *, final: bool = False) -> str:
        if self._finished:
            raise ValueError("output stream has already finished")
        if type(final) is not bool:
            raise TypeError("final must be a boolean")
        raw = self._permutation.restore(mixed_bytes)
        try:
            text = self._decoder.decode(raw, final=final)
        except UnicodeDecodeError:
            # A strict-policy failure is not a resumable partial response.
            # Require an explicit reset before this object serves a new stream.
            self._finished = True
            raise
        if final:
            self._finished = True
        return text

    def finish(self) -> str:
        return self.feed_bytes(b"", final=True)

"""Native vLLM tokenizer-mode adapter with a mixed-only runtime vocabulary."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from tokenizers import Tokenizer
from transformers import BatchEncoding, TokenizersBackend

from .codec import parse_json, require_keys
from .deployment import load_deployment
from .runtime import MixedTokenizer
from .transport import MAX_INPUT_BYTES, bytes_to_carrier, encode_envelope

# Inherit vLLM's configured service handler so startup evidence includes the
# actual process, bound artifact, and resolved local directory (never bytes).
logger = logging.getLogger("vllm.mixed_tokenizer")


class MixedVllmTokenizer(TokenizersBackend):
    """Encode envelopes with mixed BPE and decode with native Rust Fuse.

    The Rust WordLevel model is an output lookup table, not the input tokenizer.
    Both public input entry points below dispatch to the same envelope parser.
    This distinction prevents accidentally applying WordLevel to a prompt.
    """

    @classmethod
    def from_pretrained(cls, path_or_repo_id, *args, **kwargs):
        if args:
            raise ValueError("positional tokenizer overrides are unsupported")
        allowed = {"truncation_side", "trust_remote_code", "revision", "download_dir"}
        if kwargs.keys() - allowed:
            raise ValueError("unsupported tokenizer loading overrides")
        if type(kwargs.get("trust_remote_code", False)) is not bool:
            raise ValueError("trust_remote_code must be a boolean")
        if kwargs.get("revision") is not None:
            raise ValueError("mixed tokenizer requires a local pinned deployment")
        # vLLM may retain trust_remote_code=True from the trusted source loader.
        # It is only an inherited configuration value here: never forward it to
        # HF/dynamic loading. This constructor reads bound local deployment JSON
        # and creates the backend from those verified buffers, for either bool.
        return cls(
            Path(path_or_repo_id), truncation_side=kwargs.get("truncation_side", "left")
        )

    def __init__(self, directory: Path, *, truncation_side: str = "left"):
        if truncation_side not in {"left", "right"}:
            raise ValueError("invalid truncation side")
        directory = directory.resolve()
        manifest, blobs = load_deployment(directory)
        mixed = MixedTokenizer(
            parse_json(blobs["mixed_tokenizer.json"]),
            expected_digest=manifest["artifact_sha256"],
        )
        if mixed.profile_id != manifest["profile_id"]:
            raise ValueError("deployment profile mismatch")
        config = require_keys(
            parse_json(blobs["tokenizer_config.json"]),
            {
                "tokenizer_class",
                "model_max_length",
                "clean_up_tokenization_spaces",
                "input_contract",
                "output_contract",
                "profile_id",
                "bos_token_id",
                "eos_token_id",
                "pad_token_id",
            },
            "tokenizer configuration",
        )
        expected_config = {
            "tokenizer_class": "MixedVllmTokenizer",
            "model_max_length": 512,
            "clean_up_tokenization_spaces": False,
            "input_contract": "mixed-input-v1",
            "output_contract": "mixed-pua-byte-carrier-v1",
            "profile_id": mixed.profile_id,
            "bos_token_id": next(
                iter(
                    mixed.control_ids.get(
                        "tokenizer_bos", mixed.control_ids["generation_bos"]
                    )
                ),
                None,
            ),
            "eos_token_id": mixed.control_ids["tokenizer_eos"][0],
            "pad_token_id": next(
                iter(
                    mixed.control_ids.get(
                        "tokenizer_pad", mixed.control_ids["generation_pad"]
                    )
                ),
                None,
            ),
        }
        if config != expected_config:
            raise ValueError("tokenizer configuration differs from the bound profile")
        decoder_json = parse_json(blobs["tokenizer.json"])
        if decoder_json["decoder"] != {"type": "Fuse"} or any(
            decoder_json[key] is not None
            for key in (
                "normalizer",
                "pre_tokenizer",
                "post_processor",
                "padding",
                "truncation",
            )
        ):
            raise ValueError("unexpected decoder processing configuration")
        backend = Tokenizer.from_str(blobs["tokenizer.json"].decode("utf-8"))
        expected_vocab = {
            bytes_to_carrier(data): tid for tid, data in mixed.vocab_bytes.items()
        }
        for tid in range(mixed.model_vocab_size):
            if tid not in mixed.vocab_bytes:
                expected_vocab[f"\ue100INVALID_ID_{tid}"] = tid
        if backend.get_vocab() != expected_vocab:
            raise ValueError("decoder ID/bytes mapping differs from the bound profile")
        super().__init__(
            tokenizer_object=backend,
            bos_token=(
                bytes_to_carrier(mixed.token_bytes(config["bos_token_id"]))
                if config["bos_token_id"] is not None
                else None
            ),
            eos_token=bytes_to_carrier(mixed.token_bytes(config["eos_token_id"])),
            pad_token=(
                bytes_to_carrier(mixed.token_bytes(config["pad_token_id"]))
                if config["pad_token_id"] is not None
                else None
            ),
            extra_special_tokens=[
                bytes_to_carrier(mixed.token_bytes(tid))
                for tid in sorted(mixed.special_ids)
            ],
            clean_up_tokenization_spaces=False,
            model_max_length=config["model_max_length"],
            truncation_side=truncation_side,
        )
        self.mixed = mixed
        # Output-only native UTF-8/stop view; input BPE and XGrammar TI retain
        # their original mixed-byte coordinate system. Its immutable vocabulary
        # is prepared below during enabled tokenizer startup, not first request.
        self._text_detokenizer_cache = None
        self._text_detokenizer_lock = threading.Lock()
        self.deployment_directory = directory
        self.name_or_path = str(directory)
        if set(self.all_special_ids) != mixed.special_ids:
            raise ValueError("decoder special-token identity changed")
        if len(self) != mixed.model_vocab_size:
            raise ValueError("decoder vocabulary width changed")
        for tid, token in self._tokenizer.get_added_tokens_decoder().items():
            if (
                tid not in mixed.added_ids
                or token.content != bytes_to_carrier(mixed.token_bytes(tid))
                or token.special != (tid in mixed.special_ids)
            ):
                raise ValueError("decoder added-token identity changed")
        if set(self._tokenizer.get_added_tokens_decoder()) != mixed.added_ids:
            raise ValueError("decoder added-token set changed")
        # The startup hook activates the bound text configuration before it
        # selects this mixed tokenizer. Native HF tokenizers never execute this
        # constructor; their existing decoder-loading path remains unchanged.
        from .scheme31_detokenizer import prepare_output_context

        prepare_output_context(self)
        logger.info(
            "Loaded mixed tokenizer profile=%s artifact=%s directory=%s",
            mixed.profile_id,
            mixed.artifact_digest,
            directory,
        )

    @property
    def max_token_id(self) -> int:
        return self.mixed.model_vocab_size - 1

    def init_incremental_detokenizer(self, request):
        """Opt into native text-stop semantics when its bound config is set.

        An edge deployment with the trusted environment restores the carrier
        output back to plaintext inside this process; every other deployment
        keeps the existing mixed text view unchanged.
        """
        from .scheme31_edge_chat import edge_incremental_detokenizer

        edge = edge_incremental_detokenizer(self, request)
        if edge is not None:
            return edge
        from .scheme31_detokenizer import init_incremental_detokenizer

        return init_incremental_detokenizer(self, request)

    def create_multimodal_processor_factory(self, context):
        """Use bound native processed inputs/dummy tensors when explicitly enabled.

        Raw media preprocessing stays with the original trusted renderer. The
        factory supplies native encoder-budget/profiling inputs on this side;
        it does not disable encoder profiling or change model computation.
        """
        from .scheme31_mm_processor import factory_from_environment

        return factory_from_environment(context, self)

    def init_xgrammar_backend(
        self,
        vocab_size: int,
        *,
        disable_any_whitespace: bool,
        num_speculative_tokens: int,
    ):
        """Expose actual mixed bytes, never the output transport's PUA spelling.

        Missing admission configuration is an error, not an HF vocabulary
        discovery: HF would treat the carrier and invalid-ID markers as text.
        This hook is invoked only when vLLM creates a structured-output backend.
        """
        from .scheme31_runtime import Scheme31Runtime, registry_from_environment

        registry = registry_from_environment()
        if registry is None:
            raise ValueError("mixed structured output requires admission configuration")
        return Scheme31Runtime(
            self.mixed,
            vocab_size,
            disable_any_whitespace=disable_any_whitespace,
            num_speculative_tokens=num_speculative_tokens,
            registry=registry,
        )

    def init_guidance_tokenizer(self, vocab_size: int):
        """Supply mixed bytes to the experimental Guidance backend adapter."""
        from .scheme31_guidance_runtime import (
            build_guidance_tokenizer,
            validate_guidance_environment_binding,
        )

        validate_guidance_environment_binding(self.mixed, vocab_size)
        return build_guidance_tokenizer(self.mixed, vocab_size)

    @property
    def max_chars_per_token(self) -> int:
        # Native char pre-trimming would cut JSON framing before BPE runs.
        # The bounded envelope parser limits bytes; native post-tokenization
        # checks still enforce model context length on the actual token IDs.
        return MAX_INPUT_BYTES

    def encode(
        self, text, truncation=None, max_length=None, add_special_tokens=True, **kwargs
    ):
        if kwargs:
            raise ValueError(f"unsupported tokenizer options: {sorted(kwargs)}")
        if truncation is not None and type(truncation) is not bool:
            raise ValueError("truncation must be bool or None")
        if type(add_special_tokens) is not bool:
            raise ValueError("add_special_tokens must be bool")
        # Encoder-side frame pruning can rebuild protocol timestamp IDs. Only
        # exact trusted exports are allowed; this is not a plaintext encoder.
        from .scheme31_control_queries import MISSING, lookup_control_query
        from .transport import INPUT_PREFIX

        if isinstance(text, str) and not text.startswith(INPUT_PREFIX):
            controls = lookup_control_query(
                self, "encode", text, {"add_special_tokens": add_special_tokens}
            )
            if controls is not MISSING:
                if truncation or max_length is not None:
                    raise ValueError("protocol queries do not allow truncation")
                return controls
        ids = encode_envelope(text, self.mixed)
        # Its ByteLevel postprocessor changes offsets only and adds no BOS.
        # Trusted chat rendering already supplied explicit added-token events.
        if truncation and max_length is not None:
            if type(max_length) is not int or max_length < 0:
                raise ValueError("invalid tokenizer max_length")
            ids = (
                ids[-max_length:]
                if self.truncation_side == "left" and max_length
                else ids[:max_length]
            )
        return ids

    def get_vocab(self):
        """Expose mixed enumeration and optional exact protocol aliases."""
        import os

        from .scheme31_control_queries import CONTROL_CONFIG_ENV, ControlVocabulary

        vocab = super().get_vocab()
        # HF construction can call this before the bound mixed runtime exists.
        if getattr(self, "mixed", None) is not None and os.environ.get(
            CONTROL_CONFIG_ENV
        ):
            return ControlVocabulary(vocab, self)
        return vocab

    def convert_tokens_to_ids(self, tokens):
        from .scheme31_control_queries import MISSING, lookup_control_query

        if getattr(self, "mixed", None) is not None:
            if isinstance(tokens, list):
                return [self.convert_tokens_to_ids(token) for token in tokens]
            if isinstance(tokens, str):
                result = lookup_control_query(self, "token_to_id", tokens)
                if result is not MISSING:
                    return result[0]
        return super().convert_tokens_to_ids(tokens)

    def __call__(
        self,
        text,
        text_pair=None,
        add_special_tokens=True,
        truncation=False,
        max_length=None,
        **kwargs,
    ):
        if text_pair is not None or kwargs:
            raise ValueError(
                "paired text, offsets and extra tokenizer options are unsupported"
            )
        if isinstance(text, list):
            rows = [
                self.encode(item, truncation, max_length, add_special_tokens)
                for item in text
            ]
            return BatchEncoding(
                {"input_ids": rows, "attention_mask": [[1] * len(row) for row in rows]}
            )
        ids = self.encode(text, truncation, max_length, add_special_tokens)
        return BatchEncoding({"input_ids": ids, "attention_mask": [1] * len(ids)})

    def apply_chat_template(self, *args, **kwargs):
        raise ValueError("chat rendering belongs to the trusted frontend")

    def __deepcopy__(self, memo):
        # MappingProxyType in the BPE snapshot is intentionally not picklable.
        # Reconstruct from the verified startup bundle if a consumer needs a copy.
        duplicate = type(self)(
            self.deployment_directory, truncation_side=self.truncation_side
        )
        memo[id(self)] = duplicate
        return duplicate

    def __reduce__(self):
        return _restore_tokenizer, (
            str(self.deployment_directory),
            self.truncation_side,
        )


def _restore_tokenizer(directory: str, truncation_side: str):
    return MixedVllmTokenizer(Path(directory), truncation_side=truncation_side)

"""Bound native compilation with optional A/B and full-TI diagnostics.

This module receives the mixed vocabulary and immutable deployment metadata.
It never reconstructs the original vocabulary or loads the byte permutation.
The registry must be provisioned through the trusted deployment channel: its
digests bind artifacts, but are not signatures against registry replacement.

By deployment contract, ingress and EngineCore use the same native compiler,
TokenizerInfo and options, and the admitted schema reaches EngineCore unchanged.
The service path always compiles the rewritten constraint without admission
evidence; its full TI diagnostic is process-local. Historical explicit proof
APIs retain their A/B and B/C options for standalone development tests, never
for the environment-loaded vLLM service.
"""

from __future__ import annotations

import copy
import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path

from .codec import load_json, require_int, require_keys, require_sha256
from .runtime import validate_profile_id
from .scheme31_config import compiler_options as validate_compiler_options
from .scheme31_config import native_version
from .scheme31_config import verification_options as validate_verification_options
from .scheme31_store import AdmissionStore

REGISTRY_ENV = "MIXED_SCHEME31_REGISTRY"
DEBUG_TI_ENV = "MIXED_TOKENIZER_DEBUG_TI_VALIDATION"
COMPILER_OPTIONS = validate_compiler_options()
REQUEST_TYPES = frozenset({"json", "regex", "grammar", "structural_tag"})
logger = logging.getLogger("vllm.mixed_tokenizer.scheme31")


def service_verification_options():
    """Read process-local diagnostics, never a portable artifact identity."""
    value = os.environ.get(DEBUG_TI_ENV, "0").strip().lower()
    if value not in {"0", "1", "false", "true"}:
        raise ValueError(f"{DEBUG_TI_ENV} must be 0/1 or false/true")
    return validate_verification_options() | {
        "debug_ti_validation": value in {"1", "true"}
    }


def _stop_ids(value: object, vocab_size: int) -> tuple[int, ...]:
    if not isinstance(value, (list, set, tuple)):
        raise ValueError("stop-token context must be an ID collection")  # noqa: TRY004 -- malformed registry/request data
    ids = [require_int(item, "stop token ID", vocab_size) for item in value]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate stop token ID")
    return tuple(sorted(ids))


class Scheme31Registry:
    """Read deployment settings, or explicit legacy standalone proof data.

    Service loaders must set ``service_mode=True``. This ignores historical
    diagnostic fields and disables admission/certificate exchange entirely.
    """

    @classmethod
    def from_file(cls, path: Path, *, service_mode=False) -> Scheme31Registry:
        document = load_json(path)
        if (
            isinstance(document, dict)
            and document.get("format") == "scheme31-guidance-v1"
        ):
            from .scheme31_guidance import GuidanceRegistry

            return GuidanceRegistry(document)
        if isinstance(document, dict) and document.get("format") in {
            "scheme31-dynamic-v1",
            "scheme31-dynamic-v2",
            "scheme31-dynamic-v3",
        }:
            return Scheme31DynamicRegistry(document, service_mode=service_mode)
        return cls(document, service_mode=service_mode)

    def __init__(self, document: object, *, _allow_empty=False, service_mode=False):
        version_two = isinstance(document, dict) and document.get("format") in {
            "scheme31-registry-v2",
            "scheme31-registry-v3",
        }
        version_three = (
            isinstance(document, dict)
            and document.get("format") == "scheme31-registry-v3"
        )
        has_options = isinstance(document, dict) and "verification_options" in document
        document = require_keys(
            document,
            {
                "format",
                "profile_id",
                "artifact_digest",
                "model_vocab_size",
                "tokenizer_info_digest",
                "compiler_options",
                "disable_any_whitespace",
                "native_stop_token_ids",
                "entries",
            }
            | (
                {"verification_options"}
                if version_two and (not version_three or has_options)
                else set()
            )
            | ({"permutation_commitment"} if version_three else set()),
            "scheme 3.1 registry",
        )
        if document["format"] not in {
            "scheme31-registry-v1",
            "scheme31-registry-v2",
            "scheme31-registry-v3",
        }:
            raise ValueError("unsupported scheme 3.1 registry format")
        self.service_mode = service_mode
        self.verification_options = (
            service_verification_options()
            if service_mode
            else validate_verification_options(document.get("verification_options"))
        )
        self.profile_id = validate_profile_id(document["profile_id"])
        self.artifact_digest = require_sha256(document["artifact_digest"], "artifact")
        self.permutation_commitment = (
            require_sha256(document["permutation_commitment"], "permutation commitment")
            if version_three
            else None
        )
        self.vocab_size = require_int(
            document["model_vocab_size"], "vocabulary", 1 << 24
        )
        if not self.vocab_size:
            raise ValueError("registry vocabulary must be nonempty")
        digest = document["tokenizer_info_digest"]
        if (
            digest is None
            and version_three
            and (
                service_mode
                or not (
                    self.verification_options["debug_ab_validation"]
                    or self.verification_options["debug_ti_validation"]
                )
            )
        ):
            self.tokenizer_info_digest = None
        else:
            self.tokenizer_info_digest = require_sha256(digest, "TokenizerInfo")
        if document["compiler_options"] is None:
            raise ValueError("native compiler options must be explicit")
        self.compiler_options = validate_compiler_options(document["compiler_options"])
        self.disable_any_whitespace = document["disable_any_whitespace"]
        if type(self.disable_any_whitespace) is not bool:
            raise ValueError("invalid whitespace configuration")
        self.native_stop_token_ids = _stop_ids(
            document["native_stop_token_ids"], self.vocab_size
        )
        if not isinstance(document["entries"], list):
            raise ValueError("registry entries must be a list")  # noqa: TRY004 -- malformed registry data
        if (
            not document["entries"]
            and not _allow_empty
            and self.verification_options["debug_ab_validation"]
        ):
            raise ValueError("constraint registry must not be empty")
        self._entries = {}
        for entry in (
            document["entries"]
            if self.verification_options["debug_ab_validation"]
            else ()
        ):
            entry = require_keys(
                entry,
                {"request_type", "grammar_spec", "stop_token_ids", "certificate"},
                "registered constraint",
            )
            key = self._key(
                entry["request_type"], entry["grammar_spec"], entry["stop_token_ids"]
            )
            if key in self._entries or not isinstance(entry["certificate"], dict):
                raise ValueError("duplicate or malformed registered constraint")
            if not set(self.native_stop_token_ids).issubset(key[2]):
                raise ValueError("registered stop context omits a native EOS ID")
            self._entries[key] = copy.deepcopy(entry)

    def _key(self, request_type: object, grammar_spec: object, stop_token_ids):
        if (
            not isinstance(request_type, str)
            or request_type not in REQUEST_TYPES
            or not isinstance(grammar_spec, str)
            or (not grammar_spec and request_type != "regex")
        ):
            raise ValueError("unsupported effective structured-output request")
        return request_type, grammar_spec, _stop_ids(stop_token_ids, self.vocab_size)

    def entry(self, request_type: str, grammar_spec: str, stop_token_ids):
        key = self._key(request_type, grammar_spec, stop_token_ids)
        try:
            return copy.deepcopy(self._entries[key])
        except KeyError:
            # Never include an unregistered schema in an exception or log.
            raise ValueError(
                "constraint is not registered for this stop context"
            ) from None

    def validate_http_request(self, body: dict) -> None:
        """Gate the native effective request before native parsing or compilation.

        The trusted client converts choice to native EBNF in advance. JSON uses
        a string, not a dict, so the API and EngineCore see the same exact spec.
        This avoids duplicating vLLM's mutable alias-normalization machinery.
        """
        constraint = body.get("structured_outputs")
        if (
            not isinstance(constraint, dict)
            or len(constraint) != 1
            or not isinstance(next(iter(constraint.values()), None), str)
        ):
            raise ValueError("one effective mixed constraint is required")
        request_type, grammar_spec = next(iter(constraint.items()))
        supplied = body.get("stop_token_ids", [])
        if supplied is None:
            supplied = []
        supplied = _stop_ids(supplied, self.vocab_size)
        effective = set(self.native_stop_token_ids).union(supplied)
        # Both policies validate the effective native shape and numeric stop
        # context. Only explicit A/B debug requires shared admission evidence.
        self._key(request_type, grammar_spec, effective)
        if self.verification_options["debug_ab_validation"]:
            self.entry(request_type, grammar_spec, effective)
        if body.get("allowed_token_ids") is not None:
            raise ValueError("mixed constraints cannot use a token-ID allowlist")


class Scheme31DynamicRegistry(Scheme31Registry):
    """Shared immutable settings, with an optional mixed-only debug proof store.

    Normal requests carry no certificate and create no SQLite connection. If
    A/B debug is enabled, new proofs appear as atomic SQLite publications and
    existing instances reread on lookup without restarting the service.
    """

    @classmethod
    def from_file(cls, path: Path, *, service_mode=False) -> Scheme31DynamicRegistry:
        return cls(load_json(path), service_mode=service_mode)

    def __init__(self, document: object, *, service_mode=False):
        version_two = isinstance(document, dict) and document.get("format") in {
            "scheme31-dynamic-v2",
            "scheme31-dynamic-v3",
        }
        version_three = (
            isinstance(document, dict)
            and document.get("format") == "scheme31-dynamic-v3"
        )
        has_options = isinstance(document, dict) and "verification_options" in document
        document = require_keys(
            document,
            {
                "format",
                "profile_id",
                "artifact_digest",
                "model_vocab_size",
                "tokenizer_info_digest",
                "reference_tokenizer_info_digest",
                "compiler_options",
                "disable_any_whitespace",
                "native_stop_token_ids",
                "policy",
                "xgrammar_version",
                "validation_cache_capacity",
                "admission_store",
                "admission_store_capacity",
            }
            | (
                {"verification_options"}
                if version_two and (not version_three or has_options)
                else set()
            )
            | ({"permutation_commitment"} if version_three else set()),
            "dynamic scheme 3.1 configuration",
        )
        if (
            document["format"]
            not in {"scheme31-dynamic-v1", "scheme31-dynamic-v2", "scheme31-dynamic-v3"}
            or document["xgrammar_version"] != native_version()
        ):
            raise ValueError("dynamic admission requires the pinned native version")
        from .scheme31_profiles import groups_for_policy

        groups_for_policy(document["policy"])
        capacity = document["validation_cache_capacity"]
        if type(capacity) is not int or not 1 <= capacity <= 1_000_000:
            raise ValueError("invalid validation-cache capacity")
        options = (
            service_verification_options()
            if service_mode
            else validate_verification_options(document.get("verification_options"))
        )
        reference_digest = document["reference_tokenizer_info_digest"]
        if (
            reference_digest is not None
            or not version_three
            or options["debug_ab_validation"]
        ):
            require_sha256(reference_digest, "reference TokenizerInfo")
        store_path = document["admission_store"]
        # A portable production bundle may retain a relative legacy locator.
        # Service mode never opens the evidence DB, so resolving that unused
        # locator against the trusted/cloud machine would be unnecessary.
        if (
            not isinstance(store_path, str)
            or not store_path
            or (not service_mode and not Path(store_path).is_absolute())
        ):
            raise ValueError("admission store requires an absolute local path")
        base_keys = {
            "profile_id",
            "artifact_digest",
            "model_vocab_size",
            "tokenizer_info_digest",
            "compiler_options",
            "disable_any_whitespace",
            "native_stop_token_ids",
        }
        super().__init__(
            {key: document[key] for key in base_keys}
            | {
                "format": "scheme31-registry-v3"
                if version_three
                else "scheme31-registry-v2",
                "entries": [],
                "verification_options": options,
            }
            | (
                {"permutation_commitment": document["permutation_commitment"]}
                if version_three
                else {}
            ),
            _allow_empty=True,
            service_mode=service_mode,
        )
        self.verification_options = options
        self.binding = {
            key: copy.deepcopy(value)
            for key, value in document.items()
            if key not in {"format", "admission_store", "admission_store_capacity"}
            and (key != "verification_options" or not service_mode)
        }
        # Old explicit diagnostic APIs retain their historical store binding.
        # Portable v3 artifacts omit this field; service mode ignores it even
        # when reading a historical artifact. Diagnostics are process-local.
        if not service_mode and (has_options or not version_three):
            self.binding["verification_options"] = dict(options)
        self.store_path = Path(store_path)
        self.store_capacity = document["admission_store_capacity"]
        if (
            type(self.store_capacity) is not int
            or not 1 <= self.store_capacity <= 1_000_000
        ):
            raise ValueError("invalid admission-store capacity")
        self.store = (
            AdmissionStore(self.store_path, self.binding, self.store_capacity)
            if options["debug_ab_validation"]
            else None
        )

    def entry(self, request_type: str, grammar_spec: str, stop_token_ids):
        if self.store is None:
            raise ValueError("admission lookup requires A/B debug validation")
        key = self._key(request_type, grammar_spec, stop_token_ids)
        if not set(self.native_stop_token_ids).issubset(key[2]):
            raise ValueError("admitted stop context omits a native EOS ID")
        return self.store.entry(*key)


def registry_from_environment() -> Scheme31Registry | None:
    path = os.environ.get(REGISTRY_ENV)
    return Scheme31Registry.from_file(Path(path), service_mode=True) if path else None


class Scheme31Runtime:
    """vLLM's optional backend hook, preserving native compiler and Matcher code."""

    def __init__(
        self,
        mixed,
        vocab_size: int,
        *,
        disable_any_whitespace: bool,
        num_speculative_tokens: int,
        registry: Scheme31Registry,
    ):
        import xgrammar as xgr

        from .scheme31_certificate import build_raw_tokenizer_info
        from .scheme31_speculative import validate_speculative_activation
        from .scheme31_tokenizer_info import (
            MetadataTokenizerOwner,
            validate_tokenizer_info_metadata,
        )

        native_version()
        validate_speculative_activation(num_speculative_tokens)
        if (
            mixed.profile_id != registry.profile_id
            or mixed.artifact_digest != registry.artifact_digest
            or mixed.model_vocab_size != vocab_size
            or vocab_size != registry.vocab_size
            or disable_any_whitespace != registry.disable_any_whitespace
            or (
                registry.permutation_commitment is not None
                and mixed.permutation_commitment != registry.permutation_commitment
            )
        ):
            raise ValueError("scheme 3.1 deployment and registry binding differ")
        # HF special=true is NOT XGrammar's special-token classification. Keep
        # every nonempty added spelling. Trailing padding uses explicit empty
        # slots exactly like native HF TI, never the carrier's INVALID_ID text.
        # TI's EOS is tokenizer EOS; request generation EOS is a Matcher override.
        tokenizer_info = build_raw_tokenizer_info(
            mixed.vocab_bytes,
            vocab_size=vocab_size,
            stop_token_ids=mixed.control_ids["tokenizer_eos"],
        )
        # Construction already consumes the mixed vocabulary. The default
        # post-construction check only reads four scalar/small-ID properties;
        # it must not serialize or scan the vocabulary again. Retain this
        # result for the entire TI lifetime, including every later request.
        self.tokenizer_metadata = validate_tokenizer_info_metadata(
            tokenizer_info,
            vocab_type=xgr.VocabType.RAW,
            vocab_size=vocab_size,
            add_prefix_space=False,
            stop_token_ids=mixed.control_ids["tokenizer_eos"],
        )
        self.verification_options = dict(registry.verification_options)
        if self.verification_options["debug_ti_validation"]:
            from .scheme31_verified import ValidatedTokenizer

            self._validated_ti = ValidatedTokenizer(tokenizer_info)
            if registry.service_mode:
                # Debug checks the actual cloud TI against its actual mixed
                # input table. It needs no trusted-produced TI proof/hash and
                # changes no artifact. Padding follows the native empty slot.
                expected = tuple(
                    mixed.vocab_bytes.get(tid, b"") for tid in range(vocab_size)
                )
                if self._validated_ti._snapshot.decoded != expected:
                    raise ValueError(
                        "runtime TokenizerInfo bytes differ from the mixed artifact"
                    )
                # A local independent reconstruction also checks sorted-index
                # and trie contents. Structural snapshot parsing alone checks
                # trie length, so comparing decoded bytes alone is insufficient.
                # This second construction exists only in explicit TI debug.
                reference_info = build_raw_tokenizer_info(
                    mixed.vocab_bytes,
                    vocab_size=vocab_size,
                    stop_token_ids=mixed.control_ids["tokenizer_eos"],
                )
                reference_digest = ValidatedTokenizer(reference_info).digest
                if self._validated_ti.digest != reference_digest:
                    raise ValueError(
                        "runtime TokenizerInfo snapshot differs from local reconstruction"
                    )
            if (
                registry.tokenizer_info_digest is not None
                and self._validated_ti.digest != registry.tokenizer_info_digest
            ):
                raise ValueError(
                    "runtime TokenizerInfo differs from the certified table"
                )
        elif self.verification_options["debug_ab_validation"]:
            # A/B admission may still bind compiler ownership without doing a
            # cloud TI snapshot. The expected digest is deployment metadata,
            # not a claim that this mode recomputed the complete TI digest.
            self._validated_ti = MetadataTokenizerOwner(tokenizer_info)
        else:
            self._validated_ti = None
        self.tokenizer_info = copy.copy(tokenizer_info)
        if not set(self.tokenizer_metadata.stop_token_ids).issubset(
            registry.native_stop_token_ids
        ):
            raise ValueError("native stop context must include tokenizer EOS IDs")
        self.compiler_options = dict(registry.compiler_options)
        self.registry = registry
        self._admitted_lock = threading.RLock()
        self._admitted_cache = OrderedDict()
        self._admitted_statistics = {
            "hits": 0,
            "misses": 0,
            "admissions": 0,
            "debug_verifications": 0,
            "evictions": 0,
        }

    def create_compiler(self):
        """Use the native compiler/cache; ownership tracking is A/B debug only."""
        if self.verification_options["debug_ab_validation"]:
            return self._validated_ti.create_compiler(**self.compiler_options)
        import xgrammar as xgr

        return xgr.GrammarCompiler(self.tokenizer_info, **self.compiler_options)

    def _request_context(self, request_type, grammar_spec, stop_token_ids):
        """Check request shape/EOS policy using the retained small TI fields."""
        effective_stops = stop_token_ids or self.tokenizer_metadata.stop_token_ids
        key = self.registry._key(request_type, grammar_spec, effective_stops)
        if not set(self.tokenizer_metadata.stop_token_ids).issubset(key[2]):
            raise ValueError("Matcher stop override omits tokenizer EOS IDs")
        if not set(self.registry.native_stop_token_ids).issubset(key[2]):
            raise ValueError("Matcher stop override omits native generation EOS IDs")
        return key

    def _current_evidence(self, request_type, grammar_spec, stop_token_ids):
        from .scheme31_certificate import _validate_certificate
        from .scheme31_product_compare import (
            PRODUCT_CERTIFICATE_FORMAT,
            validate_product_certificate,
        )

        key = self._request_context(request_type, grammar_spec, stop_token_ids)
        effective_stops = key[2]
        entry = self.registry.entry(request_type, grammar_spec, effective_stops)
        certificate = entry["certificate"]
        # This authenticates no external producer: the configured ingress/store
        # is trusted. It checks the small admission record, not compiled product
        # C. The expected TI digest is trusted deployment metadata. Only the
        # separate TI debug switch recomputes the full cloud TI snapshot.
        if certificate.get("format") == PRODUCT_CERTIFICATE_FORMAT:
            validate_product_certificate(certificate, self.registry.profile_id)
        else:
            _validate_certificate(certificate, self.registry.profile_id)
        if (
            certificate.get("mixed_tokenizer_sha256")
            != self.registry.tokenizer_info_digest
        ):
            raise ValueError("admission evidence uses a different TokenizerInfo")
        return key, certificate

    def get_admitted_compiled(self, request_type, grammar_spec, stop_token_ids):
        """Reuse an owned immutable ctx while its ingress admission remains valid.

        Evidence absence/replacement is checked on every request. The cache owns
        a private wrapper copy, and the caller gets another copy, so rebinding
        a returned Python handle cannot replace the cache's admitted object.
        Ownership is a lifecycle check; it does not prove B/C equivalence.
        """
        if not self.verification_options["debug_ab_validation"]:
            self._request_context(request_type, grammar_spec, stop_token_ids)
            # The native compiler already owns the immutable compiled cache.
            # The default route adds neither a second cache nor certificate I/O.
            return None
        key, certificate = self._current_evidence(
            request_type, grammar_spec, stop_token_ids
        )
        with self._admitted_lock:
            cached = self._admitted_cache.get(key)
            if (
                not self.verification_options["debug_full_validation"]
                and cached is not None
                and cached[0] == certificate
            ):
                self._validated_ti.validate_origin(cached[1])
                self._admitted_cache.move_to_end(key)
                self._admitted_statistics["hits"] += 1
                logger.info(
                    "Scheme31 reused profile=%s request_type=%s",
                    self.registry.profile_id,
                    request_type,
                )
                return copy.copy(cached[1])
            self._admitted_statistics["misses"] += 1
        return None

    def compiled_cache_info(self):
        with self._admitted_lock:
            return self._admitted_statistics | {
                "size": len(self._admitted_cache),
                "capacity": self.verification_options["verified_cache_capacity"],
            }

    def clear_compiled_cache(self):
        """Drop reusable ctx references; already-created Matchers stay valid."""
        with self._admitted_lock:
            self._admitted_cache.clear()

    def admit_compiled(
        self,
        request_type: str,
        grammar_spec: str,
        compiled,
        stop_token_ids: set[int] | None,
    ) -> None:
        """Admit native C using trusted A/B evidence; compare B/C only in debug.

        The backend calls the same native entry point/options used by ingress.
        Detecting an own-compiler product incorrectly substituted for this
        request is outside the default deployment contract. Debug mode retains
        the previous complete compiled fingerprint check for diagnosis.
        """

        if not self.verification_options["debug_ab_validation"]:
            self._request_context(request_type, grammar_spec, stop_token_ids)
            return

        # Mirror the native backend: an empty override uses TI's native stops.
        # Native rejected-list masks begin with all IDs; accepted-list masks do
        # not. Applying EOS policy to every TI stop makes the normalized cache
        # equivalence valid for all three native mask storage representations.
        key, certificate = self._current_evidence(
            request_type, grammar_spec, stop_token_ids
        )
        try:
            # No arbitrary import fallback: only this backend's native compiler
            # can supply an artifact. Checking its retained handle needs no
            # serialization, token-table scan or compiled-graph reconstruction.
            self._validated_ti.validate_origin(compiled)
            if self.verification_options["debug_full_validation"]:
                from .scheme31_product_compare import (
                    PRODUCT_CERTIFICATE_FORMAT,
                    verify_product_binding,
                )

                if certificate.get("format") == PRODUCT_CERTIFICATE_FORMAT:
                    verify_product_binding(
                        compiled,
                        certificate,
                        self.registry.profile_id,
                        self._validated_ti,
                    )
                else:
                    self._validated_ti.verify(
                        compiled,
                        certificate,
                        self.registry.profile_id,
                        debug_full_validation=True,
                    )
        except (ValueError, TypeError, KeyError) as error:
            logger.error(
                "Scheme31 engine admission rejected profile=%s request_type=%s code=%s",
                self.registry.profile_id,
                request_type,
                getattr(error, "code", type(error).__name__),
            )
            raise ValueError(
                "native compiled artifact failed scheme 3.1 admission"
            ) from None
        with self._admitted_lock:
            self._admitted_statistics["admissions"] += 1
            if self.verification_options["debug_full_validation"]:
                self._admitted_statistics["debug_verifications"] += 1
            self._admitted_cache[key] = (
                copy.deepcopy(certificate),
                copy.copy(compiled),
            )
            self._admitted_cache.move_to_end(key)
            if (
                len(self._admitted_cache)
                > self.verification_options["verified_cache_capacity"]
            ):
                self._admitted_cache.popitem(last=False)
                self._admitted_statistics["evictions"] += 1
        debug_verified = self.verification_options["debug_full_validation"]
        if debug_verified:
            logger.info(
                "Scheme31 B/C debug verified profile=%s request_type=%s",
                self.registry.profile_id,
                request_type,
            )
        logger.info(
            "Scheme31 admitted profile=%s request_type=%s ingress_compiled=%s "
            "ingress_certificate=%s policy=%s bc_verified=%s evidence_format=%s",
            self.registry.profile_id,
            request_type,
            certificate["mixed_compiled_sha256"],
            certificate["certificate_sha256"],
            "ingress_and_debug_bc" if debug_verified else "ingress_only",
            "true" if debug_verified else "false",
            certificate["format"],
        )

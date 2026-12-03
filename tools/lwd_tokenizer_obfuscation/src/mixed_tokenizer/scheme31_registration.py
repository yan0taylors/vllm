"""Optional trusted A/B diagnostics for the scheme 3.1 runtime.

This module may read the original vocabulary, schema and private permutation.
The default trusted path uses ``scheme31_rewriter`` and never imports this
module. Explicit debug admission retains actual compiled-product evidence and
its necessary full-TI proof premises; no private byte table is exported.
"""

from __future__ import annotations

import copy
import json
import logging
import threading
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

from .codec import canonical_json
from .permutation import BytePermutation
from .runtime import MixedTokenizer
from .scheme31_certificate import (
    CertificateError,
    build_raw_tokenizer_info,
)
from .scheme31_config import compiler_options as validate_compiler_options
from .scheme31_config import native_stop_ids, native_version
from .scheme31_config import verification_options as validate_verification_options
from .scheme31_rewriter import native_spec as native_spec  # noqa: PLC0414 - preserve the public import
from .scheme31_rewriter import rewrite_native_constraint
from .scheme31_store import AdmissionStore
from .scheme31_verified import ValidatedPairContext, ValidatedTokenizer

COMPILER_OPTIONS = validate_compiler_options()
logger = logging.getLogger(__name__)


def compile_native(compiler, request_type, grammar_spec, *, disable_any_whitespace):
    """Invoke the same native compiler methods/options as backend_xgrammar.

    Ingress and EngineCore must choose the same entry point. In particular,
    Lark is not EBNF and the legacy structural-tag API has separate arguments.
    """
    if request_type == "json":
        return compiler.compile_json_schema(
            grammar_spec,
            any_whitespace=not disable_any_whitespace,
            separators=(",", ":") if disable_any_whitespace else None,
        )
    if request_type == "regex":
        return compiler.compile_regex(grammar_spec)
    if request_type == "grammar":
        from vllm.v1.structured_output.utils import grammar_is_likely_lark

        if grammar_is_likely_lark(grammar_spec):
            return compiler.compile_lark(grammar_spec)
        return compiler.compile_grammar(grammar_spec)
    if request_type == "structural_tag":
        import xgrammar as xgr

        tag = json.loads(grammar_spec)
        if "structures" in tag:
            items = [
                xgr.StructuralTagItem(
                    begin=item["begin"],
                    schema=json.dumps(item["schema"]),
                    end=item["end"],
                )
                for item in tag["structures"]
            ]
            return compiler.compile_structural_tag(items, tag["triggers"])
        return compiler.compile_structural_tag(grammar_spec)
    raise ValueError("unsupported native compiler entry")


@dataclass(frozen=True)
class RegisteredConstraint:
    """Trusted diagnostics plus a request that contains only the mixed schema."""

    original_request: dict
    mixed_request: dict
    registry_entry: dict
    reference_compiled: object
    mixed_compiled: object


class ConstraintRegistrar:
    """Explicit debug API: compile both sides and require admission evidence.

    Each instance owns separate reference/mixed compilers bound to immutable
    TokenizerInfo tables. A bounded single-flight cache avoids duplicate pair
    certification; native whole-grammar/rule caches remain independent. Only
    successful certificates can be published to the runtime's shared store.
    """

    def __init__(
        self,
        runtime: MixedTokenizer,
        permutation: BytePermutation,
        reference_info,
        *,
        policy: str,
        disable_any_whitespace: bool = False,
        compiler_options: dict | None = None,
        validation_cache_capacity: int = 128,
        verification_options: dict | None = None,
    ):
        from .scheme31_profiles import validate_restricted_mapping

        validate_restricted_mapping(permutation, policy)
        if permutation.commitment(runtime.profile_id) != runtime.permutation_commitment:
            raise ValueError("private mapping does not match the runtime artifact")
        self.runtime = runtime
        self.permutation = permutation
        self.policy = policy
        if type(disable_any_whitespace) is not bool:
            raise ValueError("invalid whitespace configuration")
        if (
            type(validation_cache_capacity) is not int
            or not 1 <= validation_cache_capacity <= 1_000_000
        ):
            raise ValueError("invalid validation-cache capacity")
        self.disable_any_whitespace = disable_any_whitespace
        self.compiler_options = validate_compiler_options(compiler_options)
        self.verification_options = validate_verification_options(verification_options)
        # Constructing this diagnostic class explicitly opts into A/B. Default
        # production callers use TrustedConstraintRewriter, which imports no
        # native compiler. A/B needs full trusted TI premises even when cloud
        # debug_ti_validation is off; this is not a hidden production scan.
        self.verification_options["debug_ab_validation"] = True
        self.validation_cache_capacity = validation_cache_capacity
        self._reference_validation = ValidatedTokenizer(reference_info)
        self.reference_info = self._reference_validation.tokenizer_info
        mixed_info = build_raw_tokenizer_info(
            runtime.vocab_bytes,
            vocab_size=runtime.model_vocab_size,
            stop_token_ids=runtime.control_ids["tokenizer_eos"],
        )
        self._mixed_validation = ValidatedTokenizer(mixed_info)
        self.mixed_info = self._mixed_validation.tokenizer_info
        self._pair_validation = ValidatedPairContext(
            self._reference_validation,
            self._mixed_validation,
            permutation,
            profile_id=runtime.profile_id,
            debug_full_validation=self.verification_options["debug_full_validation"],
        )
        # The 134-byte extension validates complete native products, including
        # multi-rule FSM/CFG data. Its evidence intentionally does not claim the
        # legacy single-rule all-prefix theorem. The fixed policy is already
        # part of the deployment/cache binding, so old stores cannot be reused.
        from .scheme31_profiles import EXTENDED_POLICY

        self._product_validation = None
        if policy == EXTENDED_POLICY:
            from .scheme31_product_compare import ProductPairContext

            self._product_validation = ProductPairContext(
                self._reference_validation,
                self._mixed_validation,
                permutation,
                profile_id=runtime.profile_id,
                validated_pair=self._pair_validation,
            )
        # Only owner-created compilers can borrow the verified TI snapshots.
        self.reference_compiler = self._reference_validation.create_compiler(
            **self.compiler_options
        )
        self.mixed_compiler = self._mixed_validation.create_compiler(
            **self.compiler_options
        )
        self.native_stops = native_stop_ids(runtime.control_ids)
        if not set(self.mixed_info.stop_token_ids).issubset(self.native_stops):
            raise ValueError("native stop context must include tokenizer EOS IDs")
        self._lock = threading.RLock()
        self._cache: OrderedDict[tuple, RegisteredConstraint] = OrderedDict()
        self._pending: dict[tuple, Future] = {}
        self._generation = 0
        self._statistics = {
            "hits": 0,
            "misses": 0,
            "waits": 0,
            "evictions": 0,
            "certifications": 0,
            "certification_rejections": 0,
        }
        self._store: AdmissionStore | None = None
        self._base_binding = {
            "profile_id": runtime.profile_id,
            "artifact_digest": runtime.artifact_digest,
            "permutation_commitment": runtime.permutation_commitment,
            "model_vocab_size": runtime.model_vocab_size,
            "tokenizer_info_digest": self._mixed_validation.digest,
            "reference_tokenizer_info_digest": self._reference_validation.digest,
            "compiler_options": dict(self.compiler_options),
            "disable_any_whitespace": disable_any_whitespace,
            "native_stop_token_ids": self.native_stops,
            "policy": policy,
            "xgrammar_version": native_version(),
            "validation_cache_capacity": validation_cache_capacity,
            "verification_options": dict(self.verification_options),
        }

    def register(
        self, request_type: str, specification: object, *, stop_token_ids=()
    ) -> RegisteredConstraint:
        """Rewrite once and compare both native compilation results.

        Legacy policies require the single-rule all-prefix certificate. The
        134-byte policy requires complete serialized-product correspondence;
        that evidence does not claim an arbitrary-CFG runtime theorem.

        Failed compilation, unsupported graph shape or cache divergence never
        creates a registry entry. There is no sampling-only fallback.
        """
        effective_type, original_spec, mixed_spec = rewrite_native_constraint(
            request_type, specification, self.permutation, policy=self.policy
        )
        extra_stops = list(stop_token_ids)
        if any(
            type(tid) is not int or not 0 <= tid < self.runtime.model_vocab_size
            for tid in extra_stops
        ):
            raise ValueError("invalid numeric stop token")
        effective_stops = tuple(sorted(set(self.native_stops + extra_stops)))
        # Schemas are exact native strings, not sorted JSON objects. The fixed
        # per-instance binding contributes full TI/profile/version/options; stop
        # IDs are normalized because their ordering has no Matcher semantics.
        key = (effective_type, original_spec, mixed_spec, effective_stops)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self._statistics["hits"] += 1
                return self._publish_copy(cached)
            pending = self._pending.get(key)
            owner = pending is None
            if owner:
                pending = Future()
                self._pending[key] = pending
                self._statistics["misses"] += 1
            else:
                self._statistics["waits"] += 1
            generation = self._generation
        if not owner:
            return self._publish_copy(pending.result())
        try:
            result = self._compile_pair(
                effective_type, original_spec, mixed_spec, effective_stops
            )
            # Publish before completing the future: every returned request has
            # committed evidence visible to already-running API/engine workers.
            self._publish_copy(result)
            with self._lock:
                self._statistics["certifications"] += 1
                if generation == self._generation:
                    self._cache[key] = result
                    self._cache.move_to_end(key)
                    if len(self._cache) > self.validation_cache_capacity:
                        self._cache.popitem(last=False)
                        self._statistics["evictions"] += 1
                self._pending.pop(key, None)
                pending.set_result(result)
            return self._copy_result(result)
        except BaseException as error:
            with self._lock:
                self._pending.pop(key, None)
                pending.set_exception(error)
            raise

    def _compile_pair(self, effective_type, original_spec, mixed_spec, effective_stops):
        options = {"disable_any_whitespace": self.disable_any_whitespace}
        if self._product_validation is not None:
            # Preserve vLLM's own feature checks (e.g. ignored multipleOf or
            # pattern-plus-length combinations). This is native API validity,
            # not the removed single-root/proof-range capability gate. It runs
            # only on a cache miss, never on every hot request.
            from vllm.sampling_params import SamplingParams, StructuredOutputsParams
            from vllm.v1.structured_output.backend_xgrammar import (
                validate_xgrammar_grammar,
            )

            try:
                for spec in (original_spec, mixed_spec):
                    params = SamplingParams(
                        temperature=0,
                        structured_outputs=StructuredOutputsParams(
                            **{effective_type: spec}
                        ),
                    )
                    validate_xgrammar_grammar(params)
            except Exception:  # noqa: BLE001 - sanitize every native schema-bearing error
                raise CertificateError("NATIVE_REQUEST_REJECTED") from None
        try:
            reference = compile_native(
                self.reference_compiler, effective_type, original_spec, **options
            )
            mixed = compile_native(
                self.mixed_compiler, effective_type, mixed_spec, **options
            )
        except Exception:  # noqa: BLE001 - sanitize every native schema-bearing error
            # Native parse errors can include schema literals. The caller gets
            # a fixed code, with no chained plaintext exception.
            raise CertificateError("NATIVE_COMPILATION_REJECTED") from None
        try:
            validation = self._product_validation or self._pair_validation
            certificate = validation.certify(reference, mixed)
        except CertificateError as error:
            # A/B admission is an explicitly selected debug boundary. Never
            # publish a rejected pair or forward its request to EngineCore.
            # Emit one ERROR event per actual single-flight proof attempt;
            # waiting callers receive the same failure without duplicate alarms.
            # Codes identify the failed check without exposing either schema,
            # decoded token bytes, the private map, or an exception traceback.
            with self._lock:
                self._statistics["certification_rejections"] += 1
            logger.error(
                "SCHEME31_AB_VALIDATION_REJECTED "
                "profile=%s request_type=%s reason=%s action=reject",
                self.runtime.profile_id,
                effective_type,
                error.code,
            )
            raise
        entry = {
            "request_type": effective_type,
            "grammar_spec": mixed_spec,
            "stop_token_ids": list(effective_stops),
            "certificate": certificate,
        }
        return RegisteredConstraint(
            {effective_type: original_spec},
            {effective_type: mixed_spec},
            entry,
            reference,
            mixed,
        )

    @staticmethod
    def _copy_result(result: RegisteredConstraint) -> RegisteredConstraint:
        # C++ CompiledGrammar has no mutation API. Copy Python wrappers as well
        # as dictionaries: replacing a caller's wrapper _handle or editing its
        # returned certificate must not poison a later trusted cache hit.
        return RegisteredConstraint(
            copy.deepcopy(result.original_request),
            copy.deepcopy(result.mixed_request),
            copy.deepcopy(result.registry_entry),
            copy.copy(result.reference_compiled),
            copy.copy(result.mixed_compiled),
        )

    def _publish_copy(self, result: RegisteredConstraint) -> RegisteredConstraint:
        if self._store is not None:
            self._store.publish(result.registry_entry)
        return self._copy_result(result)

    @property
    def entries(self) -> list[dict]:
        """Legacy snapshot of the bounded cache, never an unbounded schema list."""
        with self._lock:
            return [copy.deepcopy(item.registry_entry) for item in self._cache.values()]

    def cache_info(self) -> dict:
        with self._lock:
            return self._statistics | {
                "size": len(self._cache),
                "capacity": self.validation_cache_capacity,
                "inflight": len(self._pending),
            }

    def clear_cache(self, *, clear_native=False, clear_published=False) -> None:
        """Invalidate validation reuse; clearing native caches requires quiescence.

        An already-running validation may finish for its request but cannot put
        its result back into the cleared validation cache. Native cache clearing
        is rejected while validation runs rather than racing C++ construction.
        This is cache maintenance, not credential revocation: an in-flight
        successful request may republish evidence after ``clear_published``.
        """
        with self._lock:
            if clear_native and self._pending:
                raise ValueError("native cache clearing requires idle admission")
            self._generation += 1
            self._cache.clear()
            if clear_native:
                self.reference_compiler.clear_cache()
                self.mixed_compiler.clear_cache()
            if clear_published and self._store is not None:
                self._store.clear()

    def write_dynamic_config(
        self, path: Path, store_path: Path, *, max_entries=1024
    ) -> None:
        """Prepare an empty deployment; no schema compilation happens offline."""
        path, store_path = Path(path), Path(store_path).resolve()
        if path.exists():
            raise FileExistsError(path)
        document = self._base_binding | {
            "format": "scheme31-dynamic-v3",
            "admission_store": str(store_path),
            "admission_store_capacity": max_entries,
        }
        store = AdmissionStore.create(store_path, self._base_binding, max_entries)
        with path.open("xb") as stream:
            stream.write(canonical_json(document))
        self._store = store

    def bind_dynamic_config(self, path: Path) -> None:
        """Reconnect a trusted process without changing the deployment identity."""
        from .scheme31_runtime import Scheme31DynamicRegistry

        registry = Scheme31DynamicRegistry.from_file(path)
        self._bind_dynamic_registry(registry)

    def _bind_dynamic_registry(self, registry) -> None:
        """Bind an already validated deployment without rereading its config."""
        expected_binding = dict(self._base_binding)
        if "permutation_commitment" not in registry.binding:
            expected_binding.pop("permutation_commitment")
        if "verification_options" not in registry.binding:
            expected_binding.pop("verification_options")
            if self.verification_options != validate_verification_options():
                raise ValueError(
                    "legacy deployment requires default verification options"
                )
        if registry.binding != expected_binding:
            raise ValueError("trusted admission configuration differs from deployment")
        self._store = AdmissionStore(
            registry.store.path,
            registry.binding,
            registry.store.capacity,
            writable=True,
        )

    @classmethod
    def from_dynamic_config(
        cls,
        runtime,
        permutation,
        reference_info,
        path: Path,
        *,
        admission_store: Path | None = None,
    ):
        """Load fixed settings; default mode delegates without using reference TI."""
        from .scheme31_runtime import Scheme31DynamicRegistry

        if admission_store is None:
            registry = Scheme31DynamicRegistry.from_file(path)
        else:
            # Portable startup manifests own the actual store path. Rebase
            # just this locator in memory; retain every semantic binding and
            # never rewrite the immutable exported configuration.
            from .codec import load_json

            document = load_json(path)
            document["admission_store"] = str(Path(admission_store).resolve())
            registry = Scheme31DynamicRegistry(document)
        binding = registry.binding
        if not registry.verification_options["debug_ab_validation"]:
            from .scheme31_rewriter import TrustedConstraintRewriter

            return TrustedConstraintRewriter.from_registry(
                runtime, permutation, registry
            )
        result = cls(
            runtime,
            permutation,
            reference_info,
            policy=binding["policy"],
            disable_any_whitespace=binding["disable_any_whitespace"],
            compiler_options=binding["compiler_options"],
            validation_cache_capacity=binding["validation_cache_capacity"],
            verification_options=binding.get("verification_options"),
        )
        result._bind_dynamic_registry(registry)
        return result

    def registry(self) -> dict:
        """Return runtime-only immutable-version data; the table stays private."""
        if not self.entries:
            raise ValueError("cannot publish an empty constraint registry")
        return {
            "format": "scheme31-registry-v2",
            "profile_id": self.runtime.profile_id,
            "artifact_digest": self.runtime.artifact_digest,
            "model_vocab_size": self.runtime.model_vocab_size,
            "tokenizer_info_digest": self._mixed_validation.digest,
            "compiler_options": dict(self.compiler_options),
            "disable_any_whitespace": self.disable_any_whitespace,
            "native_stop_token_ids": self.native_stops,
            "entries": list(self.entries),
            "verification_options": dict(self.verification_options),
        }

    def write_registry(self, path: Path) -> None:
        """Publish exclusively after every requested registration has succeeded."""
        with Path(path).open("xb") as stream:
            stream.write(canonical_json(self.registry()))

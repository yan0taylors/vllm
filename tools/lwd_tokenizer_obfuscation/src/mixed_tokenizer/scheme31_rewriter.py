"""Trusted schema rewriting without production A/B compilation or evidence.

The default request path only applies the reviewed semantic rewrite. Native
XGrammar compilation belongs to EngineCore. The optional A/B diagnostic loader
below is deliberately lazy: ordinary deployments do not load an original HF
TokenizerInfo, snapshot a vocabulary, construct compilers, or open a proof DB.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .codec import canonical_json, load_json
from .deployment import file_digest
from .scheme31_config import compiler_options as validate_compiler_options
from .scheme31_config import native_stop_ids, native_version
from .scheme31_config import verification_options as validate_verification_options
from .scheme31_profiles import validate_restricted_mapping
from .scheme31_schema import rewrite_constraint


def native_spec(request_type: str, value: object) -> str:
    """Match the native API's string representation without sorting fields."""
    if request_type in {"json", "structural_tag"}:
        return json.dumps(value, ensure_ascii=True, allow_nan=False)
    if request_type in {"regex", "grammar"} and isinstance(value, str):
        return value
    raise ValueError("unsupported effective native constraint")


def choice_as_native_grammar(choices: list[str]) -> str:
    """Lightweight mirror of the paired vLLM 0.32.0 choice literal formatter.

    Importing vllm.v1.structured_output.utils on the first trusted choice would
    load the entire vLLM/Torch dependency chain. This pure formatting function
    preserves its exact escape contract, including the paired C0/DEL fix.
    Regression tests compare all Unicode code points and combinations against
    the real paired native helper. No new choice validation is introduced.
    """
    escapes = {"\\": r"\\", '"': r"\"", "\n": r"\n", "\r": r"\r", "\t": r"\t"}

    def escape_char(char):
        if char in escapes:
            return escapes[char]
        if ord(char) < 0x20 or ord(char) == 0x7F:
            return f"\\u{ord(char):04x}"
        return char

    escaped = ("".join(escape_char(char) for char in value) for value in choices)
    return "root ::= " + " | ".join(f'"{value}"' for value in escaped)


def rewrite_native_constraint(request_type, specification, permutation, *, policy):
    """Return native entry point and original/mixed specs for both run modes.

    Choice and JSON-object requests have native effective grammar types. Keeping
    this normalization shared prevents debug admission and default forwarding
    from silently selecting different compiler APIs or JSON property orders.
    """
    mixed_value = rewrite_constraint(
        request_type, specification, permutation, policy=policy
    )
    if request_type == "json_object":
        spec = native_spec("json", {"type": "object"})
        return "json", spec, spec
    if request_type == "choice":
        return (
            "grammar",
            choice_as_native_grammar(specification),
            choice_as_native_grammar(mixed_value),
        )
    original_value = (
        json.loads(specification)
        if request_type in {"json", "structural_tag"} and isinstance(specification, str)
        else specification
    )
    effective_mixed = (
        json.loads(mixed_value)
        if request_type == "structural_tag" and isinstance(mixed_value, str)
        else mixed_value
    )
    return (
        request_type,
        native_spec(request_type, original_value),
        native_spec(request_type, effective_mixed),
    )


@dataclass(frozen=True)
class RewrittenConstraint:
    """Compatible request result with no claim of an A/B certificate."""

    original_request: dict
    mixed_request: dict
    registry_entry: None = None
    reference_compiled: None = None
    mixed_compiled: None = None


class TrustedConstraintRewriter:
    """Fixed-profile trusted frontend; no compiler or admission store is owned.

    ``register`` keeps the existing client/session API, but its result is a
    rewritten request, not proof. Deterministic semantic failures still reject
    before forwarding; XGrammar handles native syntax/compilation failures.
    """

    def __init__(
        self,
        runtime,
        permutation,
        *,
        policy,
        disable_any_whitespace=False,
        compiler_options=None,
        validation_cache_capacity=128,
        verification_options=None,
        tokenizer_info_digest=None,
        reference_tokenizer_info_digest=None,
    ):
        validate_restricted_mapping(permutation, policy)
        if permutation.commitment(runtime.profile_id) != runtime.permutation_commitment:
            raise ValueError("private mapping does not match the runtime artifact")
        if type(disable_any_whitespace) is not bool:
            raise ValueError("invalid whitespace configuration")
        if (
            type(validation_cache_capacity) is not int
            or not 1 <= validation_cache_capacity <= 1_000_000
        ):
            raise ValueError("invalid validation-cache capacity")
        self.runtime, self.permutation, self.policy = runtime, permutation, policy
        self.disable_any_whitespace = disable_any_whitespace
        self.compiler_options = validate_compiler_options(compiler_options)
        self.verification_options = validate_verification_options(verification_options)
        if self.verification_options["debug_ab_validation"]:
            raise ValueError("A/B debug requires ConstraintRegistrar")
        self.validation_cache_capacity = validation_cache_capacity
        self.native_stops = native_stop_ids(runtime.control_ids)
        # Diagnostics are process-local choices, never deployment identity.
        # A TI debug switch does not construct any trusted TI here; the cloud
        # checks its constructed TI directly against the loaded vocabulary.
        self._base_binding = {
            "profile_id": runtime.profile_id,
            "artifact_digest": runtime.artifact_digest,
            "permutation_commitment": runtime.permutation_commitment,
            "model_vocab_size": runtime.model_vocab_size,
            "tokenizer_info_digest": tokenizer_info_digest,
            "reference_tokenizer_info_digest": reference_tokenizer_info_digest,
            "compiler_options": dict(self.compiler_options),
            "disable_any_whitespace": disable_any_whitespace,
            "native_stop_token_ids": self.native_stops,
            "policy": policy,
            "xgrammar_version": native_version(),
            "validation_cache_capacity": validation_cache_capacity,
        }

    def register(self, request_type, specification, *, stop_token_ids=()):
        """Rewrite a request without any vocabulary or compiled-product scan."""
        if any(
            type(tid) is not int or not 0 <= tid < self.runtime.model_vocab_size
            for tid in stop_token_ids
        ):
            raise ValueError("invalid numeric stop token")
        kind, original, mixed = rewrite_native_constraint(
            request_type, specification, self.permutation, policy=self.policy
        )
        return RewrittenConstraint({kind: original}, {kind: mixed})

    def write_dynamic_config(self, path: Path, store_path: Path, *, max_entries=1024):
        """Export immutable settings; default mode creates no empty proof DB."""
        if type(max_entries) is not int or not 1 <= max_entries <= 1_000_000:
            raise ValueError("invalid admission-store capacity")
        document = self._base_binding | {
            "format": "scheme31-dynamic-v3",
            "admission_store": str(Path(store_path).resolve()),
            "admission_store_capacity": max_entries,
        }
        with Path(path).open("xb") as stream:
            stream.write(canonical_json(document))

    @classmethod
    def from_registry(cls, runtime, permutation, registry):
        """Retain semantic bindings independently of process debug switches."""
        binding = dict(registry.binding)
        binding.pop("verification_options", None)
        result = cls(
            runtime,
            permutation,
            policy=binding["policy"],
            disable_any_whitespace=binding["disable_any_whitespace"],
            compiler_options=binding["compiler_options"],
            validation_cache_capacity=binding["validation_cache_capacity"],
            tokenizer_info_digest=binding["tokenizer_info_digest"],
            reference_tokenizer_info_digest=binding["reference_tokenizer_info_digest"],
        )
        expected = dict(result._base_binding)
        if "permutation_commitment" not in binding:
            expected.pop("permutation_commitment")
        if binding != expected:
            raise ValueError("trusted rewrite configuration differs from deployment")
        return result


def validate_source_tokenizer(runtime, source_dir: Path):
    """Bind trusted input controls without constructing an original HF TI."""
    from .reference import validate_generation_file_binding

    # A missing generation file selects native model defaults. Adding one later
    # would change that selection even though tokenizer bytes remain identical.
    # Check this small optional input once when loading the trusted handler.
    validate_generation_file_binding(source_dir, runtime.source_files_sha256)
    files = {
        name: digest
        for name, digest in runtime.source_files_sha256.items()
        if name.startswith("tokenizer")
    }
    if not files:
        raise ValueError("bound tokenizer source checksums required")
    for name, expected in files.items():
        if Path(name).name != name or file_digest(Path(source_dir) / name) != expected:
            raise ValueError("original tokenizer differs from the bound artifact")


def load_constraint_handler(
    runtime,
    permutation,
    path,
    *,
    source_dir: Path,
    admission_store: Path | None = None,
    debug_ab_validation: bool = False,
    guidance_tokenization_path: Path | None = None,
):
    """Select local diagnostics without writing/changing deployment artifacts.

    A/B debug never publishes a certificate or requires the cloud to match a
    debug setting. A successful result sends exactly the same mixed request as
    default mode. The in-memory diagnostic cache dies with this trusted process.
    """
    from .scheme31_runtime import Scheme31DynamicRegistry

    if type(debug_ab_validation) is not bool:
        raise ValueError("debug_ab_validation must be a boolean")
    document = load_json(path)
    if document.get("format") == "scheme31-guidance-v1":
        from .scheme31_guidance import TrustedGuidanceRewriter

        validate_source_tokenizer(runtime, source_dir)
        checker = None
        if debug_ab_validation:
            from .scheme31_guidance_debug import GuidanceDebugChecker

            checker = GuidanceDebugChecker(
                runtime,
                source_dir,
                document,
                tokenization_document=(
                    load_json(guidance_tokenization_path)
                    if guidance_tokenization_path
                    else None
                ),
            )
        return TrustedGuidanceRewriter(
            runtime, permutation, document, debug_checker=checker
        )
    if admission_store is not None:
        document["admission_store"] = str(Path(admission_store).resolve())
    registry = Scheme31DynamicRegistry(document, service_mode=True)
    validate_source_tokenizer(runtime, source_dir)
    # This also rejects profile/mapping/stop/config mismatches before any debug
    # compiler is initialized. Historical artifact debug flags are ignored.
    rewriter = TrustedConstraintRewriter.from_registry(runtime, permutation, registry)
    if not debug_ab_validation:
        return rewriter

    # A/B diagnostics inherently require both original and mixed vocabularies
    # as proof premises. These full snapshots belong only to this explicit
    # trusted debug path; the cloud's TI debug switch remains independent.
    import xgrammar as xgr
    from transformers import AutoTokenizer

    from .scheme31_registration import ConstraintRegistrar

    reference = AutoTokenizer.from_pretrained(
        source_dir, local_files_only=True, trust_remote_code=False
    )
    info = xgr.TokenizerInfo.from_huggingface(
        reference, vocab_size=runtime.model_vocab_size
    )
    result = ConstraintRegistrar(
        runtime,
        permutation,
        info,
        policy=registry.binding["policy"],
        disable_any_whitespace=registry.disable_any_whitespace,
        compiler_options=registry.compiler_options,
        validation_cache_capacity=registry.binding["validation_cache_capacity"],
    )
    # Intentionally no _bind_dynamic_registry: the registrar's local cache is
    # sufficient for this debug run, and _store remains None. Do not create,
    # open, copy, or publish a DB merely because the caller enabled diagnostics.
    return result

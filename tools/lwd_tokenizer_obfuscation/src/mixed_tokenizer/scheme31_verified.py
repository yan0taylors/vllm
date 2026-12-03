"""Owned native compilers with once-per-lifetime TokenizerInfo validation.

XGrammar 0.2.8 returns a new FFI TokenizerInfo wrapper for every compiled
artifact property access. Its public wrapper identity therefore cannot prove
that two wrappers share the same underlying tokenizer. Instead this module
constructs each native compiler itself from a validated, retained TI and marks
only that compiler's actual returned handles. No external compiler or arbitrary
artifact can be enrolled through this interface.

The ingress pair context retains every per-schema graph and token-mask proof.
EngineCore uses compiler ownership for lifecycle checks; its call to verify is
an optional B/C debug diagnostic. Debug mode can additionally repeat the old
full-TI checks as an independent regression oracle.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import xgrammar as xgr

from . import scheme31_certificate as proof
from .permutation import BytePermutation
from .runtime import validate_profile_id


@dataclass(frozen=True, slots=True)
class _Origin:
    owner: object
    handle: Any


class OwnedCompiledGrammar(xgr.CompiledGrammar):
    """Native-compatible result carrying a retained, non-address-only origin.

    This is a trusted-process ownership check, not cryptographic attestation
    against code that can rewrite private Python fields or native memory.
    """

    __slots__ = ("_scheme31_origin",)


class OwnedGrammarCompiler:
    """Delegate native compilation while retaining exact compiler ownership.

    There is deliberately no public method for stamping an arbitrary compiled
    object. The only path to an origin-bearing result invokes this instance's
    own native compiler, which was constructed from the owner's retained TI.
    """

    __slots__ = ("__compiler", "__owner")

    def __init__(self, owner: ValidatedTokenizer, **options):
        self.__owner = owner
        self.__compiler = xgr.GrammarCompiler(owner.tokenizer_info, **options)

    def __getattr__(self, name):
        attribute = getattr(self.__compiler, name)
        if not name.startswith("compile_"):
            return attribute

        def compile_owned(*args, **kwargs):
            native = attribute(*args, **kwargs)
            if type(native) is not xgr.CompiledGrammar:
                raise proof.CertificateError("NATIVE_COMPILED_TYPE")
            result = OwnedCompiledGrammar._create_from_handle(native._handle)
            result._scheme31_origin = _Origin(self.__owner._owner, native._handle)
            return result

        return compile_owned


@dataclass(frozen=True, slots=True, init=False)
class ValidatedTokenizer:
    """An immutable TI snapshot bound to compilers created by this context."""

    _tokenizer_info: Any = field(repr=False)
    _snapshot: Any = field(repr=False)
    _owner: object = field(repr=False)
    limits: proof.CertificateLimits

    def __init__(self, tokenizer_info, *, limits=None):
        proof._native_version()
        selected = limits or proof.CertificateLimits()
        # Keep a separate Python wrapper: rebinding the caller's _handle must
        # not silently change a compiler created later from this context.
        retained = copy.copy(tokenizer_info)
        checked = proof._tokenizer(retained, proof._Budget(selected))
        # Only normalized data is retained. The full JSON tree was needed for
        # validation/digest creation, but duplicating it per context is wasteful.
        snapshot = proof._Tokenizer(
            MappingProxyType({}),
            tuple(checked.decoded),
            tuple(checked.sorted_ids),
            checked.width,
            tuple(checked.stops),
            tuple(checked.specials),
            checked.ordinary_bits,
            checked.digest,
        )
        object.__setattr__(self, "_tokenizer_info", retained)
        object.__setattr__(self, "_snapshot", snapshot)
        object.__setattr__(self, "_owner", object())
        object.__setattr__(self, "limits", selected)

    @property
    def digest(self) -> str:
        return self._snapshot.digest

    @property
    def tokenizer_info(self):
        """Return an independent wrapper around the immutable retained native TI."""
        return copy.copy(self._tokenizer_info)

    def create_compiler(self, **options) -> OwnedGrammarCompiler:
        return OwnedGrammarCompiler(self, **options)

    def validate_origin(self, compiled) -> None:
        """Reject foreign or rebound wrappers without rereading the vocabulary.

        The origin retains the native FFI object itself, not its Python id or
        address. Its lifetime prevents pointer reuse. Shallow wrapper copies
        preserve ownership; _init_handle replacement no longer matches origin.
        """
        origin = getattr(compiled, "_scheme31_origin", None)
        if (
            type(compiled) is not OwnedCompiledGrammar
            or type(origin) is not _Origin
            or origin.owner is not self._owner
            or not origin.handle.same_as(compiled._handle)
        ):
            raise proof.CertificateError("COMPILED_TOKENIZER_OWNERSHIP")

    def verify(
        self,
        compiled,
        certificate: dict,
        profile_id: str,
        *,
        debug_full_validation=False,
    ) -> None:
        """Check actual graph/cache data; repeat full TI validation only for debug."""
        if type(debug_full_validation) is not bool:
            raise ValueError("debug_full_validation must be boolean")
        self.validate_origin(compiled)
        proof._validate_certificate(certificate, profile_id)
        actual = proof._compiled(
            compiled, proof._Budget(self.limits), tokenizer=self._snapshot
        )
        proof._validate_compiled_fingerprint(actual, certificate)
        if debug_full_validation:
            proof.verify_compiled_binding(compiled, certificate, profile_id)


@dataclass(frozen=True, slots=True)
class ValidatedPairContext:
    """Check a fixed TI/byte-map pair once, then prove every new actual grammar."""

    reference: ValidatedTokenizer
    mixed: ValidatedTokenizer
    permutation: BytePermutation = field(repr=False)
    profile_id: str
    debug_full_validation: bool = False

    def __post_init__(self):
        validate_profile_id(self.profile_id)
        if not isinstance(self.reference, ValidatedTokenizer) or not isinstance(
            self.mixed, ValidatedTokenizer
        ):
            raise TypeError("pair contexts require validated tokenizer owners")
        if type(self.debug_full_validation) is not bool:
            raise ValueError("debug_full_validation must be boolean")
        if not isinstance(self.permutation, BytePermutation):
            raise proof.CertificateError("BYTE_PERMUTATION_REQUIRED")
        proof._validate_tokenizer_relation(
            self.reference._snapshot,
            self.mixed._snapshot,
            self.permutation,
            proof._Budget(self.reference.limits),
        )

    def certify(self, reference, mixed) -> dict:
        """Preserve full graph and all-ID cache equivalence for every new schema."""
        self.reference.validate_origin(reference)
        self.mixed.validate_origin(mixed)
        budget = proof._Budget(self.reference.limits)
        left = proof._compiled(reference, budget, tokenizer=self.reference._snapshot)
        right = proof._compiled(mixed, budget, tokenizer=self.mixed._snapshot)
        result = proof._certify_snapshots(
            left,
            right,
            self.permutation,
            self.profile_id,
            proof._native_version(),
            budget,
        )
        if self.debug_full_validation:
            full = proof.certify_compiled_pair(
                reference,
                mixed,
                self.permutation,
                profile_id=self.profile_id,
                limits=self.reference.limits,
            )
            if full != result:
                raise proof.CertificateError("DEBUG_CERTIFICATE_MISMATCH")
        return result

"""Cache trusted native controller export once per deployment and request mode."""

from __future__ import annotations

import copy
import threading
from collections import OrderedDict
from pathlib import Path

from .codec import digest_json
from .scheme31_native_reasoning import (
    TEXT_GATE_NAMES,
    NativeControlError,
    build_native_reasoning_context,
    publish_native_reasoning_context,
)


class TrustedNativeReasoningPublisher:
    """Callable for TrustedNativeSession.reasoning_context, never cloud-side.

    The native tokenizer and profile are fixed for this object's lifetime.
    Only a digest of request mode arguments and the resulting context ID are
    retained in the LRU. A single lock coalesces concurrent identical misses;
    publication completes before the context reference can reach the engine.
    Eviction merely requires rebuilding an already immutable deployment record.
    """

    def __init__(
        self,
        runtime,
        original_tokenizer,
        parser_name,
        directory,
        *,
        permutation=None,
        parser_kwargs=None,
        marker_envelope_factory=None,
        capacity=32,
    ):
        if type(capacity) is not int or not 1 <= capacity <= 1024:
            raise NativeControlError("INVALID_CONTROL_CACHE_CAPACITY")
        if parser_name in TEXT_GATE_NAMES and permutation is None:
            raise NativeControlError("TEXT_CONTROL_MAPPING_REQUIRED")
        self.runtime = runtime
        self.original_tokenizer = original_tokenizer
        self.parser_name = parser_name
        self.directory = Path(directory)
        self.permutation = permutation
        self.parser_kwargs = copy.deepcopy(parser_kwargs or {})
        self.marker_envelope_factory = marker_envelope_factory
        self.capacity = capacity
        self._binding = (runtime.profile_id, runtime.artifact_digest)
        self._cache = OrderedDict()
        self._lock = threading.Lock()
        self._builds = 0
        self._hits = 0
        self._evictions = 0

    def __call__(self, tokenizer, parser_kwargs):
        if tokenizer is not self.original_tokenizer or self._binding != (
            self.runtime.profile_id,
            self.runtime.artifact_digest,
        ):
            raise NativeControlError("CONTROL_PUBLISHER_BINDING_CHANGED")
        if not isinstance(parser_kwargs, dict):
            raise NativeControlError("INVALID_CONTROL_REQUEST_OPTIONS")
        supplied = {**self.parser_kwargs, **copy.deepcopy(parser_kwargs)}
        try:
            key = digest_json(supplied)
        except (ValueError, TypeError):
            raise NativeControlError("INVALID_CONTROL_REQUEST_OPTIONS") from None
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._hits += 1
                return self._cache[key]
            if self.parser_name in TEXT_GATE_NAMES:
                from .scheme31_text_reasoning import build_text_reasoning_context

                record = build_text_reasoning_context(
                    self.runtime,
                    tokenizer,
                    self.parser_name,
                    self.permutation,
                    parser_kwargs=supplied,
                    marker_envelope_factory=self.marker_envelope_factory,
                )
            else:
                record = build_native_reasoning_context(
                    self.runtime,
                    tokenizer,
                    self.parser_name,
                    parser_kwargs=supplied,
                    marker_envelope_factory=self.marker_envelope_factory,
                )
            context_id = publish_native_reasoning_context(record, self.directory)
            self._builds += 1
            self._cache[key] = context_id
            if len(self._cache) > self.capacity:
                self._cache.popitem(last=False)
                self._evictions += 1
            return context_id

    def cache_info(self):
        """Return counters only; neither request arguments nor protocol text."""
        with self._lock:
            return {
                "size": len(self._cache),
                "capacity": self.capacity,
                "builds": self._builds,
                "hits": self._hits,
                "evictions": self._evictions,
            }

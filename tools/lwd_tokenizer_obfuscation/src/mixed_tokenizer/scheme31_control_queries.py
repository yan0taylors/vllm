"""Replay explicitly exported native protocol queries, without a text encoder.

Some multimodal workers rebuild timestamp/separator IDs after an encoder has
pruned frames. Those are input-embedding decisions, not output formatting. The
trusted native processor can export the finite queries it actually needs; the
worker may replay only those exact method/argument combinations. Unknown text
never falls back to a plaintext tokenizer or an inverse byte table.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path

from .codec import canonical_json, digest_json, parse_json, require_keys

CONTROL_CONFIG_ENV = "MIXED_TOKENIZER_CONTROL_CONFIG"
CONTROL_FORMAT = "scheme31-native-control-queries-v1"
MAX_QUERIES = 4096
MAX_BYTES = 4 * 1024 * 1024
MISSING = object()
_LOCK = threading.Lock()
_CACHE = {}


@contextmanager
def _publication_lock(path):
    """Serialize additive publication across both threads and ingress workers."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, path.with_suffix(path.suffix + ".lock").open("a+b") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _key(method, text, options=None):
    if not isinstance(text, str) or len(text.encode("utf-8")) > 4096:
        raise ValueError("invalid protocol query")
    if method == "encode":
        options = dict(options or {})
        if options.keys() - {"add_special_tokens"}:
            raise ValueError("unsupported protocol encode options")
        add_special = options.get("add_special_tokens", True)
        if type(add_special) is not bool:
            raise ValueError("invalid protocol encode options")
        options = {"add_special_tokens": add_special}
    elif method == "token_to_id":
        if options:
            raise ValueError("unsupported protocol token lookup options")
        options = {}
    else:
        raise ValueError("unknown protocol query method")
    return digest_json({"method": method, "text": text, "options": options})


def _binding(runtime):
    return {
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "vocab_size": runtime.model_vocab_size,
    }


def _check_ids(runtime, values):
    if not isinstance(values, list) or len(values) > 1024:
        raise ValueError("invalid protocol query result")
    for value in values:
        if type(value) is not int or not 0 <= value < runtime.model_vocab_size:
            raise ValueError("invalid protocol query token ID")
        # Reject unassigned padded vocabulary slots as well as out-of-range IDs.
        runtime.token_bytes(value)
    return list(values)


def build_control_query_config(
    runtime, original_tokenizer, *, encode_queries=(), token_queries=()
):
    """Trusted-only, explicit export; never record arbitrary request text.

    encode_queries contains (public_protocol_text, add_special_tokens) tuples.
    The caller supplies the exact timestamps/separators observed during native
    preprocessing, not all tokenizer calls. Hashes hide spellings from the
    artifact's normal display; they are not encryption against guessing.
    """
    queries = {}
    for text, add_special_tokens in encode_queries:
        key = _key("encode", text, {"add_special_tokens": add_special_tokens})
        queries[key] = _check_ids(
            runtime,
            list(
                original_tokenizer.encode(text, add_special_tokens=add_special_tokens)
            ),
        )
    for text in token_queries:
        key = _key("token_to_id", text)
        queries[key] = _check_ids(
            runtime, [original_tokenizer.convert_tokens_to_ids(text)]
        )
    if len(queries) > MAX_QUERIES:
        raise ValueError("too many protocol queries")
    record = {"format": CONTROL_FORMAT, **_binding(runtime), "queries": queries}
    record["sha256"] = digest_json(record)
    return record


def publish_control_queries(runtime, record, path: Path):
    """Atomically add queries; an existing query can never change its IDs.

    This trusted deployment path is shared with workers in the centralized
    demo. Future edge/cloud transport must install this small control product
    before submitting the corresponding processed-input packet.
    """
    import tempfile

    path = Path(path)
    with _publication_lock(path):
        queries = _validate(runtime, record)
        if path.exists():
            old = _validate(runtime, parse_json(path.read_bytes()))
            if any(
                key in queries and queries[key] != value for key, value in old.items()
            ):
                raise ValueError("protocol query changed within a deployment")
            queries = {**old, **queries}
        if len(queries) > MAX_QUERIES:
            raise ValueError("too many protocol queries")
        merged = {"format": CONTROL_FORMAT, **_binding(runtime), "queries": queries}
        merged["sha256"] = digest_json(merged)
        payload = canonical_json(merged)
        if len(payload) > MAX_BYTES:
            raise ValueError("protocol query configuration too large")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".controls-", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
            os.replace(name, path)
        finally:
            if os.path.exists(name):
                os.unlink(name)


def _validate(runtime, record):
    record = require_keys(
        record,
        {"format", "profile_id", "artifact_sha256", "vocab_size", "queries", "sha256"},
        "native protocol queries",
    )
    if record["format"] != CONTROL_FORMAT or any(
        record[key] != value for key, value in _binding(runtime).items()
    ):
        raise ValueError("protocol queries differ from the tokenizer")
    if record["sha256"] != digest_json(
        {k: v for k, v in record.items() if k != "sha256"}
    ):
        raise ValueError("invalid protocol query checksum")
    queries = record["queries"]
    if not isinstance(queries, dict) or len(queries) > MAX_QUERIES:
        raise ValueError("invalid protocol query table")
    for key, values in queries.items():
        if (
            not isinstance(key, str)
            or len(key) != 64
            or any(char not in "0123456789abcdef" for char in key)
        ):
            raise ValueError("invalid protocol query key")
        _check_ids(runtime, values)
    return queries


def lookup_control_query(facade, method, text, options=None):
    """Return an independent ID list, or MISSING when no query is authorized."""
    configured = os.environ.get(CONTROL_CONFIG_ENV)
    if not configured:
        return MISSING
    path = Path(configured).resolve()
    stat = path.stat()
    if stat.st_size > MAX_BYTES:
        raise ValueError("protocol query configuration too large")
    runtime = facade.mixed
    cache_key = (str(path), runtime.profile_id, runtime.artifact_digest)
    stamp = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
    with _LOCK:
        cached = _CACHE.get(cache_key)
        if cached is None or cached[0] != stamp:
            queries = _validate(runtime, parse_json(path.read_bytes()))
            if cached is not None and any(
                queries.get(key) != value for key, value in cached[1].items()
            ):
                raise ValueError("protocol query removal/change requires restart")
            _CACHE[cache_key] = stamp, queries
        else:
            queries = cached[1]
        values = queries.get(_key(method, text, options), MISSING)
        return MISSING if values is MISSING else list(values)


class ControlVocabulary(dict):
    """Keep mixed enumeration; explicitly exported native lookups also work."""

    def __init__(self, mixed_vocab, facade):
        super().__init__(mixed_vocab)
        self.facade = facade

    def __getitem__(self, key):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        result = lookup_control_query(self.facade, "token_to_id", key)
        if result is MISSING:
            raise KeyError(key)
        return result[0]

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key):
        return (
            dict.__contains__(self, key)
            or lookup_control_query(self.facade, "token_to_id", key) is not MISSING
        )

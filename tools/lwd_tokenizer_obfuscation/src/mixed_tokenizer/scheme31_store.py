"""Local, bounded publication of verified mixed schemas across vLLM processes.

Only the trusted admission process opens the store for writing. API and engine
processes use read-only SQLite connections and observe newly committed entries
without restart. This is a trusted local handoff, not a network credential or a
signature protocol. Original schemas, vocabulary and permutation never enter it.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from .codec import canonical_json


def admission_key(request_type: str, grammar_spec: str, stop_token_ids) -> str:
    """Keep schema text/order exact; normalize only the unordered stop-ID set."""
    return hashlib.sha256(
        canonical_json([request_type, grammar_spec, sorted(stop_token_ids)])
    ).hexdigest()


class AdmissionStore:
    """Publish only certified entries and bound their persistent working set.

    Capacity uses least-recently-admitted order: successful trusted cache hits
    republish/touch the entry too. Runtime reads do not mutate trusted evidence.
    Eviction never authorizes a fallback; missing evidence requires admission
    again. An in-flight request whose evidence was evicted fails closed.
    """

    def __init__(self, path: Path, binding: dict, capacity: int, *, writable=False):
        if type(capacity) is not int or not 1 <= capacity <= 1_000_000:
            raise ValueError("invalid admission-store capacity")
        self.path = Path(path).resolve()
        self._binding = canonical_json(binding).decode("utf-8")
        self.capacity = capacity
        self.writable = writable
        with self._connect() as connection:
            metadata = dict(connection.execute("SELECT key, value FROM metadata"))
        if metadata != {"binding": self._binding, "capacity": str(capacity)}:
            raise ValueError("admission store belongs to another deployment")

    @classmethod
    def create(cls, path: Path, binding: dict, capacity: int) -> AdmissionStore:
        if type(capacity) is not int or not 1 <= capacity <= 1_000_000:
            raise ValueError("invalid admission-store capacity")
        path = Path(path).resolve()
        path.touch(exist_ok=False, mode=0o600)
        try:
            with closing(sqlite3.connect(path, timeout=30)) as connection:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute(
                    "CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                )
                connection.executemany(
                    "INSERT INTO metadata VALUES (?, ?)",
                    [
                        ("binding", canonical_json(binding).decode("utf-8")),
                        ("capacity", str(capacity)),
                    ],
                )
                connection.execute(
                    "CREATE TABLE admissions (key TEXT PRIMARY KEY, entry TEXT NOT NULL, "
                    "sequence INTEGER NOT NULL)"
                )
                connection.commit()
            return cls(path, binding, capacity, writable=True)
        except Exception:
            path.unlink(missing_ok=True)
            raise

    @contextmanager
    def _connect(self):
        # URI mode=ro/rw prevents an accidental missing path from creating a
        # second empty database with the same apparent deployment identity.
        mode = "rw" if self.writable else "ro"
        try:
            connection = sqlite3.connect(
                f"{self.path.as_uri()}?mode={mode}", uri=True, timeout=30
            )
        except sqlite3.Error:
            raise ValueError("admission store is unavailable") from None
        try:
            with connection:
                yield connection
        except sqlite3.Error:
            # Mixed HTTP errors must not expose filesystem paths or internal
            # SQL diagnostics, and an unavailable store never means admission.
            raise ValueError("admission store is unavailable") from None
        finally:
            connection.close()

    def publish(self, entry: dict) -> None:
        if not self.writable:
            raise ValueError("runtime admission store is read-only")
        key = admission_key(
            entry["request_type"], entry["grammar_spec"], entry["stop_token_ids"]
        )
        encoded = canonical_json(entry).decode("utf-8")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "INSERT INTO admissions (key, entry, sequence) VALUES (?, ?, "
                "(SELECT COALESCE(MAX(sequence), 0) + 1 FROM admissions)) "
                "ON CONFLICT(key) DO UPDATE SET entry=excluded.entry, sequence=excluded.sequence",
                (key, encoded),
            )
            connection.execute(
                "DELETE FROM admissions WHERE key IN (SELECT key FROM admissions "
                "ORDER BY sequence DESC LIMIT -1 OFFSET ?)",
                (self.capacity,),
            )

    def entry(self, request_type: str, grammar_spec: str, stop_token_ids) -> dict:
        key = admission_key(request_type, grammar_spec, stop_token_ids)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT entry FROM admissions WHERE key=?", (key,)
            ).fetchone()
        if row is None:
            raise ValueError("constraint needs trusted online admission")
        entry = json.loads(row[0])
        if (
            not isinstance(entry, dict)
            or entry.get("request_type") != request_type
            or entry.get("grammar_spec") != grammar_spec
            or entry.get("stop_token_ids") != sorted(stop_token_ids)
            or not isinstance(entry.get("certificate"), dict)
        ):
            raise ValueError("invalid stored admission evidence")
        return entry

    def clear(self) -> None:
        if not self.writable:
            raise ValueError("runtime admission store is read-only")
        with self._connect() as connection:
            connection.execute("DELETE FROM admissions")

    def cache_info(self) -> dict:
        with self._connect() as connection:
            size = connection.execute("SELECT COUNT(*) FROM admissions").fetchone()[0]
        return {"size": size, "capacity": self.capacity}

"""Durable mapping from Hermes conversation keys to native ``agy`` sessions.

The store keeps one JSON document (``sessions.json``) under the plugin cache
directory (or an explicit root). Conversation keys are never written to disk
in the clear: every entry is filed under ``sha256(profile + "\\0" + key)``.
Writes are atomic (temp file in the same directory, ``chmod 0600``,
``os.replace``); a corrupt or unreadable document is quarantined next to the
store and treated as empty, so :meth:`SessionStore.load` never raises.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from ..config import cache_dir

_DOCUMENT_VERSION = 1


@dataclass
class SessionRecord:
    """One native session mapped to a ``(profile, conversation key)`` pair."""

    native_session_id: str
    model: str = ""
    thinking: str = ""
    mode: str = ""
    #: Fingerprint of the compaction handoff this native session was seeded for.
    #: A resumed session reads it back so the same handoff never rotates it again.
    compaction_fingerprint: str = ""
    created_at: float = 0.0
    last_turn_at: float = 0.0


#: One process-wide lock per store file so concurrent saves from threads
#: (possibly through different SessionStore instances) never interleave.
_PATH_LOCKS: dict[str, threading.Lock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    key = os.path.abspath(str(path))
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[key] = lock
        return lock


def _hashed_key(profile: str, key: str) -> str:
    """The only conversation identifier that may reach the disk."""
    return hashlib.sha256(f"{profile}\0{key}".encode("utf-8")).hexdigest()


def _empty_document() -> dict[str, Any]:
    return {"version": _DOCUMENT_VERSION, "profiles": {}}


def _is_document(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and value.get("version") == _DOCUMENT_VERSION
        and isinstance(value.get("profiles"), dict)
    )


def _record_from_dict(raw: Any) -> SessionRecord | None:
    """Coerce a stored dict back into a record; ``None`` when unusable."""
    if not isinstance(raw, dict):
        return None
    session_id = raw.get("native_session_id")
    if not isinstance(session_id, str) or not session_id:
        return None

    def text(name: str) -> str:
        value = raw.get(name)
        return value if isinstance(value, str) else ""

    def number(name: str) -> float:
        value = raw.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return 0.0
        return float(value)

    return SessionRecord(
        native_session_id=session_id,
        model=text("model"),
        thinking=text("thinking"),
        mode=text("mode"),
        compaction_fingerprint=text("compaction_fingerprint"),
        created_at=number("created_at"),
        last_turn_at=number("last_turn_at"),
    )


def _atomic_write(path: Path, payload: bytes) -> None:
    """Temp file in the same directory, ``0600``, then ``os.replace``."""
    handle_fd, temp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(handle_fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, path)
    except BaseException:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class SessionStore:
    """Reads and writes ``sessions.json`` under ``root`` (default: cache dir)."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else cache_dir()
        self.path = self.root / "sessions.json"

    # ── public API ────────────────────────────────────────────────

    def load(self, profile: str, key: str) -> SessionRecord | None:
        """The record for ``(profile, key)`` or ``None``; never raises."""
        # The lock also covers ``_read_document``: a corrupt document is
        # renamed by quarantine, and an unlocked rename could race a
        # concurrent ``save`` and destroy the freshly written file.
        with _lock_for(self.path):
            document = self._read_document()
        bucket = document["profiles"].get(profile)
        if not isinstance(bucket, dict):
            return None
        return _record_from_dict(bucket.get(_hashed_key(profile, key)))

    def save(self, profile: str, key: str, record: SessionRecord) -> None:
        """Persist ``record`` under the hashed key.

        A ``created_at`` of 0 means "keep the existing value"; a brand-new
        entry with 0 is stamped with the current time.
        """
        with _lock_for(self.path):
            document = self._read_document()
            bucket = document["profiles"].get(profile)
            if not isinstance(bucket, dict):
                bucket = {}
                document["profiles"][profile] = bucket
            hashed = _hashed_key(profile, key)
            existing = _record_from_dict(bucket.get(hashed))
            if record.created_at <= 0:
                record = replace(record, created_at=existing.created_at if existing else time.time())
            bucket[hashed] = asdict(record)
            self._write_document(document)

    def delete(self, profile: str, key: str) -> None:
        """Remove the entry for ``(profile, key)``; no-op when absent."""
        with _lock_for(self.path):
            document = self._read_document()
            bucket = document["profiles"].get(profile)
            if not isinstance(bucket, dict):
                return
            hashed = _hashed_key(profile, key)
            if hashed not in bucket:
                return
            del bucket[hashed]
            if not bucket:
                document["profiles"].pop(profile, None)
            self._write_document(document)

    # ── internals ─────────────────────────────────────────────────

    def _read_document(self) -> dict[str, Any]:
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return _empty_document()
        except OSError:
            # Unreadable file: quarantine it if we can, then act empty.
            self._quarantine()
            return _empty_document()
        try:
            document: Any = json.loads(raw.decode("utf-8"))
        except ValueError:  # includes UnicodeDecodeError
            document = None
        if not _is_document(document):
            self._quarantine()
            return _empty_document()
        return document

    def _quarantine(self) -> None:
        """Move a corrupt ``sessions.json`` aside as ``sessions.json.corrupt-<ts>``."""
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
        target = self.path.with_name(f"{self.path.name}.corrupt-{stamp}")
        try:
            # Everything lives inside the try: on Python 3.11 ``exists()``
            # re-raises ``PermissionError`` for an unreadable parent, and
            # quarantine must never propagate an error to ``load``.
            suffix = 1
            while target.exists():
                target = self.path.with_name(f"{self.path.name}.corrupt-{stamp}-{suffix}")
                suffix += 1
            os.replace(self.path, target)
        except OSError:
            pass

    def _write_document(self, document: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(document, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        _atomic_write(self.path, payload)
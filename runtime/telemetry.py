"""Privacy-safe JSONL telemetry.

One JSON object per line: ``{"ts": <epoch seconds>, "event": <name>, ...}``
appended under ``cache_dir()/telemetry.jsonl`` with mode 0600. Fields whose
lowercased name contains a sensitive substring (prompt, text, message,
argument, token, key, secret, authorization, content) are dropped at every
nesting depth before the line is written, so telemetry never carries prompt
text, tool payload or credential material. Telemetry is best-effort:
``enabled=False`` is a no-op and every failure is swallowed, so it can never
break a turn.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from ..config import cache_dir

#: Any field whose lowercased name contains one of these is never logged.
_SENSITIVE_SUBSTRINGS = (
    "prompt",
    "text",
    "message",
    "argument",
    "token",
    "key",
    "secret",
    "authorization",
    "content",
)

_DEFAULT_FILENAME = "telemetry.jsonl"


def _is_sensitive(name: str) -> bool:
    lowered = str(name).lower()
    return any(marker in lowered for marker in _SENSITIVE_SUBSTRINGS)


def _sanitize(value: Any) -> Any:
    """Drop sensitive-named keys recursively from nested payloads.

    Structured values can hide prompt or tool text under a benign top-level
    name (``error={"message": ...}``), so the filter must run at every depth.
    """
    if isinstance(value, dict):
        return {name: _sanitize(item) for name, item in value.items() if not _is_sensitive(name)}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    return value


class Telemetry:
    """Appends filtered events to ``path`` (default: ``cache_dir()/telemetry.jsonl``)."""

    def __init__(self, *, enabled: bool = True, path: Path | None = None) -> None:
        self._enabled = bool(enabled)
        self._path = Path(path) if path is not None else None
        self._lock = threading.Lock()

    def emit(self, event: str, **fields: Any) -> None:
        if not self._enabled:
            return
        try:
            path = self._path if self._path is not None else cache_dir() / _DEFAULT_FILENAME
            record: dict[str, Any] = {"ts": time.time(), "event": str(event)}
            for name, value in fields.items():
                if _is_sensitive(name):
                    continue
                record[name] = _sanitize(value)
            line = json.dumps(record, separators=(",", ":"), ensure_ascii=False, default=str)
            self._append(path, line)
        except Exception:  # telemetry never breaks a turn
            pass

    def _append(self, path: Path, line: str) -> None:
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
            os.chmod(path, 0o600)
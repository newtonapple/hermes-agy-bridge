"""One warm ``agy`` child process per live conversation key.

The pool maps conversation keys to started :class:`AcpTransport` children.
It owns child lifetime only: create, reuse, replace-after-death, reap when
idle, close. Framing and process-group teardown belong to the transport.
There is no global state here and ``os.environ`` is never mutated.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

from ..acp.transport import AcpTransport

#: Builds and returns a started transport for one child.
TransportFactory = Callable[[str, list[str], str], Any]


def _default_transport_factory(command: str, args: list[str], cwd: str) -> AcpTransport:
    return AcpTransport(command, args, cwd=cwd).start()


def _is_alive(transport: Any) -> bool:
    return bool(getattr(transport, "alive", False))


class _PoolEntry:
    __slots__ = ("transport", "last_used")

    def __init__(self, transport: Any, last_used: float) -> None:
        self.transport = transport
        self.last_used = last_used


class ProcessPool:
    """Keeps one live transport per key; every operation is thread-safe."""

    def __init__(
        self,
        command: str,
        args: list[str] | tuple[str, ...] = (),
        *,
        idle_ttl: float = 1800.0,
        transport_factory: TransportFactory | None = None,
    ) -> None:
        self.command = command
        self.args = tuple(args)
        self.idle_ttl = float(idle_ttl)
        self._transport_factory = (
            transport_factory if transport_factory is not None else _default_transport_factory
        )
        self._lock = threading.Lock()
        self._entries: dict[str, _PoolEntry] = {}

    # ── lifecycle ────────────────────────────────────────────────

    def get(self, key: str, cwd: str) -> AcpTransport:
        """The live transport for ``key``, starting one if absent or dead."""
        stale: Any = None
        try:
            with self._lock:
                entry = self._entries.get(key)
                if entry is not None and _is_alive(entry.transport):
                    entry.last_used = time.monotonic()
                    return entry.transport
                if entry is not None:
                    stale = entry.transport
                    del self._entries[key]
                transport = self._transport_factory(self.command, list(self.args), cwd)
                self._entries[key] = _PoolEntry(transport, time.monotonic())
        finally:
            if stale is not None:
                # Teardown happens outside the lock so a slow close never
                # blocks the rest of the pool, and the finally keeps it
                # running even when the replacement factory raised.
                self._close_quietly(stale)
        return transport

    def release(self, key: str) -> None:
        """Close and remove the child for ``key``; no-op when absent."""
        with self._lock:
            entry = self._entries.pop(key, None)
        if entry is not None:
            self._close_quietly(entry.transport)

    def close_all(self) -> None:
        """Close every child. Safe to call repeatedly."""
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
        for entry in entries:
            self._close_quietly(entry.transport)

    def reap_idle(self) -> int:
        """Close children idle longer than ``idle_ttl``; return how many."""
        now = time.monotonic()
        with self._lock:
            expired = [
                (key, entry)
                for key, entry in self._entries.items()
                if now - entry.last_used > self.idle_ttl
            ]
            for key, _entry in expired:
                del self._entries[key]
        for _key, entry in expired:
            self._close_quietly(entry.transport)
        return len(expired)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    # ── internals ────────────────────────────────────────────────

    @staticmethod
    def _close_quietly(transport: Any) -> None:
        try:
            transport.close()
        except Exception:  # a dying child must never break the caller
            pass
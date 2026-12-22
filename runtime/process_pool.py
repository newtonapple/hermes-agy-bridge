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
    __slots__ = ("transport", "last_used", "pinned")

    def __init__(self, transport: Any, last_used: float, pinned: int = 0) -> None:
        self.transport = transport
        self.last_used = last_used
        self.pinned = pinned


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
                pinned = entry.pinned if entry is not None else 0
                if entry is not None:
                    stale = entry.transport
                    del self._entries[key]
                transport = self._transport_factory(self.command, list(self.args), cwd)
                self._entries[key] = _PoolEntry(transport, time.monotonic(), pinned=pinned)
        finally:
            if stale is not None:
                # Teardown happens outside the lock so a slow close never
                # blocks the rest of the pool, and the finally keeps it
                # running even when the replacement factory raised.
                self._close_quietly(stale)
        return transport

    def acquire(self, key: str, cwd: str) -> Any:
        """Atomically pin the live entry for ``key`` and return its transport.

        Unlike ``get``, the entry cannot be reaped while pinned and a stale
        cached transport is replaced under the same lock that the reaper uses.
        """
        stale: Any = None
        try:
            with self._lock:
                entry = self._entries.get(key)
                if entry is not None and _is_alive(entry.transport):
                    entry.last_used = time.monotonic()
                    entry.pinned += 1
                    return entry.transport
                pinned = (entry.pinned if entry is not None else 0) + 1
                if entry is not None:
                    stale = entry.transport
                    del self._entries[key]
                transport = self._transport_factory(self.command, list(self.args), cwd)
                self._entries[key] = _PoolEntry(transport, time.monotonic(), pinned=pinned)
                return transport
        finally:
            if stale is not None:
                self._close_quietly(stale)

    def release_pin(self, key: str) -> None:
        """Unpin an acquired entry and refresh its idle clock when fully idle."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return
            entry.last_used = time.monotonic()
            if entry.pinned > 0:
                entry.pinned -= 1

    def touch(self, key: str) -> None:
        """Refresh one live entry's idle clock; no-op when absent."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.last_used = time.monotonic()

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

    def reap_idle(
        self, protected: set[str] | None = None, *, now: float | None = None
    ) -> int:
        """Close children idle longer than ``idle_ttl``; return how many.

        Keys in ``protected`` are skipped even when their idle clock is old:
        an active turn or a parked bridge call must never lose its child.
        ``now`` lets the caller supply a cutoff captured before it inspected
        conversation activity, so a turn that starts in between refreshes its
        timestamp past the cutoff and is not reaped.
        """
        skip = set(protected or ())
        cutoff = time.monotonic() if now is None else float(now)
        with self._lock:
            expired = [
                (key, entry)
                for key, entry in self._entries.items()
                if entry.pinned == 0 and key not in skip and cutoff - entry.last_used > self.idle_ttl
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
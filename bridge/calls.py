"""Parked MCP calls: the bridge thread waits here while Hermes runs the tool.

The bridge never executes a Hermes tool. ``tools/call`` parks the request, the
provider picks the parked call up on the next Hermes turn, runs the real tool,
and resolves the id with an MCP result, which wakes the blocked HTTP handler
and is the answer agy has been waiting for.

The default budget is deliberately below agy's ~180 s MCP client wall: the
model gets a clean ``isError`` text back instead of an opaque client timeout.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any

#: Seconds one parked call is held; must stay under agy's MCP client wall.
DEFAULT_PARK_TIMEOUT = 150.0

_ID_BYTES = 8


def text_result(text: str, *, is_error: bool = False) -> dict:
    """An MCP ``tools/call`` result carrying one text block."""
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def _as_result(value: Any) -> dict:
    if isinstance(value, dict) and isinstance(value.get("content"), list):
        return {"content": value["content"], "isError": bool(value.get("isError", False))}
    if isinstance(value, str):
        return text_result(value)
    try:
        return text_result(json.dumps(value, ensure_ascii=False, default=str))
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return text_result(str(value))


@dataclass
class ParkedCall:
    """One tool request handed to Hermes and not answered yet."""

    call_id: str
    tool_name: str
    arguments: dict
    created_at: float


@dataclass
class _Parked:
    """A call plus its settlement. The result is kept until ``wait`` takes it."""

    call: ParkedCall
    settled: bool = False
    result: dict | None = None


class BridgeCallStore:
    """Park / wait / resolve registry, shared by the HTTP threads and the provider.

    A call is visible to the provider as soon as ``park`` returns, so a provider
    on the same thread can settle it before the bridge thread reaches ``wait``.
    Settling therefore keeps the result in the registry until the waiter consumes
    it; only a timeout or a consumed result removes the entry. ``pending``
    reports the calls that are still unanswered, not the ones already settled.
    """

    def __init__(self, default_timeout: float = DEFAULT_PARK_TIMEOUT) -> None:
        try:
            self.default_timeout = float(default_timeout)
        except (TypeError, ValueError):
            self.default_timeout = DEFAULT_PARK_TIMEOUT
        if self.default_timeout <= 0:
            self.default_timeout = DEFAULT_PARK_TIMEOUT
        # One lock for the registry and the wakeups: a timeout and a settlement
        # race for it, so exactly one of them can take the entry.
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._parked: dict[str, _Parked] = {}

    # ── bridge side ────────────────────────────────────────────

    def park(self, tool_name: str, arguments: dict) -> ParkedCall:
        """Register a call for the provider to pick up; ids are unique."""
        with self._lock:
            call_id = f"call_{secrets.token_hex(_ID_BYTES)}"
            while call_id in self._parked:
                call_id = f"call_{secrets.token_hex(_ID_BYTES)}"
            parked = _Parked(ParkedCall(call_id, str(tool_name), dict(arguments or {}), time.time()))
            self._parked[call_id] = parked
        return parked.call

    def wait(self, call_id: str, timeout: float) -> dict | None:
        """Block the calling thread until resolved, and consume the result.

        ``None`` on timeout, for an unknown id, and for a call that an earlier
        ``wait`` already consumed.
        """
        try:
            budget = float(timeout)
        except (TypeError, ValueError):
            budget = self.default_timeout
        deadline = time.monotonic() + max(0.0, budget)
        with self._wake:
            parked = self._parked.get(call_id)
            if parked is None:
                return None
            while not parked.settled:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    # The settle side needs this same lock: if a result landed
                    # first we see ``settled`` and return it instead of dropping it.
                    self._parked.pop(call_id, None)
                    return None
                self._wake.wait(remaining)
            self._parked.pop(call_id, None)
            return parked.result

    # ── provider side ──────────────────────────────────────────

    def resolve(self, call_id: str, result: dict) -> bool:
        """Settle a parked call with an MCP result. False if it is already gone."""
        return self._settle(call_id, _as_result(result))

    def abandon(self, call_id: str, reason: str) -> bool:
        """Settle a parked call with an error text (turn cancelled, superseded…)."""
        return self._settle(call_id, text_result(f"BRIDGE CLOSED: {reason}", is_error=True))

    def _settle(self, call_id: str, result: dict) -> bool:
        with self._wake:
            parked = self._parked.get(call_id)
            if parked is None:
                # Timed out (or already consumed): nothing to wake, nothing to keep.
                return False
            if parked.settled:
                # The provider settles once; a second answer has no waiter.
                return False
            parked.result = result
            parked.settled = True
            self._wake.notify_all()
            return True

    # ── inspection ─────────────────────────────────────────────

    def get(self, call_id: str) -> ParkedCall | None:
        with self._lock:
            parked = self._parked.get(call_id)
            return parked.call if parked is not None else None

    def pending(self) -> list[ParkedCall]:
        """Calls handed to Hermes and not answered yet, in park order."""
        with self._lock:
            return [parked.call for parked in self._parked.values() if not parked.settled]


__all__ = ["BridgeCallStore", "DEFAULT_PARK_TIMEOUT", "ParkedCall", "text_result"]

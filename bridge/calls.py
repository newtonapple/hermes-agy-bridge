"""Parked MCP calls: the bridge thread waits here while Hermes runs the tool.

The bridge never executes a Hermes tool. ``tools/call`` parks the request, the
provider picks the parked call up on the next Hermes turn, runs the real tool,
and resolves the id with an MCP result. A fast call returns that result to the
original MCP request. A slow one is answered with a ``STILL RUNNING`` poll
handle instead; the call stays parked, and ``bridge_poll_result`` delivers the
settled result on the agy turn that is still open.

Two budgets keep a long tool inside agy's ~180 s MCP client wall:

* ``escalate_after`` is how long the original ``tools/call`` waits before it
  answers ``STILL RUNNING``. The call is never removed by that answer.
* ``poll_timeout`` is how long one ``bridge_poll_result`` request waits for the
  call to settle. A timeout leaves the call parked for the next poll.

A settled result is retained until one waiter takes it. Taking is atomic, so
exactly one of the original ``tools/call``, a poll, or a concurrent poll gets
the real result; the others see an unknown id after it was delivered.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any

#: Maximum initial wait for a tools/call, retained for config compatibility.
DEFAULT_PARK_TIMEOUT = 150.0
#: Seconds a normal tools/call waits before answering with a poll handle.
#: Most live tool calls finish well inside this window, so they keep the direct
#: path and cost no extra model turn; it stays under the park budget and agy's
#: ~180 s MCP client wall for the calls that do escalate.
DEFAULT_ESCALATE_AFTER = 120.0
#: Seconds one bridge_poll_result request waits for a settlement.
DEFAULT_POLL_TIMEOUT = 110.0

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


def _positive_seconds(value: Any, default: float) -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return float(default)
    return seconds if seconds > 0 else float(default)


def _wait_seconds(value: Any, default: float) -> float:
    """A per-call wait budget: zero is a legitimate non-blocking wait."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return float(default)
    return max(0.0, seconds)


@dataclass
class ParkedCall:
    """One tool request handed to Hermes and not answered yet."""

    call_id: str
    tool_name: str
    arguments: dict
    created_at: float


@dataclass
class _Parked:
    """A call plus its settlement.

    ``settled`` means the result is ready; the entry stays in the registry until
    a waiter takes it. ``abandoned`` marks a settlement that must still reach a
    waiter that was already blocked, even when close() has removed the entry.
    """

    call: ParkedCall
    settled: bool = False
    result: dict | None = None
    abandoned: bool = False


@dataclass(frozen=True)
class PollResult:
    """One wait for a parked call.

    ``call`` is ``None`` when the id is unknown (never parked, or already
    delivered). A known call with ``result is None`` is still running; a known
    call with a result has been delivered to this caller and removed.
    """

    call: ParkedCall | None = None
    result: dict | None = None

    @property
    def running(self) -> bool:
        return self.call is not None and self.result is None


class BridgeCallStore:
    """Park / wait / resolve registry, shared by the HTTP threads and the provider.

    A call is visible to the provider as soon as ``park`` returns, so a provider
    on the same thread can settle it before the bridge thread reaches its wait.
    Settling therefore keeps the result in the registry until a waiter takes it:
    once delivered the entry is removed, so a second waiter cannot replay a
    result. ``pending`` reports calls still unanswered by Hermes, not the ones
    already settled and waiting for their poll.
    """

    def __init__(
        self,
        default_timeout: float = DEFAULT_PARK_TIMEOUT,
        *,
        escalate_after: float = DEFAULT_ESCALATE_AFTER,
        poll_timeout: float = DEFAULT_POLL_TIMEOUT,
    ) -> None:
        self.default_timeout = _positive_seconds(default_timeout, DEFAULT_PARK_TIMEOUT)
        self.escalate_after = _positive_seconds(escalate_after, DEFAULT_ESCALATE_AFTER)
        self.poll_timeout = _positive_seconds(poll_timeout, DEFAULT_POLL_TIMEOUT)
        # One lock for the registry and the wakeups: a timeout and a settlement
        # race for it, so exactly one of them can take the entry.
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._parked: dict[str, _Parked] = {}

    @property
    def early_ack_timeout(self) -> float:
        """The initial tools/call wait: escalate_after, capped by the old park budget."""
        return min(self.escalate_after, self.default_timeout)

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

    def poll(self, call_id: str, timeout: float) -> PollResult:
        """Wait up to *timeout* for a settlement; take a settled result.

        A timeout leaves a running call parked and returns it with no result.
        An unknown id returns an empty result. The first waiter to see a
        settlement removes and returns it; every other waiter then sees an
        unknown id. An abandoned call still reaches a waiter that was already
        blocked, even if ``close`` removed the entry underneath it.
        """
        budget = _wait_seconds(timeout, self.poll_timeout)
        deadline = time.monotonic() + budget
        with self._wake:
            parked = self._parked.get(call_id)
            if parked is None:
                return PollResult()
            while not parked.settled:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if self._parked.get(call_id) is not parked:
                        # A concurrent waiter delivered it, or close discarded it.
                        return PollResult()
                    return PollResult(call=parked.call)
                self._wake.wait(remaining)
            if self._parked.get(call_id) is parked:
                self._parked.pop(call_id, None)
                return PollResult(call=parked.call, result=parked.result)
            if parked.abandoned:
                return PollResult(call=parked.call, result=parked.result)
            return PollResult()

    def wait(self, call_id: str, timeout: float) -> dict | None:
        """Block until resolved and consume the result.

        Kept for callers that hold the original request open for the whole
        call. ``None`` on timeout, for an unknown id, and for a call that an
        earlier wait already consumed.
        """
        budget = _wait_seconds(timeout, self.default_timeout)
        deadline = time.monotonic() + budget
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
            if self._parked.get(call_id) is parked:
                self._parked.pop(call_id, None)
                return parked.result
            if parked.abandoned:
                return parked.result
            return None

    # ── provider side ──────────────────────────────────────────

    def resolve(self, call_id: str, result: dict) -> bool:
        """Settle a parked call with an MCP result. False if it is already gone."""
        return self._settle(call_id, _as_result(result))

    def abandon(self, call_id: str, reason: str) -> bool:
        """Settle a parked call with an error text (turn cancelled, superseded…).

        The error stays available to a waiter or a later poll, exactly like a
        real result, and is removed when that waiter takes it. ``close`` calls
        ``discard`` after this so shutdown leaves no entry behind.
        """
        return self._settle(
            call_id,
            text_result(f"BRIDGE CLOSED: {reason}", is_error=True),
            abandoned=True,
        )

    def _settle(self, call_id: str, result: dict, *, abandoned: bool = False) -> bool:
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
            parked.abandoned = abandoned
            self._wake.notify_all()
            return True

    def discard(self, call_id: str) -> bool:
        """Forget a call without handing its result to anyone (bridge close)."""
        with self._lock:
            return self._parked.pop(call_id, None) is not None

    # ── inspection ─────────────────────────────────────────────

    def get(self, call_id: str) -> ParkedCall | None:
        with self._lock:
            parked = self._parked.get(call_id)
            return parked.call if parked is not None else None

    def pending(self) -> list[ParkedCall]:
        """Calls handed to Hermes and not answered yet, in park order."""
        with self._lock:
            return [parked.call for parked in self._parked.values() if not parked.settled]


__all__ = [
    "BridgeCallStore",
    "DEFAULT_ESCALATE_AFTER",
    "DEFAULT_PARK_TIMEOUT",
    "DEFAULT_POLL_TIMEOUT",
    "ParkedCall",
    "PollResult",
    "text_result",
]

"""ACP session primitives: new/load/prompt/cancel/config."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .transport import AcpError, AcpTransport, PendingRequest

Json = dict[str, Any]

# fs/terminal are deliberately false: agy keeps its own native tool loop, and
# this client has no human file-approval channel. Advertising false makes the
# agent do the work itself instead of asking the bridge to.
INITIALIZE_PARAMS: Json = {
    "protocolVersion": 1,
    "clientCapabilities": {
        "fs": {"readTextFile": False, "writeTextFile": False},
        "terminal": False,
    },
    "clientInfo": {"name": "hermes-agy-bridge", "title": "Hermes agy bridge", "version": "0.1.0"},
}

UpdateListener = Callable[[Json], None]


@dataclass
class PromptResult:
    stop_reason: str = "end_turn"
    usage: dict[str, Any] = field(default_factory=dict)


class Turn:
    """One in-flight ``session/prompt``; updates arrive through the session listener."""

    def __init__(self, session: "AcpSession", pending: PendingRequest) -> None:
        self.session = session
        self.pending = pending
        self.started_at = time.monotonic()

    @property
    def done(self) -> bool:
        return self.pending.done

    def cancel(self) -> None:
        with self.session._cancel_lock:
            try:
                self.session.transport.notify("session/cancel", {"sessionId": self.session.session_id})
            except AcpError:
                pass

    def wait(self, timeout: float = 900.0) -> PromptResult:
        result = self.pending.wait(timeout)
        payload = result if isinstance(result, dict) else {}
        return PromptResult(
            stop_reason=str(payload.get("stopReason") or "end_turn"),
            usage=payload.get("usage") if isinstance(payload.get("usage"), dict) else {},
        )


class AcpSession:
    """A live ACP session on one transport."""

    def __init__(
        self,
        transport: AcpTransport,
        session_id: str,
        *,
        config_options: list[Json] | None = None,
        models: list[Json] | None = None,
        modes: Json | None = None,
    ) -> None:
        self.transport = transport
        self.session_id = session_id
        self.config_options = list(config_options or [])
        self.models = list(models or [])
        self.modes = dict(modes or {})
        self._listener: UpdateListener | None = None
        self._suspend_updates = False
        self._cancel_lock = threading.Lock()
        self._config_lock = threading.Lock()
        #: Bumped whenever the option snapshot is replaced, so a local fold-in of
        #: a selection can tell a server-authored update from its own write.
        self._config_generation = 0
        self.transport.register_session(self.session_id, self.handle_notification)

    def _set_config_options(self, options: list[Json]) -> None:
        with self._config_lock:
            self.config_options = [entry for entry in options if isinstance(entry, dict)]
            self._config_generation += 1

    # ── construction ────────────────────────────────────────────

    @classmethod
    def new(
        cls,
        transport: AcpTransport,
        *,
        cwd: str,
        mcp_servers: list[Json] | None = None,
        timeout: float = 60.0,
    ) -> "AcpSession":
        result = transport.request(
            "session/new",
            {"cwd": cwd, "mcpServers": list(mcp_servers or [])},
            timeout=timeout,
        )
        return cls._from_result(transport, result)

    @classmethod
    def load(
        cls,
        transport: AcpTransport,
        session_id: str,
        *,
        cwd: str,
        mcp_servers: list[Json] | None = None,
        timeout: float = 60.0,
    ) -> "AcpSession":
        """Resume a native session. Replayed history arrives before the reply."""
        session = cls(transport, session_id)
        session._suspend_updates = True
        try:
            result = transport.request(
                "session/load",
                {"sessionId": session_id, "cwd": cwd, "mcpServers": list(mcp_servers or [])},
                timeout=timeout,
            )
        except BaseException:
            transport.unregister_session(session.session_id)
            raise
        finally:
            session._suspend_updates = False
        payload = result if isinstance(result, dict) else {}
        if payload.get("sessionId") and str(payload["sessionId"]) != session.session_id:
            transport.unregister_session(session.session_id)
            session.session_id = str(payload["sessionId"])
            transport.register_session(session.session_id, session.handle_notification)
        config_options = payload.get("configOptions")
        if isinstance(config_options, list):
            session._set_config_options(config_options)
        raw_models = payload.get("models")
        if isinstance(raw_models, dict) and isinstance(raw_models.get("availableModels"), list):
            session.models = [entry for entry in raw_models["availableModels"] if isinstance(entry, dict)]
        modes = payload.get("modes")
        if isinstance(modes, dict):
            session.modes = modes
        return session

    @classmethod
    def _from_result(cls, transport: AcpTransport, result: Any) -> "AcpSession":
        payload = result if isinstance(result, dict) else {}
        session_id = str(payload.get("sessionId") or "").strip()
        if not session_id:
            raise AcpError("agy session/new returned no sessionId")
        models: list[Json] = []
        raw_models = payload.get("models")
        if isinstance(raw_models, dict):
            available = raw_models.get("availableModels")
            if isinstance(available, list):
                models = [entry for entry in available if isinstance(entry, dict)]
        config_options = payload.get("configOptions")
        modes = payload.get("modes")
        return cls(
            transport,
            session_id,
            config_options=config_options if isinstance(config_options, list) else [],
            models=models,
            modes=modes if isinstance(modes, dict) else {},
        )

    # ── updates ────────────────────────────────────────────────

    def set_listener(self, listener: UpdateListener | None) -> None:
        self._listener = listener

    def handle_notification(self, message: Json) -> None:
        if self._suspend_updates:
            return
        params = message.get("params")
        if not isinstance(params, dict):
            return
        if params.get("sessionId") and params.get("sessionId") != self.session_id:
            return
        update = params.get("update")
        if not isinstance(update, dict):
            return
        if update.get("sessionUpdate") == "config_option_update":
            options = update.get("configOptions")
            if isinstance(options, list):
                self._set_config_options(options)
        listener = self._listener
        if listener is None:
            return
        try:
            listener(update)
        except Exception:  # never let a consumer kill the transport reader
            pass

    # ── config ──────────────────────────────────────────────────

    def set_model(self, model_id: str, *, timeout: float = 30.0) -> bool:
        """Select a model. Read :attr:`config_generation` first and pass it to
        :meth:`sync_model_selection`, the answer carries no options.
        """
        try:
            self.transport.request(
                "session/set_model", {"sessionId": self.session_id, "modelId": model_id}, timeout=timeout
            )
            return True
        except AcpError:
            return False

    @property
    def config_generation(self) -> int:
        """Version of the local option snapshot; moves on every server-authored update."""
        return self._config_generation

    @staticmethod
    def _option_names(option: Json) -> tuple[str, ...]:
        return (
            str(option.get("id") or "").strip().lower(),
            str(option.get("category") or "").strip().lower(),
        )

    #: Names a runtime gives the thinking-level option besides its category.
    _LEVEL_NAMES = ("thought_level", "thinking_level")

    def _reported_value(self, name: str) -> str:
        names = set(self._LEVEL_NAMES) if name in self._LEVEL_NAMES else set()
        names.add(name)
        for option in self.config_options:
            if not isinstance(option, dict):
                continue
            if names & {item for item in self._option_names(option) if item}:
                return str(option.get("currentValue") or "")
        return ""

    def selection_snapshot(self) -> tuple[str, str, int]:
        """``(reported_model, reported_level, generation)`` read as one snapshot.

        The values and their version come from under the same lock: read
        separately, a server update can land between them, and a guard armed on
        that pair believes a snapshot confirmed a selection it never saw. An
        axis the runtime does not expose reads as ``""`` (absent).
        """
        with self._config_lock:
            return (
                self._reported_value("model"),
                self._reported_value("thought_level"),
                self._config_generation,
            )

    def sync_model_selection(self, *, base: str, level: str, generation: int) -> None:
        """Fold a composite selection into the local option snapshot.

        ``session/set_model`` answers with an empty result, so a client that
        keeps reading ``thought_level`` from the snapshot would revert a warm
        selection on the next effort-less turn. ``generation`` is the snapshot
        version captured before the request: when a ``config_option_update``
        frame already arrived, that server-authored list is newer and stands
        untouched.
        """
        with self._config_lock:
            if generation != self._config_generation:
                return
            updated = False
            for option in self.config_options:
                if not isinstance(option, dict):
                    continue
                names = set(self._option_names(option))
                if "model" in names:
                    wanted = base
                elif names & set(self._LEVEL_NAMES):
                    wanted = level
                else:
                    continue
                if wanted and str(option.get("currentValue") or "") != wanted:
                    option["currentValue"] = wanted
                    updated = True
            if updated:
                self._config_generation += 1

    def set_config(self, config_id: str, value: str, *, timeout: float = 30.0) -> bool:
        try:
            result = self.transport.request(
                "session/set_config_option",
                {"sessionId": self.session_id, "configId": config_id, "value": value},
                timeout=timeout,
            )
        except AcpError:
            return False
        if isinstance(result, dict) and isinstance(result.get("configOptions"), list):
            self._set_config_options(result["configOptions"])
        return True

    def set_mode(self, mode_id: str, *, timeout: float = 30.0) -> bool:
        return self.set_config("mode", mode_id, timeout=timeout)

    def config_value(self, config_id: str) -> str:
        for option in self.config_options:
            if str(option.get("id") or "") == config_id or str(option.get("category") or "") == config_id:
                return str(option.get("currentValue") or "")
        return ""

    def config_values(self, config_id: str) -> list[str]:
        for option in self.config_options:
            if str(option.get("id") or "") == config_id or str(option.get("category") or "") == config_id:
                return [
                    str(entry.get("value"))
                    for entry in option.get("options") or []
                    if isinstance(entry, dict) and entry.get("value") is not None
                ]
        return []

    # ── turns ───────────────────────────────────────────────────

    def prompt(self, blocks: list[Json], *, timeout: float = 900.0) -> Turn:
        del timeout  # the caller owns the turn budget when it waits
        pending = self.transport.request_async(
            "session/prompt", {"sessionId": self.session_id, "prompt": blocks}
        )
        return Turn(self, pending)

    def cancel(self) -> None:
        try:
            self.transport.notify("session/cancel", {"sessionId": self.session_id})
        except AcpError:
            pass

    def close(self, *, timeout: float = 10.0) -> None:
        self.transport.unregister_session(self.session_id)
        try:
            self.transport.request("session/close", {"sessionId": self.session_id}, timeout=timeout)
        except AcpError:
            pass

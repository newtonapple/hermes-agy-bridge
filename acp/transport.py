"""JSON-RPC 2.0 over the official ``agy acp`` stdio child.

One transport == one ``agy`` process. It owns framing, request/response
correlation, agent-initiated requests (permissions, fs) and process-group
teardown. It knows nothing about Hermes or about prompts.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
from typing import Any, Callable

Json = dict[str, Any]
NotificationHandler = Callable[[Json], None]
RequestHandler = Callable[[Json], Any]


LOOPBACK_NO_PROXY = ("localhost", "127.0.0.1", "::1")


def with_loopback_no_proxy(base_env: dict[str, str]) -> dict[str, str]:
    """Return a copy of ``base_env`` with loopback hosts in NO_PROXY/no_proxy.

    agy reaches the bridge over 127.0.0.1 HTTP. An inherited proxy setting can
    route that loopback request off-box and stall the tool bridge, so merge
    every existing NO_PROXY spelling and always include the loopback hosts.
    """
    entries: list[str] = []
    seen: set[str] = set()
    for key, value in base_env.items():
        if key.lower() != "no_proxy" or not isinstance(value, str):
            continue
        for raw in value.split(","):
            entry = raw.strip()
            if not entry:
                continue
            folded = entry.lower()
            if folded in seen:
                continue
            entries.append(entry)
            seen.add(folded)
    for host in LOOPBACK_NO_PROXY:
        folded = host.lower()
        if folded in seen:
            continue
        entries.append(host)
        seen.add(folded)
    merged = ",".join(entries)
    output = {key: value for key, value in base_env.items() if key.lower() != "no_proxy"}
    output["NO_PROXY"] = merged
    output["no_proxy"] = merged
    return output


def _child_env() -> dict[str, str]:
    """Hermes' child-env policy when available; never mutate os.environ."""
    try:
        from terminal_backends.local import hermes_subprocess_env

        env = hermes_subprocess_env(inherit_credentials=True)
    except Exception:
        env = dict(os.environ)
    try:
        from agent.delegation_context import delegated_child_subprocess_env

        env = delegated_child_subprocess_env(env)
    except Exception:
        pass
    env.setdefault("HOME", os.path.expanduser("~"))
    env.setdefault("NO_COLOR", "1")
    return with_loopback_no_proxy(env)


class AcpError(RuntimeError):
    """A JSON-RPC error, a closed child, or an unexpected protocol state."""

    def __init__(self, message: str, *, code: int | None = None, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


class AcpTimeout(AcpError):
    """The agent did not answer within the caller's budget."""


class AcpClosed(AcpError):
    """The child exited or the transport was closed."""


class PendingRequest:
    """One outbound request; wake-on-settle so readers never poll."""

    __slots__ = ("id", "method", "_event", "_result", "_error", "_transport")

    def __init__(self, request_id: int, method: str, transport: "AcpTransport") -> None:
        self.id = request_id
        self.method = method
        self._event = threading.Event()
        self._result: Any = None
        self._error: BaseException | None = None
        self._transport = transport

    def _settle(self, *, result: Any = None, error: BaseException | None = None) -> None:
        self._result = result
        self._error = error
        self._event.set()

    @property
    def done(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float | None = None) -> Any:
        if not self._event.wait(timeout):
            self._transport._forget(self.id)
            raise AcpTimeout(f"agy did not answer {self.method} within {timeout:g}s")
        if self._error is not None:
            raise self._error
        return self._result


class AcpTransport:
    """A single warm ``agy acp --stdio`` process."""

    def __init__(
        self,
        command: str,
        args: list[str] | tuple[str, ...] = (),
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        on_notification: NotificationHandler | None = None,
        on_request: RequestHandler | None = None,
        label: str = "agy",
    ) -> None:
        self.command = command
        self.args = list(args)
        self.cwd = cwd or os.getcwd()
        self.label = label
        self._env = dict(env) if env is not None else None
        self._on_notification = on_notification
        self._on_request = on_request
        self._proc: subprocess.Popen[str] | None = None
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, PendingRequest] = {}
        self._sessions: dict[str, NotificationHandler] = {}
        self._next_id = 0
        self._closed = threading.Event()
        self._reader_threads: list[threading.Thread] = []
        self._stderr_lines: list[str] = []
        self._stderr_lock = threading.Lock()

    # ── lifecycle ────────────────────────────────────────────────

    def _spawn_env(self) -> dict[str, str]:
        """Environment for the child with loopback proxy bypass applied."""
        return with_loopback_no_proxy(self._env) if self._env is not None else _child_env()

    def start(self) -> "AcpTransport":
        if self._proc is not None:
            return self
        # Keep the official runtime's HOME/credential discovery untouched while
        # stripping bot/GitHub/infra secrets Hermes never hands to a model child.
        env = self._spawn_env()
        try:
            self._proc = subprocess.Popen(
                [self.command, *self.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=self.cwd,
                env=env,
                start_new_session=True,
            )
        except FileNotFoundError as exc:
            raise AcpError(
                f"Could not start the official `{self.command}` CLI. Install it or put it on PATH."
            ) from exc
        except OSError as exc:
            raise AcpError(f"Could not start `{self.command}`: {exc}") from exc
        stdout_thread = threading.Thread(target=self._read_stdout, name="agy-acp-stdout", daemon=True)
        stderr_thread = threading.Thread(target=self._read_stderr, name="agy-acp-stderr", daemon=True)
        stdout_thread.start()
        stderr_thread.start()
        self._reader_threads = [stdout_thread, stderr_thread]
        return self

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and not self._closed.is_set()

    def close(self, *, timeout: float = 3.0) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        self._fail_pending(AcpClosed(f"{self.label} transport closed"))
        proc = self._proc
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except (OSError, ValueError):
                    pass
            self._terminate(proc, timeout)
        finally:
            for thread in self._reader_threads:
                thread.join(timeout=1.0)

    @staticmethod
    def _terminate(proc: subprocess.Popen[str], timeout: float) -> None:
        if proc.poll() is not None:
            return
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            else:  # pragma: no cover - Windows
                proc.terminate()
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.terminate()
            except OSError:
                return
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                else:  # pragma: no cover - Windows
                    proc.kill()
            except (ProcessLookupError, PermissionError, OSError):
                pass

    # ── wire ─────────────────────────────────────────────────────

    def _write(self, message: Json) -> None:
        if not self.alive or self._proc is None or self._proc.stdin is None:
            raise AcpClosed(self._dead_reason())
        payload = json.dumps(message, separators=(",", ":"), ensure_ascii=False)
        try:
            with self._write_lock:
                self._proc.stdin.write(payload + "\n")
                self._proc.stdin.flush()
        except (BrokenPipeError, ValueError, OSError) as exc:
            raise AcpClosed(self._dead_reason()) from exc

    def _allocate(self, method: str) -> PendingRequest:
        with self._pending_lock:
            self._next_id += 1
            request = PendingRequest(self._next_id, method, self)
            self._pending[request.id] = request
        return request

    def _forget(self, request_id: int) -> None:
        with self._pending_lock:
            self._pending.pop(request_id, None)

    def _fail_pending(self, error: BaseException) -> None:
        with self._pending_lock:
            pending = list(self._pending.values())
            self._pending.clear()
        self._sessions.clear()
        for request in pending:
            request._settle(error=error)

    def set_notification_handler(self, handler: NotificationHandler | None) -> None:
        self._on_notification = handler

    def set_request_handler(self, handler: RequestHandler | None) -> None:
        self._on_request = handler

    def request(self, method: str, params: Any = None, *, timeout: float = 60.0) -> Any:
        return self.request_async(method, params).wait(timeout)

    def request_async(self, method: str, params: Any = None) -> PendingRequest:
        request = self._allocate(method)
        try:
            self._write({"jsonrpc": "2.0", "id": request.id, "method": method, "params": params or {}})
        except BaseException:
            self._forget(request.id)
            raise
        return request

    def notify(self, method: str, params: Any = None) -> None:
        self._write({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def respond(self, request_id: Any, *, result: Any = None, error: Json | None = None) -> None:
        message: Json = {"jsonrpc": "2.0", "id": request_id}
        if error is not None:
            message["error"] = error
        else:
            message["result"] = result if result is not None else {}
        self._write(message)

    # ── readers ──────────────────────────────────────────────────

    def _read_stdout(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if isinstance(message, dict):
                    self._dispatch(message)
        except (ValueError, OSError):
            pass
        finally:
            reason = self._dead_reason()
            self._closed.set()
            self._fail_pending(AcpClosed(reason))

    def _read_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                with self._stderr_lock:
                    self._stderr_lines.append(line.rstrip())
                    if len(self._stderr_lines) > 200:
                        del self._stderr_lines[:100]
        except (ValueError, OSError):
            pass

    def stderr_tail(self, lines: int = 20) -> str:
        with self._stderr_lock:
            return "\n".join(self._stderr_lines[-lines:])

    def _dispatch(self, message: Json) -> None:
        message_id = message.get("id")
        method = message.get("method")
        if isinstance(method, str):
            if message_id is not None:
                self._handle_agent_request(message)
            else:
                self._handle_notification(message)
            return
        if message_id is None:
            return
        with self._pending_lock:
            request = self._pending.pop(message_id, None)
        if request is None:
            return
        error = message.get("error")
        if isinstance(error, dict):
            request._settle(
                error=AcpError(
                    f"{self.label} {request.method} failed: {error.get('message') or error}",
                    code=error.get("code") if isinstance(error.get("code"), int) else None,
                    data=error.get("data"),
                )
            )
        else:
            request._settle(result=message.get("result") or {})

    def register_session(self, session_id: str, handler: NotificationHandler) -> None:
        if session_id:
            self._sessions[session_id] = handler

    def unregister_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def _handle_notification(self, message: Json) -> None:
        params = message.get("params")
        session_id = params.get("sessionId") if isinstance(params, dict) else None
        handler = self._sessions.get(str(session_id)) if session_id else None
        if handler is None:
            handler = self._on_notification
        if handler is None:
            return
        try:
            handler(message)
        except Exception:  # never let a consumer kill the reader
            pass

    def _handle_agent_request(self, message: Json) -> None:
        handler = self._on_request
        if handler is None:
            self._safe_respond(message.get("id"), error={"code": -32601, "message": "unsupported client request"})
            return

        def run() -> None:
            try:
                result = handler(message)
            except Exception as exc:  # noqa: BLE001 - report to the agent, never crash the reader
                self._safe_respond(message.get("id"), error={"code": -32603, "message": str(exc)})
                return
            self._safe_respond(message.get("id"), result=result)

        threading.Thread(target=run, name="agy-acp-agent-request", daemon=True).start()

    def _safe_respond(self, request_id: Any, *, result: Any = None, error: Json | None = None) -> None:
        try:
            self.respond(request_id, result=result, error=error)
        except AcpClosed:
            pass

    def _dead_reason(self) -> str:
        proc = self._proc
        code = proc.poll() if proc is not None else None
        tail = self.stderr_tail(6)
        reason = f"{self.label} process exited (code {code})" if code is not None else f"{self.label} process is closed"
        if tail:
            reason = f"{reason}: {tail}"
        return reason

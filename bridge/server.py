"""Loopback MCP Streamable-HTTP server: Hermes tools, served to ``agy``.

Wire contract measured against ``agy 1.5.27``: the client POSTs
``server/discover``, ``initialize``, ``notifications/initialized`` and
``tools/list`` to ``/mcp``, then invokes a tool through its native
``call_mcp_tool``, which arrives here as an ordinary ``tools/call``.

Three rules shape the whole module:

* the server never runs a Hermes tool. Handshake and meta reads are answered
  in-process; every real tool is parked and the handler thread waits for the
  provider to resolve it (see :mod:`bridge.calls`), or answers a STILL RUNNING
  poll handle when the early window elapses;
* the server owns ``bridge_poll_result``: it delivers a settled parked result
  and never parks or routes that tool to Hermes;
* the server never 500s. Bad tokens, oversized bodies, malformed JSON and
  unknown methods get 401/413/JSON-RPC errors, and a bad tool request gets an
  ``isError: true`` text result so the model can recover;
* the endpoint is the IPv4 loopback with a per-instance token, and every HTTP
  method pays the token check before it reaches anything interesting.
"""

from __future__ import annotations

import hmac
import json
import secrets
import socket
import threading
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from .calls import BridgeCallStore, ParkedCall, PollResult, text_result
from .catalog import META_CALL, META_INFO, META_SEARCH, POLL_TOOL, Catalog

#: The MCP server name agy passes to ``call_mcp_tool`` as ``ServerName``.
SERVER_NAME = "hermes"
SERVER_TITLE = "Hermes tool bridge"
SERVER_VERSION = "0.1.0"
MCP_PATH = "/mcp"
TOKEN_HEADER = "x-bridge-token"

#: The only address the bridge will bind: IPv4 loopback, literal, no name
#: resolution and no IPv6 (``ThreadingHTTPServer`` binds an IPv4 socket).
BIND_HOST = "127.0.0.1"

#: Bodies above this are rejected. The 413 is sent without reading the rejected
#: body: a client that declared a body and waits for the answer before uploading
#: must not be able to hold a handler for its whole socket timeout.
MAX_BODY_BYTES = 1024 * 1024

#: JSON-RPC version this transport speaks; the envelope is checked per message.
JSONRPC_VERSION = "2.0"

#: agy sends ``protocolVersion: "2025-11-25"`` and a newer
#: ``mcp-protocol-version`` header than anything standardized. The header is
#: ignored on purpose; never answer 400 because of it.
SUPPORTED_VERSIONS: tuple[str, ...] = ("2025-06-18", "2025-11-25")
LATEST_PROTOCOL_VERSION = SUPPORTED_VERSIONS[-1]
CAPABILITIES: dict[str, Any] = {"tools": {"listChanged": False}}
SERVER_INFO: dict[str, Any] = {"name": SERVER_NAME, "title": SERVER_TITLE, "version": SERVER_VERSION}

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INTERNAL_ERROR = -32603

#: Seconds ``close()`` lets a woken handler finish writing its reply before its
#: socket is taken away. Parked calls are settled first, so this is a grace
#: period for the handler, not a wait for Hermes.
HANDLER_GRACE_SECONDS = 0.5
#: Returned instead of a reply for a notification, or for a response to a
#: request the bridge never sent: both get 202 with an empty body.
_NO_REPLY = object()


class _RpcError(Exception):
    """A JSON-RPC error reply; never a crash and never an HTTP 500."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _error(request_id: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _ok(request_id: Any, result: Any) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "result": result if result is not None else {}}


def _drop(connection: Any) -> None:
    """Wake a handler parked in ``readline``; closing here would race its own
    ``finish`` and print a traceback on every shutdown."""
    try:
        connection.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


class BridgeServer:
    """One loopback MCP endpoint per Hermes conversation."""

    def __init__(
        self,
        catalog: Catalog,
        calls: BridgeCallStore,
        *,
        token: str | None = None,
        host: str = BIND_HOST,
    ) -> None:
        if host != BIND_HOST:
            # The bridge hands Hermes tool access to a local process; anything
            # but the literal IPv4 loopback is a routable or name-resolved bind.
            raise ValueError(f"the bridge binds {BIND_HOST} only, got host {host!r}")
        self.host = host
        self.token = token or secrets.token_urlsafe(24)
        self.calls = calls
        self._state_lock = threading.Lock()
        self._catalog = catalog
        self._http: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._url = ""
        # Park gate: `_closed` is checked and the call registered under it, so a
        # shutdown can never miss a call that is being parked right now.
        self._park_lock = threading.Lock()
        self._closed = True
        self._parked_ids: set[str] = set()
        # Accepted sockets by handler thread, so close() can release the ones
        # sitting in a keep-alive read.
        self._handlers: dict[threading.Thread, Any] = {}

    # ── catalog ────────────────────────────────────────────────

    def set_catalog(self, catalog: Catalog) -> None:
        """Swap the catalog; the provider refreshes it on every Hermes turn."""
        with self._state_lock:
            self._catalog = catalog

    @property
    def catalog(self) -> Catalog:
        with self._state_lock:
            return self._catalog

    # ── lifecycle ──────────────────────────────────────────────

    def start(self) -> dict:
        """Bind, serve in a daemon thread, return the ``mcpServers`` entry."""
        with self._state_lock:
            if self._thread is None:
                # Port 0: the OS picks a free loopback port, so concurrent
                # conversations never collide.
                http = ThreadingHTTPServer((self.host, 0), partial(_BridgeHandler, bridge=self))
                http.daemon_threads = True
                thread = threading.Thread(
                    target=http.serve_forever, name="hermes-bridge-mcp", daemon=True
                )
                self._http = http
                self._thread = thread
                self._url = f"http://{self.host}:{http.server_address[1]}{MCP_PATH}"
                thread.start()
            with self._park_lock:
                # A restarted server parks again; the previous listener is gone.
                self._closed = False
            return self._entry()

    @property
    def info(self) -> dict:
        """The ``session/new`` ``mcpServers`` entry (starts the listener if needed)."""
        return self.start()

    def _entry(self) -> dict:
        return {
            "type": "http",
            "name": SERVER_NAME,
            "url": self._url,
            "headers": [{"name": TOKEN_HEADER, "value": self.token}],
        }

    def close(self) -> None:
        """Stop serving, settle this listener's calls, release its sockets.

        Idempotent, safe to call from a handler thread, and never waits for
        Hermes: the handler threads it joins have already been answered by the
        abandons above.
        """
        with self._park_lock:
            self._closed = True
            call_ids = list(self._parked_ids)
            self._parked_ids.clear()
        for call_id in call_ids:
            # Wakes every blocked handler with an error text, so no thread is
            # left holding a request for the rest of its poll window.
            self.calls.abandon(call_id, "bridge closed")
            # A settled result nobody polled has no waiter to wake: drop it too.
            self.calls.discard(call_id)
        with self._state_lock:
            http, thread = self._http, self._thread
            self._http, self._thread, self._url = None, None, ""
            current = threading.current_thread()
            handlers = [(t, conn) for t, conn in self._handlers.items() if t is not current]
        if http is None:
            return
        in_handler = thread is not None and current is thread
        try:
            # serve_forever must not be shut down from its own thread.
            if not in_handler:
                http.shutdown()
            # A parked handler was woken above: give it a moment to write its
            # reply, on a shared deadline so many handlers cannot add up.
            deadline = time.monotonic() + HANDLER_GRACE_SECONDS
            for handler, _conn in handlers:
                handler.join(max(0.0, deadline - time.monotonic()))
            # Anything still running is idle in a keep-alive read: drop it so no
            # accepted connection outlives the listener.
            for handler, conn in handlers:
                if handler.is_alive():
                    _drop(conn)
        finally:
            # The handler threads are daemons, so this only releases the
            # listening socket; the joins above are what waits for clients.
            http.server_close()
            if thread is not None and not in_handler:
                thread.join(timeout=5.0)

    # ── request handling ───────────────────────────────────────

    def handle(self, message: dict) -> dict:
        """Answer one JSON-RPC request; raises :class:`_RpcError` for bad methods."""
        method = str(message.get("method") or "")
        params = message.get("params")
        params = params if isinstance(params, dict) else {}
        if method == "initialize":
            requested = str(params.get("protocolVersion") or "")
            version = requested if requested in SUPPORTED_VERSIONS else LATEST_PROTOCOL_VERSION
            return {
                "protocolVersion": version,
                "capabilities": dict(CAPABILITIES),
                "serverInfo": dict(SERVER_INFO),
            }
        if method == "server/discover":
            return {
                "supportedVersions": list(SUPPORTED_VERSIONS),
                "capabilities": dict(CAPABILITIES),
                "serverInfo": dict(SERVER_INFO),
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            # Read the catalog per request: it changes between Hermes turns.
            return {"tools": self.catalog.mcp_tools()}
        if method == "tools/call":
            return self.call_tool(params)
        raise _RpcError(METHOD_NOT_FOUND, f"unsupported method {method!r}")

    def call_tool(self, params: dict) -> dict:
        """Dispatch one ``tools/call``; always an MCP result dict, never an exception."""
        name = str(params.get("name") or "").strip()
        if not name:
            return text_result("tools/call needs a tool name", is_error=True)
        arguments = params.get("arguments")
        if arguments is None:
            args: dict = {}
        elif not isinstance(arguments, dict):
            # Parking {} for a call whose arguments arrived in some other shape
            # would run the tool with arguments the model never sent.
            return text_result("tools/call arguments must be a JSON object", is_error=True)
        else:
            args = arguments
        catalog = self.catalog
        if name in (META_SEARCH, META_INFO):
            return self._meta_read(catalog, name, args)
        if name == META_CALL:
            try:
                meta = catalog.parse_meta_call(name, args)
            except ValueError as exc:
                return text_result(str(exc), is_error=True)
            return self._park_and_wait(meta.target, meta.arguments)
        if name == POLL_TOOL:
            # Bridge-owned: answered here, never parked for Hermes.
            return self._poll_call(args)
        if catalog.resolve(name) is None:
            return text_result(
                f"unknown Hermes tool {name}; find tools with hermes_tool_search",
                is_error=True,
            )
        try:
            prepared = catalog.prepare_call_arguments(name, args)
        except ValueError as exc:
            return text_result(str(exc), is_error=True)
        return self._park_and_wait(name, prepared)

    def _meta_read(self, catalog: Catalog, name: str, args: dict) -> dict:
        """Search and info are answered here: they read the catalog, not Hermes."""
        try:
            meta = catalog.parse_meta_call(name, args)
        except ValueError as exc:
            return text_result(str(exc), is_error=True)
        if meta.target == META_SEARCH:
            return text_result(
                catalog.search_result_text(
                    str(meta.arguments.get("query") or ""), meta.arguments.get("limit")
                )
            )
        rows = catalog.info(list(meta.arguments.get("names") or ()))
        return text_result(json.dumps(rows, ensure_ascii=False))

    def _park_and_wait(self, tool_name: str, arguments: dict) -> dict:
        """Hand the real tool to Hermes and wait for an early answer.

        The wait is the short escalation window, not the whole call budget: a
        still-running call is answered with a poll handle and stays parked for
        ``bridge_poll_result``. Only a settlement (or shutdown) removes it here.
        """
        with self._park_lock:
            if self._closed:
                # Shutting down: nothing new may be handed to a provider that
                # is already tearing the conversation down.
                return text_result(f"BRIDGE CLOSED: {tool_name} was not sent to Hermes", is_error=True)
            parked = self.calls.park(tool_name, arguments)
            self._parked_ids.add(parked.call_id)
        answer = self.calls.poll(parked.call_id, self.calls.early_ack_timeout)
        if answer.running:
            # Keep the id parked: the model polls it, Hermes settles it, or
            # close abandons it. The HTTP handler is free to return now.
            return text_result(self._still_running(answer.call))
        with self._park_lock:
            self._parked_ids.discard(parked.call_id)
        if answer.call is None:
            return text_result(
                f"BRIDGE CLOSED: {tool_name} was abandoned before its result arrived",
                is_error=True,
            )
        return answer.result

    def _poll_call(self, arguments: dict) -> dict:
        """Answer ``bridge_poll_result``: real result, STILL RUNNING, or an error."""
        raw = arguments.get("callId")
        call_id = raw.strip() if isinstance(raw, str) else ""
        if not call_id:
            return text_result("bridge_poll_result needs a non-empty callId string", is_error=True)
        with self._park_lock:
            if self._closed:
                # close() already abandoned every parked call; polling now could
                # only wait on an id it is about to drop.
                return text_result(
                    f"BRIDGE CLOSED: {call_id} was abandoned before its result arrived",
                    is_error=True,
                )
        answer: PollResult = self.calls.poll(call_id, self.calls.poll_timeout)
        if answer.call is None:
            with self._park_lock:
                self._parked_ids.discard(call_id)
                closed = self._closed
            if closed:
                # close() discarded the entry under a waiter that was already
                # blocked, so a missing call here is shutdown, not a wrong id.
                return text_result(
                    f"BRIDGE CLOSED: {call_id} was abandoned before its result arrived",
                    is_error=True,
                )
            return text_result(
                f'no bridge call "{call_id}": it either finished and was already delivered, '
                "or the callId is wrong",
                is_error=True,
            )
        if answer.running:
            # A poll timeout never removes the call; the next poll can take it.
            return text_result(self._still_running(answer.call))
        with self._park_lock:
            self._parked_ids.discard(call_id)
        return answer.result

    def _still_running(self, call: ParkedCall) -> str:
        """The non-error poll handle returned for a call that has not settled."""
        return (
            f"STILL RUNNING: {call.tool_name} ({call.call_id}) has not finished. "
            f'Call bridge_poll_result with callId "{call.call_id}" now: it waits up to '
            f"{self.calls.poll_timeout:g}s and returns the moment the call settles. "
            "Keep polling until the result arrives; ending the turn now strands it."
        )

    # ── handler bookkeeping ────────────────────────────────────

    def _enter_handler(self, connection: Any) -> None:
        with self._state_lock:
            self._handlers[threading.current_thread()] = connection

    def _leave_handler(self) -> None:
        with self._state_lock:
            self._handlers.pop(threading.current_thread(), None)


class _BridgeHandler(BaseHTTPRequestHandler):
    """One MCP POST. Threading keeps a parked call from stalling anything else."""

    protocol_version = "HTTP/1.1"
    server_version = f"{SERVER_NAME}-bridge/{SERVER_VERSION}"
    # Idle keep-alive connections are dropped so parked calls cannot pile up
    # threads forever; a blocked call waits in the store, not on the socket.
    timeout = 300.0

    def __init__(self, request: Any, client_address: Any, server: Any, *, bridge: BridgeServer) -> None:
        self.bridge = bridge
        super().__init__(request, client_address, server)

    # Silent by design: Hermes owns the logs, and request bodies carry prompts.
    def log_message(self, fmt: str, *args: Any) -> None:
        del fmt, args

    def setup(self) -> None:
        super().setup()
        self.bridge._enter_handler(self.connection)

    def finish(self) -> None:
        try:
            super().finish()
        finally:
            self.bridge._leave_handler()

    # Every method goes through the same gate: a tokenless HEAD or OPTIONS must
    # not reach the stdlib's 501, and must not leak which routes exist.
    def do_POST(self) -> None:  # noqa: N802 - stdlib handler name
        self._handle_request()

    def do_GET(self) -> None:  # noqa: N802
        self._handle_request()

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle_request()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._handle_request()

    def do_PUT(self) -> None:  # noqa: N802
        self._handle_request()

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle_request()

    def do_PATCH(self) -> None:  # noqa: N802
        self._handle_request()

    # ── wire ───────────────────────────────────────────────────

    def _handle_request(self) -> None:
        if not self._authorized():
            # Answer without reading the body, so close the connection: leaving
            # an unread request body in the socket would desync keep-alive.
            self.close_connection = True
            self._respond(401, b"unauthorized", "text/plain; charset=utf-8")
            return
        route = self._route()
        if route is None:
            self.close_connection = True
            self._respond(400, b"malformed request target", "text/plain; charset=utf-8")
            return
        if route != MCP_PATH:
            self.close_connection = True
            self._respond(404, b"not found", "text/plain; charset=utf-8")
            return
        if self.command != "POST":
            self.close_connection = True
            self._respond(405, b"POST only", "text/plain; charset=utf-8", extra=[("Allow", "POST")])
            return
        body = self._read_body()
        if body is None:
            return  # already answered (413 / 400)
        try:
            text = body.decode("utf-8") if body else ""
            message = json.loads(text) if text.strip() else None
        except (ValueError, RecursionError):
            # RecursionError is a decoder giving up on nesting, not a bug: it is
            # the same malformed-JSON answer, so the client can correct itself.
            self._send_json(200, _error(None, PARSE_ERROR, "request body is not valid JSON"))
            return
        try:
            reply = self._dispatch(message)
        except Exception as exc:  # noqa: BLE001 - the bridge must never crash a client
            self._send_json(200, _error(None, INTERNAL_ERROR, f"bridge failure: {exc}"))
            return
        if reply is _NO_REPLY:
            self._send(202, b"", "application/json")
        else:
            self._send_json(200, reply)

    def _dispatch(self, message: Any) -> Any:
        """Answer one JSON-RPC message; ``_NO_REPLY`` means "202, no body".

        The envelope is validated before anything is dispatched, and exactly one
        message is accepted per POST: the MCP transports in scope (2025-06-18,
        2025-11-25) carry no batching, so a JSON array must not fan out into
        several tool calls.
        """
        if message is None:
            return _error(None, PARSE_ERROR, "empty request body")
        if not isinstance(message, dict):
            return _error(None, INVALID_REQUEST, "expected a single JSON-RPC object")
        request_id = message.get("id")
        if message.get("jsonrpc") != JSONRPC_VERSION:
            return _error(request_id, INVALID_REQUEST, f'jsonrpc must be "{JSONRPC_VERSION}"')
        method = message.get("method")
        if isinstance(method, str) and method:
            if "id" not in message:
                return _NO_REPLY  # notification
            try:
                return _ok(request_id, self.bridge.handle(message))
            except _RpcError as exc:
                return _error(request_id, exc.code, exc.message)
            except Exception as exc:  # noqa: BLE001 - report to the client, keep serving
                return _error(request_id, INTERNAL_ERROR, f"bridge failure: {exc}")
        if request_id is not None and ("result" in message or "error" in message):
            return _NO_REPLY  # a response to a request the bridge never sent
        return _error(request_id, INVALID_REQUEST, "missing method")

    def _authorized(self) -> bool:
        given = str(self.headers.get(TOKEN_HEADER) or "")
        if not given:
            return False
        # Bytes: compare_digest rejects non-ASCII str, and the header is user-supplied.
        return hmac.compare_digest(given.encode("utf-8", "replace"), self.bridge.token.encode())

    def _route(self) -> str | None:
        """The request target's path, or ``None`` when the target is malformed.

        ``urlsplit`` raises ``ValueError`` on things like an unterminated IPv6
        host, and that happens before any handler code: answer it here instead
        of letting the connection die on an uncaught exception.
        """
        try:
            return urlsplit(self.path).path
        except ValueError:
            return None

    def _read_body(self) -> bytes | None:
        raw_length = str(self.headers.get("Content-Length") or "").strip()
        try:
            length = int(raw_length) if raw_length else 0
        except ValueError:
            length = -1
        if length < 0:
            self.close_connection = True
            self._respond(400, b"invalid Content-Length", "text/plain; charset=utf-8")
            return None
        if length > MAX_BODY_BYTES:
            # 413 first, then close: draining a body the client has not uploaded
            # yet would block this handler for the full socket timeout.
            self.close_connection = True
            self._respond(413, b"payload too large", "text/plain; charset=utf-8")
            return None
        try:
            return self.rfile.read(length) if length else b""
        except OSError:
            self.close_connection = True
            return b""

    def _respond(
        self,
        code: int,
        body: bytes,
        content_type: str,
        *,
        extra: list[tuple[str, str]] | None = None,
    ) -> None:
        """Send one response; HEAD gets the headers and the length, no body."""
        include_body = self.command != "HEAD"
        try:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for name, value in extra or ():
                self.send_header(name, value)
            self.end_headers()
            if body and include_body:
                self.wfile.write(body)
            self.wfile.flush()
        except OSError:
            # Client gone (disconnect, aborted park, closed by shutdown):
            # never crash the server.
            self.close_connection = True

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self._respond(code, body, content_type)

    def _send_json(self, code: int, payload: Any) -> None:
        try:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
            body = json.dumps(_error(None, INTERNAL_ERROR, f"unserializable reply: {exc}")).encode()
        self._respond(code, body, "application/json")


__all__ = [
    "BIND_HOST",
    "BridgeServer",
    "MAX_BODY_BYTES",
    "MCP_PATH",
    "SUPPORTED_VERSIONS",
    "SERVER_NAME",
    "TOKEN_HEADER",
]

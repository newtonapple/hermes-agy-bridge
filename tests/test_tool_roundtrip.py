"""Round-trip tests for the loopback MCP bridge (Lane 1, `server.py` + `calls.py`).

A stdlib ``urllib`` client plays the part ``agy 1.5.27`` measured on the wire:
initialize → notifications/initialized → tools/list → tools/call. The parked
call assertions prove the server never runs a tool: it answers only once the
test resolves the call the way the provider would. Raw sockets cover the shapes
``urllib`` refuses to build: an oversized declaration with no payload, a
malformed request target, a keep-alive connection that has to be dropped.
"""

from __future__ import annotations

import json
import os
import re
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

from . import ROOT  # noqa: F401  # test bootstrap: registers agy_bridge_plugin

from agy_bridge_plugin.bridge.calls import BridgeCallStore
from agy_bridge_plugin.bridge.catalog import (
    META_CALL,
    META_INFO,
    META_SEARCH,
    POLL_TOOL,
    Catalog,
)
from agy_bridge_plugin.bridge.server import (
    BIND_HOST,
    MAX_BODY_BYTES,
    MCP_PATH,
    TOKEN_HEADER,
    BridgeServer,
)
from agy_bridge_plugin.config import AgyConfig, load_config

DIRECT = ("render_widget", "web_search")

#: Nesting the JSON decoder refuses to walk into: deep enough for every
#: interpreter, small enough to stay under the body cap.
NESTED = "[" * 200000 + "]" * 200000


def _tool(name: str, description: str = "") -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description or f"{name} tool",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }


def _catalog(**kwargs) -> Catalog:
    tools = [_tool(name) for name in DIRECT] + [_tool("read_file", "Read a file")]
    return Catalog(tools, direct_names=DIRECT, **kwargs)


def _catalog_with_host_discovery() -> Catalog:
    """A catalog where Hermes' deferral is active, so `tool_search` is callable."""
    tools = [
        *[_tool(name) for name in DIRECT],
        _tool("read_file", "Read a file"),
        _tool("tool_search", "Search additional tools that are loaded on demand"),
        _tool("tool_describe", "Load the full JSON schemas for tools returned by tool_search"),
        _tool("tool_call", "Invoke deferred tools: calls is an array of {name, arguments}"),
    ]
    return Catalog(tools, direct_names=DIRECT)


def _post(
    url: str,
    token: str | None,
    payload: bytes | None,
    *,
    method: str = "POST",
    path: str | None = None,
) -> tuple[int, str]:
    # ``url`` is the full endpoint; ``path`` swaps the served route for 404 checks.
    target = url if path is None else url[: -len(MCP_PATH)] + path
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        # agy sends a version newer than anything standardized: must be ignored.
        "mcp-protocol-version": "2099-01-01",
        **({TOKEN_HEADER: token} if token is not None else {}),
    }
    request = urllib.request.Request(target, data=payload, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8")


def _rpc(url: str, token: str | None, message: dict) -> tuple[int, dict]:
    status, text = _post(url, token, json.dumps({"jsonrpc": "2.0", "id": 1, **message}).encode("utf-8"))
    return status, (json.loads(text) if text.strip() else {})


def _text(result: dict) -> str:
    return "\n".join(str(part.get("text") or "") for part in result.get("content") or [])


def _still_running_id(text: str) -> str:
    """The callId quoted by a STILL RUNNING answer."""
    match = re.search(r'callId "([^"]+)"', text)
    if match is None:
        raise AssertionError(f"no callId in {text!r}")
    return match.group(1)


def _mcp(text: str) -> dict:
    return {"content": [{"type": "text", "text": text}], "isError": False}


def _port(url: str) -> int:
    return int(url.rsplit(":", 1)[1].split("/", 1)[0])


class CallStoreTest(unittest.TestCase):
    """The park / wait / resolve race the HTTP layer depends on."""

    def test_resolve_before_wait_is_kept(self) -> None:
        # The provider can settle a call as soon as park() returns, before the
        # bridge thread reaches wait(): that result must not be lost.
        store = BridgeCallStore(default_timeout=5.0)
        call = store.park("read_file", {"path": "/x"})
        self.assertTrue(store.resolve(call.call_id, _mcp("early")))
        self.assertEqual(store.pending(), [], "a settled call is no longer pending")
        self.assertEqual(_text(store.wait(call.call_id, 5.0)), "early")
        self.assertIsNone(store.get(call.call_id), "wait() consumed the result")
        self.assertFalse(store.resolve(call.call_id, _mcp("late")), "a consumed call is gone")

    def test_abandon_before_wait_is_kept(self) -> None:
        store = BridgeCallStore(default_timeout=5.0)
        call = store.park("render_widget", {})
        self.assertTrue(store.abandon(call.call_id, "turn cancelled"))
        self.assertEqual(store.pending(), [])
        result = store.wait(call.call_id, 5.0)
        self.assertTrue(result["isError"])
        self.assertIn("turn cancelled", _text(result))
        self.assertIsNone(store.get(call.call_id))

    def test_poll_timeout_keeps_the_call_pollable(self) -> None:
        store = BridgeCallStore(default_timeout=5.0, escalate_after=0.01, poll_timeout=0.01)
        call = store.park("read_file", {"path": "/slow"})
        timed = store.poll(call.call_id, 0.01)
        self.assertTrue(timed.running)
        self.assertEqual(timed.call, call)
        self.assertEqual(store.pending(), [call], "a poll timeout leaves the call parked")
        self.assertEqual(store.get(call.call_id), call)

        # The result settles while no poll is waiting: it is retained, not
        # dropped and not reported as pending to the provider again.
        self.assertTrue(store.resolve(call.call_id, _mcp("finished")))
        self.assertEqual(store.pending(), [], "a settled call is not handed to Hermes again")
        self.assertEqual(store.get(call.call_id), call)
        delivered = store.poll(call.call_id, 0.0)
        self.assertEqual(delivered.call, call)
        self.assertEqual(_text(delivered.result), "finished")
        self.assertIsNone(store.get(call.call_id), "the poll delivery removes the call")
        self.assertIsNone(store.poll(call.call_id, 0.0).call, "a second poll sees no call")

    def test_poll_delivers_a_settled_result_once(self) -> None:
        store = BridgeCallStore(default_timeout=5.0)
        call = store.park("read_file", {})
        self.assertTrue(store.resolve(call.call_id, _mcp("only once")))
        first = store.poll(call.call_id, 0.0)
        self.assertEqual(_text(first.result), "only once")
        second = store.poll(call.call_id, 0.0)
        self.assertIsNone(second.call)
        self.assertIsNone(second.result)

    def test_abandon_before_poll_is_kept(self) -> None:
        store = BridgeCallStore(default_timeout=5.0)
        call = store.park("render_widget", {})
        self.assertTrue(store.abandon(call.call_id, "turn cancelled"))
        self.assertEqual(store.pending(), [])
        answer = store.poll(call.call_id, 0.0)
        self.assertEqual(answer.call, call)
        self.assertTrue(answer.result["isError"])
        self.assertIn("turn cancelled", _text(answer.result))
        self.assertIsNone(store.get(call.call_id))

    def test_unknown_poll_id_is_empty(self) -> None:
        store = BridgeCallStore(default_timeout=5.0)
        answer = store.poll("call_missing", 0.0)
        self.assertIsNone(answer.call)
        self.assertIsNone(answer.result)
        self.assertFalse(answer.running)

    def test_timeout_drops_the_call_and_a_late_resolve_is_safe(self) -> None:
        store = BridgeCallStore(default_timeout=5.0)
        call = store.park("render_widget", {})
        self.assertIsNone(store.wait(call.call_id, 0.0))
        self.assertEqual(store.pending(), [])
        self.assertFalse(store.resolve(call.call_id, _mcp("late")))
        self.assertFalse(store.abandon(call.call_id, "late"))
        self.assertIsNone(store.get(call.call_id))

    def test_a_settlement_that_wins_the_race_reaches_the_waiter(self) -> None:
        # Timeout and settlement race for one entry: resolve() reporting success
        # must imply the waiter got that result, never a silent TIMEOUT.
        for _ in range(200):
            store = BridgeCallStore(default_timeout=5.0)
            call = store.park("read_file", {})
            box: dict = {}

            def wait() -> None:
                box["result"] = store.wait(call.call_id, 0.001)

            thread = threading.Thread(target=wait)
            thread.start()
            settled = store.resolve(call.call_id, _mcp("v"))
            thread.join(10)
            if settled:
                self.assertEqual(_text(box["result"]), "v")
            else:
                self.assertIsNone(box["result"])
            self.assertEqual(store.pending(), [])

    def test_resolve_wakes_a_blocked_waiter(self) -> None:
        store = BridgeCallStore(default_timeout=5.0)
        call = store.park("read_file", {})
        box: dict = {}
        thread = threading.Thread(target=lambda: box.update(result=store.wait(call.call_id, 5.0)))
        thread.start()
        self.assertEqual([entry.call_id for entry in store.pending()], [call.call_id])
        time.sleep(0.05)
        self.assertTrue(thread.is_alive(), "wait() must block until the provider answers")
        store.resolve(call.call_id, _mcp("awake"))
        thread.join(10)
        self.assertEqual(_text(box["result"]), "awake")

    def test_ids_are_unique_under_concurrency(self) -> None:
        store = BridgeCallStore(default_timeout=5.0)
        calls: list = []
        lock = threading.Lock()

        def park_all() -> None:
            parked = [store.park("read_file", {}) for _ in range(40)]
            with lock:
                calls.extend(parked)

        threads = [threading.Thread(target=park_all) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual(len({call.call_id for call in calls}), len(calls))


class ToolRoundTripTest(unittest.TestCase):
    def setUp(self) -> None:
        self.calls = BridgeCallStore(default_timeout=5.0)
        self.server = BridgeServer(_catalog(), self.calls)
        entry = self.server.start()
        self.url = entry["url"]
        self.token = entry["headers"][0]["value"]
        self.port = _port(self.url)

    def tearDown(self) -> None:
        self.server.close()

    # ── helpers ────────────────────────────────────────────────

    def await_parked(self, count: int = 1, timeout: float = 10.0) -> list:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            pending = self.calls.pending()
            if len(pending) >= count:
                return pending
            time.sleep(0.02)
        self.fail(f"the bridge parked {len(self.calls.pending())} call(s), wanted {count}")

    def call_async(self, message: dict) -> tuple[threading.Thread, dict]:
        box: dict = {}

        def run() -> None:
            status, response = _rpc(self.url, self.token, message)
            box.update({"status": status, "response": response})

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, box

    def head(
        self,
        request_line: str,
        *,
        length: int = 0,
        token: str | None = "keep",
        extra: tuple[str, ...] = (),
    ) -> bytes:
        """A hand-built request head; ``token=None`` leaves the token out."""
        value = self.token if token == "keep" else token
        lines = [request_line, f"Host: {BIND_HOST}", *extra]
        if value is not None:
            lines.append(f"{TOKEN_HEADER}: {value}")
        lines.append(f"Content-Length: {length}")
        return ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")

    def raw(self, head: bytes, body: bytes = b"", *, upload: bool = True) -> tuple[bytes, float]:
        """Send raw bytes on a fresh socket, read the reply, report the elapsed time.

        ``upload`` puts the body on a second thread: a server that rejects a body
        has to answer while it is still travelling, not after it lands.
        """
        started = time.monotonic()
        with socket.create_connection((BIND_HOST, self.port), timeout=30) as sock:
            sock.sendall(head)

            def send_body() -> None:
                try:
                    sock.sendall(body)
                except OSError:  # the server closed the connection: expected
                    pass

            writer = None
            if body and upload:
                writer = threading.Thread(target=send_body, daemon=True)
                writer.start()
            chunks: list[bytes] = []
            try:
                while True:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    chunks.append(chunk)
            except OSError:
                pass
            if writer is not None:
                writer.join(30)
        return b"".join(chunks), time.monotonic() - started

    @staticmethod
    def status_of(response: bytes) -> bytes:
        return response.split(b"\r\n", 1)[0]

    @staticmethod
    def read_message(sock: socket.socket) -> tuple[bytes, bytes]:
        """Read exactly one HTTP response from a raw socket: head and body.

        The bridge writes headers and body as separate sends, so one ``recv``
        does not necessarily carry the whole reply.
        """
        buffered = b""
        while b"\r\n\r\n" not in buffered:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buffered += chunk
        head, _, body = buffered.partition(b"\r\n\r\n")
        length = 0
        for line in head.split(b"\r\n")[1:]:
            name, _, value = line.partition(b":")
            if name.strip().lower() == b"content-length":
                length = int(value.strip() or 0)
        while len(body) < length:
            chunk = sock.recv(4096)
            if not chunk:
                break
            body += chunk
        return head, body

    # ── handshake ──────────────────────────────────────────────

    def test_initialize_and_tools_list(self) -> None:
        try:
            status, initialize = _rpc(
                self.url,
                self.token,
                {"method": "initialize", "params": {"protocolVersion": "2025-11-25", "capabilities": {}}},
            )
            self.assertEqual(status, 200)
            self.assertEqual(initialize["result"]["protocolVersion"], "2025-11-25")
            self.assertEqual(initialize["result"]["capabilities"], {"tools": {"listChanged": False}})
            self.assertEqual(initialize["result"]["serverInfo"]["name"], "hermes")

            status, listed = _rpc(self.url, self.token, {"method": "tools/list", "params": {}})
            self.assertEqual(status, 200)
            self.assertEqual(
                [entry["name"] for entry in listed["result"]["tools"]],
                ["render_widget", "web_search", META_SEARCH, META_INFO, META_CALL, POLL_TOOL],
            )
        finally:
            self.server.close()

    def test_server_discover_and_bad_requests_never_crash(self) -> None:
        try:
            status, discover = _rpc(self.url, self.token, {"method": "server/discover", "params": {}})
            self.assertEqual(status, 200)
            self.assertEqual(discover["result"]["supportedVersions"], ["2025-06-18", "2025-11-25"])
            self.assertEqual(discover["result"]["capabilities"], {"tools": {"listChanged": False}})

            status, unknown = _rpc(self.url, self.token, {"method": "prompts/list", "params": {}})
            self.assertEqual(status, 200)
            self.assertEqual(unknown["error"]["code"], -32601)
            self.assertIn("prompts/list", unknown["error"]["message"])

            for body in (b"{not json", b"", b"[1, 2"):
                status, text = _post(self.url, self.token, body)
                self.assertEqual(status, 200, body)
                self.assertEqual(json.loads(text)["error"]["code"], -32700, body)

            status, text = _post(self.url, self.token, b'"a string"')
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(text)["error"]["code"], -32600)

            # Missing params are tolerated: the bridge answers, it does not 400.
            status, response = _rpc(self.url, self.token, {"method": "tools/list"})
            self.assertEqual(status, 200)
            self.assertIn("tools", response["result"])
        finally:
            self.server.close()

    def test_jsonrpc_envelope_is_validated_before_dispatch(self) -> None:
        try:
            ping = {"jsonrpc": "2.0", "id": 7, "method": "ping", "params": {}}
            call = {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "render_widget", "arguments": {}},
            }
            cases = [
                (b"{}", "an empty object is not a request"),
                (b'{"id": 7, "method": "ping"}', "jsonrpc is missing"),
                (b'{"jsonrpc": "1.0", "id": 7, "method": "ping"}', "jsonrpc is wrong"),
                (b'{"jsonrpc": 2.0, "id": 7, "method": "ping"}', "jsonrpc is not a string"),
                (b'{"jsonrpc": "2.0", "id": 7}', "no method"),
                (b'{"jsonrpc": "2.0", "id": 7, "method": 5}', "method is not a string"),
                (b'{"jsonrpc": "2.0", "id": 7, "method": ""}', "method is empty"),
                (json.dumps([ping, call]).encode(), "a batch must not fan out"),
                (json.dumps([call]).encode(), "one call inside an array must not run"),
            ]
            for body, why in cases:
                status, text = _post(self.url, self.token, body)
                self.assertEqual(status, 200, why)
                self.assertEqual(json.loads(text)["error"]["code"], -32600, f"{why}: {text[:160]}")
                self.assertEqual(self.calls.pending(), [], f"{why} must dispatch nothing")

            # A response to a request the bridge never sent: accepted, no reply.
            for body in (
                b'{"jsonrpc":"2.0","id":9,"result":{"ok":true}}',
                b'{"jsonrpc":"2.0","id":9,"error":{"code":1,"message":"gone"}}',
            ):
                status, text = _post(self.url, self.token, body)
                self.assertEqual(status, 202, body)
                self.assertEqual(text, "")

            # The same messages, sent for real, still work.
            status, response = _rpc(self.url, self.token, {"method": "ping", "params": {}})
            self.assertEqual(status, 200)
            self.assertEqual(response["result"], {})
        finally:
            self.server.close()

    def test_notification_202(self) -> None:
        try:
            payload = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
            status, text = _post(self.url, self.token, payload.encode("utf-8"))
            self.assertEqual(status, 202)
            self.assertEqual(text, "")

            # An unknown method with no id is a notification: still 202, never an error.
            status, text = _post(self.url, self.token, b'{"jsonrpc":"2.0","method":"notifications/cancelled"}')
            self.assertEqual(status, 202)
            self.assertEqual(text, "")
        finally:
            self.server.close()

    def test_bad_token_401(self) -> None:
        try:
            payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}).encode("utf-8")
            for token in (None, "nope", self.token + "x", "é"):
                status, _ = _post(self.url, token, payload)
                self.assertEqual(status, 401, token)
            status, _ = _post(self.url, self.token, payload, method="GET")
            self.assertEqual(status, 405)
            status, _ = _post(self.url, self.token, payload, path="/hermes")
            self.assertEqual(status, 404)
        finally:
            self.server.close()

    def test_every_method_is_authenticated_before_dispatch(self) -> None:
        try:
            # HEAD and OPTIONS have no dedicated handler: without a gate they
            # reach the stdlib's 501, answering tokenless requests for free.
            for method in ("HEAD", "OPTIONS", "GET", "PUT", "DELETE", "PATCH"):
                status, _ = _post(self.url, None, None, method=method)
                self.assertEqual(status, 401, method)
                status, _ = _post(self.url, "nope", None, method=method)
                self.assertEqual(status, 401, method)
            for method in ("HEAD", "OPTIONS", "GET", "PUT", "DELETE", "PATCH"):
                status, _ = _post(self.url, self.token, None, method=method)
                self.assertEqual(status, 405, method)
            # A tokenless request for another route must not say which routes exist.
            status, _ = _post(self.url, None, None, path="/hermes")
            self.assertEqual(status, 401)
            # HEAD with a token: the 405 headers and no body.
            response, _ = self.raw(self.head(f"HEAD {MCP_PATH} HTTP/1.1"))
            self.assertIn(b" 405 ", self.status_of(response))
            self.assertIn(b"Allow: POST", response)
            self.assertEqual(response.partition(b"\r\n\r\n")[2], b"")
        finally:
            self.server.close()

    def test_malformed_request_target_gets_a_controlled_400(self) -> None:
        try:
            # An absolute-form target urlsplit() cannot parse. Uncaught at the
            # parse site, it drops the connection with no reply at all.
            response, elapsed = self.raw(self.head("POST http://[::1/mcp HTTP/1.1"))
            self.assertIn(b" 400 ", self.status_of(response), response[:160])
            self.assertLess(elapsed, 5.0)
            # The server is unharmed.
            status, reply = _rpc(self.url, self.token, {"method": "ping", "params": {}})
            self.assertEqual(status, 200)
            self.assertEqual(reply["result"], {})
        finally:
            self.server.close()

    def test_deeply_nested_body_is_a_parse_error(self) -> None:
        try:
            body = b'{"jsonrpc":"2.0","id":1,"method":"tools/list","pad":' + NESTED.encode("ascii") + b"}"
            self.assertLess(len(body), MAX_BODY_BYTES)
            status, text = _post(self.url, self.token, body)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(text)["error"]["code"], -32700)
            self.assertEqual(self.calls.pending(), [])
            status, reply = _rpc(self.url, self.token, {"method": "ping", "params": {}})
            self.assertEqual(status, 200)
            self.assertEqual(reply["result"], {})
        finally:
            self.server.close()

    def test_oversized_body_413_without_uploading_it(self) -> None:
        try:
            declared = MAX_BODY_BYTES + 1
            # A client that declares an oversized body and waits for the answer
            # must not be kept waiting by a server that drains it.
            response, elapsed = self.raw(
                self.head(
                    f"POST {MCP_PATH} HTTP/1.1",
                    length=declared,
                    extra=("Content-Type: application/json",),
                )
            )
            self.assertIn(b" 413 ", self.status_of(response), response[:160])
            self.assertIn(b"payload too large", response)
            self.assertLess(elapsed, 5.0, "the bridge waited for a body it was going to reject")

            # The same declaration with the whole payload in flight still gets a
            # 413: the write may be cut short, the answer is not late.
            payload = b'{"jsonrpc":"2.0","id":1,"method":"tools/list","pad":"' + b"x" * declared + b'"}'
            response, elapsed = self.raw(
                self.head(
                    f"POST {MCP_PATH} HTTP/1.1",
                    length=len(payload),
                    extra=("Content-Type: application/json",),
                ),
                payload,
            )
            self.assertIn(b" 413 ", self.status_of(response), response[:160])
            self.assertLess(elapsed, 5.0)

            status, reply = _rpc(self.url, self.token, {"method": "ping", "params": {}})
            self.assertEqual(status, 200)
            self.assertEqual(reply["result"], {})
        finally:
            self.server.close()

    def test_a_large_body_under_the_cap_is_served(self) -> None:
        try:
            body = json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"pad": "x" * 400_000}}
            ).encode("ascii")
            self.assertLess(len(body), MAX_BODY_BYTES)
            status, text = _post(self.url, self.token, body)
            self.assertEqual(status, 200)
            self.assertEqual(len(json.loads(text)["result"]["tools"]), 6)
        finally:
            self.server.close()

    # ── parking ────────────────────────────────────────────────

    def test_parked_call_round_trip(self) -> None:
        try:
            arguments = {"path": "/tmp/widget.html"}
            thread, box = self.call_async(
                {"method": "tools/call", "params": {"name": "render_widget", "arguments": arguments}}
            )
            call = self.await_parked()[0]
            self.assertEqual(call.tool_name, "render_widget")
            self.assertEqual(call.arguments, arguments)
            self.assertTrue(call.call_id.startswith("call_"))
            thread.join(timeout=0.3)
            self.assertTrue(thread.is_alive(), "the bridge answered before Hermes ran the tool")

            self.assertTrue(self.calls.resolve(call.call_id, _mcp("PONG")))
            thread.join(timeout=10)
            self.assertFalse(thread.is_alive())
            self.assertEqual(box["status"], 200)
            result = box["response"]["result"]
            self.assertEqual(result["isError"], False)
            self.assertEqual(_text(result), "PONG")
            self.assertIn("PONG", json.dumps(box["response"]))
            self.assertEqual(self.calls.pending(), [])
        finally:
            self.server.close()

    def test_fast_call_returns_the_real_result_without_still_running(self) -> None:
        self.calls.escalate_after = 5.0
        try:
            thread, box = self.call_async(
                {"method": "tools/call", "params": {"name": "render_widget", "arguments": {}}}
            )
            call = self.await_parked()[0]
            self.assertTrue(self.calls.resolve(call.call_id, _mcp("FAST")))
            thread.join(timeout=10)
            self.assertEqual(box["response"]["result"]["isError"], False)
            self.assertEqual(_text(box["response"]["result"]), "FAST")
            self.assertNotIn("STILL RUNNING", _text(box["response"]["result"]))
            self.assertIsNone(self.calls.get(call.call_id))
        finally:
            self.server.close()

    def test_early_ack_returns_still_running_and_keeps_the_call(self) -> None:
        self.calls.escalate_after = 0.2
        try:
            status, response = _rpc(
                self.url, self.token, {"method": "tools/call", "params": {"name": "web_search", "arguments": {}}}
            )
            self.assertEqual(status, 200)
            result = response["result"]
            self.assertFalse(result["isError"], "STILL RUNNING is a normal tool result")
            text = _text(result)
            self.assertTrue(text.startswith("STILL RUNNING: web_search"), text)
            call_id = _still_running_id(text)
            self.assertIn(POLL_TOOL, text)
            self.assertEqual(self.calls.get(call_id).tool_name, "web_search")
            self.assertEqual([call.call_id for call in self.calls.pending()], [call_id])

            # The parked call is settled by the Hermes tool result exactly as
            # before the early ack; the poll that has not happened yet gets it.
            self.assertTrue(self.calls.resolve(call_id, _mcp("PONG")))
            self.assertEqual(self.calls.pending(), [])
            self.assertIsNotNone(self.calls.get(call_id), "a settled result is retained for its poll")
            status, response = _rpc(
                self.url,
                self.token,
                {"method": "tools/call", "params": {"name": POLL_TOOL, "arguments": {"callId": call_id}}},
            )
            self.assertEqual(status, 200)
            self.assertFalse(response["result"]["isError"])
            self.assertEqual(_text(response["result"]), "PONG")
            self.assertIsNone(self.calls.get(call_id), "poll delivery removes the call")

            # Exactly one delivery: the same id is now unknown.
            status, response = _rpc(
                self.url,
                self.token,
                {"method": "tools/call", "params": {"name": POLL_TOOL, "arguments": {"callId": call_id}}},
            )
            self.assertEqual(status, 200)
            self.assertTrue(response["result"]["isError"])
            self.assertIn("no bridge call", _text(response["result"]))
        finally:
            self.server.close()

    def test_poll_timeout_returns_still_running_and_leaves_the_call_pollable(self) -> None:
        self.calls.escalate_after = 0.1
        self.calls.poll_timeout = 0.2
        try:
            status, response = _rpc(
                self.url, self.token, {"method": "tools/call", "params": {"name": "web_search", "arguments": {}}}
            )
            self.assertEqual(status, 200)
            call_id = _still_running_id(_text(response["result"]))

            started = time.monotonic()
            status, response = _rpc(
                self.url,
                self.token,
                {"method": "tools/call", "params": {"name": POLL_TOOL, "arguments": {"callId": call_id}}},
            )
            self.assertEqual(status, 200)
            self.assertGreaterEqual(time.monotonic() - started, 0.15)
            self.assertFalse(response["result"]["isError"])
            text = _text(response["result"])
            self.assertTrue(text.startswith("STILL RUNNING: web_search"), text)
            self.assertEqual(_still_running_id(text), call_id)
            self.assertIsNotNone(self.calls.get(call_id), "a poll timeout must not remove the call")
            self.assertEqual([call.call_id for call in self.calls.pending()], [call_id])

            self.assertTrue(self.calls.resolve(call_id, _mcp("LATE")))
            status, response = _rpc(
                self.url,
                self.token,
                {"method": "tools/call", "params": {"name": POLL_TOOL, "arguments": {"callId": call_id}}},
            )
            self.assertEqual(status, 200)
            self.assertEqual(_text(response["result"]), "LATE")
            self.assertIsNone(self.calls.get(call_id))
        finally:
            self.server.close()

    def test_unknown_poll_call_id_is_a_clear_error(self) -> None:
        try:
            for arguments in ({"callId": "call_missing"}, {}, {"callId": "   "}, {"callId": 7}):
                status, response = _rpc(
                    self.url,
                    self.token,
                    {"method": "tools/call", "params": {"name": POLL_TOOL, "arguments": arguments}},
                )
                self.assertEqual(status, 200, arguments)
                self.assertTrue(response["result"]["isError"], arguments)
                text = _text(response["result"])
                if isinstance(arguments, dict) and arguments.get("callId") == "call_missing":
                    self.assertIn("call_missing", text)
                    self.assertIn("no bridge call", text)
                else:
                    self.assertIn("callId", text)
                self.assertEqual(self.calls.pending(), [])
        finally:
            self.server.close()

    def test_poll_tool_is_never_parked_for_hermes(self) -> None:
        self.calls.escalate_after = 0.1
        self.calls.poll_timeout = 5.0
        try:
            status, response = _rpc(
                self.url, self.token, {"method": "tools/call", "params": {"name": "web_search", "arguments": {}}}
            )
            self.assertEqual(status, 200)
            call_id = _still_running_id(_text(response["result"]))

            # A polling request is answered in-process: while it is blocked, the
            # only parked call is still the original Hermes tool.
            started = threading.Event()
            original_poll = self.calls.poll
            call_id_seen = call_id

            def signaling_poll(call_id: str, timeout: float):
                if call_id == call_id_seen:
                    started.set()
                return original_poll(call_id, timeout)

            self.calls.poll = signaling_poll
            thread, box = self.call_async(
                {"method": "tools/call", "params": {"name": POLL_TOOL, "arguments": {"callId": call_id}}}
            )
            self.assertTrue(started.wait(5), "the poll request never reached the store")
            self.assertEqual([call.call_id for call in self.calls.pending()], [call_id])
            self.assertTrue(self.calls.resolve(call_id, _mcp("POLLED")))
            thread.join(timeout=10)
            self.assertEqual(_text(box["response"]["result"]), "POLLED")
            self.assertEqual(self.calls.pending(), [])
        finally:
            self.server.close()

    def test_poll_tool_is_listed_and_a_hermes_collision_is_hidden(self) -> None:
        try:
            swapped = Catalog(
                [_tool("render_widget"), _tool(POLL_TOOL, "a Hermes tool with the same name")],
                direct_names=("render_widget",),
            )
            self.server.set_catalog(swapped)
            listed = _rpc(self.url, self.token, {"method": "tools/list", "params": {}})[1]["result"]["tools"]
            rows = [entry for entry in listed if entry["name"] == POLL_TOOL]
            self.assertEqual(len(rows), 1)
            self.assertIn("STILL RUNNING", rows[0]["description"])
            self.assertNotIn("a Hermes tool with the same name", [entry["description"] for entry in listed])
            self.assertIsNone(self.server.catalog.resolve(POLL_TOOL))
        finally:
            self.server.close()

    def test_close_wakes_a_poll_waiter(self) -> None:
        self.calls.escalate_after = 0.1
        self.calls.poll_timeout = 10.0
        try:
            status, response = _rpc(
                self.url, self.token, {"method": "tools/call", "params": {"name": "web_search", "arguments": {}}}
            )
            self.assertEqual(status, 200)
            call_id = _still_running_id(_text(response["result"]))
            started = threading.Event()
            original_wait = self.calls._wake.wait

            def signaling_wait(timeout: float | None = None):
                # Wait is entered with the store lock held, so abandon() cannot
                # run until this waiter is queued: close cannot discard first.
                started.set()
                return original_wait(timeout)

            self.calls._wake.wait = signaling_wait
            thread, box = self.call_async(
                {"method": "tools/call", "params": {"name": POLL_TOOL, "arguments": {"callId": call_id}}}
            )
            self.assertTrue(started.wait(5), "the poll waiter never reached the store")
            self.server.close()
            thread.join(timeout=10)
            self.assertFalse(thread.is_alive(), "a poll waiter outlived close()")
            self.assertTrue(box["response"]["result"]["isError"])
            self.assertIn("BRIDGE CLOSED", _text(box["response"]["result"]))
            self.assertIsNone(self.calls.get(call_id))
        finally:
            self.server.close()

    def test_poll_after_close_reports_bridge_closed(self) -> None:
        self.calls.escalate_after = 0.1
        try:
            status, response = _rpc(
                self.url, self.token, {"method": "tools/call", "params": {"name": "web_search", "arguments": {}}}
            )
            self.assertEqual(status, 200)
            call_id = _still_running_id(_text(response["result"]))
            self.server.close()
            result = self.server.call_tool({"name": POLL_TOOL, "arguments": {"callId": call_id}})
            self.assertTrue(result["isError"])
            self.assertIn("BRIDGE CLOSED", _text(result))
            self.assertNotIn("no bridge call", _text(result))
        finally:
            self.server.close()

    def test_poll_that_misses_a_call_during_close_reports_bridge_closed(self) -> None:
        self.calls.escalate_after = 0.1
        try:
            status, response = _rpc(
                self.url, self.token, {"method": "tools/call", "params": {"name": "web_search", "arguments": {}}}
            )
            self.assertEqual(status, 200)
            call_id = _still_running_id(_text(response["result"]))
            original_poll = self.calls.poll
            polled = threading.Event()

            def polling_through_close(call_id: str, timeout: float):
                # close() discards the parked id while this poll is inside the
                # store: the empty PollResult is shutdown, not a wrong callId.
                polled.set()
                self.server.close()
                return original_poll(call_id, timeout)

            self.calls.poll = polling_through_close
            status, response = _rpc(
                self.url,
                self.token,
                {"method": "tools/call", "params": {"name": POLL_TOOL, "arguments": {"callId": call_id}}},
            )
            self.assertEqual(status, 200)
            self.assertTrue(polled.is_set(), "the poll never reached the store")
            self.assertTrue(response["result"]["isError"])
            self.assertIn("BRIDGE CLOSED", _text(response["result"]))
            self.assertNotIn("no bridge call", _text(response["result"]))
        finally:
            self.server.close()

    def test_close_drops_a_settled_result_nobody_polled(self) -> None:
        self.calls.escalate_after = 0.1
        try:
            status, response = _rpc(
                self.url, self.token, {"method": "tools/call", "params": {"name": "web_search", "arguments": {}}}
            )
            self.assertEqual(status, 200)
            call_id = _still_running_id(_text(response["result"]))
            self.assertTrue(self.calls.resolve(call_id, _mcp("UNPOLLED")))
            self.assertIsNotNone(self.calls.get(call_id))
            self.server.close()
            self.assertIsNone(self.calls.get(call_id))
        finally:
            self.server.close()

    def test_hermes_tool_call_on_the_poll_tool_is_a_clear_error(self) -> None:
        try:
            status, response = _rpc(
                self.url,
                self.token,
                {
                    "method": "tools/call",
                    "params": {"name": META_CALL, "arguments": {"name": POLL_TOOL}},
                },
            )
            self.assertEqual(status, 200)
            self.assertTrue(response["result"]["isError"])
            text = _text(response["result"])
            self.assertIn(POLL_TOOL, text)
            self.assertIn("bridge tool", text)
            self.assertIn("call_mcp_tool", text)
            self.assertNotIn("hermes_tool_search", text)
            self.assertEqual(self.calls.pending(), [])
        finally:
            self.server.close()

    def test_meta_call_unwraps(self) -> None:
        try:
            thread, box = self.call_async(
                {
                    "method": "tools/call",
                    "params": {
                        "name": META_CALL,
                        "arguments": {"name": "read_file", "arguments_json": '{"path": "/x"}'},
                    },
                }
            )
            call = self.await_parked()[0]
            self.assertEqual(call.tool_name, "read_file")
            self.assertEqual(call.arguments, {"path": "/x"})
            self.assertFalse(call.tool_name.startswith("hermes_tool_"))
            self.calls.resolve(call.call_id, _mcp("file body"))
            thread.join(timeout=10)
            self.assertEqual(_text(box["response"]["result"]), "file body")
        finally:
            self.server.close()

    def test_meta_call_bad_arguments_never_park(self) -> None:
        try:
            # "read_file" is a live tool, so every value here reaches the argument
            # parser: a supplied value the bridge cannot use must answer isError
            # and must not park the target with {} in its place.
            for arguments_json in ("", "   ", "{oops", "[1,2]", '"text"', "5"):
                status, response = _rpc(
                    self.url,
                    self.token,
                    {
                        "method": "tools/call",
                        "params": {
                            "name": META_CALL,
                            "arguments": {"name": "read_file", "arguments_json": arguments_json},
                        },
                    },
                )
                self.assertEqual(status, 200, repr(arguments_json))
                self.assertTrue(response["result"]["isError"], repr(arguments_json))
                self.assertIn("arguments_json", _text(response["result"]), repr(arguments_json))
                self.assertEqual(self.calls.pending(), [], repr(arguments_json))
            self.assertEqual(_rpc(self.url, self.token, {"method": "ping", "params": {}})[0], 200)
        finally:
            self.server.close()

    def test_meta_call_nested_arguments_is_a_tool_error(self) -> None:
        try:
            status, response = _rpc(
                self.url,
                self.token,
                {
                    "method": "tools/call",
                    "params": {
                        "name": META_CALL,
                        "arguments": {"name": "read_file", "arguments_json": NESTED},
                    },
                },
            )
            self.assertEqual(status, 200)
            self.assertTrue(response["result"]["isError"])
            self.assertIn("nested too deeply", _text(response["result"]))
            self.assertEqual(self.calls.pending(), [])
        finally:
            self.server.close()

    def test_non_object_tool_arguments_is_an_error(self) -> None:
        try:
            for arguments in ("{}", ["a"], 5, True):
                status, response = _rpc(
                    self.url,
                    self.token,
                    {"method": "tools/call", "params": {"name": "read_file", "arguments": arguments}},
                )
                self.assertEqual(status, 200, repr(arguments))
                self.assertTrue(response["result"]["isError"], repr(arguments))
                self.assertIn("JSON object", _text(response["result"]))
                self.assertEqual(self.calls.pending(), [], repr(arguments))

            # An omitted arguments object is legal MCP: park it with no arguments.
            thread, box = self.call_async({"method": "tools/call", "params": {"name": "read_file"}})
            call = self.await_parked()[0]
            self.assertEqual(call.arguments, {})
            self.calls.resolve(call.call_id, _mcp("no args"))
            thread.join(timeout=10)
            self.assertEqual(_text(box["response"]["result"]), "no args")
        finally:
            self.server.close()

    def test_direct_call_validates_required_and_normalizes_aliases(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "note": {"type": ["string", "null"]},
            },
            "required": ["file_path"],
        }
        tool = {
            "type": "function",
            "function": {"name": "read_file", "description": "Read", "parameters": schema},
        }
        try:
            self.server.set_catalog(Catalog([tool], direct_names=("read_file",)))
            status, response = _rpc(
                self.url,
                self.token,
                {"method": "tools/call", "params": {"name": "read_file", "arguments": {}}},
            )
            self.assertEqual(status, 200)
            self.assertTrue(response["result"]["isError"])
            self.assertIn(
                "missing required argument file_path for read_file(file_path: string, note?: string|null)",
                _text(response["result"]),
            )
            self.assertEqual(self.calls.pending(), [])

            status, response = _rpc(
                self.url,
                self.token,
                {
                    "method": "tools/call",
                    "params": {
                        "name": META_CALL,
                        "arguments": {
                            "name": "read_file",
                            "arguments_json": "{}",
                        },
                    },
                },
            )
            self.assertEqual(status, 200)
            self.assertTrue(response["result"]["isError"])
            self.assertIn(
                "missing required argument file_path for read_file(file_path: string, note?: string|null)",
                _text(response["result"]),
            )
            self.assertEqual(self.calls.pending(), [])

            thread, box = self.call_async(
                {
                    "method": "tools/call",
                    "params": {"name": "read_file", "arguments": {"path": "/tmp/x"}},
                }
            )
            call = self.await_parked()[0]
            self.assertEqual(call.tool_name, "read_file")
            self.assertEqual(call.arguments, {"file_path": "/tmp/x"})
            self.calls.resolve(call.call_id, _mcp("file body"))
            thread.join(timeout=10)
            self.assertEqual(_text(box["response"]["result"]), "file body")
        finally:
            self.server.close()

    def test_meta_search_and_info_are_answered_in_process(self) -> None:
        try:
            status, response = _rpc(
                self.url,
                self.token,
                {"method": "tools/call", "params": {"name": META_SEARCH, "arguments": {"query": "file", "limit": 3}}},
            )
            self.assertEqual(status, 200)
            rows = json.loads(_text(response["result"]))
            self.assertEqual([row["name"] for row in rows], ["read_file"])
            self.assertEqual(set(rows[0]), {"name", "description"})
            self.assertEqual(self.calls.pending(), [])

            status, response = _rpc(
                self.url,
                self.token,
                {"method": "tools/call", "params": {"name": META_INFO, "arguments": {"names": ["read_file", "ghost"]}}},
            )
            self.assertEqual(status, 200)
            rows = json.loads(_text(response["result"]))
            self.assertEqual([row["name"] for row in rows], ["read_file"])
            self.assertEqual(rows[0]["inputSchema"]["properties"]["path"]["type"], "string")

            # A live target with unparseable arguments names the arguments; an
            # unknown target names the tool. Both are isError, both park nothing.
            status, response = _rpc(
                self.url,
                self.token,
                {
                    "method": "tools/call",
                    "params": {"name": META_CALL, "arguments": {"name": "read_file", "arguments_json": "{oops"}},
                },
            )
            self.assertEqual(status, 200)
            self.assertTrue(response["result"]["isError"])
            self.assertIn("arguments_json", _text(response["result"]))

            status, response = _rpc(
                self.url,
                self.token,
                {
                    "method": "tools/call",
                    "params": {"name": META_CALL, "arguments": {"name": "ghost", "arguments_json": "{oops"}},
                },
            )
            self.assertEqual(status, 200)
            self.assertTrue(response["result"]["isError"])
            self.assertIn("ghost", _text(response["result"]))
            self.assertEqual(self.calls.pending(), [])
        finally:
            self.server.close()

    def test_search_no_match_hints_at_the_deferred_proxy(self) -> None:
        try:
            self.server.set_catalog(_catalog_with_host_discovery())
            status, response = _rpc(
                self.url,
                self.token,
                {"method": "tools/call", "params": {"name": META_SEARCH, "arguments": {"query": "notion pages"}}},
            )
            self.assertEqual(status, 200)
            self.assertFalse(response["result"]["isError"])
            text = _text(response["result"])
            rows_text, separator, hint = text.partition("\n\n")
            self.assertEqual(separator, "\n\n")
            self.assertEqual(json.loads(rows_text), [])
            self.assertIn('"name": "tool_search"', hint)
            self.assertIn('"arguments_json": "{\\"queries\\": [\\"notion pages\\"]}"', hint)
            self.assertIn("hermes_tool_call", hint)
            self.assertIn("tool_describe", hint)
            self.assertIn("tool_call", hint)
            self.assertEqual(self.calls.pending(), [])

            # Without tool_search in the catalog the hint would name a call the
            # bridge rejects, so the answer stays a plain empty list.
            self.server.set_catalog(_catalog())
            status, response = _rpc(
                self.url,
                self.token,
                {"method": "tools/call", "params": {"name": META_SEARCH, "arguments": {"query": "notion pages"}}},
            )
            self.assertEqual(status, 200)
            self.assertFalse(response["result"]["isError"])
            self.assertEqual(_text(response["result"]), "[]")
            self.assertEqual(self.calls.pending(), [])
        finally:
            self.server.close()

    def test_deferred_mcp_tools_flow_through_the_host_pair(self) -> None:
        deferred = "connectors__notion__search_pages"
        host_tools = [
            _tool("tool_search", "Search additional tools that are loaded on demand"),
            _tool("tool_describe", "Load the full JSON schemas for tools returned by tool_search"),
            _tool("tool_call", "Invoke deferred tools: calls is an array of {name, arguments}"),
        ]
        tools = [_tool(name) for name in DIRECT] + [_tool("read_file", "Read a file")] + host_tools
        try:
            self.server.set_catalog(Catalog(tools, direct_names=DIRECT))
            status, reply = _rpc(self.url, self.token, {"method": "tools/list", "params": {}})
            listed = [entry["name"] for entry in reply["result"]["tools"]]
            self.assertEqual(listed, [*DIRECT, META_SEARCH, META_INFO, META_CALL, POLL_TOOL])
            for name in ("tool_search", "tool_describe", "tool_call", deferred):
                self.assertNotIn(name, listed, "deferred tools must stay out of tools/list")

            # The host discovery tools are ordinary deferred catalog entries:
            # searchable by name and inspectable for their schema.
            status, response = _rpc(
                self.url,
                self.token,
                {"method": "tools/call", "params": {"name": META_SEARCH, "arguments": {"query": "tool_search"}}},
            )
            self.assertIn(
                "tool_search", [row["name"] for row in json.loads(_text(response["result"]))]
            )
            status, response = _rpc(
                self.url,
                self.token,
                {"method": "tools/call", "params": {"name": META_INFO, "arguments": {"names": ["tool_search"]}}},
            )
            self.assertEqual(json.loads(_text(response["result"]))[0]["name"], "tool_search")

            # The deferred MCP tool is not in that catalog: a direct search
            # cannot find it, and the empty result names the proxy path.
            status, response = _rpc(
                self.url,
                self.token,
                {"method": "tools/call", "params": {"name": META_SEARCH, "arguments": {"query": "notion"}}},
            )
            searched = _text(response["result"])
            self.assertEqual(json.loads(searched.partition("\n\n")[0]), [])
            self.assertIn("hermes_tool_call", searched)

            # Host tool_search through the pair returns the deferred name.
            thread, box = self.call_async(
                {
                    "method": "tools/call",
                    "params": {
                        "name": META_CALL,
                        "arguments": {
                            "name": "tool_search",
                            "arguments_json": '{"queries": ["notion pages"]}',
                        },
                    },
                }
            )
            call = self.await_parked()[0]
            self.assertEqual(call.tool_name, "tool_search")
            self.assertEqual(call.arguments, {"queries": ["notion pages"]})
            self.calls.resolve(call.call_id, _mcp(json.dumps({"tools": [{"name": deferred}]})))
            thread.join(timeout=10)
            self.assertIn(deferred, _text(box["response"]["result"]))

            # Host tool_describe through the pair returns the schema.
            thread, box = self.call_async(
                {
                    "method": "tools/call",
                    "params": {
                        "name": META_CALL,
                        "arguments": {"name": "tool_describe", "arguments_json": json.dumps({"names": [deferred]})},
                    },
                }
            )
            call = self.await_parked()[0]
            self.assertEqual(call.tool_name, "tool_describe")
            self.assertEqual(call.arguments, {"names": [deferred]})
            self.calls.resolve(call.call_id, _mcp('{"tools": {"%s": {"parameters": {}}}}' % deferred))
            thread.join(timeout=10)
            self.assertIn("parameters", _text(box["response"]["result"]))

            # Host tool_call through the pair executes the exact deferred tool.
            calls = {"calls": [{"name": deferred, "arguments": {"query": "roadmap"}}]}
            thread, box = self.call_async(
                {
                    "method": "tools/call",
                    "params": {
                        "name": META_CALL,
                        "arguments": {"name": "tool_call", "arguments_json": json.dumps(calls)},
                    },
                }
            )
            call = self.await_parked()[0]
            self.assertEqual(call.tool_name, "tool_call")
            self.assertEqual(call.arguments, calls)
            self.calls.resolve(call.call_id, _mcp("two pages"))
            thread.join(timeout=10)
            self.assertEqual(_text(box["response"]["result"]), "two pages")
            self.assertEqual(self.calls.pending(), [])
        finally:
            self.server.close()

    def test_set_catalog_changes_tools_list(self) -> None:
        try:
            swapped = Catalog([_tool("skill_view"), _tool("brand_new_tool")], direct_names=("skill_view",))
            self.server.set_catalog(swapped)
            names = [entry["name"] for entry in _rpc(self.url, self.token, {"method": "tools/list", "params": {}})[1]["result"]["tools"]]
            self.assertEqual(names, ["skill_view", META_SEARCH, META_INFO, META_CALL, POLL_TOOL])

            thread, box = self.call_async(
                {"method": "tools/call", "params": {"name": "brand_new_tool", "arguments": {}}}
            )
            call = self.await_parked()[0]
            self.assertEqual(call.tool_name, "brand_new_tool")
            self.calls.resolve(call.call_id, _mcp("fresh"))
            thread.join(timeout=10)
            self.assertEqual(_text(box["response"]["result"]), "fresh")

            status, response = _rpc(
                self.url, self.token, {"method": "tools/call", "params": {"name": "render_widget", "arguments": {}}}
            )
            self.assertEqual(status, 200)
            self.assertTrue(response["result"]["isError"])
        finally:
            self.server.close()

    def test_two_concurrent_calls_both_reach_the_store(self) -> None:
        try:
            first, box_first = self.call_async(
                {"method": "tools/call", "params": {"name": "render_widget", "arguments": {"path": "/a"}}}
            )
            second, box_second = self.call_async(
                {"method": "tools/call", "params": {"name": "web_search", "arguments": {"query": "b"}}}
            )
            parked = {call.tool_name: call for call in self.await_parked(2)}
            self.assertEqual(set(parked), {"render_widget", "web_search"})
            self.assertNotEqual(parked["render_widget"].call_id, parked["web_search"].call_id)

            # A blocked tools/call must not stall tools/list.
            status, listed = _rpc(self.url, self.token, {"method": "tools/list", "params": {}})
            self.assertEqual(status, 200)
            self.assertTrue(listed["result"]["tools"])

            self.calls.resolve(parked["render_widget"].call_id, _mcp("one"))
            self.calls.resolve(parked["web_search"].call_id, _mcp("two"))
            first.join(timeout=10)
            second.join(timeout=10)
            self.assertEqual(_text(box_first["response"]["result"]), "one")
            self.assertEqual(_text(box_second["response"]["result"]), "two")
            self.assertEqual(self.calls.pending(), [])
        finally:
            self.server.close()

    def test_abandon_wakes_the_handler_with_an_error(self) -> None:
        try:
            thread, box = self.call_async(
                {"method": "tools/call", "params": {"name": "render_widget", "arguments": {}}}
            )
            call = self.await_parked()[0]
            self.assertTrue(self.calls.abandon(call.call_id, "turn cancelled"))
            thread.join(timeout=10)
            self.assertTrue(box["response"]["result"]["isError"])
            self.assertIn("turn cancelled", _text(box["response"]["result"]))
        finally:
            self.server.close()

    # ── shutdown ───────────────────────────────────────────────

    def test_close_abandons_an_outstanding_call(self) -> None:
        thread, box = self.call_async(
            {"method": "tools/call", "params": {"name": "render_widget", "arguments": {}}}
        )
        call = self.await_parked()[0]
        started = time.monotonic()
        self.server.close()
        self.assertLess(time.monotonic() - started, 10.0, "close() waited for Hermes")
        thread.join(timeout=10)
        self.assertFalse(thread.is_alive(), "a parked handler outlived close()")
        result = box["response"]["result"]
        self.assertTrue(result["isError"])
        self.assertIn("BRIDGE CLOSED", _text(result))
        self.assertEqual(self.calls.pending(), [])
        self.assertIsNone(self.calls.get(call.call_id))

    def test_close_refuses_new_parks(self) -> None:
        self.server.close()
        result = self.server.handle(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "render_widget", "arguments": {}}}
        )
        self.assertTrue(result["isError"])
        self.assertIn("BRIDGE CLOSED", _text(result))
        self.assertEqual(self.calls.pending(), [])
        # Reads are answered in-process, so they survive a closed park gate.
        self.assertTrue(self.server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["tools"])

    def test_close_drops_an_idle_keep_alive_connection(self) -> None:
        sock = socket.create_connection((BIND_HOST, self.port), timeout=30)
        self.addCleanup(sock.close)
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {}}).encode("ascii")
        sock.sendall(self.head(f"POST {MCP_PATH} HTTP/1.1", length=len(body)) + body)
        head, text = self.read_message(sock)
        self.assertIn(b" 200 ", self.status_of(head))
        self.assertEqual(json.loads(text)["result"], {})

        # The connection now sits in a keep-alive read: close() must not leave it
        # and its handler thread alive for the handler socket timeout.
        started = time.monotonic()
        self.server.close()
        self.assertLess(time.monotonic() - started, 10.0, "close() waited on an idle connection")
        self.assertEqual(sock.recv(4096), b"", "the idle keep-alive socket survived close()")

    def test_start_is_idempotent_and_entry_is_documented(self) -> None:
        try:
            entry = self.server.start()
            self.assertEqual(entry, self.server.info)
            self.assertEqual(entry["type"], "http")
            self.assertEqual(entry["name"], "hermes")
            self.assertTrue(entry["url"].startswith("http://127.0.0.1:"))
            self.assertTrue(entry["url"].endswith(MCP_PATH))
            self.assertEqual(entry["headers"], [{"name": TOKEN_HEADER, "value": self.token}])
            self.server.close()
            self.server.close()
            self.assertTrue(self.server.start()["url"].startswith("http://127.0.0.1:"))
        finally:
            self.server.close()

    def test_server_binds_the_literal_ipv4_loopback_only(self) -> None:
        catalog, calls = _catalog(), BridgeCallStore()
        self.assertEqual(BridgeServer(catalog, calls).host, BIND_HOST)
        for host in ("localhost", "::1", "0.0.0.0", "127.0.0.2", "example.com", ""):
            with self.assertRaises(ValueError, msg=host):
                BridgeServer(catalog, calls, host=host)
        server = BridgeServer(catalog, calls)
        try:
            url = server.start()["url"]
            self.assertTrue(url.startswith(f"http://{BIND_HOST}:"))
            # The bound address answers, and demands a token from a plain socket.
            with socket.create_connection((BIND_HOST, _port(url)), timeout=10) as sock:
                sock.sendall(b"GET " + MCP_PATH.encode("ascii") + b" HTTP/1.1\r\nHost: x\r\n\r\n")
                head, _text = self.read_message(sock)
                self.assertIn(b" 401 ", self.status_of(head))
        finally:
            server.close()


class PollConfigTest(unittest.TestCase):
    """The old park budget stays accepted; the handshake adds two new budgets."""

    def test_defaults_keep_the_park_timeout_and_add_poll_budgets(self) -> None:
        config = AgyConfig()
        self.assertEqual(config.bridge_park_timeout, 150.0)
        self.assertEqual(config.bridge_escalate_after, 120.0)
        self.assertEqual(config.bridge_poll_timeout, 110.0)
        # Normal live tools finish well inside the early-ack window: a shorter
        # one would add a model turn and a poll to every 50-110 s call. The
        # window still fires before agy's ~180 s MCP wall.
        store = BridgeCallStore()
        self.assertEqual(store.escalate_after, 120.0)
        self.assertEqual(store.early_ack_timeout, 120.0)
        self.assertLess(store.early_ack_timeout, store.default_timeout)
        self.assertLess(store.default_timeout, 180.0)

    def test_environment_overrides_the_bridge_budgets(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "AGY_BRIDGE_PARK_TIMEOUT": "90",
                "AGY_BRIDGE_ESCALATE_AFTER": "5",
                "AGY_BRIDGE_POLL_TIMEOUT": "60",
            },
        ):
            config = load_config()
        self.assertEqual(config.bridge_park_timeout, 90.0)
        self.assertEqual(config.bridge_escalate_after, 5.0)
        self.assertEqual(config.bridge_poll_timeout, 60.0)

    def test_early_ack_is_capped_by_the_old_park_budget(self) -> None:
        store = BridgeCallStore(default_timeout=3.0, escalate_after=120.0, poll_timeout=110.0)
        self.assertEqual(store.early_ack_timeout, 3.0)
        store = BridgeCallStore(default_timeout=90.0, escalate_after=120.0, poll_timeout=110.0)
        self.assertEqual(store.early_ack_timeout, 90.0)
        store = BridgeCallStore(default_timeout=150.0, escalate_after=200.0, poll_timeout=110.0)
        self.assertEqual(store.early_ack_timeout, 150.0)


if __name__ == "__main__":
    unittest.main()

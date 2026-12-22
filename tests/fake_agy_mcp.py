"""Fake `agy acp` server that also acts as an MCP client.

When a prompt contains ``CALL_TOOL`` it performs the same MCP handshake a
real agy does against the loopback bridge, waits for the (parked) tool result,
echoes it, and ends the turn. This exercises the whole provider without
spending quota.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fake_agy import MODELS, Server, result, send, update  # noqa: E402


def _post(url: str, token: str, message: dict) -> dict:
    body = json.dumps(message).encode()
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "x-bridge-token": token,
            "mcp-protocol-version": "2025-11-25",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.read()
        return json.loads(raw) if raw else {}


class McpServer(Server):
    def __init__(self) -> None:
        super().__init__()
        self.mcp_url = ""
        self.mcp_token = ""
        self._mcp_id = 0

    def _remember_servers(self, params: dict) -> None:
        servers = params.get("mcpServers") or []
        if servers and isinstance(servers[0], dict):
            self.mcp_url = str(servers[0].get("url") or "")
            for header in servers[0].get("headers") or []:
                if isinstance(header, dict) and header.get("name") == "x-bridge-token":
                    self.mcp_token = str(header.get("value") or "")

    def handle(self, message: dict) -> None:
        method = message.get("method")
        params = message.get("params") or {}
        if method == "session/new":
            self._log_method(method)
            self._remember_servers(params)
            result(
                message.get("id"),
                {
                    "sessionId": self.session_id,
                    "models": {"availableModels": MODELS, "currentModelId": self.model},
                    "configOptions": self.config(),
                    "modes": {"currentModeId": self.mode, "availableModes": []},
                },
            )
            return
        if method == "session/load":
            if os.environ.get("FAKE_AGY_NO_SESSION") == "1":
                # Same missing-session answer as the plain fake (see fake_agy).
                super().handle(message)
                return
            self._log_method(method)
            self._remember_servers(params)
            result(
                message.get("id"),
                {
                    "sessionId": params.get("sessionId") or self.session_id,
                    "configOptions": self.config(),
                },
            )
            return
        if method == "session/prompt":
            self._log_method(method)
            self.pending_prompt = str(message.get("id"))
            threading.Thread(target=self.run_mcp_turn, args=(message.get("id"), params), daemon=True).start()
            return
        super().handle(message)

    def _mcp(self, method: str, params: dict | None = None) -> dict:
        self._mcp_id += 1
        response = _post(
            self.mcp_url,
            self.mcp_token,
            {"jsonrpc": "2.0", "id": self._mcp_id, "method": method, "params": params or {}},
        )
        if "error" in response:
            raise RuntimeError(response["error"].get("message") or "mcp error")
        return response.get("result") or {}

    def _poll_until_settled(self, text: str) -> str:
        """Follow the poll handshake when FAKE_AGY_MCP_POLL is on.

        The bridge answers a slow tools/call with STILL RUNNING and a callId;
        a real agy model calls bridge_poll_result immediately. The marker file
        lets a test know the first poll is in flight before it settles the call.
        """
        if os.environ.get("FAKE_AGY_MCP_POLL") != "1":
            return text
        marker = os.environ.get("FAKE_AGY_POLL_MARKER", "")
        marker_written = False
        for _ in range(20):
            match = re.search(r'callId "([^"]+)"', text)
            if match is None or not text.startswith("STILL RUNNING:"):
                return text
            if marker and not marker_written:
                try:
                    with open(marker, "w", encoding="utf-8") as handle:
                        handle.write("polling")
                except OSError:
                    pass
                marker_written = True
            answer = self._mcp(
                "tools/call",
                {"name": "bridge_poll_result", "arguments": {"callId": match.group(1)}},
            )
            text = "\n".join(
                str(part.get("text") or "")
                for part in answer.get("content") or []
                if isinstance(part, dict)
            )
        return text

    def _mcp_notify(self, method: str, params: dict | None = None) -> None:
        _post(
            self.mcp_url,
            self.mcp_token,
            {"jsonrpc": "2.0", "method": method, "params": params or {}},
        )

    def run_mcp_turn(self, request_id, params: dict) -> None:
        text = "\n".join(
            str(block.get("text") or "") for block in params.get("prompt") or [] if isinstance(block, dict)
        )
        if "CALL_TOOL" not in text:
            super().run_turn(request_id, params)
            return
        native_span = os.environ.get("FAKE_AGY_NATIVE_TOOL_IN_PROGRESS") == "1"
        if native_span:
            update(
                self.session_id,
                {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "native-span",
                    "name": "run_command",
                    "status": "in_progress",
                    "args": {},
                },
            )
        used = os.environ.get("FAKE_AGY_USAGE_USED", "").strip()
        if used:
            update(self.session_id, {"sessionUpdate": "usage_update", "used": int(used), "size": 1_048_576})
            # The bridge parks the call below; give the client's reader thread a
            # moment to apply the usage frame before the turn boundary returns.
            time.sleep(0.05)
        if os.environ.get("FAKE_AGY_USAGE_ZERO") == "1":
            # A later zero reading must not erase the positive occupancy above.
            update(self.session_id, {"sessionUpdate": "usage_update", "used": 0, "size": 1_048_576})
            time.sleep(0.05)
        try:
            self._mcp("server/discover", {})
            self._mcp("initialize", {"protocolVersion": "2025-11-25", "capabilities": {}})
            self._mcp_notify("notifications/initialized")
            listed = self._mcp("tools/list")
            names = [entry.get("name") for entry in listed.get("tools") or []]
            tool = os.environ.get("FAKE_AGY_MCP_TOOL") or ("render_widget" if "render_widget" in names else names[0])
            arguments = json.loads(os.environ.get("FAKE_AGY_MCP_ARGS_JSON") or '{"source":"root = Text(\\"x\\")"}')
            answer = self._mcp("tools/call", {"name": tool, "arguments": arguments})
            content = answer.get("content") or []
            echoed = "\n".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
            echoed = self._poll_until_settled(echoed)
            delay = float(os.environ.get("FAKE_AGY_MCP_DELAY", "0") or 0)
            if delay > 0:
                time.sleep(delay)
            if native_span:
                update(
                    self.session_id,
                    {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": "native-span",
                        "name": "run_command",
                        "status": "completed",
                        "output": "",
                    },
                )
            update(self.session_id, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": echoed}})
            usage = (
                {"inputTokens": 0, "outputTokens": 0, "cachedReadTokens": 0}
                if os.environ.get("FAKE_AGY_ZERO_RESULT_USAGE") == "1"
                else {"inputTokens": 100, "outputTokens": len(echoed), "cachedReadTokens": 50}
            )
            result(request_id, {"stopReason": "end_turn", "usage": usage})
        except Exception as exc:  # noqa: BLE001
            update(self.session_id, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"BRIDGE_ERROR: {exc}"}})
            result(request_id, {"stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 1}})


if __name__ == "__main__":
    server = McpServer()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if isinstance(message, dict):
            server.handle(message)

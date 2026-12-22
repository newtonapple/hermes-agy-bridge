"""Minimal fake `agy acp` server for tests.

Speaks the subset of ACP the provider uses: initialize, session/new,
session/load, set_model, set_config_option, prompt, cancel, close.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time

#: Composite siblings (``availableModels``); the base ids live in the ``model``
#: config option below, exactly as the real server splits the two axes.
MODELS = [
    {"modelId": "gemini-4-neon-high", "name": "Gemini 4 Neon (High)"},
    {"modelId": "gemini-4-neon-xhigh", "name": "Gemini 4 Neon (XHigh)"},
    {"modelId": "gemini-4-neon-medium", "name": "Gemini 4 Neon (Medium)"},
    {"modelId": "gemini-3.8-flash-high", "name": "Gemini 3.8 Flash (High)"},
    {"modelId": "gemini-3.8-flash-low", "name": "Gemini 3.8 Flash (Low)"},
]

CONFIG = [
    {
        "id": "model",
        "name": "Model",
        "category": "model",
        "type": "select",
        "currentValue": "gemini-4-neon",
        "options": [
            {"value": "gemini-4-neon", "name": "Gemini 4 Neon"},
            {"value": "gemini-3.8-flash", "name": "Gemini 3.8 Flash"},
        ],
    },
    {
        "id": "thought_level",
        "name": "Thinking Level",
        "category": "thought_level",
        "type": "select",
        "currentValue": "medium",
        "options": [
            {"value": "low", "name": "Low"},
            {"value": "medium", "name": "Medium"},
            {"value": "high", "name": "High"},
        ],
    },
    {
        "id": "mode",
        "name": "Mode",
        "category": "mode",
        "type": "select",
        "currentValue": "default",
        "options": [
            {"value": "default", "name": "Default"},
            {"value": "accept-edits", "name": "Accept edits"},
        ],
    },
]

_write_lock = threading.Lock()


def send(message: dict) -> None:
    with _write_lock:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()


def update(session_id: str, payload: dict) -> None:
    send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": session_id, "update": payload}})


def result(request_id, payload: dict) -> None:
    send({"jsonrpc": "2.0", "id": request_id, "result": payload})


def error(request_id, code: int, message: str) -> None:
    send({"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}})


class Server:
    def __init__(self) -> None:
        self.session_id = os.environ.get("FAKE_AGY_SESSION_ID", "sess-1")
        self.model = "gemini-4-neon"
        self.level = "medium"
        self.mode = "default"
        self.pending_prompt: str | None = None
        self.cancelled: set[str] = set()

    def config(self) -> list[dict]:
        config = json.loads(json.dumps(CONFIG))
        config[0]["currentValue"] = self.model
        config[1]["currentValue"] = self.level
        config[2]["currentValue"] = self.mode
        return config

    def _log_method(self, method: object) -> None:
        path = os.environ.get("FAKE_AGY_METHOD_LOG", "")
        if not path:
            return
        try:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(f"{method}\n")
        except OSError:
            pass

    def handle(self, message: dict) -> None:
        method = message.get("method")
        self._log_method(method)
        request_id = message.get("id")
        params = message.get("params") or {}
        if method == "initialize":
            result(
                request_id,
                {
                    "protocolVersion": 1,
                    "agentCapabilities": {"loadSession": True},
                    "agentInfo": {"name": "fake-agy", "version": "1.5.27"},
                },
            )
        elif method == "session/new":
            result(
                request_id,
                {
                    "sessionId": self.session_id,
                    "models": {"availableModels": MODELS, "currentModelId": self.model},
                    "configOptions": self.config(),
                    "modes": {"currentModeId": self.mode, "availableModes": []},
                },
            )
        elif method == "session/load":
            if os.environ.get("FAKE_AGY_NO_SESSION") == "1":
                error(request_id, -32002, "Session not found")
                return
            update(self.session_id, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "replayed"}})
            result(
                request_id,
                {"sessionId": params.get("sessionId") or self.session_id, "configOptions": self.config()},
            )
        elif method == "session/set_model":
            requested = str(params.get("modelId") or "")
            for level in ("xhigh", "high", "medium", "low"):
                if requested.endswith("-" + level):
                    self.model = requested[: -(len(level) + 1)]
                    self.level = level
                    break
            else:
                self.model = requested
            result(request_id, {})
        elif method == "session/set_config_option":
            config_id = str(params.get("configId") or "")
            value = str(params.get("value") or "")
            if config_id == "thought_level" and value == "xhigh":
                error(request_id, -32602, 'Thinking level "xhigh" is not offered')
                return
            if config_id == "model":
                # Like the real server, a composite value silently selects its
                # base id; the level rides on the ``thought_level`` option.
                for level in ("xhigh", "high", "medium", "low"):
                    if value.endswith("-" + level):
                        value = value[: -(len(level) + 1)]
                        break
                self.model = value
            elif config_id == "thought_level":
                self.level = value
            elif config_id == "mode":
                self.mode = value
            result(request_id, {"configOptions": self.config()})
        elif method == "session/prompt":
            self.pending_prompt = str(request_id)
            threading.Thread(target=self.run_turn, args=(request_id, params), daemon=True).start()
        elif method == "session/cancel":
            if os.environ.get("FAKE_AGY_IGNORE_CANCEL") == "1":
                return
            if self.pending_prompt:
                self.cancelled.add(self.pending_prompt)
            self.pending_prompt = None
        elif method == "session/close":
            result(request_id, {})
        elif request_id is not None:
            error(request_id, -32601, f"unknown method {method}")

    def run_turn(self, request_id, params: dict) -> None:
        if os.environ.get("FAKE_AGY_PERMISSION") == "1":
            send(
                {
                    "jsonrpc": "2.0",
                    "id": f"perm-{request_id}",
                    "method": "session/request_permission",
                    "params": {
                        "sessionId": self.session_id,
                        "toolCall": {"sessionUpdate": "tool_call", "toolCallId": "call-1", "name": "run_command", "status": "pending"},
                        "options": [
                            {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                            {"optionId": "deny", "name": "Deny", "kind": "reject_once"},
                        ],
                    },
                }
            )
        if os.environ.get("FAKE_AGY_NATIVE_FAIL") == "1":
            update(
                self.session_id,
                {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "call-native",
                    "name": "run_command",
                    "status": "in_progress",
                    "args": {"CommandLine": "echo hi"},
                },
            )
            update(
                self.session_id,
                {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "call-native",
                    "name": "run_command",
                    "status": "failed",
                    "output": "",
                },
            )
            result(request_id, {"stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 4}})
            return
        image_count = sum(
            1 for block in (params.get("prompt") or [])
            if isinstance(block, dict) and block.get("type") == "image"
        )
        if os.environ.get("FAKE_AGY_ECHO_IMAGES") == "1":
            text = f"images:{image_count}"
        elif os.environ.get("FAKE_AGY_ECHO_JSON") == "1":
            # The blocks themselves, so a test can pin the exact ACP image fields
            # and the text that rides beside them.
            text = json.dumps(params.get("prompt") or [])
        elif os.environ.get("FAKE_AGY_ECHO_BLOCKS") == "1":
            # The block sequence the engine received, in order, so a test can pin
            # image-before-text and the absence of an empty text block.
            types = [
                str(block.get("type") or "?")
                for block in (params.get("prompt") or [])
                if isinstance(block, dict)
            ]
            text = "blocks:" + ",".join(types)
        elif os.environ.get("FAKE_AGY_ECHO_PROMPT") == "1":
            blocks = params.get("prompt") or []
            text = "\n".join(
                str(block.get("text") or "") for block in blocks if isinstance(block, dict)
            )
        else:
            text = os.environ.get("FAKE_AGY_TEXT", "hello")
        chunks = max(1, int(os.environ.get("FAKE_AGY_CHUNKS", "2")))
        size = max(1, (len(text) + chunks - 1) // chunks)
        for index in range(0, len(text), size):
            if str(request_id) in self.cancelled:
                result(request_id, {"stopReason": "cancelled", "usage": {"inputTokens": 1}})
                return
            update(self.session_id, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text[index : index + size]}})
            time.sleep(float(os.environ.get("FAKE_AGY_DELAY", "0")))
        if os.environ.get("FAKE_AGY_NO_USAGE_UPDATE") != "1":
            used = os.environ.get("FAKE_AGY_USAGE_USED", "").strip()
            update(
                self.session_id,
                {
                    "sessionUpdate": "usage_update",
                    "used": int(used) if used else 10 + len(text),
                    "size": 1_048_576,
                },
            )
        native_output = os.environ.get("FAKE_AGY_NATIVE_OUTPUT", "")
        if native_output:
            update(
                self.session_id,
                {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "native-out",
                    "name": "run_command",
                    "status": "failed",
                    "output": native_output,
                },
            )
        payload = {"stopReason": os.environ.get("FAKE_AGY_STOP_REASON") or "end_turn"}
        if os.environ.get("FAKE_AGY_NO_RESULT_USAGE") != "1":
            payload["usage"] = {"inputTokens": 10, "outputTokens": len(text), "cachedReadTokens": 0}
        result(request_id, payload)


def main() -> None:
    server = Server()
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


if __name__ == "__main__":
    main()

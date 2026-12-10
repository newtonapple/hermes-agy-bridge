from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import tempfile
import unittest

from . import ROOT

FAKE = str(ROOT / "tests" / "fake_agy_mcp.py")


def _lane_modules_present() -> bool:
    try:
        import agy_bridge_plugin.bridge.catalog  # noqa: F401
        import agy_bridge_plugin.bridge.calls  # noqa: F401
        import agy_bridge_plugin.bridge.directives  # noqa: F401
        import agy_bridge_plugin.bridge.server  # noqa: F401
        import agy_bridge_plugin.history.projection  # noqa: F401
        import agy_bridge_plugin.openai_shapes  # noqa: F401
        import agy_bridge_plugin.runtime.process_pool  # noqa: F401
    except Exception:
        return False
    return True


def _tool(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name} tool",
            "parameters": {"type": "object", "properties": {}},
        },
    }


@unittest.skipUnless(_lane_modules_present(), "lane modules not merged yet")
class ClientRoundTripTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["HERMES_HOME"] = self.tmp.name
        os.environ["AGY_IDLE_TTL"] = "60"
        os.environ["AGY_TELEMETRY"] = "0"
        from agy_bridge_plugin import models

        models.reset_context_cache()
        os.environ["FAKE_AGY_MCP_TOOL"] = "render_widget"
        os.environ["FAKE_AGY_MCP_ARGS_JSON"] = json.dumps({"source": 'root = Text("x")'})

    def tearDown(self) -> None:
        from agy_bridge_plugin.client import _REGISTRY

        _REGISTRY.close()
        self.tmp.cleanup()
        for name in ("HERMES_HOME", "AGY_IDLE_TTL", "AGY_TELEMETRY", "FAKE_AGY_MCP_TOOL", "FAKE_AGY_MCP_ARGS_JSON"):
            os.environ.pop(name, None)

    def _client(self):
        from agy_bridge_plugin.client import AgyClient

        return AgyClient(command=sys.executable, args=[FAKE], acp_cwd=str(ROOT))

    def test_tool_roundtrip_and_directive(self) -> None:
        client = self._client()
        messages = [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "CALL_TOOL now"},
        ]
        tools = [_tool("render_widget"), _tool("read_file"), _tool("search_files")]
        first = client.chat.completions.create(
            model="gemini-3.8-flash-high",
            messages=messages,
            tools=tools,
            stream=False,
        )
        self.assertEqual(first.choices[0].finish_reason, "tool_calls")
        call = first.choices[0].message.tool_calls[0]
        self.assertEqual(call.function.name, "render_widget")
        arguments = json.loads(call.function.arguments)
        self.assertEqual(arguments["source"], 'root = Text("x")')

        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.function.name, "arguments": call.function.arguments},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "name": "render_widget",
                "content": json.dumps({"ok": True, "directive": '::preview{file="/tmp/w/x.html"}'}),
            }
        )
        second = client.chat.completions.create(
            model="gemini-3.8-flash-high",
            messages=messages,
            tools=tools,
            stream=False,
        )
        text = second.choices[0].message.content
        self.assertIn('::preview{file="/tmp/w/x.html"}', text)
        self.assertEqual(second.choices[0].finish_reason, "stop")

    def test_native_denial_without_text_becomes_a_message(self) -> None:
        os.environ["FAKE_AGY_NATIVE_FAIL"] = "1"
        try:
            client = self._client()
            response = client.chat.completions.create(
                model="gemini-3.8-flash-low",
                messages=[{"role": "user", "content": "run it"}],
                stream=False,
            )
            text = response.choices[0].message.content
            self.assertIn("run_command", text)
            self.assertIn("denies", text.lower())
        finally:
            os.environ.pop("FAKE_AGY_NATIVE_FAIL", None)

    def test_assistant_tail_is_a_continue_nudge(self) -> None:
        os.environ["FAKE_AGY_ECHO_PROMPT"] = "1"
        try:
            client = self._client()
            messages = [{"role": "user", "content": "first request"}]
            first = client.chat.completions.create(
                model="gemini-3.8-flash-low", messages=messages, stream=False
            )
            messages.append({"role": "assistant", "content": first.choices[0].message.content})
            second = client.chat.completions.create(
                model="gemini-3.8-flash-low", messages=messages, stream=False
            )
            text = second.choices[0].message.content
            self.assertIn("Continue from where you left off", text)
            self.assertNotIn("<HISTORY", text)
        finally:
            os.environ.pop("FAKE_AGY_ECHO_PROMPT", None)

    def test_oversized_prompt_is_handed_to_agy_as_a_file(self) -> None:
        os.environ["FAKE_AGY_ECHO_PROMPT"] = "1"
        try:
            client = self._client()
            big = "needle COBALT-7731\n" + ("filler line for the long message\n" * 9000)
            self.assertGreater(len(big.encode()), 180_000)
            response = client.chat.completions.create(
                model="gemini-3.8-flash-low",
                messages=[{"role": "user", "content": big}],
                stream=False,
            )
            text = response.choices[0].message.content
            self.assertIn("read_file", text)
            self.assertIn("inbound/", text)
            self.assertNotIn("filler line for the long message", text)
            inbound = Path(os.environ["HERMES_HOME"]) / "cache" / "agy-bridge" / "inbound"
            self.assertEqual(list(inbound.glob("*.txt")), [])
        finally:
            os.environ.pop("FAKE_AGY_ECHO_PROMPT", None)

    def test_stream_shapes(self) -> None:
        client = self._client()
        chunks = client.chat.completions.create(
            model="gemini-3.8-flash-high",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
        )
        self.assertTrue(chunks)
        self.assertEqual(chunks[0].choices[0].delta.role, "assistant")
        self.assertEqual(chunks[-1].choices, [])
        # Occupancy, not the billing sum: fake used = 10 + len("hello").
        self.assertEqual(chunks[-1].usage.prompt_tokens, 10)
        self.assertEqual(chunks[-1].usage.total_tokens, 10 + len("hello"))
        from agy_bridge_plugin.models import context_length_for

        # The fake ACP reports 1,048,576 in usage_update.size, like real agy.
        self.assertEqual(context_length_for("gemini-3.8-flash-high"), 1_048_576)


if __name__ == "__main__":
    unittest.main()

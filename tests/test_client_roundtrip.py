from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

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


#: A 1x1 PNG, the smallest payload the fake accepts as an image block.
TINY_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ"
    "/pLvAAAAAElFTkSuQmCC"
)
DATA_URL = f"data:image/png;base64,{TINY_PNG}"

#: A second inline image, so a test can tell this turn's picture from an older one.
OTHER_DATA_URL = "data:image/png;base64,QUJD"

#: The ACP block the fake receives for ``DATA_URL``.
TINY_BLOCK = {"type": "image", "data": TINY_PNG, "mimeType": "image/png"}


def _image_message(text: str = "what colour", url: str = DATA_URL) -> dict:
    content: list[dict] = []
    if text:
        content.append({"type": "text", "text": text})
    content.append({"type": "image_url", "image_url": {"url": url}})
    return {"role": "user", "content": content}


class InternalHiddenTest(unittest.TestCase):
    """Only bridge-owned names are hidden; Hermes' discovery tools are proxied."""

    def test_host_discovery_tools_are_visible_and_bridge_names_stay_hidden(self) -> None:
        from agy_bridge_plugin.bridge.catalog import Catalog
        from agy_bridge_plugin.client import _INTERNAL_HIDDEN
        from agy_bridge_plugin.config import DEFAULT_DIRECT_TOOLS

        for name in ("tool_search", "tool_describe", "tool_call"):
            self.assertNotIn(name, _INTERNAL_HIDDEN)
        for name in (
            "hermes_tool_search",
            "hermes_tool_info",
            "hermes_tool_call",
            "bridge_poll_result",
            "agy_doctor",
        ):
            self.assertIn(name, _INTERNAL_HIDDEN)

        tools = [
            _tool(name)
            for name in (
                "tool_search",
                "tool_describe",
                "tool_call",
                "hermes_tool_search",
                "bridge_poll_result",
                "render_widget",
            )
        ]
        catalog = Catalog(tools, direct_names=DEFAULT_DIRECT_TOOLS, hidden=_INTERNAL_HIDDEN)
        self.assertEqual(catalog.direct_names, ("render_widget",))
        self.assertEqual(
            catalog.all_names, ("render_widget", "tool_call", "tool_describe", "tool_search")
        )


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
        for name in (
            "HERMES_HOME",
            "AGY_IDLE_TTL",
            "AGY_TELEMETRY",
            "FAKE_AGY_MCP_TOOL",
            "FAKE_AGY_MCP_ARGS_JSON",
            "AGY_BRIDGE_ESCALATE_AFTER",
            "AGY_BRIDGE_POLL_TIMEOUT",
            "FAKE_AGY_MCP_POLL",
            "FAKE_AGY_POLL_MARKER",
            "AGY_STALL_TIMEOUT",
            "FAKE_AGY_DELAY",
            "FAKE_AGY_CHUNKS",
            "FAKE_AGY_TEXT",
            "HERMES_SESSION_KEY",
            "FAKE_AGY_IGNORE_CANCEL",
            "FAKE_AGY_STOP_REASON",
            "FAKE_AGY_NATIVE_OUTPUT",
            "FAKE_AGY_NATIVE_TOOL_IN_PROGRESS",
            "FAKE_AGY_MCP_DELAY",
            "FAKE_AGY_METHOD_LOG",
        ):
            os.environ.pop(name, None)

    def _client(self):
        from agy_bridge_plugin.client import AgyClient

        return AgyClient(command=sys.executable, args=[FAKE], acp_cwd=str(ROOT))

    def _drop_the_warm_session(self) -> None:
        """Close every live child and conversation; the durable record survives.

        The next request therefore resumes a native session the fake has
        forgotten (``FAKE_AGY_NO_SESSION``), which is the failed-load path.
        """
        from agy_bridge_plugin.client import _REGISTRY

        _REGISTRY.close()

    def test_bridge_prompt_requires_polling_a_still_running_call(self) -> None:
        from agy_bridge_plugin.client import _BRIDGE_INSTRUCTIONS

        text = _BRIDGE_INSTRUCTIONS.format(direct="render_widget")
        self.assertIn("STILL RUNNING", text)
        self.assertIn("bridge_poll_result", text)
        self.assertIn("Do not end the turn", text)

    def test_bridge_prompt_proxies_deferred_tools_through_the_pair(self) -> None:
        from agy_bridge_plugin.client import _BRIDGE_INSTRUCTIONS

        text = _BRIDGE_INSTRUCTIONS.format(direct="render_widget")
        self.assertIn('"name": "tool_search"', text)
        self.assertIn('\\"queries\\"', text)
        self.assertIn("tool_describe", text)
        self.assertIn('"calls"', text)
        self.assertIn("no match", text)
        self.assertIn("never request", text)
        self.assertNotIn("Do not call Hermes'", text)

    def test_deferred_host_tool_search_flows_through_the_pair(self) -> None:
        os.environ["FAKE_AGY_MCP_TOOL"] = "hermes_tool_call"
        os.environ["FAKE_AGY_MCP_ARGS_JSON"] = json.dumps(
            {
                "name": "tool_search",
                "arguments_json": json.dumps({"queries": ["notion pages"]}),
            }
        )
        os.environ["FAKE_AGY_ECHO_PROMPT"] = "1"
        try:
            client = self._client()
            tools = [
                _tool("render_widget"),
                _tool("tool_search"),
                _tool("tool_describe"),
                _tool("tool_call"),
            ]
            messages = [{"role": "user", "content": "CALL_TOOL now"}]
            first = client.chat.completions.create(
                model="gemini-3.8-flash-low", messages=messages, tools=tools, stream=False
            )
            self.assertEqual(first.choices[0].finish_reason, "tool_calls")
            call = first.choices[0].message.tool_calls[0]
            self.assertEqual(call.function.name, "tool_search")
            self.assertEqual(json.loads(call.function.arguments), {"queries": ["notion pages"]})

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
                    "name": "tool_search",
                    "content": "connectors__notion__search_pages",
                }
            )
            second = client.chat.completions.create(
                model="gemini-3.8-flash-low", messages=messages, tools=tools, stream=False
            )
            self.assertEqual(second.choices[0].finish_reason, "stop")
            self.assertIn("connectors__notion__search_pages", second.choices[0].message.content)
        finally:
            os.environ.pop("FAKE_AGY_ECHO_PROMPT", None)
            os.environ["FAKE_AGY_MCP_TOOL"] = "render_widget"
            os.environ["FAKE_AGY_MCP_ARGS_JSON"] = json.dumps({"source": 'root = Text("x")'})

    def test_a_slow_tool_gets_a_poll_handshake_and_keeps_one_turn(self) -> None:
        """A >escalate-window tool is polled, not timed out and retried.

        The fake agy calls tools/call, receives STILL RUNNING after the short
        early-ack window, then calls bridge_poll_result exactly as the provider
        prompt tells the model to. The Hermes tool result arrives while that
        poll is blocked; the poll delivers it and the original agy turn ends
        with the result instead of a late AcpClosed turn.
        """
        marker = Path(self.tmp.name) / "poll.marker"
        os.environ["AGY_BRIDGE_ESCALATE_AFTER"] = "0.2"
        os.environ["AGY_BRIDGE_POLL_TIMEOUT"] = "10"
        os.environ["FAKE_AGY_MCP_POLL"] = "1"
        os.environ["FAKE_AGY_POLL_MARKER"] = str(marker)
        client = self._client()
        tools = [_tool("render_widget")]
        messages = [{"role": "user", "content": "CALL_TOOL now"}]

        first = client.chat.completions.create(
            model="gemini-3.8-flash-low", messages=messages, tools=tools, stream=False
        )
        self.assertEqual(first.choices[0].finish_reason, "tool_calls")
        call = first.choices[0].message.tool_calls[0]
        self.assertEqual(call.function.name, "render_widget")

        deadline = time.monotonic() + 10.0
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(marker.exists(), "the fake never received STILL RUNNING and polled")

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
                "content": "the long tool result",
            }
        )
        second = client.chat.completions.create(
            model="gemini-3.8-flash-low", messages=messages, tools=tools, stream=False
        )
        self.assertEqual(second.choices[0].finish_reason, "stop")
        self.assertIn("the long tool result", second.choices[0].message.content)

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

    def test_user_image_reaches_the_acp_prompt(self) -> None:
        os.environ["FAKE_AGY_ECHO_IMAGES"] = "1"
        try:
            client = self._client()
            response = client.chat.completions.create(
                model="gemini-3.8-flash-low",
                messages=[_image_message()],
                stream=False,
            )
            self.assertEqual(response.choices[0].message.content, "images:1")
        finally:
            os.environ.pop("FAKE_AGY_ECHO_IMAGES", None)

    def test_images_ride_as_blocks_before_the_request_text(self) -> None:
        """A fresh session seeds the preamble, then the image, then the question."""
        os.environ["FAKE_AGY_ECHO_BLOCKS"] = "1"
        try:
            client = self._client()
            response = client.chat.completions.create(
                model="gemini-3.8-flash-low",
                messages=[_image_message()],
                stream=False,
            )
            self.assertEqual(response.choices[0].message.content, "blocks:text,image,text")
        finally:
            os.environ.pop("FAKE_AGY_ECHO_BLOCKS", None)

    def test_image_only_turn_sends_no_empty_text_block(self) -> None:
        os.environ["FAKE_AGY_ECHO_BLOCKS"] = "1"
        try:
            client = self._client()
            response = client.chat.completions.create(
                model="gemini-3.8-flash-low",
                messages=[_image_message(text="")],
                stream=False,
            )
            self.assertEqual(response.choices[0].message.content, "blocks:text,image")
        finally:
            os.environ.pop("FAKE_AGY_ECHO_BLOCKS", None)

    def test_later_turns_never_replay_an_earlier_image(self) -> None:
        os.environ["FAKE_AGY_ECHO_IMAGES"] = "1"
        try:
            client = self._client()
            messages = [_image_message()]
            first = client.chat.completions.create(
                model="gemini-3.8-flash-low", messages=messages, stream=False
            )
            self.assertEqual(first.choices[0].message.content, "images:1")
            messages.append({"role": "assistant", "content": "a red pixel"})
            messages.append({"role": "user", "content": "and now?"})
            second = client.chat.completions.create(
                model="gemini-3.8-flash-low", messages=messages, stream=False
            )
            self.assertEqual(second.choices[0].message.content, "images:0")
        finally:
            os.environ.pop("FAKE_AGY_ECHO_IMAGES", None)

    def test_warm_session_keeps_images_before_the_text(self) -> None:
        """Every turn sends its own newest image, first, with no empty text block."""
        os.environ["FAKE_AGY_ECHO_BLOCKS"] = "1"
        try:
            client = self._client()
            messages = [_image_message()]
            first = client.chat.completions.create(
                model="gemini-3.8-flash-low", messages=messages, stream=False
            )
            self.assertEqual(first.choices[0].message.content, "blocks:text,image,text")
            messages.append({"role": "assistant", "content": "a red pixel"})
            messages.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": DATA_URL}}]})
            second = client.chat.completions.create(
                model="gemini-3.8-flash-low", messages=messages, stream=False
            )
            self.assertEqual(second.choices[0].message.content, "blocks:image")
            messages.append({"role": "assistant", "content": "a blue pixel"})
            messages.append(_image_message(text="and this one?"))
            third = client.chat.completions.create(
                model="gemini-3.8-flash-low", messages=messages, stream=False
            )
            self.assertEqual(third.choices[0].message.content, "blocks:image,text")
        finally:
            os.environ.pop("FAKE_AGY_ECHO_BLOCKS", None)

    def test_a_recovery_never_replays_an_answered_image(self) -> None:
        """An assistant tail is recovery: a snapshot is text, and no image rides it."""
        os.environ["FAKE_AGY_ECHO_IMAGES"] = "1"
        try:
            client = self._client()
            response = client.chat.completions.create(
                model="gemini-3.8-flash-low",
                messages=[
                    _image_message(),
                    {"role": "assistant", "content": "an answer Hermes did not keep"},
                ],
                stream=False,
            )
            self.assertEqual(response.choices[0].message.content, "images:0")
        finally:
            os.environ.pop("FAKE_AGY_ECHO_IMAGES", None)

    def test_a_failed_load_sends_only_the_new_turn_image(self) -> None:
        """On the snapshot path the new picture rides exactly once; the old is history."""
        os.environ["FAKE_AGY_ECHO_JSON"] = "1"
        try:
            client = self._client()
            messages = [_image_message()]
            first = client.chat.completions.create(
                model="gemini-3.8-flash-low", messages=messages, stream=False
            )
            first_blocks = json.loads(first.choices[0].message.content)
            self.assertEqual(
                [block["type"] for block in first_blocks], ["text", "image", "text"]
            )
            messages.append({"role": "assistant", "content": "a red pixel"})
            self._drop_the_warm_session()
            os.environ["FAKE_AGY_NO_SESSION"] = "1"
            messages.append(_image_message(text="and this one?", url=OTHER_DATA_URL))
            second = self._client().chat.completions.create(
                model="gemini-3.8-flash-low", messages=messages, stream=False
            )
            blocks = json.loads(second.choices[0].message.content)
            # Preamble, this turn's image, this turn's text, then the snapshot.
            self.assertEqual([block["type"] for block in blocks], ["text", "image", "text", "text"])
            self.assertEqual([block["data"] for block in blocks if block["type"] == "image"], ["QUJD"])
            self.assertTrue(blocks[-1]["text"].startswith("<HISTORY"))
            self.assertIn("what colour", blocks[-1]["text"])
        finally:
            os.environ.pop("FAKE_AGY_ECHO_JSON", None)
            os.environ.pop("FAKE_AGY_NO_SESSION", None)

    def test_a_failed_load_without_snapshot_budget_sends_the_image_alone(self) -> None:
        """An empty render adds no text block: the prompt stays preamble plus image."""
        os.environ["FAKE_AGY_ECHO_BLOCKS"] = "1"
        try:
            client = self._client()
            messages = [_image_message()]
            first = client.chat.completions.create(
                model="gemini-3.8-flash-low", messages=messages, stream=False
            )
            self.assertEqual(first.choices[0].message.content, "blocks:text,image,text")
            messages.append({"role": "assistant", "content": "a red pixel"})
            self._drop_the_warm_session()
            os.environ["FAKE_AGY_NO_SESSION"] = "1"
            os.environ["AGY_MAX_SNAPSHOT_BYTES"] = "0"
            messages.append(_image_message(text="", url=OTHER_DATA_URL))
            second = self._client().chat.completions.create(
                model="gemini-3.8-flash-low", messages=messages, stream=False
            )
            self.assertEqual(second.choices[0].message.content, "blocks:text,image")
        finally:
            for name in ("FAKE_AGY_ECHO_BLOCKS", "FAKE_AGY_NO_SESSION", "AGY_MAX_SNAPSHOT_BYTES"):
                os.environ.pop(name, None)

    def test_an_unusable_image_turn_answers_instead_of_raising(self) -> None:
        """A skipped image leaves nothing to send: reply, and keep the session state."""
        os.environ["FAKE_AGY_ECHO_IMAGES"] = "1"
        references = {
            "remote url": "https://example.com/pixel.png",
            "broken file": "/definitely/not/here/pixel.png",
            "unreadable file": "/tmp",
            "signature only": "file://[bad/pixel.png",
            "path with a nul": "file:///tmp/pixel%00.png",
        }
        try:
            for label, reference in references.items():
                with self.subTest(label):
                    client = self._client()
                    messages = [
                        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": reference}}]}
                    ]
                    response = client.chat.completions.create(
                        model="gemini-3.8-flash-low", messages=messages, stream=False
                    )
                    self.assertEqual(response.choices[0].finish_reason, "stop")
                    text = response.choices[0].message.content
                    self.assertIn("image", text)
                    self.assertIn("Nothing was sent", text)
                    self.assertNotIn("images:", text)  # the fake was never prompted
                    # Nothing was consumed: the next real turn still seeds the preamble.
                    messages.append(_image_message(text="how about now?"))
                    follow = client.chat.completions.create(
                        model="gemini-3.8-flash-low", messages=messages, stream=False
                    )
                    self.assertEqual(follow.choices[0].message.content, "images:1")
        finally:
            os.environ.pop("FAKE_AGY_ECHO_IMAGES", None)

    def test_two_image_only_openings_do_not_share_a_native_session(self) -> None:
        """With no Hermes session id, the opening picture names the conversation.

        The second request is a new conversation, so it seeds the preamble again.
        A shared native session would answer the second picture with the first one
        still in context, and send no preamble.
        """
        from unittest import mock

        os.environ["FAKE_AGY_ECHO_BLOCKS"] = "1"
        with mock.patch.dict(os.environ):
            for name in ("HERMES_SESSION_ID", "HERMES_SESSION_KEY"):
                os.environ.pop(name, None)
            try:
                client = self._client()
                messages = [_image_message(text="", url=DATA_URL)]
                first = client.chat.completions.create(
                    model="gemini-3.8-flash-low", messages=messages, stream=False
                )
                self.assertEqual(first.choices[0].message.content, "blocks:text,image")
                second = client.chat.completions.create(
                    model="gemini-3.8-flash-low",
                    messages=[_image_message(text="", url=OTHER_DATA_URL)],
                    stream=False,
                )
                self.assertEqual(second.choices[0].message.content, "blocks:text,image")
            finally:
                os.environ.pop("FAKE_AGY_ECHO_BLOCKS", None)

    def test_a_spilled_prompt_keeps_its_image_block(self) -> None:
        """The oversized text becomes a file handoff; the image stays an image block."""
        os.environ["FAKE_AGY_ECHO_JSON"] = "1"
        try:
            client = self._client()
            big = "look at this, plus " + ("filler line for the long message\n" * 9000)
            self.assertGreater(len(big.encode()), 180_000)
            response = client.chat.completions.create(
                model="gemini-3.8-flash-low",
                messages=[_image_message(text=big)],
                stream=False,
            )
            blocks = json.loads(response.choices[0].message.content)
            self.assertEqual([block["type"] for block in blocks], ["text", "image", "text"])
            self.assertEqual(blocks[1], TINY_BLOCK)
            spilled = blocks[2]["text"]
            self.assertIn("read_file", spilled)
            self.assertIn("inbound/", spilled)
            self.assertNotIn("filler line for the long message", spilled)
            inbound = Path(os.environ["HERMES_HOME"]) / "cache" / "agy-bridge" / "inbound"
            self.assertEqual(list(inbound.glob("*.txt")), [])
        finally:
            os.environ.pop("FAKE_AGY_ECHO_JSON", None)

    def test_fresh_occupancy_anchors_context_without_rewriting_billing(self) -> None:
        """A 1234 occupancy anchors context; raw 10/20 billing stays intact."""
        os.environ["FAKE_AGY_USAGE_USED"] = "1234"
        os.environ["FAKE_AGY_TEXT"] = "x" * 20
        try:
            client = self._client()
            response = client.chat.completions.create(
                model="gemini-3.8-flash-high",
                messages=[{"role": "user", "content": "hello"}],
                stream=False,
            )
        finally:
            os.environ.pop("FAKE_AGY_USAGE_USED", None)
            os.environ.pop("FAKE_AGY_TEXT", None)

        usage = response.usage
        self.assertEqual(usage.prompt_tokens, 10)
        self.assertEqual(usage.completion_tokens, 20)
        self.assertEqual(usage.total_tokens, 30)
        self.assertEqual(usage.initial_prompt_tokens, 1214)
        self.assertEqual(usage.initial_cached_tokens, 0)

    def test_cancel_mid_turn_raises_and_next_model_turn_succeeds(self) -> None:
        from agy_bridge_plugin.acp.transport import AcpTimeout
        from agy_bridge_plugin.client import _REGISTRY

        os.environ["HERMES_SESSION_KEY"] = "cancel-switch-session"
        os.environ["FAKE_AGY_TEXT"] = "x" * 200
        os.environ["FAKE_AGY_CHUNKS"] = "20"
        os.environ["FAKE_AGY_DELAY"] = "0.2"
        try:
            client = self._client()
            result: dict = {}

            def run_slow() -> None:
                try:
                    result["response"] = client.chat.completions.create(
                        model="gemini-4-neon",
                        reasoning_effort="high",
                        messages=[{"role": "user", "content": "slow turn"}],
                        stream=False,
                    )
                except BaseException as exc:  # noqa: BLE001 - asserted below
                    result["error"] = exc

            thread = threading.Thread(target=run_slow, daemon=True)
            thread.start()
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                conversations = _REGISTRY.snapshot()
                if conversations and conversations[0].prompt is not None:
                    break
                time.sleep(0.02)
            old = _REGISTRY.snapshot()
            self.assertTrue(old, "slow turn never started")
            client.cancel()
            thread.join(timeout=10.0)
            self.assertFalse(thread.is_alive())
            self.assertNotIn("response", result)
            self.assertIsInstance(result.get("error"), AcpTimeout)

            for name in ("FAKE_AGY_DELAY", "FAKE_AGY_CHUNKS", "FAKE_AGY_TEXT"):
                os.environ.pop(name, None)
            switched = client.chat.completions.create(
                model="gemini-3.8-flash",
                reasoning_effort="high",
                messages=[{"role": "user", "content": "after cancel"}],
                stream=False,
            )
            self.assertEqual(switched.choices[0].finish_reason, "stop")
            self.assertTrue(switched.choices[0].message.content)
            replacement = _REGISTRY.snapshot()
            self.assertEqual(len(replacement), 1)
            self.assertIsNot(replacement[0], old[0])
            self.assertEqual(replacement[0].current_model, "gemini-3.8-flash-high")
            self.assertEqual(replacement[0].current_level, "high")
            replacement[0].session.set_config("mode", "default")
            self.assertEqual(
                (
                    replacement[0].session.config_value("model"),
                    replacement[0].session.config_value("thought_level"),
                ),
                ("gemini-3.8-flash", "high"),
            )
        finally:
            for name in ("FAKE_AGY_DELAY", "FAKE_AGY_CHUNKS", "FAKE_AGY_TEXT", "HERMES_SESSION_KEY"):
                os.environ.pop(name, None)

    def test_cancel_does_not_wait_for_an_unresponsive_prompt(self) -> None:
        from agy_bridge_plugin.acp.transport import AcpTimeout
        from agy_bridge_plugin.client import _REGISTRY

        os.environ["FAKE_AGY_IGNORE_CANCEL"] = "1"
        os.environ["FAKE_AGY_TEXT"] = "z" * 200
        os.environ["FAKE_AGY_CHUNKS"] = "20"
        os.environ["FAKE_AGY_DELAY"] = "2.0"
        try:
            client = self._client()
            result: dict = {}

            def run_slow() -> None:
                try:
                    result["response"] = client.chat.completions.create(
                        model="gemini-4-neon",
                        messages=[{"role": "user", "content": "unresponsive turn"}],
                        stream=False,
                    )
                except BaseException as exc:  # noqa: BLE001 - asserted below
                    result["error"] = exc

            thread = threading.Thread(target=run_slow, daemon=True)
            thread.start()
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                conversations = _REGISTRY.snapshot()
                if conversations and conversations[0].prompt is not None:
                    break
                time.sleep(0.02)
            self.assertTrue(_REGISTRY.snapshot())
            started = time.monotonic()
            client.cancel()
            thread.join(timeout=5.0)
            elapsed = time.monotonic() - started
            self.assertFalse(thread.is_alive())
            self.assertIsInstance(result.get("error"), AcpTimeout)
            self.assertLess(elapsed, 1.5, f"cancel waited {elapsed:.2f}s for the upstream")
        finally:
            for name in ("FAKE_AGY_IGNORE_CANCEL", "FAKE_AGY_TEXT", "FAKE_AGY_CHUNKS", "FAKE_AGY_DELAY"):
                os.environ.pop(name, None)

    def test_cancel_then_immediate_same_key_model_switch_succeeds(self) -> None:
        from agy_bridge_plugin.acp.transport import AcpTimeout
        from agy_bridge_plugin.client import _REGISTRY

        os.environ["HERMES_SESSION_KEY"] = "same-key-switch"
        os.environ["FAKE_AGY_TEXT"] = "s" * 200
        os.environ["FAKE_AGY_CHUNKS"] = "20"
        os.environ["FAKE_AGY_DELAY"] = "0.2"
        os.environ["FAKE_AGY_IGNORE_CANCEL"] = "1"
        try:
            client = self._client()
            first: dict = {}

            def slow_first() -> None:
                try:
                    first["response"] = client.chat.completions.create(
                        model="gemini-4-neon",
                        messages=[{"role": "user", "content": "first slow"}],
                        stream=False,
                    )
                except BaseException as exc:  # noqa: BLE001 - asserted below
                    first["error"] = exc

            thread = threading.Thread(target=slow_first, daemon=True)
            thread.start()
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                conversations = _REGISTRY.snapshot()
                if conversations and conversations[0].prompt is not None:
                    break
                time.sleep(0.02)
            self.assertTrue(_REGISTRY.snapshot())
            client.cancel()
            # Start the replacement immediately, without joining the cancelled
            # worker first, and make the new child fast.
            for name in (
                "FAKE_AGY_TEXT",
                "FAKE_AGY_CHUNKS",
                "FAKE_AGY_DELAY",
                "FAKE_AGY_IGNORE_CANCEL",
            ):
                os.environ.pop(name, None)
            second = client.chat.completions.create(
                model="gemini-3.8-flash",
                reasoning_effort="high",
                messages=[{"role": "user", "content": "replacement immediately"}],
                stream=False,
            )
            thread.join(timeout=10.0)
            self.assertFalse(thread.is_alive())
            self.assertIsInstance(first.get("error"), AcpTimeout)
            self.assertEqual(second.choices[0].finish_reason, "stop")
            self.assertTrue(second.choices[0].message.content)
        finally:
            for name in (
                "HERMES_SESSION_KEY",
                "FAKE_AGY_TEXT",
                "FAKE_AGY_CHUNKS",
                "FAKE_AGY_DELAY",
                "FAKE_AGY_IGNORE_CANCEL",
            ):
                os.environ.pop(name, None)

    def test_server_cancelled_result_raises_instead_of_returning_fallback(self) -> None:
        from agy_bridge_plugin.acp.transport import AcpTimeout

        os.environ["FAKE_AGY_TEXT"] = ""
        os.environ["FAKE_AGY_STOP_REASON"] = "cancelled"
        os.environ["FAKE_AGY_NATIVE_OUTPUT"] = "Command exited with code 0."
        try:
            client = self._client()
            with self.assertRaises(AcpTimeout) as caught:
                client.chat.completions.create(
                    model="gemini-4-neon",
                    messages=[{"role": "user", "content": "server cancelled"}],
                    stream=False,
                )
            self.assertIn("cancelled", str(caught.exception))
        finally:
            for name in ("FAKE_AGY_TEXT", "FAKE_AGY_STOP_REASON", "FAKE_AGY_NATIVE_OUTPUT"):
                os.environ.pop(name, None)

    def test_native_tool_spanning_a_bridge_continuation_is_not_stalled(self) -> None:
        from agy_bridge_plugin.client import _REGISTRY

        os.environ["AGY_STALL_TIMEOUT"] = "0.2"
        os.environ["FAKE_AGY_NATIVE_TOOL_IN_PROGRESS"] = "1"
        os.environ["FAKE_AGY_MCP_DELAY"] = "0.4"
        try:
            client = self._client()
            tools = [_tool("render_widget")]
            messages = [{"role": "user", "content": "CALL_TOOL now"}]
            first = client.chat.completions.create(
                model="gemini-4-neon", messages=messages, tools=tools, stream=False
            )
            self.assertEqual(first.choices[0].finish_reason, "tool_calls")
            call = first.choices[0].message.tool_calls[0]
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                            },
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.function.name,
                    "content": "tool finished",
                }
            )
            second = client.chat.completions.create(
                model="gemini-4-neon", messages=messages, tools=tools, stream=False
            )
            self.assertEqual(second.choices[0].finish_reason, "stop")
            self.assertEqual(second.choices[0].message.content, "tool finished")
            self.assertTrue(_REGISTRY.snapshot())
        finally:
            for name in (
                "AGY_STALL_TIMEOUT",
                "FAKE_AGY_NATIVE_TOOL_IN_PROGRESS",
                "FAKE_AGY_MCP_DELAY",
            ):
                os.environ.pop(name, None)

    def test_cancel_after_parked_tool_call_retires_and_replaces_cleanly(self) -> None:
        from agy_bridge_plugin.client import _REGISTRY

        os.environ["HERMES_SESSION_KEY"] = "parked-cancel-switch"
        try:
            client = self._client()
            tools = [_tool("render_widget")]
            messages = [{"role": "user", "content": "CALL_TOOL now"}]
            first = client.chat.completions.create(
                model="gemini-4-neon", messages=messages, tools=tools, stream=False
            )
            self.assertEqual(first.choices[0].finish_reason, "tool_calls")
            old = _REGISTRY.snapshot()
            self.assertTrue(old)
            client.cancel()
            self.assertTrue(old[0].retired)

            replacement = client.chat.completions.create(
                model="gemini-3.8-flash",
                reasoning_effort="high",
                messages=[{"role": "user", "content": "fresh after parked cancel"}],
                stream=False,
            )
            self.assertEqual(replacement.choices[0].finish_reason, "stop")
            text = replacement.choices[0].message.content or ""
            self.assertEqual(text, "hello")
            self.assertNotIn("BRIDGE CLOSED", text)
            current = _REGISTRY.snapshot()
            self.assertEqual(len(current), 1)
            self.assertIsNot(current[0], old[0])
        finally:
            os.environ.pop("HERMES_SESSION_KEY", None)

    def test_ephemeral_dispatches_do_not_retain_key_locks(self) -> None:
        from agy_bridge_plugin.client import _REGISTRY

        client = self._client()
        for index in range(5):
            key = f"aux:test:{index}:nonce"
            conversation = client._conversation(
                [{"role": "user", "content": f"aux {index}"}], ephemeral_key=key
            )
            self.assertIsNotNone(conversation)
            _REGISTRY.evict(key)
        self.assertEqual(len([key for key in _REGISTRY._key_locks if key.startswith("aux:")]), 0)

    def test_cancel_during_resume_prevents_prompt_submission(self) -> None:
        from pathlib import Path

        from agy_bridge_plugin.acp.session import AcpSession
        from agy_bridge_plugin.acp.transport import AcpTimeout

        methods = Path(self.tmp.name) / "methods.log"
        os.environ["HERMES_SESSION_KEY"] = "cancel-during-resume"
        os.environ["FAKE_AGY_METHOD_LOG"] = str(methods)
        try:
            client = self._client()
            first = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "seed session"}],
                stream=False,
            )
            self.assertEqual(first.choices[0].finish_reason, "stop")
            self._drop_the_warm_session()
            methods.write_text("", encoding="utf-8")

            entered = threading.Event()
            release = threading.Event()
            result: dict = {}
            real_load = AcpSession.load

            def blocking_load(cls, *args, **kwargs):
                entered.set()
                self.assertTrue(release.wait(5.0))
                return real_load(*args, **kwargs)

            def run_resumed() -> None:
                try:
                    result["response"] = client.chat.completions.create(
                        model="gemini-3.8-flash",
                        reasoning_effort="high",
                        messages=[{"role": "user", "content": "resume now"}],
                        stream=False,
                    )
                except BaseException as exc:  # noqa: BLE001 - asserted below
                    result["error"] = exc

            with mock.patch.object(AcpSession, "load", classmethod(blocking_load)):
                thread = threading.Thread(target=run_resumed, daemon=True)
                thread.start()
                self.assertTrue(entered.wait(5.0))
                client.cancel()
                release.set()
                thread.join(timeout=10.0)
            self.assertFalse(thread.is_alive())
            self.assertNotIn("response", result)
            self.assertIsInstance(result.get("error"), AcpTimeout)
            calls = methods.read_text(encoding="utf-8").splitlines()
            self.assertIn("session/load", calls)
            self.assertNotIn("session/prompt", calls)
        finally:
            for name in ("HERMES_SESSION_KEY", "FAKE_AGY_METHOD_LOG"):
                os.environ.pop(name, None)

    def test_cancel_during_acquisition_aborts_before_dispatch(self) -> None:
        from agy_bridge_plugin.acp.transport import AcpTimeout

        os.environ["HERMES_SESSION_KEY"] = "cancel-during-acquisition"
        try:
            client = self._client()
            entered = threading.Event()
            release = threading.Event()
            real_conversation = client._conversation
            result: dict = {}

            def blocking_conversation(messages, *, ephemeral_key=""):
                entered.set()
                self.assertTrue(release.wait(5.0))
                return real_conversation(messages, ephemeral_key=ephemeral_key)

            def run_request() -> None:
                try:
                    result["response"] = client.chat.completions.create(
                        model="gemini-4-neon",
                        messages=[{"role": "user", "content": "acquisition wait"}],
                        stream=False,
                    )
                except BaseException as exc:  # noqa: BLE001 - asserted below
                    result["error"] = exc

            with mock.patch.object(client, "_conversation", side_effect=blocking_conversation):
                thread = threading.Thread(target=run_request, daemon=True)
                thread.start()
                self.assertTrue(entered.wait(5.0))
                client.cancel()
                release.set()
                thread.join(timeout=10.0)
            self.assertFalse(thread.is_alive())
            self.assertNotIn("response", result)
            self.assertIsInstance(result.get("error"), AcpTimeout)
        finally:
            os.environ.pop("HERMES_SESSION_KEY", None)

    def test_cancelled_stale_acquisition_does_not_cancel_newer_same_key_request(self) -> None:
        from agy_bridge_plugin.acp.transport import AcpTimeout

        os.environ["HERMES_SESSION_KEY"] = "stale-acquisition-replacement"
        try:
            client = self._client()
            entered = threading.Event()
            release = threading.Event()
            real_conversation = client._conversation
            first: dict = {}
            second: dict = {}
            blocking_enabled = {"on": True}

            def blocking_conversation(messages, *, ephemeral_key=""):
                if blocking_enabled["on"]:
                    blocking_enabled["on"] = False
                    entered.set()
                    self.assertTrue(release.wait(5.0))
                return real_conversation(messages, ephemeral_key=ephemeral_key)

            def run_first() -> None:
                try:
                    first["response"] = client.chat.completions.create(
                        model="gemini-4-neon",
                        messages=[{"role": "user", "content": "stale acquisition"}],
                        stream=False,
                    )
                except BaseException as exc:  # noqa: BLE001 - asserted below
                    first["error"] = exc

            def run_second() -> None:
                try:
                    second["response"] = client.chat.completions.create(
                        model="gemini-3.8-flash",
                        reasoning_effort="high",
                        messages=[{"role": "user", "content": "newer replacement"}],
                        stream=False,
                    )
                except BaseException as exc:  # noqa: BLE001 - asserted below
                    second["error"] = exc

            with mock.patch.object(client, "_conversation", side_effect=blocking_conversation):
                thread_a = threading.Thread(target=run_first, daemon=True)
                thread_a.start()
                self.assertTrue(entered.wait(5.0))
                client.cancel()
                os.environ["FAKE_AGY_TEXT"] = "slow replacement"
                os.environ["FAKE_AGY_CHUNKS"] = "2"
                os.environ["FAKE_AGY_DELAY"] = "0.4"
                thread_b = threading.Thread(target=run_second, daemon=True)
                thread_b.start()
                deadline = time.monotonic() + 10.0
                active_b = None
                while time.monotonic() < deadline:
                    for conversation in self._registry_conversations():
                        if conversation.prompt is not None and not conversation.retired:
                            active_b = conversation
                            break
                    if active_b is not None:
                        break
                    time.sleep(0.02)
                self.assertIsNotNone(active_b, "replacement prompt did not start")
                release.set()
                thread_a.join(timeout=10.0)
                self.assertFalse(thread_a.is_alive())
                # A's stale completion must not retire or cancel B's live turn.
                self.assertFalse(active_b.retired)
                try:
                    thread_b.join(timeout=10.0)
                finally:
                    for name in ("FAKE_AGY_TEXT", "FAKE_AGY_CHUNKS", "FAKE_AGY_DELAY"):
                        os.environ.pop(name, None)
                self.assertFalse(thread_b.is_alive())
            self.assertFalse(thread_a.is_alive())
            self.assertFalse(thread_b.is_alive())
            self.assertNotIn("response", first)
            self.assertIsInstance(first.get("error"), AcpTimeout)
            self.assertNotIn("error", second)
            self.assertEqual(second["response"].choices[0].finish_reason, "stop")
        finally:
            os.environ.pop("HERMES_SESSION_KEY", None)

    def test_queued_same_key_request_is_cancelled_with_the_active_turn(self) -> None:
        from agy_bridge_plugin.acp.transport import AcpTimeout

        os.environ["HERMES_SESSION_KEY"] = "queued-cancel-same-key"
        os.environ["FAKE_AGY_TEXT"] = "q" * 200
        os.environ["FAKE_AGY_CHUNKS"] = "20"
        os.environ["FAKE_AGY_DELAY"] = "0.2"
        try:
            client = self._client()
            first: dict = {}
            second: dict = {}

            def run_first() -> None:
                try:
                    first["response"] = client.chat.completions.create(
                        model="gemini-4-neon",
                        messages=[{"role": "user", "content": "active first"}],
                        stream=False,
                    )
                except BaseException as exc:  # noqa: BLE001 - asserted below
                    first["error"] = exc

            def run_second() -> None:
                try:
                    second["response"] = client.chat.completions.create(
                        model="gemini-3.8-flash",
                        messages=[{"role": "user", "content": "queued second"}],
                        stream=False,
                    )
                except BaseException as exc:  # noqa: BLE001 - asserted below
                    second["error"] = exc

            thread_a = threading.Thread(target=run_first, daemon=True)
            thread_a.start()
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                conversations = self._registry_conversations()
                if conversations and conversations[0].prompt is not None:
                    break
                time.sleep(0.02)
            thread_b = threading.Thread(target=run_second, daemon=True)
            thread_b.start()
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                with client._inflight_lock:
                    if sum(client._inflight.values()) >= 2:
                        break
                time.sleep(0.02)
            with client._inflight_lock:
                self.assertGreaterEqual(sum(client._inflight.values()), 2)
            client.cancel()
            for thread in (thread_a, thread_b):
                thread.join(timeout=10.0)
                self.assertFalse(thread.is_alive())
            self.assertNotIn("response", first)
            self.assertNotIn("response", second)
            self.assertIsInstance(first.get("error"), AcpTimeout)
            self.assertIsInstance(second.get("error"), AcpTimeout)
        finally:
            for name in (
                "HERMES_SESSION_KEY",
                "FAKE_AGY_TEXT",
                "FAKE_AGY_CHUNKS",
                "FAKE_AGY_DELAY",
            ):
                os.environ.pop(name, None)

    def _registry_conversations(self):
        from agy_bridge_plugin.client import _REGISTRY

        return _REGISTRY.snapshot()

    def test_stall_watchdog_aborts_a_silent_turn(self) -> None:
        from agy_bridge_plugin.acp.transport import AcpTimeout

        os.environ["AGY_STALL_TIMEOUT"] = "0.2"
        os.environ["FAKE_AGY_TEXT"] = "y" * 200
        os.environ["FAKE_AGY_CHUNKS"] = "2"
        os.environ["FAKE_AGY_DELAY"] = "1.0"
        try:
            client = self._client()
            with self.assertRaises(AcpTimeout) as caught:
                client.chat.completions.create(
                    model="gemini-4-neon",
                    messages=[{"role": "user", "content": "silent turn"}],
                    stream=False,
                )
            self.assertIn("stalled", str(caught.exception))
        finally:
            for name in ("AGY_STALL_TIMEOUT", "FAKE_AGY_TEXT", "FAKE_AGY_CHUNKS", "FAKE_AGY_DELAY"):
                os.environ.pop(name, None)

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
        # Raw billing stays, occupancy anchors context.
        self.assertEqual(chunks[-1].usage.prompt_tokens, 10)
        self.assertEqual(chunks[-1].usage.total_tokens, 10 + len("hello"))
        self.assertEqual(
            chunks[-1].usage.initial_prompt_tokens,
            chunks[-1].usage.prompt_tokens,
        )
        from agy_bridge_plugin.models import context_length_for

        # The fake ACP reports 1,048,576 in usage_update.size, like real agy.
        self.assertEqual(context_length_for("gemini-3.8-flash-high"), 1_048_576)


if __name__ == "__main__":
    unittest.main()

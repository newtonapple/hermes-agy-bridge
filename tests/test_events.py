"""Classification of raw ACP ``session/update`` frames into typed events."""

from __future__ import annotations

import unittest

from agy_bridge_plugin.acp.events import EVENT_KINDS, AcpEvent, NativeTool, classify_update


def frame(update: dict) -> dict:
    """The notification envelope agy actually sends."""
    return {"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "s-1", "update": update}}


class TextEventsTest(unittest.TestCase):
    def test_agent_message_chunk_is_text(self) -> None:
        event = classify_update(
            {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "hello"}}
        )
        self.assertEqual(event.kind, "text")
        self.assertEqual(event.text, "hello")
        self.assertIsNone(event.native)
        self.assertEqual(event.raw["sessionUpdate"], "agent_message_chunk")

    def test_agent_thought_chunk_is_thought(self) -> None:
        event = classify_update(
            {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "thinking…"}}
        )
        self.assertEqual(event.kind, "thought")
        self.assertEqual(event.text, "thinking…")

    def test_text_keeps_directive_and_media_lines_verbatim(self) -> None:
        raw = "::preview{path=/tmp/a.html}\nMEDIA:/tmp/a.html"
        event = classify_update({"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": raw}})
        self.assertEqual(event.text, raw)

    def test_text_chunk_without_content_is_empty_text(self) -> None:
        event = classify_update({"sessionUpdate": "agent_message_chunk"})
        self.assertEqual(event.kind, "text")
        self.assertEqual(event.text, "")


class NativeToolEventsTest(unittest.TestCase):
    def test_tool_call(self) -> None:
        event = classify_update(
            {
                "sessionUpdate": "tool_call",
                "toolCallId": "call_x",
                "name": "read_file",
                "status": "pending",
                "title": "Read config.py",
                "args": {"path": "config.py"},
                "rawInput": {"path": "config.py"},
                "kind": "execute",
            }
        )
        self.assertEqual(event.kind, "native_tool")
        self.assertEqual(
            event.native,
            NativeTool(
                tool_call_id="call_x",
                name="read_file",
                status="pending",
                title="Read config.py",
                arguments={"path": "config.py"},
                output="",
            ),
        )
        # The raw frame is kept for telemetry, including the ACP ``kind``.
        self.assertEqual(event.raw["kind"], "execute")

    def test_tool_call_falls_back_to_raw_input(self) -> None:
        event = classify_update(
            {"sessionUpdate": "tool_call", "toolCallId": "call_r", "name": "grep_search", "rawInput": {"q": "x"}}
        )
        assert event.native is not None
        self.assertEqual(event.native.arguments, {"q": "x"})
        self.assertEqual(event.native.status, "pending")

    def test_empty_args_does_not_shadow_raw_input(self) -> None:
        """``"args": {}`` means "not filled in", so ``rawInput``/``input`` win."""
        event = classify_update(
            {
                "sessionUpdate": "tool_call",
                "toolCallId": "call_e",
                "name": "read_file",
                "args": {},
                "rawInput": {"path": "config.py"},
            }
        )
        assert event.native is not None
        self.assertEqual(event.native.arguments, {"path": "config.py"})
        by_input = classify_update(
            {"sessionUpdate": "tool_call", "toolCallId": "call_i", "name": "read_file", "args": {}, "input": {"path": "a.py"}}
        )
        assert by_input.native is not None
        self.assertEqual(by_input.native.arguments, {"path": "a.py"})
        # Nothing populated anywhere stays an empty dict.
        empty = classify_update({"sessionUpdate": "tool_call", "args": {}, "rawInput": {}})
        assert empty.native is not None
        self.assertEqual(empty.native.arguments, {})

    def test_tool_call_update_with_output(self) -> None:
        event = classify_update(
            {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "call_x",
                "name": "read_file",
                "status": "completed",
                "content": [{"type": "content", "content": {"type": "text", "text": "chunk one"}}],
                "output": "file body",
            }
        )
        self.assertEqual(event.kind, "native_tool")
        assert event.native is not None
        self.assertEqual(event.native.tool_call_id, "call_x")
        self.assertEqual(event.native.status, "completed")
        self.assertEqual(event.native.output, "file body")
        self.assertEqual(event.native.title, "")

    def test_tool_call_update_output_falls_back_to_content_blocks(self) -> None:
        event = classify_update(
            {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "call_y",
                "name": "run_command",
                "status": "failed",
                "content": [
                    {"type": "content", "content": {"type": "text", "text": "line 1"}},
                    {"type": "content", "content": {"type": "text", "text": "line 2"}},
                    {"type": "diff", "path": "a.py"},
                ],
            }
        )
        assert event.native is not None
        self.assertEqual(event.native.output, "line 1\nline 2")
        self.assertEqual(event.native.status, "failed")

    def test_tool_call_missing_fields_are_defaults(self) -> None:
        event = classify_update({"sessionUpdate": "tool_call"})
        assert event.native is not None
        self.assertEqual(
            event.native,
            NativeTool(tool_call_id="", name="", status="pending", title="", arguments={}, output=""),
        )

    def test_tool_call_non_dict_arguments_are_dropped(self) -> None:
        event = classify_update({"sessionUpdate": "tool_call", "toolCallId": 7, "name": "x", "args": "nope"})
        assert event.native is not None
        self.assertEqual(event.native.arguments, {})
        self.assertEqual(event.native.tool_call_id, "7")

    def test_status_spelling_is_folded_and_unknown_status_is_kept(self) -> None:
        def status_of(status: object) -> str:
            event = classify_update({"sessionUpdate": "tool_call_update", "toolCallId": "c", "status": status})
            assert event.native is not None
            return event.native.status

        self.assertEqual(status_of("in-progress"), "in_progress")
        self.assertEqual(status_of("COMPLETED"), "completed")
        self.assertEqual(status_of("waiting_on_user"), "waiting_on_user")
        self.assertEqual(status_of(None), "pending")


class StructuredEventsTest(unittest.TestCase):
    def test_usage_update(self) -> None:
        event = classify_update({"sessionUpdate": "usage_update", "used": 123, "size": 1000})
        self.assertEqual(event.kind, "usage")
        self.assertEqual(event.usage, {"used": 123, "size": 1000})

    def test_config_option_update(self) -> None:
        options = [{"id": "model", "currentValue": "gemini-4-neon"}]
        event = classify_update({"sessionUpdate": "config_option_update", "configOptions": options})
        self.assertEqual(event.kind, "config")
        self.assertEqual(event.raw["configOptions"], options)

    def test_current_mode_update(self) -> None:
        event = classify_update({"sessionUpdate": "current_mode_update", "currentModeId": "auto"})
        self.assertEqual(event.kind, "mode")
        self.assertEqual(event.raw["currentModeId"], "auto")

    def test_plan(self) -> None:
        entries = [{"content": "step 1", "status": "pending"}]
        event = classify_update({"sessionUpdate": "plan", "entries": entries})
        self.assertEqual(event.kind, "plan")
        self.assertEqual(event.raw["entries"], entries)

    def test_available_commands_update(self) -> None:
        commands = [{"name": "/review", "description": "review the diff"}]
        event = classify_update({"sessionUpdate": "available_commands_update", "availableCommands": commands})
        self.assertEqual(event.kind, "commands")
        self.assertEqual(event.raw["availableCommands"], commands)

    def test_user_message_chunk_is_not_model_output(self) -> None:
        event = classify_update(
            {"sessionUpdate": "user_message_chunk", "content": {"type": "text", "text": "hi"}}
        )
        self.assertEqual(event.kind, "unknown")
        self.assertEqual(event.text, "")
        self.assertEqual(event.raw["sessionUpdate"], "user_message_chunk")

    def test_session_info_update_is_unknown(self) -> None:
        event = classify_update({"sessionUpdate": "session_info_update", "title": "new title"})
        self.assertEqual(event.kind, "unknown")
        self.assertEqual(event.raw["title"], "new title")


class KindContractTest(unittest.TestCase):
    def test_every_documented_kind_is_produced(self) -> None:
        frames = [
            {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "t"}},
            {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "t"}},
            {"sessionUpdate": "tool_call", "toolCallId": "c", "name": "read_file"},
            {"sessionUpdate": "usage_update", "used": 1, "size": 2},
            {"sessionUpdate": "config_option_update", "configOptions": []},
            {"sessionUpdate": "current_mode_update", "currentModeId": "auto"},
            {"sessionUpdate": "plan", "entries": []},
            {"sessionUpdate": "available_commands_update", "availableCommands": []},
            {"sessionUpdate": "something_new_in_agy"},
        ]
        produced = {classify_update(update).kind for update in frames}
        self.assertEqual(produced, set(EVENT_KINDS))


class RobustnessTest(unittest.TestCase):
    def test_frames_without_a_usable_discriminator_are_unknown(self) -> None:
        for update in (
            {},
            {"sessionUpdate": None},
            {"sessionUpdate": 5},
            {"sessionUpdate": ""},
            {"sessionUpdate": "   "},
            {"sessionUpdate": "no_such_update"},
            {"update": "nested by mistake"},
            None,
            [],
            "text",
            7,
            True,
        ):
            with self.subTest(update=update):
                event = classify_update(update)  # type: ignore[arg-type]
                self.assertIsInstance(event, AcpEvent)
                self.assertEqual(event.kind, "unknown")
                self.assertIsInstance(event.raw, dict)

    def test_malformed_payloads_never_raise(self) -> None:
        """A recognised discriminator with a junk body still classifies."""
        cases = [
            ({"sessionUpdate": "tool_call", "toolCallId": None, "name": 3, "args": [1, 2]}, "native_tool"),
            ({"sessionUpdate": "tool_call_update", "output": {"type": "text"}}, "native_tool"),
            ({"sessionUpdate": "agent_message_chunk", "content": "plain string"}, "text"),
            ({"sessionUpdate": "agent_message_chunk", "content": [{"type": "text", "text": None}]}, "text"),
            ({"sessionUpdate": "agent_thought_chunk", "content": 12}, "thought"),
            ({"sessionUpdate": "usage_update", "used": "many"}, "usage"),
            ({"sessionUpdate": "plan"}, "plan"),
        ]
        for update, kind in cases:
            with self.subTest(update=update):
                event = classify_update(update)
                self.assertEqual(event.kind, kind)
                self.assertEqual(event.raw, update)

    def test_events_are_frozen(self) -> None:
        event = classify_update({"sessionUpdate": "plan", "entries": []})
        with self.assertRaises(Exception):
            event.kind = "text"  # type: ignore[misc]

    def test_full_notification_envelope_classifies(self) -> None:
        """The documented input is the ``params.update`` dict of the envelope."""
        notification = frame({"sessionUpdate": "tool_call", "toolCallId": "c", "name": "read_file"})
        event = classify_update(notification["params"]["update"])
        self.assertEqual(event.kind, "native_tool")
        assert event.native is not None
        self.assertEqual(event.native.name, "read_file")


if __name__ == "__main__":
    unittest.main()

"""Native tool policy: four modes, permission frames, and session safety."""

from __future__ import annotations

import os
import sys
import threading
import unittest

from . import ROOT

FAKE = str(ROOT / "tests" / "fake_agy.py")

from agy_bridge_plugin.acp.events import classify_update  # noqa: E402
from agy_bridge_plugin.bridge.native_policy import NativePolicy  # noqa: E402

OPTIONS = [
    {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
    {"optionId": "deny", "name": "Deny", "kind": "reject_once"},
]


def perm_params(name: str, options: list[dict] | None = None) -> dict:
    return {
        "sessionId": "sess-1",
        "toolCall": {
            "sessionUpdate": "tool_call",
            "toolCallId": "call_1",
            "name": name,
            "status": "pending",
            "args": {"command": "rm -rf /"},
        },
        "options": OPTIONS if options is None else options,
    }


class ModeMatrixTest(unittest.TestCase):
    def test_yolo_allows_every_native_tool(self) -> None:
        policy = NativePolicy("yolo")
        for name in ("run_command", "write_file", "delete_file", "read_file", "call_mcp_tool", "frobnicate", ""):
            with self.subTest(name=name):
                self.assertEqual(policy.decide(name), "allow")

    def test_routed_allows_read_only_and_bridge_and_denies_mutation(self) -> None:
        policy = NativePolicy("routed")
        self.assertEqual(policy.decide("read_file"), "allow")
        self.assertEqual(policy.decide("grep_search"), "allow")
        self.assertEqual(policy.decide("call_mcp_tool"), "allow")
        self.assertEqual(policy.decide("run_command"), "deny")
        self.assertEqual(policy.decide("write_file"), "deny")
        self.assertEqual(policy.decide("delete_file"), "deny")
        self.assertEqual(policy.decide("read_terminal"), "deny")

    def test_auto_edit_allows_file_edits_but_not_shell(self) -> None:
        policy = NativePolicy("auto_edit")
        for name in ("write_file", "write_to_file", "edit_file", "replace_file_content", "multi_edit"):
            with self.subTest(name=name):
                self.assertEqual(policy.decide(name), "allow")
        self.assertEqual(policy.decide("read_file"), "allow")
        self.assertEqual(policy.decide("call_mcp_tool"), "allow")
        for name in ("run_command", "read_terminal", "delete_file", "ask_question"):
            with self.subTest(name=name):
                self.assertEqual(policy.decide(name), "deny")

    def test_readonly_allows_read_only_and_bridge_only(self) -> None:
        policy = NativePolicy("readonly")
        self.assertEqual(policy.decide("read_file"), "allow")
        self.assertEqual(policy.decide("view_file_outline"), "allow")
        # Bridge calls are Hermes-mediated, not native mutations.
        self.assertEqual(policy.decide("call_mcp_tool"), "allow")
        for name in ("write_file", "edit_file", "run_command", "frobnicate"):
            with self.subTest(name=name):
                self.assertEqual(policy.decide(name), "deny")

    def test_unknown_and_empty_names_deny_outside_yolo(self) -> None:
        for mode in ("routed", "auto_edit", "readonly"):
            policy = NativePolicy(mode)
            self.assertEqual(policy.decide("mystery_tool"), "deny")
            self.assertEqual(policy.decide(""), "deny")
            self.assertEqual(policy.decide("   "), "deny")
            self.assertEqual(policy.decide(None), "deny")  # type: ignore[arg-type]

    def test_tool_names_are_case_insensitive(self) -> None:
        policy = NativePolicy("routed")
        self.assertEqual(policy.decide("Read_File"), "allow")
        self.assertEqual(policy.decide("  RUN_COMMAND  "), "deny")
        self.assertEqual(NativePolicy("auto_edit").decide("Write_To_File"), "allow")

    def test_invalid_mode_folds_to_routed(self) -> None:
        self.assertEqual(NativePolicy("YOLO").mode, "yolo")
        self.assertEqual(NativePolicy("nonsense").mode, "routed")
        self.assertEqual(NativePolicy("").mode, "routed")
        self.assertEqual(NativePolicy().mode, "routed")
        self.assertEqual(NativePolicy("nonsense").decide("run_command"), "deny")

    def test_decide_is_pure(self) -> None:
        policy = NativePolicy("routed")
        first = policy.decide("run_command", "pending", {"command": "ls"})
        second = policy.decide("run_command", "pending", {"command": "ls"})
        self.assertEqual(first, second)
        self.assertEqual(first, "deny")
        # Status and raw input never change a name-keyed decision.
        self.assertEqual(policy.decide("read_file", "completed", {"path": "x"}), "allow")
        self.assertEqual(policy.mode, "routed")

    def test_deny_reason_points_at_the_bridge(self) -> None:
        reason = NativePolicy("routed").deny_reason("run_command")
        self.assertIn("run_command", reason)
        self.assertIn("hermes_tool_call", reason)
        self.assertIn("terminal", reason)
        self.assertIn("routed", reason)
        self.assertIn("hermes", NativePolicy("readonly").deny_reason("write_file"))

    def test_decision_from_a_classified_native_tool_event(self) -> None:
        """The documented handoff: event -> policy, no session involved."""
        event = classify_update(
            {
                "sessionUpdate": "tool_call",
                "toolCallId": "c1",
                "name": "run_command",
                "status": "pending",
                "args": {"command": "ls"},
            }
        )
        assert event.native is not None
        routed = NativePolicy("routed").decide(event.native.name, event.native.status, event.native.arguments)
        self.assertEqual(routed, "deny")
        self.assertEqual(NativePolicy("yolo").decide(event.native.name), "allow")
        self.assertEqual(NativePolicy("readonly").decide(event.native.name), "deny")


class PermissionResponseTest(unittest.TestCase):
    def test_allow_picks_the_first_allow_option(self) -> None:
        policy = NativePolicy("routed")
        self.assertEqual(
            policy.permission_response(perm_params("read_file")),
            {"outcome": {"outcome": "selected", "optionId": "allow"}},
        )

    def test_allow_prefers_allow_always_when_listed_first(self) -> None:
        options = [
            {"optionId": "always", "name": "Allow always", "kind": "allow_always"},
            {"optionId": "once", "name": "Allow once", "kind": "allow_once"},
        ]
        self.assertEqual(
            NativePolicy("routed").permission_response(perm_params("read_file", options)),
            {"outcome": {"outcome": "selected", "optionId": "always"}},
        )

    def test_deny_picks_the_first_reject_option(self) -> None:
        self.assertEqual(
            NativePolicy("routed").permission_response(perm_params("run_command")),
            {"outcome": {"outcome": "selected", "optionId": "deny"}},
        )
        self.assertEqual(
            NativePolicy("auto_edit").permission_response(perm_params("run_command")),
            {"outcome": {"outcome": "selected", "optionId": "deny"}},
        )

    def test_yolo_allows_a_shell_step(self) -> None:
        self.assertEqual(
            NativePolicy("yolo").permission_response(perm_params("run_command")),
            {"outcome": {"outcome": "selected", "optionId": "allow"}},
        )

    def test_missing_matching_option_fails_closed(self) -> None:
        allow_only = [{"optionId": "allow", "name": "Allow", "kind": "allow_once"}]
        self.assertEqual(
            NativePolicy("routed").permission_response(perm_params("run_command", allow_only)),
            {"outcome": {"outcome": "cancelled"}},
        )
        reject_only = [{"optionId": "deny", "name": "Deny", "kind": "reject_once"}]
        self.assertEqual(
            NativePolicy("routed").permission_response(perm_params("read_file", reject_only)),
            {"outcome": {"outcome": "cancelled"}},
        )
        self.assertEqual(
            NativePolicy("routed").permission_response(perm_params("read_file", [])),
            {"outcome": {"outcome": "cancelled"}},
        )

    def test_options_with_blank_ids_or_kinds_are_skipped(self) -> None:
        options = [
            {"optionId": "", "name": "Ghost", "kind": "allow_once"},
            {"optionId": "real", "name": "Real", "kind": ""},
            {"optionId": "pick", "name": "Pick", "kind": "allow_once"},
        ]
        self.assertEqual(
            NativePolicy("routed").permission_response(perm_params("read_file", options)),
            {"outcome": {"outcome": "selected", "optionId": "pick"}},
        )

    def test_malformed_params_never_raise_and_fail_closed(self) -> None:
        policy = NativePolicy("routed")
        for params in (
            {},
            None,
            [],
            "nope",
            {"options": "not a list"},
            {"options": [1, "x", None]},
            {"toolCall": "not a dict"},
            {"toolCall": {"name": 42}},
            {"toolCall": {"name": "read_file"}, "options": None},
            {"toolCall": {"name": "read_file", "status": None, "rawInput": "junk"}, "options": []},
        ):
            with self.subTest(params=params):
                self.assertEqual(
                    policy.permission_response(params),  # type: ignore[arg-type]
                    {"outcome": {"outcome": "cancelled"}},
                )

    def test_unreadable_tool_name_is_treated_as_unknown(self) -> None:
        """A readable frame with no usable name denies (routed), never crashes."""
        for tool_call in ({"name": 42}, {"title": "Run a command"}, {}):
            with self.subTest(tool_call=tool_call):
                self.assertEqual(
                    NativePolicy("routed").permission_response({"toolCall": tool_call, "options": OPTIONS}),
                    {"outcome": {"outcome": "selected", "optionId": "deny"}},
                )
                self.assertEqual(
                    NativePolicy("yolo").permission_response({"toolCall": tool_call, "options": OPTIONS}),
                    {"outcome": {"outcome": "selected", "optionId": "allow"}},
                )

    def test_unreadable_tool_call_fails_closed_in_every_mode(self) -> None:
        """A frame whose ``toolCall`` cannot be read approves nothing, not even in ``yolo``."""
        for tool_call in ("not a dict", 7, ["run_command"], None):
            for mode in ("yolo", "routed", "auto_edit", "readonly"):
                with self.subTest(tool_call=tool_call, mode=mode):
                    self.assertEqual(
                        NativePolicy(mode).permission_response({"toolCall": tool_call, "options": OPTIONS}),
                        {"outcome": {"outcome": "cancelled"}},
                    )
        for params in ({"options": OPTIONS}, {"toolCall": None, "options": OPTIONS}):
            with self.subTest(params=params):
                self.assertEqual(
                    NativePolicy("yolo").permission_response(params),
                    {"outcome": {"outcome": "cancelled"}},
                )

    def test_tool_name_and_input_fallbacks_match_the_event_layer(self) -> None:
        """``toolName`` and ``rawInput``/``input`` are read like :mod:`acp.events`."""
        by_tool_name = {"toolCall": {"toolName": "run_command"}, "options": OPTIONS}
        self.assertEqual(
            NativePolicy("routed").permission_response(by_tool_name),
            {"outcome": {"outcome": "selected", "optionId": "deny"}},
        )
        self.assertEqual(
            NativePolicy("yolo").permission_response(by_tool_name),
            {"outcome": {"outcome": "selected", "optionId": "allow"}},
        )
        # An empty ``args`` dict must not hide the populated ``rawInput``.
        params = perm_params("read_file")
        params["toolCall"]["args"] = {}
        params["toolCall"]["rawInput"] = {"path": "config.py"}
        self.assertEqual(
            NativePolicy("routed").permission_response(params),
            {"outcome": {"outcome": "selected", "optionId": "allow"}},
        )
        params["toolCall"].pop("rawInput")
        params["toolCall"]["input"] = {"path": "config.py"}
        self.assertEqual(
            NativePolicy("routed").permission_response(params),
            {"outcome": {"outcome": "selected", "optionId": "allow"}},
        )
        # ``name`` wins over ``toolName``; neither is filled from the title.
        both = {"toolCall": {"name": "read_file", "toolName": "run_command"}, "options": OPTIONS}
        self.assertEqual(
            NativePolicy("routed").permission_response(both),
            {"outcome": {"outcome": "selected", "optionId": "allow"}},
        )

    def test_permission_response_does_not_mutate_the_frame(self) -> None:
        params = perm_params("run_command")
        snapshot = {"sessionId": params["sessionId"], "toolCall": dict(params["toolCall"]), "options": list(params["options"])}
        NativePolicy("routed").permission_response(params)
        self.assertEqual(params, snapshot)


class NoSessionControlTest(unittest.TestCase):
    """A native tool event is activity: nothing here may retire the session."""

    def test_policy_exposes_no_session_or_cancel_path(self) -> None:
        forbidden = ("cancel", "session", "close", "retire", "restart", "transport", "kill", "prompt", "spawn")
        names = [name for name in dir(NativePolicy) if not name.startswith("__")]
        offenders = [name for name in names if any(word in name.lower() for word in forbidden)]
        self.assertEqual(offenders, [])
        self.assertEqual(
            names,
            ["_permission_response", "allowed_names", "decide", "deny_reason", "mode", "permission_response"],
        )

    def test_events_module_does_not_import_the_session_layers(self) -> None:
        import agy_bridge_plugin.acp.events as events

        self.assertNotIn("AcpSession", vars(events))
        self.assertNotIn("AcpTransport", vars(events))


class FakeAgyIntegrationTest(unittest.TestCase):
    """Native tool activity against a live (fake) agy session."""

    def test_native_tool_events_do_not_cancel_the_session(self) -> None:
        from agy_bridge_plugin.acp.session import AcpSession, INITIALIZE_PARAMS
        from agy_bridge_plugin.acp.transport import AcpTransport

        policy = NativePolicy("routed")
        transport = AcpTransport(sys.executable, [FAKE], cwd=str(ROOT))
        transport.start()
        sent: list[str] = []
        original_notify = transport.notify

        def notify(method: str, params: object = None) -> None:
            sent.append(method)
            original_notify(method, params)

        try:
            transport.request("initialize", INITIALIZE_PARAMS, timeout=20)
            session = AcpSession.new(transport, cwd=str(ROOT))
            transport.notify = notify  # type: ignore[method-assign]
            events: list = []
            session.set_listener(lambda update: events.append(classify_update(update)))

            for update in (
                {"sessionUpdate": "tool_call", "toolCallId": "c1", "name": "read_file", "status": "pending"},
                {"sessionUpdate": "tool_call_update", "toolCallId": "c1", "name": "read_file", "status": "completed", "output": "ok"},
                {"sessionUpdate": "tool_call", "toolCallId": "c2", "name": "run_command", "status": "pending"},
            ):
                session.handle_notification(
                    {"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": session.session_id, "update": update}}
                )

            self.assertEqual([event.kind for event in events], ["native_tool", "native_tool", "native_tool"])
            decisions = [
                policy.decide(event.native.name, event.native.status, event.native.arguments)
                for event in events
                if event.native is not None
            ]
            self.assertEqual(decisions, ["allow", "allow", "deny"])
            self.assertEqual(sent, [])
            self.assertIn(session.session_id, transport._sessions)
            self.assertTrue(transport.alive)

            turn = session.prompt([{"type": "text", "text": "hi"}])
            self.assertEqual(turn.wait(timeout=20).stop_reason, "end_turn")
            self.assertEqual(session.session_id, "sess-1")
        finally:
            transport.close()

    def test_permission_request_is_answered_from_the_policy(self) -> None:
        from agy_bridge_plugin.acp.session import AcpSession, INITIALIZE_PARAMS
        from agy_bridge_plugin.acp.transport import AcpTransport

        policy = NativePolicy("routed")
        answers: list[dict] = []
        answered = threading.Event()

        def on_request(message: dict) -> dict:
            answer = policy.permission_response(message.get("params") or {})
            answers.append(answer)
            # The transport answers on a daemon thread; signal so the assertions
            # below do not race with it.
            answered.set()
            return answer

        os.environ["FAKE_AGY_PERMISSION"] = "1"
        try:
            transport = AcpTransport(sys.executable, [FAKE], cwd=str(ROOT), on_request=on_request)
            transport.start()
            try:
                transport.request("initialize", INITIALIZE_PARAMS, timeout=20)
                session = AcpSession.new(transport, cwd=str(ROOT))
                texts: list[str] = []
                session.set_listener(
                    lambda update: texts.append(classify_update(update).text)
                    if update.get("sessionUpdate") == "agent_message_chunk"
                    else None
                )
                turn = session.prompt([{"type": "text", "text": "hi"}])
                result = turn.wait(timeout=20)
                self.assertTrue(answered.wait(timeout=5))
                self.assertEqual(answers, [{"outcome": {"outcome": "selected", "optionId": "deny"}}])
                self.assertEqual(result.stop_reason, "end_turn")
                self.assertEqual("".join(texts), "hello")
                self.assertTrue(transport.alive)
                self.assertEqual(session.session_id, "sess-1")
            finally:
                transport.close()
        finally:
            del os.environ["FAKE_AGY_PERMISSION"]


if __name__ == "__main__":
    unittest.main()

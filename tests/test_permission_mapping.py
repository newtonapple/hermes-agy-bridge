"""Hermes approval bypass maps to agy native yolo, per request."""

from __future__ import annotations

import unittest

from . import PLUGIN  # noqa: F401 - loads the plugin package

FRAME = {
    "toolCall": {"name": "run_command", "status": "pending"},
    "options": [
        {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
        {"optionId": "deny", "name": "Deny", "kind": "reject_once"},
    ],
}


class PermissionMappingTest(unittest.TestCase):
    def setUp(self) -> None:
        from agy_bridge_plugin import client

        self.client = client
        self.state = {"bypass": False}
        self.previous = client._hermes_approval_bypass
        client._hermes_approval_bypass = lambda session_key="": self.state["bypass"]

    def tearDown(self) -> None:
        self.client._hermes_approval_bypass = self.previous

    def _policy(self):
        from agy_bridge_plugin.bridge.native_policy import NativePolicy

        return self.client._effective_policy(NativePolicy("routed"), "session-1")

    def test_hermes_yolo_allows_native_shell(self) -> None:
        policy = self._policy()
        self.assertEqual(policy.decide("run_command"), "deny")
        self.state["bypass"] = True
        policy = self._policy()
        self.assertEqual(policy.decide("run_command"), "allow")
        self.assertEqual(policy.decide("write_file"), "allow")

    def test_read_only_native_is_allowed_either_way(self) -> None:
        self.assertEqual(self._policy().decide("read_file"), "allow")
        self.state["bypass"] = True
        self.assertEqual(self._policy().decide("read_file"), "allow")

    def test_mid_session_toggle_applies_to_the_next_request(self) -> None:
        denied = self._policy().permission_response(FRAME)
        self.assertEqual(denied["outcome"]["optionId"], "deny")

        self.state["bypass"] = True
        allowed = self._policy().permission_response(FRAME)
        self.assertEqual(allowed["outcome"]["optionId"], "allow")

        self.state["bypass"] = False
        denied_again = self._policy().permission_response(FRAME)
        self.assertEqual(denied_again["outcome"]["optionId"], "deny")

    def test_malformed_frame_still_fails_closed_under_bypass(self) -> None:
        self.state["bypass"] = True
        policy = self._policy()
        self.assertEqual(policy.permission_response({})["outcome"]["outcome"], "cancelled")


if __name__ == "__main__":
    unittest.main()


class FakeSession:
    def __init__(self, ok: bool = True) -> None:
        self.calls: list[str] = []
        self.ok = ok

    def set_mode(self, mode: str) -> bool:
        self.calls.append(mode)
        return self.ok


class FakeTelemetry:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def emit(self, event: str, **fields) -> None:
        self.events.append((event, fields))


class AgyModeMappingTest(unittest.TestCase):
    def _conversation(self, mode: str = "default"):
        import threading
        from types import SimpleNamespace

        from agy_bridge_plugin import client

        conv = object.__new__(client.Conversation)
        conv.config = SimpleNamespace(mode=mode)
        conv.agy_mode = ""
        conv._mode_lock = threading.Lock()
        conv.telemetry = FakeTelemetry()
        return conv

    def test_bypass_selects_the_real_auto_mode(self) -> None:
        conv = self._conversation()
        self.assertEqual(conv._desired_agy_mode(True), "auto")
        self.assertEqual(conv._desired_agy_mode(False), "default")

    def test_non_bypass_keeps_the_configured_mode(self) -> None:
        conv = self._conversation(mode="plan")
        self.assertEqual(conv._desired_agy_mode(False), "plan")

    def test_mode_is_set_once_and_updates_on_toggle(self) -> None:
        conv = self._conversation()
        session = FakeSession()
        conv._sync_agy_mode(session, False)
        self.assertEqual(session.calls, ["default"])
        self.assertEqual(conv.agy_mode, "default")

        conv._sync_agy_mode(session, False)
        self.assertEqual(session.calls, ["default"])

        conv._sync_agy_mode(session, True)
        self.assertEqual(session.calls, ["default", "auto"])
        self.assertEqual(conv.agy_mode, "auto")

        conv._sync_agy_mode(session, False)
        self.assertEqual(session.calls, ["default", "auto", "default"])

    def test_failed_mode_change_does_not_claim_success(self) -> None:
        conv = self._conversation()
        session = FakeSession(ok=False)
        conv._sync_agy_mode(session, True)
        self.assertEqual(conv.agy_mode, "")
        self.assertIn(("agy_mode_failed", {"mode": "auto"}), conv.telemetry.events)

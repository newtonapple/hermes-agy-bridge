from __future__ import annotations

import os
import sys
import unittest

from . import ROOT

FAKE = str(ROOT / "tests" / "fake_agy.py")


class AcpTransportTest(unittest.TestCase):
    def test_new_session_and_prompt(self) -> None:
        from agy_bridge_plugin.acp.session import AcpSession, INITIALIZE_PARAMS
        from agy_bridge_plugin.acp.transport import AcpTransport

        transport = AcpTransport(sys.executable, [FAKE], cwd=str(ROOT))
        transport.start()
        try:
            init = transport.request("initialize", INITIALIZE_PARAMS, timeout=20)
            self.assertEqual(init["protocolVersion"], 1)
            session = AcpSession.new(transport, cwd=str(ROOT))
            text: list[str] = []
            session.set_listener(
                lambda update: text.append(update["content"]["text"])
                if update.get("sessionUpdate") == "agent_message_chunk"
                else None
            )
            turn = session.prompt([{"type": "text", "text": "hi"}])
            result = turn.wait(timeout=20)
            self.assertEqual(result.stop_reason, "end_turn")
            self.assertEqual("".join(text), "hello")
            self.assertEqual(result.usage.get("inputTokens"), 10)
        finally:
            transport.close()

    def test_permission_request_is_answered(self) -> None:
        from agy_bridge_plugin.acp.session import AcpSession, INITIALIZE_PARAMS
        from agy_bridge_plugin.acp.transport import AcpTransport

        seen: list[str] = []

        def on_request(message):
            seen.append(message["method"])
            return {"outcome": {"outcome": "selected", "optionId": "deny"}}

        os.environ["FAKE_AGY_PERMISSION"] = "1"
        try:
            transport = AcpTransport(sys.executable, [FAKE], cwd=str(ROOT), on_request=on_request)
            transport.start()
            try:
                transport.request("initialize", INITIALIZE_PARAMS, timeout=20)
                session = AcpSession.new(transport, cwd=str(ROOT))
                turn = session.prompt([{"type": "text", "text": "hi"}])
                turn.wait(timeout=20)
            finally:
                transport.close()
        finally:
            del os.environ["FAKE_AGY_PERMISSION"]
        self.assertIn("session/request_permission", seen)

    def test_close_is_idempotent_and_kills_child(self) -> None:
        from agy_bridge_plugin.acp.session import INITIALIZE_PARAMS
        from agy_bridge_plugin.acp.transport import AcpClosed, AcpTransport

        transport = AcpTransport(sys.executable, [FAKE], cwd=str(ROOT))
        transport.start()
        transport.request("initialize", INITIALIZE_PARAMS, timeout=20)
        transport.close()
        transport.close()
        self.assertFalse(transport.alive)
        with self.assertRaises(AcpClosed):
            transport.request("initialize", INITIALIZE_PARAMS, timeout=2)


if __name__ == "__main__":
    unittest.main()

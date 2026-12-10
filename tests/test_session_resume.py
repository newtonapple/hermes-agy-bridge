from __future__ import annotations

import os
import sys
import unittest

from . import ROOT

FAKE = str(ROOT / "tests" / "fake_agy.py")


class SessionResumeTest(unittest.TestCase):
    def test_load_resumes_and_suppresses_replay(self) -> None:
        from agy_bridge_plugin.acp.session import AcpSession, INITIALIZE_PARAMS
        from agy_bridge_plugin.acp.transport import AcpTransport

        transport = AcpTransport(sys.executable, [FAKE], cwd=str(ROOT))
        transport.start()
        try:
            transport.request("initialize", INITIALIZE_PARAMS, timeout=20)
            session = AcpSession.load(transport, "sess-9", cwd=str(ROOT))
            self.assertEqual(session.session_id, "sess-9")
            text: list[str] = []
            session.set_listener(lambda update: text.append(str(update)))
            self.assertEqual(text, [])
        finally:
            transport.close()

    def test_missing_session_raises(self) -> None:
        from agy_bridge_plugin.acp.session import AcpSession, INITIALIZE_PARAMS
        from agy_bridge_plugin.acp.transport import AcpError, AcpTransport

        os.environ["FAKE_AGY_NO_SESSION"] = "1"
        try:
            transport = AcpTransport(sys.executable, [FAKE], cwd=str(ROOT))
            transport.start()
            try:
                transport.request("initialize", INITIALIZE_PARAMS, timeout=20)
                with self.assertRaises(AcpError) as caught:
                    AcpSession.load(transport, "gone", cwd=str(ROOT))
                self.assertEqual(caught.exception.code, -32002)
            finally:
                transport.close()
        finally:
            del os.environ["FAKE_AGY_NO_SESSION"]


if __name__ == "__main__":
    unittest.main()

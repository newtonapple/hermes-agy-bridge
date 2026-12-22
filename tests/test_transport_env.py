"""Loopback MCP traffic must bypass inherited proxies for every agy child."""

from __future__ import annotations

import io
import unittest
from unittest import mock

from . import ROOT  # noqa: F401  # test bootstrap: registers agy_bridge_plugin

from agy_bridge_plugin.acp.transport import _child_env, with_loopback_no_proxy


class LoopbackNoProxyTest(unittest.TestCase):
    def test_merges_both_spellings_and_preserves_other_env(self) -> None:
        base = {
            "HTTP_PROXY": "http://proxy.example:8080",
            "NO_PROXY": "corp.example, localhost",
            "no_proxy": "other.example, CORP.EXAMPLE",
            "PATH": "/usr/bin",
        }
        result = with_loopback_no_proxy(base)
        expected = "corp.example,localhost,other.example,127.0.0.1,::1"
        self.assertEqual(result["NO_PROXY"], expected)
        self.assertEqual(result["no_proxy"], expected)
        self.assertEqual(result["HTTP_PROXY"], base["HTTP_PROXY"])
        self.assertEqual(result["PATH"], "/usr/bin")
        self.assertEqual(base["NO_PROXY"], "corp.example, localhost")
        self.assertEqual(sum(1 for key in result if key.lower() == "no_proxy"), 2)

    def test_adds_loopback_when_no_proxy_absent(self) -> None:
        result = with_loopback_no_proxy({"ALL_PROXY": "socks5://proxy"})
        self.assertEqual(result["NO_PROXY"], "localhost,127.0.0.1,::1")
        self.assertEqual(result["no_proxy"], result["NO_PROXY"])

    def test_explicit_env_gets_loopback_bypass_without_mutating_input(self) -> None:
        from agy_bridge_plugin.acp.transport import AcpTransport

        base = {"HTTP_PROXY": "http://proxy", "NO_PROXY": "corp.example"}
        transport = AcpTransport("agy", ["acp", "--stdio"], cwd="/tmp", env=base)
        env = transport._spawn_env()
        self.assertEqual(env["NO_PROXY"], "corp.example,localhost,127.0.0.1,::1")
        self.assertEqual(env["no_proxy"], env["NO_PROXY"])
        self.assertEqual(base, {"HTTP_PROXY": "http://proxy", "NO_PROXY": "corp.example"})

    def test_start_passes_loopback_env_to_popen(self) -> None:
        from agy_bridge_plugin.acp.transport import AcpTransport

        proc = mock.Mock()
        proc.stdout = io.StringIO("")
        proc.stderr = io.StringIO("")
        proc.stdin = mock.Mock()
        proc.poll.return_value = None
        base = {"HTTP_PROXY": "http://proxy", "NO_PROXY": "corp.example"}
        with mock.patch(
            "agy_bridge_plugin.acp.transport.subprocess.Popen", return_value=proc
        ) as popen:
            transport = AcpTransport("agy", ["acp", "--stdio"], cwd="/tmp", env=base)
            transport.start()
            env = popen.call_args.kwargs["env"]
        self.assertEqual(env["NO_PROXY"], "corp.example,localhost,127.0.0.1,::1")
        self.assertEqual(env["no_proxy"], env["NO_PROXY"])
        self.assertEqual(env["HTTP_PROXY"], "http://proxy")
        self.assertEqual(base["NO_PROXY"], "corp.example")
        for thread in transport._reader_threads:
            thread.join(timeout=2.0)

    def test_child_env_gets_loopback_bypass(self) -> None:
        with mock.patch(
            "terminal_backends.local.hermes_subprocess_env",
            return_value={"HTTP_PROXY": "http://proxy", "NO_PROXY": "corp.example"},
        ), mock.patch(
            "agent.delegation_context.delegated_child_subprocess_env",
            side_effect=lambda env: env,
        ):
            env = _child_env()
        self.assertEqual(env["NO_PROXY"], "corp.example,localhost,127.0.0.1,::1")
        self.assertEqual(env["no_proxy"], env["NO_PROXY"])
        self.assertEqual(env["HTTP_PROXY"], "http://proxy")
        self.assertEqual(env["NO_COLOR"], "1")


if __name__ == "__main__":
    unittest.main()

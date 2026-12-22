"""Native occupancy survives turn boundaries; auxiliary calls stay isolated.

Hermes anchors its pre-API token estimate on the last API usage. A tool-call
boundary has no usage of its own, so the provider must answer with agy's last
reported occupancy instead of zero. Hermes' compression and title calls run in
an auxiliary context and must never share the main conversation.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from unittest import mock

from . import ROOT

FAKE = str(ROOT / "tests" / "fake_agy_mcp.py")

try:
    from agent.auxiliary_client import _RELAY_AUX_CALL_CONTEXT
except Exception:  # pragma: no cover - Hermes is the runtime this plugin serves
    _RELAY_AUX_CALL_CONTEXT = None


def _tool(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name} tool",
            "parameters": {"type": "object", "properties": {}},
        },
    }


def _assistant_tool_call(call: dict) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]},
            }
        ],
    }


class _FakeConversationTest(unittest.TestCase):
    """A fresh plugin cache and one disposable fake-ACP world per test."""

    def setUp(self) -> None:
        from agy_bridge_plugin import models

        self._home = tempfile.TemporaryDirectory()
        self._previous_home = os.environ.get("HERMES_HOME")
        os.environ["HERMES_HOME"] = self._home.name
        os.environ["AGY_TELEMETRY"] = "0"
        os.environ["AGY_IDLE_TTL"] = "60"
        os.environ["FAKE_AGY_MCP_TOOL"] = "render_widget"
        os.environ["FAKE_AGY_MCP_ARGS_JSON"] = '{"source": "root = Text(\\"x\\")"}'
        models.reset_probe_cache()
        models.reset_context_cache()
        self._pools = []
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        from agy_bridge_plugin import models
        from agy_bridge_plugin.client import _REGISTRY

        _REGISTRY.close()
        for pool in self._pools:
            pool.close_all()
        models.reset_probe_cache()
        models.reset_context_cache()
        for name in (
            "AGY_TELEMETRY",
            "AGY_IDLE_TTL",
            "FAKE_AGY_MCP_TOOL",
            "FAKE_AGY_MCP_ARGS_JSON",
            "FAKE_AGY_USAGE_USED",
            "FAKE_AGY_USAGE_ZERO",
            "FAKE_AGY_NO_USAGE_UPDATE",
            "FAKE_AGY_NO_RESULT_USAGE",
            "FAKE_AGY_ZERO_RESULT_USAGE",
        ):
            os.environ.pop(name, None)
        if self._previous_home is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = self._previous_home
        self._home.cleanup()

    def set_env(self, **values: str) -> None:
        for name, value in values.items():
            previous = os.environ.get(name)
            self.addCleanup(
                lambda name=name, previous=previous: (
                    os.environ.__setitem__(name, previous)
                    if previous is not None
                    else os.environ.pop(name, None)
                )
            )
            os.environ[name] = value

    def conversation(self, *, key: str, persist: bool = True):
        from agy_bridge_plugin.client import Conversation
        from agy_bridge_plugin.config import AgyConfig
        from agy_bridge_plugin.runtime.process_pool import ProcessPool
        from agy_bridge_plugin.runtime.session_store import SessionStore
        from agy_bridge_plugin.runtime.telemetry import Telemetry

        pool = ProcessPool(sys.executable, [FAKE], idle_ttl=60)
        self._pools.append(pool)
        conversation = Conversation(
            key=key,
            profile="agy",
            cwd=str(ROOT),
            config=AgyConfig(),
            pool=pool,
            store=SessionStore(),
            telemetry=Telemetry(enabled=False),
            command=sys.executable,
            args=[FAKE],
            persist=persist,
        )
        self.addCleanup(conversation.close)
        return conversation

    def client(self):
        from agy_bridge_plugin.client import AgyClient

        return AgyClient(command=sys.executable, args=[FAKE], acp_cwd=str(ROOT))


class NativeOccupancyTest(_FakeConversationTest):
    """The usage anchor is agy's occupancy, never a turn-relative zero."""

    def test_a_tool_boundary_and_a_zero_usage_turn_keep_the_last_occupancy(self) -> None:
        # One explicit usage frame on the parked turn; its continuation carries
        # ACP billing but no fresh frame, and a later turn carries no usage at
        # all. Billing stays raw; the anchor keeps 1234.
        self.set_env(
            FAKE_AGY_USAGE_USED="1234",
            FAKE_AGY_NO_USAGE_UPDATE="1",
            FAKE_AGY_NO_RESULT_USAGE="1",
        )
        conversation = self.conversation(key="anchor-tool")
        tools = [_tool("render_widget")]
        messages = [{"role": "user", "content": "CALL_TOOL now"}]

        first = conversation.run(
            messages=messages,
            tools=tools,
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        self.assertEqual(first["finish_reason"], "tool_calls")
        self.assertEqual(first["usage"]["prompt_tokens"], 0)
        self.assertEqual(first["usage"]["total_tokens"], 0)
        self.assertEqual(first["usage"]["initial_prompt_tokens"], 1234)
        call = first["tool_calls"][0]

        messages.append(_assistant_tool_call(call))
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "name": call["name"],
                "content": "the bridge result",
            }
        )
        second = conversation.run(
            messages=messages,
            tools=tools,
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        self.assertEqual(second["finish_reason"], "stop")
        completion = second["usage"]["completion_tokens"]
        self.assertGreater(completion, 0)
        self.assertEqual(second["usage"]["prompt_tokens"], 100)
        self.assertEqual(second["usage"]["total_tokens"], 100 + completion)
        self.assertEqual(second["usage"]["initial_prompt_tokens"], 1234 - completion)
        self.assertEqual(second["usage"]["initial_prompt_tokens"] + completion, 1234)
        self.assertEqual(second["usage"]["prompt_tokens_details"]["cached_tokens"], 50)
        self.assertEqual(conversation.last_context_used, 1234)

        # A later normal turn whose ACP result carries no usage at all still
        # answers with the last native occupancy.
        messages.append({"role": "assistant", "content": second["text"]})
        messages.append({"role": "user", "content": "and the next question"})
        third = conversation.run(
            messages=messages,
            tools=tools,
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        self.assertEqual(third["finish_reason"], "stop")
        self.assertEqual(third["usage"]["prompt_tokens"], 0)
        self.assertEqual(third["usage"]["completion_tokens"], 0)
        self.assertEqual(third["usage"]["total_tokens"], 0)
        self.assertEqual(third["usage"]["initial_prompt_tokens"], 1234)

    def test_a_retained_occupancy_bills_raw_result_usage(self) -> None:
        # The parked turn reports 1234 occupancy, but the continuation's own
        # ACP usage is inputTokens=100. Its input must not be replaced by the
        # retained context; the anchor carries the context instead.
        self.set_env(FAKE_AGY_USAGE_USED="1234")
        conversation = self.conversation(key="retained-billing")
        tools = [_tool("render_widget")]
        messages = [{"role": "user", "content": "CALL_TOOL now"}]
        first = conversation.run(
            messages=messages,
            tools=tools,
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        self.assertEqual(first["finish_reason"], "tool_calls")
        self.assertEqual(first["usage"]["initial_prompt_tokens"], 1234)

        call = first["tool_calls"][0]
        messages.append(_assistant_tool_call(call))
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "name": call["name"],
                "content": "the bridge result",
            }
        )
        second = conversation.run(
            messages=messages,
            tools=tools,
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        usage = second["usage"]
        self.assertEqual(second["finish_reason"], "stop")
        self.assertEqual(usage["prompt_tokens"], 100)
        self.assertGreater(usage["completion_tokens"], 0)
        self.assertEqual(usage["total_tokens"], 100 + usage["completion_tokens"])
        self.assertEqual(
            usage["initial_prompt_tokens"], 1234 - usage["completion_tokens"]
        )
        self.assertEqual(
            usage["initial_prompt_tokens"] + usage["completion_tokens"], 1234
        )
        self.assertEqual(usage["initial_cached_tokens"], 50)
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 50)

    def test_cumulative_cache_does_not_inflate_hermes_context(self) -> None:
        """Raw multi-inference billing stays raw; Hermes compacts on occupancy."""
        from agent.usage_anchor import (
            anchored_context_tokens,
            capture_usage_anchor,
        )
        from agent.usage_pricing import normalize_usage

        from agy_bridge_plugin.client import _usage_payload
        from agy_bridge_plugin.openai_shapes import completion_response

        # The observed long turn: 290,819 native occupancy, but ACP billing sums
        # six internal inferences to 1,738,663 cached input tokens.
        raw = {
            "inputTokens": 1_738_663,
            "outputTokens": 87_544,
            "totalTokens": 1_826_207,
            "cachedReadTokens": 1_738_663,
            "thoughtTokens": 0,
        }
        usage = _usage_payload(raw, occupancy=290_819)
        self.assertEqual(usage["prompt_tokens"], 1_738_663)
        self.assertEqual(usage["total_tokens"], 1_826_207)
        self.assertEqual(usage["initial_prompt_tokens"], 290_819 - 87_544)
        self.assertEqual(usage["initial_cached_tokens"], 290_819 - 87_544)
        self.assertLessEqual(
            usage["initial_cached_tokens"], usage["initial_prompt_tokens"]
        )
        self.assertLess(usage["initial_prompt_tokens"], int(1_048_576 * 0.85))

        response = completion_response("gemini-4-neon", "ok", [], usage, "stop")
        canonical = normalize_usage(response.usage)
        self.assertEqual(canonical.prompt_tokens, 1_738_663)
        self.assertEqual(canonical.cache_read_tokens, 1_738_663)

        # Hermes record_response_usage takes context_prompt_tokens from
        # initial_prompt_tokens before feeding the compressor and anchor.
        context_prompt = getattr(response.usage, "initial_prompt_tokens", None)
        self.assertEqual(context_prompt, 290_819 - 87_544)
        messages = [{"role": "user", "content": "hello"}]
        anchor = capture_usage_anchor(
            context_prompt, response.usage.completion_tokens, messages
        )
        self.assertIsNotNone(anchor)
        self.assertEqual(anchor["prompt_tokens"], 290_819 - 87_544)
        self.assertEqual(anchored_context_tokens(messages, anchor), 290_819)
        self.assertLess(
            anchored_context_tokens(messages, anchor), int(1_048_576 * 0.85)
        )

    def test_anchor_pressure_near_threshold_equals_native_occupancy(self) -> None:
        from agent.usage_anchor import (
            anchored_context_tokens,
            capture_usage_anchor,
        )

        from agy_bridge_plugin.client import _usage_payload

        threshold = int(1_048_576 * 0.85)
        messages = [{"role": "user", "content": "hello"}]
        raw = {
            "inputTokens": 5_000_000,
            "outputTokens": 87_544,
            "totalTokens": 5_087_544,
            "cachedReadTokens": 5_000_000,
        }
        for occupancy, expected_compressed in (
            (850_000, False),
            (900_000, True),
        ):
            usage = _usage_payload(raw, occupancy=occupancy)
            anchor = capture_usage_anchor(
                usage["initial_prompt_tokens"],
                usage["completion_tokens"],
                messages,
            )
            self.assertIsNotNone(anchor)
            pressure = anchored_context_tokens(messages, anchor)
            self.assertEqual(pressure, occupancy)
            self.assertEqual(pressure >= threshold, expected_compressed)

    def test_a_cached_split_smaller_than_occupancy_is_kept(self) -> None:
        from agy_bridge_plugin.client import _usage_payload

        usage = _usage_payload(
            {
                "inputTokens": 100,
                "outputTokens": 10,
                "totalTokens": 110,
                "cachedReadTokens": 50,
            },
            occupancy=60,
        )
        self.assertEqual(usage["initial_prompt_tokens"], 50)
        self.assertEqual(usage["initial_cached_tokens"], 50)

    def test_cached_reads_above_raw_input_still_cap_context_split(self) -> None:
        from agent.usage_pricing import normalize_usage

        from agy_bridge_plugin.client import _usage_payload
        from agy_bridge_plugin.openai_shapes import completion_response

        usage = _usage_payload(
            {
                "inputTokens": 100,
                "outputTokens": 10,
                "totalTokens": 110,
                "cachedReadTokens": 150,
            },
            occupancy=60,
        )
        self.assertEqual(usage["prompt_tokens"], 100)
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 150)
        self.assertEqual(usage["initial_prompt_tokens"], 50)
        self.assertEqual(usage["initial_cached_tokens"], 50)
        response = completion_response("gemini-4-neon", "ok", [], usage, "stop")
        canonical = normalize_usage(response.usage)
        self.assertEqual(canonical.prompt_tokens, 150)
        self.assertEqual(canonical.total_tokens, 160)

    def test_cumulative_output_above_occupancy_keeps_raw_billing(self) -> None:
        from agy_bridge_plugin.client import _usage_payload

        usage = _usage_payload(
            {
                "inputTokens": 100,
                "outputTokens": 500,
                "totalTokens": 600,
                "cachedReadTokens": 50,
            },
            occupancy=100,
        )
        self.assertEqual(usage["completion_tokens"], 500)
        self.assertEqual(usage["total_tokens"], 600)
        self.assertEqual(usage["initial_prompt_tokens"], 1)
        self.assertEqual(usage["initial_cached_tokens"], 1)

    def test_an_all_zero_result_usage_falls_back_without_billing(self) -> None:
        self.set_env(FAKE_AGY_USAGE_USED="1234", FAKE_AGY_ZERO_RESULT_USAGE="1")
        conversation = self.conversation(key="zero-result-usage")
        tools = [_tool("render_widget")]
        messages = [{"role": "user", "content": "CALL_TOOL now"}]
        first = conversation.run(
            messages=messages,
            tools=tools,
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        self.assertEqual(first["finish_reason"], "tool_calls")

        call = first["tool_calls"][0]
        messages.append(_assistant_tool_call(call))
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "name": call["name"],
                "content": "the bridge result",
            }
        )
        second = conversation.run(
            messages=messages,
            tools=tools,
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        usage = second["usage"]
        self.assertEqual(usage["prompt_tokens"], 0)
        self.assertEqual(usage["completion_tokens"], 0)
        self.assertEqual(usage["total_tokens"], 0)
        self.assertEqual(usage["initial_prompt_tokens"], 1234)
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 0)

    def test_a_zero_usage_frame_does_not_erase_the_last_occupancy(self) -> None:
        self.set_env(
            FAKE_AGY_USAGE_USED="1234",
            FAKE_AGY_USAGE_ZERO="1",
            FAKE_AGY_NO_RESULT_USAGE="1",
        )
        conversation = self.conversation(key="anchor-zero-frame")
        outcome = conversation.run(
            messages=[{"role": "user", "content": "CALL_TOOL now"}],
            tools=[_tool("render_widget")],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )

        self.assertEqual(outcome["finish_reason"], "tool_calls")
        self.assertEqual(conversation.context_used, 0)
        self.assertEqual(conversation.last_context_used, 1234)
        self.assertEqual(conversation._native_occupancy(), 1234)
        self.assertEqual(outcome["usage"]["prompt_tokens"], 0)
        self.assertEqual(outcome["usage"]["initial_prompt_tokens"], 1234)

    def test_cancel_during_pool_acquisition_prevents_recovery_prompt(self) -> None:
        from agy_bridge_plugin.acp.transport import AcpTimeout

        conversation = self.conversation(key="cancel-during-pin")
        tools = [_tool("render_widget")]
        messages = [{"role": "user", "content": "CALL_TOOL now"}]
        first = conversation.run(
            messages=messages,
            tools=tools,
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        self.assertEqual(first["finish_reason"], "tool_calls")
        call = first["tool_calls"][0]
        messages.append(_assistant_tool_call(call))
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "name": call["name"],
                "content": "the bridge result",
            }
        )

        entered = threading.Event()
        release = threading.Event()
        real_begin = conversation._begin_pool_turn

        def blocked_begin() -> None:
            entered.set()
            self.assertTrue(release.wait(5.0))
            real_begin()

        conversation._begin_pool_turn = blocked_begin  # type: ignore[method-assign]
        result: dict = {}

        def continue_turn() -> None:
            try:
                result["outcome"] = conversation.run(
                    messages=messages,
                    tools=tools,
                    model="gemini-4-neon",
                    effort="medium",
                    timeout=30.0,
                )
            except BaseException as exc:  # noqa: BLE001 - asserted below
                result["error"] = exc

        with mock.patch.object(
            conversation,
            "_recover",
            side_effect=AssertionError("recovery must not run after cancel"),
        ) as recover:
            thread = threading.Thread(target=continue_turn, daemon=True)
            thread.start()
            self.assertTrue(entered.wait(5.0))
            conversation.cancel("turn cancelled")
            release.set()
            thread.join(timeout=10.0)
        self.assertFalse(thread.is_alive())
        self.assertFalse(recover.called)
        self.assertNotIn("outcome", result)
        self.assertIsInstance(result.get("error"), AcpTimeout)

    def test_a_failed_completed_turn_clears_the_active_prompt(self) -> None:
        from types import SimpleNamespace

        from agy_bridge_plugin.acp.transport import AcpError

        conversation = self.conversation(key="failed-completed-turn")
        conversation.ensure_session()
        turn = SimpleNamespace(done=True, wait=mock.Mock(side_effect=AcpError("boom")))
        conversation.prompt = turn
        with self.assertRaises(AcpError):
            conversation._await_turn(turn, timeout=5.0)
        self.assertIsNone(conversation.prompt)
        self.assertFalse(conversation.is_active())

    def test_cancelled_parked_prompt_becomes_inactive_and_reaps(self) -> None:
        from types import SimpleNamespace

        conversation = self.conversation(key="cancelled-parked-prompt")
        conversation.ensure_session()
        prompt = SimpleNamespace(done=False)
        conversation.prompt = prompt
        conversation.calls.park("render_widget", {})
        self.assertTrue(conversation.is_active())
        # A client cancel abandons parked calls and the cancelled prompt settles.
        conversation._abandon_calls("turn cancelled")
        prompt.done = True
        self.assertFalse(conversation.is_active())
        conversation.pool._entries[conversation.pool_key].last_used = 0.0
        self.assertEqual(conversation.pool.reap_idle(now=61.0), 1)
        self.assertEqual(len(conversation.pool), 0)

    def test_unresolved_bridge_calls_keep_the_conversation_active(self) -> None:
        conversation = self.conversation(key="active-parked-call")
        conversation.ensure_session()
        parked = conversation.calls.park("render_widget", {})
        self.assertTrue(conversation.is_active())
        conversation.calls.abandon(parked.call_id, "test cleanup")
        self.assertFalse(conversation.is_active())

    def test_an_unusable_image_reply_keeps_the_anchor_without_billing(self) -> None:
        from agy_bridge_plugin.client import UNUSABLE_IMAGE_REPLY

        conversation = self.conversation(key="anchor-image")
        conversation.ensure_session()
        conversation._on_update(
            {"sessionUpdate": "usage_update", "used": 1234, "size": 1_048_576}
        )

        outcome = conversation.run(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/x.png"},
                        }
                    ],
                }
            ],
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )

        self.assertEqual(outcome["text"], UNUSABLE_IMAGE_REPLY)
        self.assertEqual(outcome["usage"]["prompt_tokens"], 0)
        self.assertEqual(outcome["usage"]["total_tokens"], 0)
        self.assertEqual(outcome["usage"]["initial_prompt_tokens"], 1234)

    def test_a_new_native_session_resets_the_occupancy(self) -> None:
        conversation = self.conversation(key="anchor-reset")
        conversation.ensure_session()
        conversation._on_update(
            {"sessionUpdate": "usage_update", "used": 1234, "size": 1_048_576}
        )
        self.assertEqual(conversation._native_occupancy(), 1234)

        conversation._new_session()

        self.assertEqual(conversation.last_context_used, 0)
        self.assertEqual(conversation.context_used, 0)
        self.assertEqual(conversation._native_occupancy(), 0)


class FallbackAccountingTest(_FakeConversationTest):
    """A fallback anchors the context without billing the occupancy again."""

    def test_a_tool_boundary_does_not_bill_the_retained_occupancy(self) -> None:
        from types import SimpleNamespace

        from agent.turn_usage import add_session_usage
        from agent.usage_anchor import anchored_context_tokens, capture_usage_anchor
        from agent.usage_pricing import normalize_usage

        from agy_bridge_plugin.openai_shapes import completion_response

        self.set_env(
            FAKE_AGY_USAGE_USED="1234",
            FAKE_AGY_NO_USAGE_UPDATE="1",
            FAKE_AGY_NO_RESULT_USAGE="1",
        )
        conversation = self.conversation(key="fallback-accounting")
        messages = [{"role": "user", "content": "CALL_TOOL now"}]
        outcome = conversation.run(
            messages=messages,
            tools=[_tool("render_widget")],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        usage = outcome["usage"]
        self.assertEqual(usage["prompt_tokens"], 0)
        self.assertEqual(usage["completion_tokens"], 0)
        self.assertEqual(usage["total_tokens"], 0)
        self.assertEqual(usage["initial_prompt_tokens"], 1234)
        self.assertEqual(usage["initial_cached_tokens"], 0)
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(usage["thought_tokens"], 0)

        response = completion_response(
            "gemini-4-neon",
            outcome["text"],
            outcome["tool_calls"],
            usage,
            outcome["finish_reason"],
        )
        canonical = normalize_usage(response.usage)
        self.assertEqual(canonical.prompt_tokens, 0)
        self.assertEqual(canonical.total_tokens, 0)

        agent = SimpleNamespace(
            session_prompt_tokens=100,
            session_completion_tokens=20,
            session_total_tokens=120,
            session_input_tokens=90,
            session_output_tokens=20,
            session_cache_read_tokens=10,
            session_cache_write_tokens=0,
            session_reasoning_tokens=0,
        )
        before = dict(vars(agent))
        add_session_usage(
            agent,
            canonical,
            prompt_tokens=canonical.prompt_tokens,
            completion_tokens=canonical.output_tokens,
            total_tokens=canonical.total_tokens,
        )
        self.assertEqual(dict(vars(agent)), before)

        anchor = capture_usage_anchor(
            response.usage.initial_prompt_tokens,
            response.usage.completion_tokens,
            messages,
        )
        self.assertIsNotNone(anchor)
        agent._usage_anchor = anchor
        self.assertEqual(anchor["prompt_tokens"], 1234)
        self.assertEqual(anchored_context_tokens(messages, agent._usage_anchor), 1234)


class BridgeStartupFailureTest(_FakeConversationTest):
    """A child launch failure must not leave the loopback listener running."""

    def test_a_failed_child_start_closes_the_bridge_listener(self) -> None:
        from agy_bridge_plugin.bridge.server import BridgeServer
        from agy_bridge_plugin.client import Conversation
        from agy_bridge_plugin.config import AgyConfig
        from agy_bridge_plugin.runtime.process_pool import ProcessPool
        from agy_bridge_plugin.runtime.session_store import SessionStore
        from agy_bridge_plugin.runtime.telemetry import Telemetry

        pool = ProcessPool(sys.executable, [FAKE], idle_ttl=60)
        self._pools.append(pool)
        started: list = []
        original_start = BridgeServer.start

        def record_start(server):
            entry = original_start(server)
            started.append(server)
            return entry

        with mock.patch.object(BridgeServer, "start", record_start), mock.patch.object(
            pool, "get", side_effect=RuntimeError("child launch failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "child launch failed"):
                Conversation(
                    key="bridge-leak",
                    profile="agy",
                    cwd=str(ROOT),
                    config=AgyConfig(),
                    pool=pool,
                    store=SessionStore(),
                    telemetry=Telemetry(enabled=False),
                    command=sys.executable,
                    args=[FAKE],
                )

        self.assertEqual(len(started), 1)
        self.assertIsNone(started[0]._http)
        self.assertIsNone(started[0]._thread)
        self.assertTrue(started[0]._closed)


class ConversationCloseTest(_FakeConversationTest):
    """A close interrupt must not strand the native child process."""

    def test_an_interrupted_native_close_still_releases_the_child(self) -> None:
        conversation = self.conversation(key="interrupted-close")
        conversation.ensure_session()
        session = conversation.session
        self.assertIsNotNone(session)
        self.assertEqual(len(conversation.pool), 1)

        with mock.patch.object(session, "close", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                conversation.close()

        self.assertIsNone(conversation.session)
        self.assertEqual(len(conversation.pool), 0)

    def test_an_interrupted_bridge_close_still_releases_the_child(self) -> None:
        conversation = self.conversation(key="interrupted-bridge-close")
        conversation.ensure_session()
        self.assertEqual(len(conversation.pool), 1)

        with mock.patch.object(conversation.server, "close", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                conversation.close()

        self.assertIsNone(conversation.session)
        self.assertEqual(len(conversation.pool), 0)


@unittest.skipUnless(_RELAY_AUX_CALL_CONTEXT is not None, "Hermes auxiliary module unavailable")
class AuxiliaryIsolationTest(_FakeConversationTest):
    """Compression and title calls get their own ephemeral conversation."""

    @contextmanager
    def aux_context(self, task: str, request_id: str):
        token = _RELAY_AUX_CALL_CONTEXT.set({"task": task, "request_id": request_id})
        try:
            yield
        finally:
            _RELAY_AUX_CALL_CONTEXT.reset(token)

    def test_two_auxiliary_calls_get_distinct_ephemeral_conversations(self) -> None:
        from agy_bridge_plugin.client import _REGISTRY

        self.set_env(HERMES_SESSION_KEY="main-session")
        messages = [{"role": "user", "content": "the same prompt"}]
        client = self.client()
        # The same cached client also owns the main conversation.
        client.chat.completions.create(model="gemini-4-neon", messages=messages, stream=False)
        main_conversation = _REGISTRY.snapshot()[0]
        self.assertEqual(len(_REGISTRY.snapshot()), 1)

        seen: dict[str, list] = {}
        seen_lock = threading.Lock()
        original_get = _REGISTRY.get

        def record_get(**kwargs):
            conversation = original_get(**kwargs)
            with seen_lock:
                seen.setdefault(threading.current_thread().name, []).append(conversation)
            return conversation

        barrier = threading.Barrier(2)
        errors: list[BaseException] = []

        def aux_call(task: str, request_id: str) -> None:
            token = _RELAY_AUX_CALL_CONTEXT.set({"task": task, "request_id": request_id})
            try:
                barrier.wait(timeout=10)
                client.chat.completions.create(
                    model="gemini-4-neon", messages=messages, stream=False
                )
            except BaseException as exc:  # noqa: BLE001 - reported by the test body
                errors.append(exc)
            finally:
                _RELAY_AUX_CALL_CONTEXT.reset(token)

        threads = [
            threading.Thread(
                target=aux_call,
                args=("title_generation", "aux-title"),
                name="aux-title",
                daemon=True,
            ),
            threading.Thread(
                target=aux_call,
                args=("compression", "aux-compress"),
                name="aux-compress",
                daemon=True,
            ),
        ]
        with mock.patch.object(_REGISTRY, "get", side_effect=record_get):
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30.0)

        self.assertFalse(errors, errors)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(len(seen.get("aux-title") or []), 1)
        self.assertEqual(len(seen.get("aux-compress") or []), 1)
        first = seen["aux-title"][0]
        second = seen["aux-compress"][0]
        self.assertIsNot(first, second)
        self.assertNotEqual(first.key, second.key)
        self.assertNotEqual(first.key, main_conversation.key)
        self.assertNotEqual(second.key, main_conversation.key)
        self.assertTrue(first.key.startswith("aux:title_generation:aux-title"))
        self.assertTrue(second.key.startswith("aux:compression:aux-compress"))
        self.assertFalse(first.persist)
        self.assertFalse(second.persist)
        self.assertIsNone(_REGISTRY.get_by_key(first.key))
        self.assertIsNone(_REGISTRY.get_by_key(second.key))
        self.assertIs(_REGISTRY.get_by_key(main_conversation.key), main_conversation)
        self.assertEqual(main_conversation.turn_count, 1)
        self.assertFalse([key for key in client._keys if key.startswith("aux:")])

    def test_overlapping_dispatches_with_the_same_scoped_id_are_isolated(self) -> None:
        from agy_bridge_plugin.client import _REGISTRY

        self.set_env(HERMES_SESSION_KEY="main-session")
        messages = [{"role": "user", "content": "the same prompt"}]
        client = self.client()
        client.chat.completions.create(model="gemini-4-neon", messages=messages, stream=False)
        main_conversation = _REGISTRY.snapshot()[0]

        seen: dict[str, list] = {}
        seen_lock = threading.Lock()
        original_get = _REGISTRY.get
        barrier = threading.Barrier(2)

        def record_get(**kwargs):
            conversation = original_get(**kwargs)
            with seen_lock:
                seen.setdefault(threading.current_thread().name, []).append(conversation)
            # Both conversations are acquired before either can dispatch and
            # evict. ``original_get`` has returned, so no registry lock is held.
            barrier.wait(timeout=10)
            return conversation

        errors: list[BaseException] = []

        def aux_call() -> None:
            token = _RELAY_AUX_CALL_CONTEXT.set(
                {"task": "compression", "request_id": "same-request"}
            )
            try:
                client.chat.completions.create(
                    model="gemini-4-neon", messages=messages, stream=False
                )
            except BaseException as exc:  # noqa: BLE001 - reported by the test body
                errors.append(exc)
            finally:
                _RELAY_AUX_CALL_CONTEXT.reset(token)

        threads = [
            threading.Thread(target=aux_call, name="aux-same-one", daemon=True),
            threading.Thread(target=aux_call, name="aux-same-two", daemon=True),
        ]
        with mock.patch.object(_REGISTRY, "get", side_effect=record_get):
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30.0)

        self.assertFalse(errors, errors)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        first = seen["aux-same-one"][0]
        second = seen["aux-same-two"][0]
        self.assertIsNot(first, second)
        self.assertNotEqual(first.key, second.key)
        self.assertNotEqual(first.key, main_conversation.key)
        self.assertNotEqual(second.key, main_conversation.key)
        self.assertTrue(first.key.startswith("aux:compression:same-request:"))
        self.assertTrue(second.key.startswith("aux:compression:same-request:"))
        self.assertIsNone(_REGISTRY.get_by_key(first.key))
        self.assertIsNone(_REGISTRY.get_by_key(second.key))
        self.assertIs(_REGISTRY.get_by_key(main_conversation.key), main_conversation)
        self.assertFalse([key for key in client._keys if key.startswith("aux:")])

    def test_an_auxiliary_call_does_not_reuse_the_main_conversation(self) -> None:
        from agy_bridge_plugin.client import _REGISTRY

        messages = [{"role": "user", "content": "same opening"}]
        main = self.client()
        main.chat.completions.create(model="gemini-4-neon", messages=messages, stream=False)
        main_conversation = _REGISTRY.snapshot()[0]
        main_key = main_conversation.key

        recorded: list = []
        original_get = _REGISTRY.get

        def record_get(**kwargs):
            conversation = original_get(**kwargs)
            recorded.append(conversation)
            return conversation

        # Hermes caches auxiliary clients: this one was built outside the scope.
        auxiliary = self.client()
        with self.aux_context("compression", "aux-main"), mock.patch.object(
            _REGISTRY, "get", side_effect=record_get
        ):
            response = auxiliary.chat.completions.create(
                model="gemini-4-neon", messages=messages, stream=False
            )
        self.assertTrue(response.choices[0].message.content)

        self.assertEqual(len(recorded), 1)
        auxiliary_key = recorded[0].key
        self.assertNotEqual(auxiliary_key, main_key)
        self.assertIsNone(_REGISTRY.get_by_key(auxiliary_key))
        self.assertFalse([key for key in auxiliary._keys if key.startswith("aux:")])
        self.assertIs(_REGISTRY.get_by_key(main_key), main_conversation)
        self.assertEqual(main_conversation.turn_count, 1)

    def test_the_auxiliary_conversation_is_evicted_after_the_call(self) -> None:
        from agy_bridge_plugin.client import _REGISTRY

        recorded: list = []
        original_get = _REGISTRY.get

        def record_get(**kwargs):
            conversation = original_get(**kwargs)
            recorded.append(conversation)
            return conversation

        with self.aux_context("compression", "aux-evict"):
            client = self.client()
            with mock.patch.object(_REGISTRY, "get", side_effect=record_get):
                client.chat.completions.create(
                    model="gemini-4-neon",
                    messages=[{"role": "user", "content": "summarize"}],
                    stream=False,
                )

        self.assertEqual(len(recorded), 1)
        conversation = recorded[0]
        self.assertIsNone(_REGISTRY.get_by_key(conversation.key))
        self.assertIsNone(conversation.session)
        self.assertFalse(conversation.transport.alive)
        self.assertFalse([key for key in client._keys if key.startswith("aux:")])

    def test_an_auxiliary_error_still_evicts_the_conversation(self) -> None:
        from agy_bridge_plugin.client import Conversation, _REGISTRY

        with self.aux_context("compression", "aux-error"):
            client = self.client()
            with mock.patch.object(Conversation, "run", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    client.chat.completions.create(
                        model="gemini-4-neon",
                        messages=[{"role": "user", "content": "summarize"}],
                        stream=False,
                    )
        self.assertEqual(_REGISTRY.snapshot(), [])
        self.assertFalse([key for key in client._keys if key.startswith("aux:")])

    def test_an_eviction_failure_still_discards_the_auxiliary_key(self) -> None:
        from agy_bridge_plugin.client import _REGISTRY

        client = self.client()
        with self.aux_context("compression", "aux-evict-error"):
            with mock.patch.object(
                _REGISTRY, "evict", side_effect=RuntimeError("evict failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "evict failed"):
                    client.chat.completions.create(
                        model="gemini-4-neon",
                        messages=[{"role": "user", "content": "summarize"}],
                        stream=False,
                    )
        self.assertFalse([key for key in client._keys if key.startswith("aux:")])

    def test_an_acquisition_failure_discards_the_auxiliary_key(self) -> None:
        from agy_bridge_plugin.client import _REGISTRY

        with self.aux_context("compression", "aux-acquire-error"):
            client = self.client()
            with mock.patch.object(_REGISTRY, "get", side_effect=RuntimeError("no child")):
                with self.assertRaisesRegex(RuntimeError, "no child"):
                    client.chat.completions.create(
                        model="gemini-4-neon",
                        messages=[{"role": "user", "content": "summarize"}],
                        stream=False,
                    )
        self.assertFalse([key for key in client._keys if key.startswith("aux:")])

    def test_auxiliary_calls_leave_no_session_record(self) -> None:
        from agy_bridge_plugin.config import cache_dir

        with self.aux_context("compression", "aux-record"):
            client = self.client()
            client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "summarize"}],
                stream=False,
            )
        self.assertFalse((cache_dir() / "sessions.json").exists())


class MainPathTest(_FakeConversationTest):
    """Without an auxiliary context the warm main conversation is unchanged."""

    def test_a_text_only_main_call_keeps_its_warm_conversation(self) -> None:
        from agy_bridge_plugin.client import _REGISTRY

        messages = [{"role": "user", "content": "hello"}]
        client = self.client()
        client.chat.completions.create(model="gemini-4-neon", messages=messages, stream=False)
        main = _REGISTRY.snapshot()[0]

        client.chat.completions.create(model="gemini-4-neon", messages=messages, stream=False)

        self.assertIs(_REGISTRY.snapshot()[0], main)
        self.assertTrue(main.persist)
        self.assertEqual(main.turn_count, 2)
        self.assertIsNotNone(main.store.load(main.profile, main.record_key))


if __name__ == "__main__":
    unittest.main()

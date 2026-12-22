"""ProcessPool lifecycle and telemetry privacy, exercised with fakes only."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path

from agy_bridge_plugin.runtime.process_pool import ProcessPool
from agy_bridge_plugin.runtime.telemetry import Telemetry


class FakeTransport:
    """Stand-in for ``AcpTransport``: no subprocess, records lifecycle calls."""

    def __init__(self, command: str, args: list[str], cwd: str) -> None:
        self.command = command
        self.args = args
        self.cwd = cwd
        self.alive = True
        self.closed = False
        self.close_calls = 0

    def start(self) -> "FakeTransport":
        return self

    def close(self) -> None:
        self.close_calls += 1
        self.alive = False
        self.closed = True


class BlockingCloseTransport(FakeTransport):
    """A fake whose close() blocks until the test releases it."""

    def __init__(self, command: str, args: list[str], cwd: str) -> None:
        super().__init__(command, args, cwd)
        self.close_started = threading.Event()
        self.release_close = threading.Event()

    def close(self) -> None:
        self.close_started.set()
        self.release_close.wait(timeout=5.0)
        super().close()


class ReentrantTransport(FakeTransport):
    """A fake whose ``close()`` calls back into the pool.

    The pool's lock is a plain ``threading.Lock``, so the ``len(pool)``
    reentry inside ``close()`` only returns when the pool is not holding its
    lock on this thread; if teardown ever runs under the lock it deadlocks
    right here.
    """

    def __init__(self, command: str, args: list[str], cwd: str, pool: ProcessPool) -> None:
        super().__init__(command, args, cwd)
        self._pool = pool
        self.observed_len: int | None = None

    def close(self) -> None:
        super().close()
        self.observed_len = len(self._pool)


@contextmanager
def _hermes_home(root: Path):
    previous = os.environ.get("HERMES_HOME")
    os.environ["HERMES_HOME"] = str(root)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = previous


class ProcessPoolTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.cwd = self._tmp.name
        self.spawned: list[FakeTransport] = []

    def factory(self, command: str, args: list[str], cwd: str) -> FakeTransport:
        transport = FakeTransport(command, args, cwd)
        self.spawned.append(transport)
        return transport

    def make_pool(self, **kwargs) -> ProcessPool:
        return ProcessPool("agy", ["acp", "--stdio"], transport_factory=self.factory, **kwargs)

    def test_same_key_reuses_one_child(self) -> None:
        pool = self.make_pool()
        first = pool.get("conv-1", self.cwd)
        second = pool.get("conv-1", self.cwd)
        self.assertIs(first, second)
        self.assertEqual(len(self.spawned), 1)
        self.assertEqual(len(pool), 1)
        self.assertEqual(first.command, "agy")
        self.assertEqual(first.args, ["acp", "--stdio"])
        self.assertEqual(first.cwd, self.cwd)

    def test_distinct_keys_get_distinct_children(self) -> None:
        pool = self.make_pool()
        first = pool.get("a", self.cwd)
        second = pool.get("b", self.cwd)
        self.assertIsNot(first, second)
        self.assertEqual(len(self.spawned), 2)
        self.assertEqual(len(pool), 2)

    def test_release_closes_and_removes(self) -> None:
        pool = self.make_pool()
        transport = pool.get("a", self.cwd)
        pool.release("a")
        self.assertTrue(transport.closed)
        self.assertEqual(len(pool), 0)
        pool.release("a")  # idempotent
        again = pool.get("a", self.cwd)
        self.assertIsNot(again, transport)
        self.assertEqual(len(self.spawned), 2)

    def test_close_all_closes_every_child_and_is_idempotent(self) -> None:
        pool = self.make_pool()
        first = pool.get("a", self.cwd)
        second = pool.get("b", self.cwd)
        pool.close_all()
        self.assertTrue(first.closed)
        self.assertTrue(second.closed)
        self.assertEqual(len(pool), 0)
        pool.close_all()  # second call must not raise
        self.assertEqual(len(pool), 0)

    def test_reap_idle_closes_entries_past_the_ttl(self) -> None:
        pool = self.make_pool(idle_ttl=0.0)
        first = pool.get("a", self.cwd)
        second = pool.get("b", self.cwd)
        time.sleep(0.01)
        self.assertEqual(pool.reap_idle(), 2)
        self.assertTrue(first.closed)
        self.assertTrue(second.closed)
        self.assertEqual(len(pool), 0)
        self.assertEqual(pool.reap_idle(), 0)

    def test_reap_idle_keeps_entries_inside_the_ttl(self) -> None:
        pool = self.make_pool(idle_ttl=3600.0)
        transport = pool.get("a", self.cwd)
        self.assertEqual(pool.reap_idle(), 0)
        self.assertFalse(transport.closed)
        self.assertEqual(len(pool), 1)

    def test_get_replacement_preserves_active_pin(self) -> None:
        pool = self.make_pool(idle_ttl=0.0)
        transport = pool.acquire("a", self.cwd)
        transport.alive = False
        replacement = pool.get("a", self.cwd)
        self.assertIsNot(replacement, transport)
        self.assertEqual(pool._entries["a"].pinned, 1)
        time.sleep(0.01)
        self.assertEqual(pool.reap_idle(), 0)
        self.assertFalse(replacement.closed)
        pool.release_pin("a")
        time.sleep(0.01)
        self.assertEqual(pool.reap_idle(), 1)
        self.assertTrue(replacement.closed)

    def test_acquire_pins_entry_from_reaper(self) -> None:
        pool = self.make_pool(idle_ttl=0.0)
        transport = pool.acquire("a", self.cwd)
        time.sleep(0.01)
        self.assertEqual(pool.reap_idle(), 0)
        self.assertFalse(transport.closed)
        pool.release_pin("a")
        time.sleep(0.01)
        self.assertEqual(pool.reap_idle(), 1)
        self.assertTrue(transport.closed)

    def test_acquire_replaces_entry_while_reaper_close_is_blocked(self) -> None:
        created: list[FakeTransport] = []

        def factory(command: str, args: list[str], cwd: str) -> FakeTransport:
            if not created:
                transport: FakeTransport = BlockingCloseTransport(command, args, cwd)
            else:
                transport = FakeTransport(command, args, cwd)
            created.append(transport)
            return transport

        pool = ProcessPool("agy", ["acp", "--stdio"], idle_ttl=0.0, transport_factory=factory)
        first = pool.get("a", self.cwd)
        second = pool.get("b", self.cwd)
        time.sleep(0.01)
        reaped: list[int] = []
        thread = threading.Thread(target=lambda: reaped.append(pool.reap_idle()), daemon=True)
        thread.start()
        self.assertTrue(first.close_started.wait(timeout=5.0), "reaper did not reach first close")
        # Both entries are removed from the pool, but the reaper is still
        # blocked closing the first one. A turn on the second key must get a
        # fresh pinned transport, never the stale one about to be closed.
        replacement = pool.acquire("b", self.cwd)
        self.assertIsNot(replacement, second)
        self.assertTrue(replacement.alive)
        first.release_close.set()
        thread.join(timeout=5.0)
        self.assertFalse(thread.is_alive())
        self.assertTrue(first.closed)
        self.assertTrue(second.closed)
        self.assertFalse(replacement.closed)
        self.assertEqual(reaped, [2])
        pool.release_pin("b")
        self.assertEqual(len(pool), 1)
        pool.close_all()

    def test_touch_refreshes_the_idle_clock(self) -> None:
        from unittest import mock

        pool = self.make_pool(idle_ttl=50.0)
        with mock.patch("time.monotonic", side_effect=[0.0, 100.0, 101.0]):
            pool.get("a", self.cwd)
            pool.touch("a")
            self.assertEqual(pool.reap_idle(), 0)
        self.assertEqual(len(pool), 1)

    def test_touch_absent_key_is_a_noop(self) -> None:
        pool = self.make_pool()
        pool.touch("missing")
        self.assertEqual(len(pool), 0)

    def test_reap_idle_skips_protected_keys(self) -> None:
        pool = self.make_pool(idle_ttl=0.0)
        active = pool.get("a", self.cwd)
        idle = pool.get("b", self.cwd)
        time.sleep(0.01)
        self.assertEqual(pool.reap_idle(protected={"a"}), 1)
        self.assertFalse(active.closed)
        self.assertTrue(idle.closed)
        self.assertIn("a", pool._entries)
        self.assertEqual(pool.reap_idle(), 1)
        self.assertTrue(active.closed)
        self.assertEqual(len(pool), 0)

    def test_registry_reap_cutoff_ignores_a_turn_that_starts_mid_scan(self) -> None:
        from unittest import mock

        from agy_bridge_plugin.client import _ConversationRegistry

        registry = _ConversationRegistry()
        pool = self.make_pool(idle_ttl=0.0)
        registry._pool = pool
        transport = pool.get("active", self.cwd)
        pool._entries["active"].last_used = 0.0

        cwd = self.cwd

        class RacingConversation:
            pool_key = "active"

            def is_active(self) -> bool:
                # A turn starts, parks and releases its pin after the reaper
                # captured its cutoff but before expiration is evaluated.
                pool.acquire("active", cwd)
                pool.release_pin("active")
                return False

        registry._items["a"] = RacingConversation()
        with mock.patch("time.monotonic", side_effect=[100.0, 200.0, 200.0]):
            self.assertEqual(registry.reap(), 0)
        self.assertFalse(transport.closed)
        self.assertEqual(len(pool), 1)

    def test_registry_reaper_protects_active_conversations(self) -> None:
        from agy_bridge_plugin.client import _ConversationRegistry

        class FakeConversation:
            def __init__(self, pool_key: str, active: bool) -> None:
                self.pool_key = pool_key
                self.active = active

            def is_active(self) -> bool:
                return self.active

        registry = _ConversationRegistry()
        pool = self.make_pool(idle_ttl=0.0)
        registry._pool = pool
        active_transport = pool.get("active", self.cwd)
        idle_transport = pool.get("idle", self.cwd)
        registry._items["a"] = FakeConversation("active", True)
        registry._items["b"] = FakeConversation("idle", False)
        time.sleep(0.01)
        self.assertEqual(registry.reap(), 1)
        self.assertFalse(active_transport.closed)
        self.assertTrue(idle_transport.closed)
        registry._items["a"].active = False
        time.sleep(0.01)
        self.assertEqual(registry.reap(), 1)
        self.assertTrue(active_transport.closed)

    def test_dead_transport_is_replaced(self) -> None:
        pool = self.make_pool()
        first = pool.get("a", self.cwd)
        first.alive = False
        second = pool.get("a", self.cwd)
        self.assertIsNot(second, first)
        self.assertTrue(first.closed)
        self.assertEqual(len(pool), 1)
        self.assertIs(pool.get("a", self.cwd), second)

    def test_pool_never_mutates_the_environment(self) -> None:
        before = dict(os.environ)
        pool = self.make_pool()
        pool.get("a", self.cwd)
        pool.release("a")
        pool.close_all()
        self.assertEqual(dict(os.environ), before)

    def test_no_pool_lock_is_held_while_closing(self) -> None:
        """Every close() path must run with the pool lock released."""

        def factory(command: str, args: list[str], cwd: str) -> ReentrantTransport:
            transport = ReentrantTransport(command, args, cwd, pool)
            self.spawned.append(transport)
            return transport

        pool = ProcessPool("agy", ["acp", "--stdio"], idle_ttl=0.0, transport_factory=factory)

        # Dead-child replacement in get(): the stale transport's close()
        # re-enters while its replacement is already installed.
        first = pool.get("a", self.cwd)
        first.alive = False
        got: list[FakeTransport] = []
        self.run_guarded(lambda: got.append(pool.get("a", self.cwd)))
        replacement = got[0]
        self.assertIsNot(replacement, first)
        self.assertTrue(first.closed)
        self.assertFalse(replacement.closed)
        self.assertEqual(first.observed_len, 1)
        self.assertEqual(len(pool), 1)

        # release(): the entry is gone before its close() re-enters.
        self.run_guarded(lambda: pool.release("a"))
        self.assertTrue(replacement.closed)
        self.assertEqual(replacement.observed_len, 0)

        # close_all(): every close() re-enters an already-emptied pool.
        second = pool.get("b", self.cwd)
        third = pool.get("c", self.cwd)
        self.run_guarded(pool.close_all)
        self.assertTrue(second.closed)
        self.assertTrue(third.closed)
        self.assertEqual(second.observed_len, 0)
        self.assertEqual(third.observed_len, 0)

        # reap_idle(): expired entries are removed before their close() runs.
        fourth = pool.get("d", self.cwd)
        fifth = pool.get("e", self.cwd)
        time.sleep(0.01)
        reaped: list[int] = []
        self.run_guarded(lambda: reaped.append(pool.reap_idle()))
        self.assertEqual(reaped, [2])
        self.assertTrue(fourth.closed)
        self.assertTrue(fifth.closed)
        self.assertEqual(fourth.observed_len, 0)
        self.assertEqual(fifth.observed_len, 0)

    def test_stale_transport_is_closed_even_when_the_replacement_fails(self) -> None:
        """A dead entry must be torn down even if spawning its replacement raises."""
        attempts = {"count": 0}

        def flaky_factory(command: str, args: list[str], cwd: str) -> FakeTransport:
            attempts["count"] += 1
            if attempts["count"] == 1:
                return FakeTransport(command, args, cwd)
            raise RuntimeError("spawn failed")

        pool = ProcessPool("agy", ["acp", "--stdio"], transport_factory=flaky_factory)
        first = pool.get("a", self.cwd)
        first.alive = False
        with self.assertRaises(RuntimeError):
            pool.get("a", self.cwd)
        self.assertTrue(first.closed)
        self.assertEqual(len(pool), 0)

    def run_guarded(self, op) -> None:
        """Run ``op`` on a daemon thread so a close-time deadlock fails this
        test instead of hanging the whole suite."""
        thread = threading.Thread(target=op, daemon=True)
        thread.start()
        thread.join(timeout=5.0)
        self.assertFalse(
            thread.is_alive(),
            "deadlock: the pool held its lock while closing a transport",
        )


class TelemetryTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_emit_writes_valid_jsonl_and_drops_sensitive_fields(self) -> None:
        path = self.root / "nested" / "telemetry.jsonl"
        telemetry = Telemetry(path=path)
        telemetry.emit(
            "turn_done",
            duration=1.25,
            model="gemini-4-neon",
            ok=True,
            tool_name="read_file",
            bridge_tool="hermes_tool_call",
            error_code=-32002,
            turns=3,
            prompt_text="SECRET prompt body",
            user_prompt="SECRET prompt body",
            prompt="SECRET prompt body",
            message_body="SECRET",
            text_body="SECRET",
            tool_arguments={"query": "SECRET"},
            arguments="SECRET",
            api_key="SECRET",
            token_count=7,
            max_tokens=7,
            client_secret="SECRET",
            authorization="Bearer SECRET",
            content="SECRET payload",
            next_page_token="SECRET",
            error={"code": -32002, "message": "SECRET", "message_text": "SECRET"},
            details={
                "prompt": "SECRET prompt body",
                "arguments": {"query": "SECRET"},
                "tool_name": "read_file",
            },
            nested=[{"content": "SECRET payload"}, {"secret": "SECRET"}],
            deep={"a": [{"b": {"token_count": 9, "model": "gemini-4-neon"}}]},
            pair=("safe", {"content": "SECRET"}),
        )
        telemetry.emit("turn_failed", error_code="EACCES")
        blob = path.read_text(encoding="utf-8")
        lines = blob.splitlines()
        self.assertEqual(len(lines), 2)
        first = json.loads(lines[0])
        second = json.loads(lines[1])
        self.assertIsInstance(first["ts"], (int, float))
        self.assertGreater(first["ts"], 0)
        self.assertEqual(first["event"], "turn_done")
        # Counters, booleans, durations, model ids, tool names, error codes survive.
        self.assertEqual(first["duration"], 1.25)
        self.assertEqual(first["model"], "gemini-4-neon")
        self.assertIs(first["ok"], True)
        self.assertEqual(first["tool_name"], "read_file")
        self.assertEqual(first["bridge_tool"], "hermes_tool_call")
        self.assertEqual(first["error_code"], -32002)
        self.assertEqual(first["turns"], 3)
        # Sensitive keys are dropped at every nesting depth; safe metadata
        # survives at any depth.
        self.assertEqual(first["error"], {"code": -32002})
        self.assertEqual(first["details"], {"tool_name": "read_file"})
        self.assertEqual(first["nested"], [{}, {}])
        self.assertEqual(first["deep"], {"a": [{"b": {"model": "gemini-4-neon"}}]})
        self.assertEqual(first["pair"], ["safe", {}])
        self.assertEqual(second["event"], "turn_failed")
        self.assertEqual(second["error_code"], "EACCES")
        # Sensitive names and values never reach the file.
        for marker in (
            "prompt",
            "text",
            "message",
            "argument",
            "token",
            "key",
            "secret",
            "authorization",
            "content",
            "SECRET",
        ):
            self.assertNotIn(marker, blob)
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)

    def test_disabled_emits_nothing(self) -> None:
        path = self.root / "telemetry.jsonl"
        Telemetry(enabled=False, path=path).emit("turn_done", duration=1.0)
        self.assertFalse(path.exists())

    def test_failures_are_swallowed(self) -> None:
        blocker = self.root / "blocker"
        blocker.write_text("not a directory", encoding="utf-8")
        telemetry = Telemetry(path=blocker / "telemetry.jsonl")
        telemetry.emit("turn_done", duration=1.0)  # must not raise

    def test_default_path_uses_the_plugin_cache_dir(self) -> None:
        with _hermes_home(self.root):
            Telemetry().emit("profile_ready", model="gemini-4-neon")
        path = self.root / "cache" / "agy-bridge" / "telemetry.jsonl"
        self.assertTrue(path.is_file())
        record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(record["event"], "profile_ready")
        self.assertEqual(record["model"], "gemini-4-neon")


if __name__ == "__main__":
    unittest.main()
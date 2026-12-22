"""Base model + Hermes thinking level, driven over the fake ``agy acp`` server.

The picker sends a base id (``gemini-4-neon``); the provider turns it plus the
request's reasoning effort into the exact composite the server selects.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

from . import PLUGIN, ROOT

FAKE = str(ROOT / "tests" / "fake_agy.py")


class _AgyFixture(unittest.TestCase):
    """One warm fake-ACP conversation per test, with a fresh plugin cache."""

    def setUp(self) -> None:
        from agy_bridge_plugin import models

        self._home = tempfile.TemporaryDirectory()
        self._previous_home = os.environ.get("HERMES_HOME")
        os.environ["HERMES_HOME"] = self._home.name
        os.environ["AGY_TELEMETRY"] = "0"
        models.reset_probe_cache()
        self._pools = []

    def tearDown(self) -> None:
        from agy_bridge_plugin import models
        from agy_bridge_plugin.client import _REGISTRY

        _REGISTRY.close()
        for pool in self._pools:
            pool.close_all()
        models.reset_probe_cache()
        if self._previous_home is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = self._previous_home
        for name in ("AGY_TELEMETRY", "FAKE_AGY_ECHO_PROMPT"):
            os.environ.pop(name, None)
        self._home.cleanup()

    def conversation(
        self,
        *,
        key: str,
        thought_level: str = "",
        command: str = sys.executable,
        args: list[str] | None = None,
    ):
        """One conversation on one runtime: the fake by default, a stub on request."""
        from agy_bridge_plugin.client import Conversation
        from agy_bridge_plugin.config import AgyConfig
        from agy_bridge_plugin.runtime.process_pool import ProcessPool
        from agy_bridge_plugin.runtime.session_store import SessionStore
        from agy_bridge_plugin.runtime.telemetry import Telemetry

        config = replace(AgyConfig(), thought_level=thought_level)
        child_args = [FAKE] if args is None else list(args)
        pool = ProcessPool(command, child_args, idle_ttl=60)
        self._pools.append(pool)
        conversation = Conversation(
            key=key,
            profile="agy",
            cwd=str(ROOT),
            config=config,
            pool=pool,
            store=SessionStore(),
            telemetry=Telemetry(enabled=False),
            command=command,
            args=child_args,
        )
        self.addCleanup(conversation.close)
        return conversation

    def live_session(self, conversation):
        session = conversation.ensure_session()
        self.assertTrue(session.models)
        return session

    def server_state(self, session):
        """The fake's own selection, read back over the wire.

        Every ``set_config_option`` reply carries the live ``configOptions``, so
        a no-op mode write is how a test asks the server what it settled on.
        """
        session.set_config("mode", "default")
        return session.config_value("model"), session.config_value("thought_level")

    def resume(self, conversation):
        """Drop the live session and resume it from the durable record."""
        conversation.session = None
        session = conversation.ensure_session()
        self.assertIsNotNone(session)
        self.assertIsNotNone(session.session_id)
        return session

    def set_env(self, **values: str) -> None:
        """Environment for children spawned from here on, restored at teardown."""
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

    def record_calls(self, session) -> list[tuple[str, str]]:
        """Every selection request the client sends from here on."""
        calls: list[tuple[str, str]] = []
        real_set_model = session.set_model
        real_set_config = session.set_config

        def set_model(model_id: str, **kwargs) -> bool:
            calls.append(("set_model", model_id))
            return real_set_model(model_id, **kwargs)

        def set_config(config_id: str, value: str, **kwargs) -> bool:
            calls.append((config_id, value))
            return real_set_config(config_id, value, **kwargs)

        session.set_model = set_model  # type: ignore[method-assign]
        session.set_config = set_config  # type: ignore[method-assign]
        return calls


class ApplyModelTest(_AgyFixture):
    def test_base_id_plus_effort_selects_the_composite(self) -> None:
        conversation = self.conversation(key="apply-medium")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-4-neon", "medium")
        self.assertEqual(conversation.current_model, "gemini-4-neon-medium")
        self.assertEqual(self.server_state(session), ("gemini-4-neon", "medium"))

    def test_base_id_plus_high_and_xhigh_select_their_own_composite(self) -> None:
        conversation = self.conversation(key="apply-high")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-4-neon", "high")
        self.assertEqual(conversation.current_model, "gemini-4-neon-high")
        self.assertEqual(self.server_state(session), ("gemini-4-neon", "high"))
        # xhigh exists as a composite sibling and is rejected as a thinking
        # level: it has to travel as ``-xhigh`` through session/set_model.
        conversation.apply_model(session, "gemini-4-neon", "xhigh")
        self.assertEqual(conversation.current_model, "gemini-4-neon-xhigh")
        self.assertEqual(self.server_state(session), ("gemini-4-neon", "xhigh"))

    def test_no_effort_uses_the_session_current_level(self) -> None:
        conversation = self.conversation(key="apply-current")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-4-neon", "")
        # The fake starts a session at medium; nothing here forces high.
        self.assertEqual(conversation.current_model, "gemini-4-neon-medium")
        self.assertEqual(self.server_state(session), ("gemini-4-neon", "medium"))

    def test_configured_thought_level_beats_the_session_value(self) -> None:
        conversation = self.conversation(key="apply-config", thought_level="high")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-4-neon", "")
        self.assertEqual(conversation.current_model, "gemini-4-neon-high")
        self.assertEqual(self.server_state(session), ("gemini-4-neon", "high"))

    def test_explicit_effort_beats_the_configured_thought_level(self) -> None:
        conversation = self.conversation(key="apply-explicit", thought_level="high")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-4-neon", "medium")
        self.assertEqual(conversation.current_model, "gemini-4-neon-medium")
        self.assertEqual(self.server_state(session), ("gemini-4-neon", "medium"))

    def test_composite_request_wins_and_is_left_unchanged(self) -> None:
        conversation = self.conversation(key="apply-composite")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-3.8-flash-low", "medium")
        self.assertEqual(conversation.current_model, "gemini-3.8-flash-low")
        self.assertEqual(self.server_state(session), ("gemini-3.8-flash", "low"))

    def test_same_selection_is_not_reapplied(self) -> None:
        conversation = self.conversation(key="apply-idempotent")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-4-neon", "high")
        calls = self.record_calls(session)
        conversation.apply_model(session, "gemini-4-neon", "high")
        self.assertEqual(calls, [])
        # The same base id at a different level is a new selection.
        conversation.apply_model(session, "gemini-4-neon", "medium")
        self.assertEqual(calls, [("set_model", "gemini-4-neon-medium")])

    def test_effort_less_follow_up_keeps_the_warm_composite_level(self) -> None:
        conversation = self.conversation(key="apply-warm-level")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-4-neon", "high")
        # ``set_model`` answers with an empty result, so the local option
        # snapshot has to be folded by the client: no readback happened here.
        self.assertEqual(session.config_value("thought_level"), "high")
        calls = self.record_calls(session)
        conversation.apply_model(session, "gemini-4-neon", "")
        self.assertEqual(calls, [])
        self.assertEqual(conversation.current_model, "gemini-4-neon-high")
        # And the server is still on the level the user chose.
        self.assertEqual(self.server_state(session), ("gemini-4-neon", "high"))

    def test_a_warm_base_selection_keeps_its_level_too(self) -> None:
        # A base-only catalog selects through the config options; the same
        # effort-less follow-up must not revert to the server's opening level.
        conversation = self.conversation(key="apply-warm-base")
        session = self.live_session(conversation)
        session.models = [{"modelId": "gemini-4-neon", "name": "Gemini 4 Neon"}]
        conversation.apply_model(session, "gemini-4-neon", "high")
        calls = self.record_calls(session)
        conversation.apply_model(session, "gemini-4-neon", "")
        self.assertEqual(calls, [])
        self.assertEqual(self.server_state(session), ("gemini-4-neon", "high"))

    def test_base_only_catalog_writes_the_thought_level_option(self) -> None:
        # A resumed session reports no ``availableModels``: the cached base
        # catalog is all the provider has, so the level rides on the option.
        conversation = self.conversation(key="apply-base-only")
        session = self.live_session(conversation)
        session.models = [{"modelId": "gemini-4-neon", "name": "Gemini 4 Neon"}]
        conversation.apply_model(session, "gemini-4-neon", "high")
        self.assertEqual(conversation.current_model, "gemini-4-neon")
        self.assertEqual(self.server_state(session), ("gemini-4-neon", "high"))

    def test_base_only_catalog_clamps_xhigh_to_the_offered_level(self) -> None:
        conversation = self.conversation(key="apply-xhigh-clamp")
        session = self.live_session(conversation)
        session.models = [{"modelId": "gemini-4-neon", "name": "Gemini 4 Neon"}]
        conversation.apply_model(session, "gemini-4-neon", "xhigh")
        # The fake rejects the level the way agy does (-32602), so the provider
        # lands on the highest level the session offers - and remembers that one.
        self.assertEqual(self.server_state(session), ("gemini-4-neon", "high"))
        self.assertEqual(conversation.current_model, "gemini-4-neon")
        self.assertEqual(conversation.current_level, "high")
        record = conversation.store.load(conversation.profile, conversation.record_key)
        self.assertEqual(record.model, "gemini-4-neon")
        self.assertEqual(record.thinking, "high")
        # A resume of that record sees the accepted level, not the refused one,
        # so an effort-less turn has nothing to rewrite.
        resumed = self.resume(conversation)
        calls = self.record_calls(resumed)
        conversation.apply_model(resumed, "gemini-4-neon", "")
        self.assertEqual(calls, [])
        self.assertEqual(conversation.current_level, "high")

    def test_unknown_model_leaves_the_session_alone(self) -> None:
        conversation = self.conversation(key="apply-unknown")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-9-titan", "high")
        self.assertEqual(conversation.current_model, "")
        self.assertEqual(self.server_state(session), ("gemini-4-neon", "medium"))


class ResumeTest(_AgyFixture):
    """``session/load`` reports no ``availableModels``: the verified catalog must survive."""

    def test_resume_resolves_an_explicit_composite(self) -> None:
        conversation = self.conversation(key="resume-composite")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-4-neon", "medium")

        resumed = self.resume(conversation)
        self.assertEqual(resumed.session_id, session.session_id)
        self.assertIn("gemini-4-neon-xhigh", conversation._offered(resumed))
        conversation.apply_model(resumed, "gemini-4-neon-xhigh", "")
        self.assertEqual(conversation.current_model, "gemini-4-neon-xhigh")
        self.assertEqual(self.server_state(resumed), ("gemini-4-neon", "xhigh"))

    def test_resume_resolves_base_plus_the_thinking_level(self) -> None:
        conversation = self.conversation(key="resume-base")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-4-neon", "medium")

        resumed = self.resume(conversation)
        conversation.apply_model(resumed, "gemini-4-neon", "xhigh")
        self.assertEqual(conversation.current_model, "gemini-4-neon-xhigh")
        self.assertEqual(self.server_state(resumed), ("gemini-4-neon", "xhigh"))

    def test_resume_refreshes_the_catalog_when_nothing_is_cached(self) -> None:
        import os

        from agy_bridge_plugin import models
        from agy_bridge_plugin.config import cache_dir

        conversation = self.conversation(key="resume-refresh")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-4-neon", "medium")
        catalog = cache_dir() / "available_models.json"
        self.assertTrue(catalog.is_file())
        os.unlink(catalog)
        models.reset_probe_cache()

        resumed = self.resume(conversation)
        # Nothing cached: the client asked the server again, and the verified
        # siblings are on disk for the next resume.
        self.assertIn("gemini-4-neon-xhigh", conversation._offered(resumed))
        self.assertTrue(catalog.is_file())
        conversation.apply_model(resumed, "gemini-4-neon", "xhigh")
        self.assertEqual(self.server_state(resumed), ("gemini-4-neon", "xhigh"))

    def test_resume_survives_a_dead_catalog_probe(self) -> None:
        from agy_bridge_plugin import models
        from agy_bridge_plugin.config import cache_dir

        conversation = self.conversation(key="resume-probe-fails")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-3.8-flash-high", "")
        (cache_dir() / "available_models.json").unlink()
        models.reset_probe_cache()
        # Point the refresh at a server that dies on contact: the resumed turn
        # must still run, with the request left as the caller wrote it.
        conversation.command = sys.executable
        conversation.args = ["-c", "import sys; sys.exit(1)"]
        resumed = self.resume(conversation)
        self.assertEqual(conversation._offered(resumed), [])
        # The server reports the pair; with no catalog the composite is not a
        # name this runtime offers, so the base id is the current model and the
        # reported level is the current level.
        self.assertEqual(conversation.current_base, "gemini-3.8-flash")
        self.assertEqual(conversation.current_level, "high")
        self.assertEqual(conversation.current_model, "gemini-3.8-flash")
        calls = self.record_calls(resumed)
        conversation.apply_model(resumed, "gemini-3.8-flash", "")
        self.assertEqual(calls, [])


    def test_resume_ignores_a_catalog_prewarmed_by_another_runtime(self) -> None:
        """``AGY_BIN`` moved: runtime A's siblings are not runtime B's."""
        from agy_bridge_plugin import models

        from .acp_stub import RICH_MODEL_OPTION, stub_args

        # This conversation (runtime B, the fake) reports and persists its own
        # catalog, then A's probe overwrites the shared document.
        conversation = self.conversation(key="foreign-catalog")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-4-neon", "medium")
        self.assertIn("gemini-4-neon-xhigh", conversation._offered(session))
        models.probe_models(sys.executable, stub_args(RICH_MODEL_OPTION), cwd=str(ROOT))
        self.assertIn(
            "gemini-4-argon-xhigh",
            [row["id"] for row in models.cached_available_models(sys.executable, stub_args(RICH_MODEL_OPTION))],
        )

        # B resumes: A's catalog is a miss for B, so B probes B.
        models.reset_probe_cache()
        resumed = self.resume(conversation)
        offered = conversation._offered(resumed)
        self.assertIn("gemini-4-neon-xhigh", offered)
        self.assertNotIn("gemini-4-argon-xhigh", offered)
        conversation.apply_model(resumed, "gemini-4-neon-xhigh", "")
        self.assertEqual(conversation.current_model, "gemini-4-neon-xhigh")
        self.assertEqual(self.server_state(resumed), ("gemini-4-neon", "xhigh"))


class NoThinkingLevelOptionTest(_AgyFixture):
    """A runtime that exposes no ``thought_level`` option: the applied level is the record."""

    def setUp(self) -> None:
        super().setUp()
        from .acp_stub import no_level_session, stub_args

        self.payload = no_level_session(
            [("gemini-4-neon", "Gemini 4 Neon")],
            [
                ("gemini-4-neon-low", "Gemini 4 Neon (Low)"),
                ("gemini-4-neon-medium", "Gemini 4 Neon (Medium)"),
                ("gemini-4-neon-high", "Gemini 4 Neon (High)"),
                ("gemini-4-neon-xhigh", "Gemini 4 Neon (XHigh)"),
            ],
        )
        self.args = stub_args(self.payload)

    def test_xhigh_survives_an_effort_less_follow_up(self) -> None:
        conversation = self.conversation(key="no-level-xhigh", args=self.args)
        session = conversation.ensure_session()
        # The server reports no thinking-level option at all.
        self.assertEqual(session.config_value("thought_level"), "")
        conversation.apply_model(session, "gemini-4-neon", "xhigh")
        self.assertEqual(conversation.current_model, "gemini-4-neon-xhigh")
        calls = self.record_calls(session)
        conversation.apply_model(session, "gemini-4-neon", "")
        # Nothing re-selected: the known applied level stands, not the family's
        # strongest sibling chosen afresh, and not a downgrade.
        self.assertEqual(calls, [])
        self.assertEqual(conversation.current_model, "gemini-4-neon-xhigh")

    def test_a_fresh_session_defaults_to_medium_not_high(self) -> None:
        # With no option and no prior selection, an effort-less request must not
        # be read as "take the strongest level the family offers".
        conversation = self.conversation(key="no-level-fresh", args=self.args)
        session = conversation.ensure_session()
        conversation.apply_model(session, "gemini-4-neon", "")
        self.assertEqual(conversation.current_model, "gemini-4-neon-medium")
        self.assertEqual(conversation.current_level, "medium")

    def test_resume_restores_the_level_from_the_saved_composite_suffix(self) -> None:
        conversation = self.conversation(key="no-level-resume", args=self.args)
        session = conversation.ensure_session()
        conversation.apply_model(session, "gemini-4-neon", "xhigh")
        self.assertEqual(conversation.current_model, "gemini-4-neon-xhigh")

        resumed = self.resume(conversation)
        self.assertEqual(resumed.config_value("thought_level"), "")
        self.assertEqual(conversation.current_level, "xhigh")
        calls = self.record_calls(resumed)
        conversation.apply_model(resumed, "gemini-4-neon", "")
        self.assertEqual(calls, [])
        self.assertEqual(conversation.current_model, "gemini-4-neon-xhigh")

    def test_resume_restores_a_persisted_base_selection_level(self) -> None:
        from .acp_stub import no_level_session, stub_args

        # No composite siblings either: the selection went out as base + level
        # over the config options, so the record's thinking is the only witness.
        args = stub_args(no_level_session([("gemini-4-neon", "Gemini 4 Neon")], []))
        conversation = self.conversation(key="no-level-resume-thinking", args=args)
        session = conversation.ensure_session()
        conversation.apply_model(session, "gemini-4-neon", "high")
        self.assertEqual(conversation.current_model, "gemini-4-neon")
        self.assertEqual(conversation.current_level, "high")

        resumed = self.resume(conversation)
        self.assertEqual(resumed.config_value("thought_level"), "")
        self.assertEqual(conversation.current_level, "high")
        calls = self.record_calls(resumed)
        conversation.apply_model(resumed, "gemini-4-neon", "")
        self.assertEqual(calls, [])


class TurnCompletionKeepsLevelTest(_AgyFixture):
    """A finished turn must not erase the level a later resume reads back."""

    def test_the_recorded_thinking_level_survives_a_turn(self) -> None:
        from agy_bridge_plugin.client import AgyClient, _REGISTRY

        os.environ["FAKE_AGY_ECHO_PROMPT"] = "1"
        client = AgyClient(command=sys.executable, args=[FAKE], acp_cwd=str(ROOT))
        self.addCleanup(_REGISTRY.close)
        messages = [{"role": "user", "content": "keep the level"}]
        response = client.chat.completions.create(
            model="gemini-4-neon", messages=messages, reasoning_effort="high", stream=False
        )
        self.assertTrue(response.choices[0].message.content)
        conversation = _REGISTRY.snapshot()[0]
        self.assertEqual(conversation.current_model, "gemini-4-neon-high")
        record = conversation.store.load(conversation.profile, conversation.record_key)
        self.assertEqual(record.model, "gemini-4-neon-high")
        self.assertEqual(record.thinking, "high")


class ResumeSwitchModelTest(_AgyFixture):
    """An old thread resumes and a mid-conversation model switch reaches the server."""

    def test_resume_then_switch_base_model_mid_conversation(self) -> None:
        import tempfile
        from pathlib import Path

        methods = Path(tempfile.mkdtemp(dir=self._home.name)) / "methods.log"
        self.set_env(FAKE_AGY_TEXT="ok", FAKE_AGY_METHOD_LOG=str(methods))
        conversation = self.conversation(key="resume-switch")
        first = conversation.run(
            messages=[{"role": "user", "content": "first"}],
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        self.assertEqual(first["finish_reason"], "stop")
        conversation.close()

        # A new Conversation simulates a gateway restart: the durable record
        # resumes the native session, then the next turn switches model.
        methods.write_text("", encoding="utf-8")
        resumed = self.conversation(key="resume-switch")
        second = resumed.run(
            messages=[
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "second, with another model"},
            ],
            tools=[],
            model="gemini-3.8-flash",
            effort="high",
            timeout=30.0,
        )
        self.assertEqual(second["finish_reason"], "stop")
        self.assertEqual(resumed.current_model, "gemini-3.8-flash-high")
        self.assertEqual(self.server_state(resumed.session), ("gemini-3.8-flash", "high"))
        calls = methods.read_text(encoding="utf-8").splitlines()
        self.assertIn("session/load", calls)
        self.assertNotIn("session/new", calls)


class LifecycleFollowupTest(_AgyFixture):
    """Recovery keeps the requested model; transient resume keeps the record."""

    def test_recovery_reapplies_the_requested_model_and_effort(self) -> None:
        self.set_env(FAKE_AGY_TEXT="ok")
        conversation = self.conversation(key="recover-model")
        outcome = conversation.run(
            messages=[
                {"role": "user", "content": "earlier"},
                {"role": "assistant", "content": "stale answer"},
            ],
            tools=[],
            model="gemini-3.8-flash",
            effort="high",
            timeout=30.0,
        )
        self.assertEqual(outcome["finish_reason"], "stop")
        self.assertEqual(conversation.current_model, "gemini-3.8-flash-high")
        self.assertEqual(conversation.current_level, "high")
        self.assertEqual(
            self.server_state(conversation.session), ("gemini-3.8-flash", "high")
        )

    def test_cancel_during_recovery_model_selection_submits_no_prompt(self) -> None:
        import threading
        from pathlib import Path

        from agy_bridge_plugin.acp.transport import AcpTimeout

        methods = Path(self._home.name) / "recovery-cancel.log"
        self.set_env(FAKE_AGY_TEXT="ok", FAKE_AGY_METHOD_LOG=str(methods))
        conversation = self.conversation(key="recover-cancel")
        original_apply = conversation.apply_model
        calls = 0
        entered = threading.Event()
        release = threading.Event()

        def blocked_apply(session, model, effort) -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                entered.set()
                self.assertTrue(release.wait(5.0))
            return original_apply(session, model, effort)

        conversation.apply_model = blocked_apply  # type: ignore[method-assign]
        result: dict = {}

        def run_recovery() -> None:
            try:
                result["outcome"] = conversation.run(
                    messages=[
                        {"role": "user", "content": "earlier"},
                        {"role": "assistant", "content": "stale answer"},
                    ],
                    tools=[],
                    model="gemini-3.8-flash",
                    effort="high",
                    timeout=30.0,
                )
            except BaseException as exc:  # noqa: BLE001 - asserted below
                result["error"] = exc

        thread = threading.Thread(target=run_recovery, daemon=True)
        thread.start()
        self.assertTrue(entered.wait(5.0))
        conversation.cancel()
        release.set()
        thread.join(timeout=10.0)
        self.assertFalse(thread.is_alive())
        self.assertNotIn("outcome", result)
        self.assertIsInstance(result.get("error"), AcpTimeout)
        calls_log = methods.read_text(encoding="utf-8").splitlines()
        self.assertNotIn("session/prompt", calls_log)
        # The cancelled recovery must not leave an unseeded replacement record:
        # the next conversation rebuilds from the snapshot history.
        self.assertIsNone(
            conversation.store.load(conversation.profile, conversation.record_key)
        )
        self.set_env(FAKE_AGY_ECHO_PROMPT="1")
        resumed = self.conversation(key="recover-cancel")
        echoed = resumed.run(
            messages=[
                {"role": "user", "content": "HISTORY-MARKER-123"},
                {"role": "assistant", "content": "stale answer"},
                {"role": "user", "content": "new question after resume"},
            ],
            tools=[],
            model="gemini-3.8-flash",
            effort="high",
            timeout=30.0,
        )
        self.assertIn("HISTORY-MARKER-123", echoed["text"])
        self.assertIn("new question after resume", echoed["text"])

    def test_cancel_during_initial_model_selection_leaves_no_unseeded_record(self) -> None:
        import threading
        from pathlib import Path

        from agy_bridge_plugin.acp.transport import AcpTimeout

        methods = Path(self._home.name) / "first-select-cancel.log"
        self.set_env(FAKE_AGY_TEXT="ok", FAKE_AGY_METHOD_LOG=str(methods))
        conversation = self.conversation(key="first-select-cancel")
        original_apply = conversation.apply_model
        entered = threading.Event()
        release = threading.Event()

        def blocked_apply(session, model, effort) -> None:
            entered.set()
            self.assertTrue(release.wait(5.0))
            return original_apply(session, model, effort)

        conversation.apply_model = blocked_apply  # type: ignore[method-assign]
        result: dict = {}

        def run_first() -> None:
            try:
                result["outcome"] = conversation.run(
                    messages=[
                        {"role": "user", "content": "PRIOR-HISTORY-456"},
                        {"role": "assistant", "content": "prior answer"},
                        {"role": "user", "content": "current question"},
                    ],
                    tools=[],
                    model="gemini-3.8-flash",
                    effort="high",
                    timeout=30.0,
                )
            except BaseException as exc:  # noqa: BLE001 - asserted below
                result["error"] = exc

        thread = threading.Thread(target=run_first, daemon=True)
        thread.start()
        self.assertTrue(entered.wait(5.0))
        conversation.cancel()
        release.set()
        thread.join(timeout=10.0)
        self.assertFalse(thread.is_alive())
        self.assertNotIn("outcome", result)
        self.assertIsInstance(result.get("error"), AcpTimeout)
        calls_log = methods.read_text(encoding="utf-8").splitlines()
        self.assertNotIn("session/prompt", calls_log)
        self.assertIsNone(
            conversation.store.load(conversation.profile, conversation.record_key)
        )

        self.set_env(FAKE_AGY_ECHO_PROMPT="1")
        resumed = self.conversation(key="first-select-cancel")
        echoed = resumed.run(
            messages=[
                {"role": "user", "content": "PRIOR-HISTORY-456"},
                {"role": "assistant", "content": "prior answer"},
                {"role": "user", "content": "current question"},
            ],
            tools=[],
            model="gemini-3.8-flash",
            effort="high",
            timeout=30.0,
        )
        self.assertIn("PRIOR-HISTORY-456", echoed["text"])
        self.assertIn("current question", echoed["text"])

    def test_large_current_prompt_does_not_displace_cold_history_snapshot(self) -> None:
        self.set_env(FAKE_AGY_ECHO_PROMPT="1")
        conversation = self.conversation(key="cold-large-prompt")
        huge = "HUGE-CURRENT-" + ("x" * 80000)
        outcome = conversation.run(
            messages=[
                {"role": "user", "content": "KEEP-PRIOR-HISTORY-789"},
                {"role": "assistant", "content": "prior answer"},
                {"role": "user", "content": huge},
            ],
            tools=[],
            model="gemini-3.8-flash",
            effort="high",
            timeout=30.0,
        )
        self.assertIn("KEEP-PRIOR-HISTORY-789", outcome["text"])
        self.assertIn("HUGE-CURRENT-", outcome["text"])

    def test_transient_resume_closure_preserves_the_session_record(self) -> None:
        from agy_bridge_plugin.acp.session import AcpSession
        from agy_bridge_plugin.acp.transport import AcpClosed

        self.set_env(FAKE_AGY_TEXT="ok")
        conversation = self.conversation(key="transient-load")
        first = conversation.run(
            messages=[{"role": "user", "content": "save record"}],
            tools=[],
            model="gemini-4-neon",
            effort="medium",
            timeout=30.0,
        )
        self.assertEqual(first["finish_reason"], "stop")
        record = conversation.store.load(conversation.profile, conversation.record_key)
        self.assertIsNotNone(record)
        conversation.session = None
        with mock.patch.object(
            AcpSession, "load", side_effect=AcpClosed("child died during load")
        ):
            with self.assertRaises(AcpClosed):
                conversation.ensure_session()
        again = conversation.store.load(conversation.profile, conversation.record_key)
        self.assertIsNotNone(again)
        self.assertEqual(again.native_session_id, record.native_session_id)


class ServerUpdateReapplyTest(_AgyFixture):
    """A server-authored option update voids the reuse guard."""

    def push(self, session, *, model: str, level: str) -> None:
        import json

        options = json.loads(json.dumps(session.config_options))
        for option in options:
            if option.get("category") == "model":
                option["currentValue"] = model
            if option.get("category") == "thought_level":
                option["currentValue"] = level
        session.handle_notification(
            {
                "params": {
                    "sessionId": session.session_id,
                    "update": {"sessionUpdate": "config_option_update", "configOptions": options},
                }
            }
        )

    def test_an_explicit_selection_the_server_moved_is_sent_again(self) -> None:
        conversation = self.conversation(key="reapply-server")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-4-neon", "high")
        self.push(session, model="gemini-4-neon", level="low")
        calls = self.record_calls(session)
        conversation.apply_model(session, "gemini-4-neon", "high")
        self.assertEqual(calls, [("set_model", "gemini-4-neon-high")])
        self.assertEqual(self.server_state(session), ("gemini-4-neon", "high"))

    def test_an_update_to_the_same_selection_is_not_reapplied(self) -> None:
        conversation = self.conversation(key="reapply-agree")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-4-neon", "high")
        self.push(session, model="gemini-4-neon", level="high")
        calls = self.record_calls(session)
        conversation.apply_model(session, "gemini-4-neon", "high")
        self.assertEqual(calls, [])


class CompositeSuffixOnBaseOnlyCatalogTest(_AgyFixture):
    """A composite request keeps its suffix when the catalog lists only the base row."""

    def test_the_requested_suffix_wins_over_a_conflicting_effort(self) -> None:
        conversation = self.conversation(key="suffix-base-only")
        session = self.live_session(conversation)
        session.models = [{"modelId": "gemini-4-neon", "name": "Gemini 4 Neon"}]
        # ``-low`` is the request; Hermes says high. The suffix is the ask.
        conversation.apply_model(session, "gemini-4-neon-low", "high")
        self.assertEqual(conversation.current_model, "gemini-4-neon")
        self.assertEqual(conversation.current_level, "low")
        self.assertEqual(self.server_state(session), ("gemini-4-neon", "low"))

    def test_the_requested_suffix_wins_over_the_configured_level(self) -> None:
        conversation = self.conversation(key="suffix-config", thought_level="xhigh")
        session = self.live_session(conversation)
        session.models = [{"modelId": "gemini-4-neon", "name": "Gemini 4 Neon"}]
        conversation.apply_model(session, "gemini-4-neon-medium", "")
        self.assertEqual(self.server_state(session), ("gemini-4-neon", "medium"))

    def test_a_base_request_still_uses_the_effort(self) -> None:
        # The suffix rule is about the request, not a ban on Hermes' level.
        conversation = self.conversation(key="suffix-effort")
        session = self.live_session(conversation)
        session.models = [{"modelId": "gemini-4-neon", "name": "Gemini 4 Neon"}]
        conversation.apply_model(session, "gemini-4-neon", "high")
        self.assertEqual(self.server_state(session), ("gemini-4-neon", "high"))

    def test_a_dotted_id_keeps_its_suffix(self) -> None:
        # The server spells this family with a dot; the folded comparison must
        # match it, while the wire keeps the server's own spelling.
        conversation = self.conversation(key="suffix-dotted")
        session = self.live_session(conversation)
        session.models = [{"modelId": "gemini-3.8-flash", "name": "Gemini 3.8 Flash"}]
        conversation.apply_model(session, "gemini-3.8-flash-low", "high")
        self.assertEqual(conversation.current_model, "gemini-3.8-flash")
        self.assertEqual(conversation.current_level, "low")
        self.assertEqual(self.server_state(session), ("gemini-3.8-flash", "low"))

    def test_a_dashed_alias_of_a_dotted_id_keeps_its_suffix(self) -> None:
        conversation = self.conversation(key="suffix-dashed")
        session = self.live_session(conversation)
        session.models = [{"modelId": "gemini-3.8-flash", "name": "Gemini 3.8 Flash"}]
        # The picker's dash spelling of the same dotted id resolves identically.
        conversation.apply_model(session, "gemini-3-8-flash-medium", "high")
        self.assertEqual(self.server_state(session), ("gemini-3.8-flash", "medium"))


class ResumeReportsAnotherLevelTest(_AgyFixture):
    """A saved selection the server contradicts is not a selection in effect."""

    def payload(self):
        from .acp_stub import level_session, stub_args

        return stub_args(
            level_session(
                [("gemini-4-neon", "Gemini 4 Neon")],
                [
                    ("gemini-4-neon-low", "Gemini 4 Neon (Low)"),
                    ("gemini-4-neon-medium", "Gemini 4 Neon (Medium)"),
                    ("gemini-4-neon-high", "Gemini 4 Neon (High)"),
                ],
            )
        )

    def test_the_first_explicit_request_after_resume_is_sent(self) -> None:
        # The runtime pushed low while answering set_model, so the record says
        # high and the session runs low: the report is the truth to resume from.
        self.set_env(AGY_STUB_PUSH_DURING_SET_MODEL="1")
        args = self.payload()
        conversation = self.conversation(key="resume-conflict", args=args)
        session = conversation.ensure_session()
        conversation.apply_model(session, "gemini-4-neon", "high")
        record = conversation.store.load(conversation.profile, conversation.record_key)
        self.assertEqual(record.model, "gemini-4-neon-high")
        self.assertEqual(record.thinking, "high")

        resumed = self.resume(conversation)
        self.assertEqual(resumed.config_value("thought_level"), "low")
        self.assertEqual(conversation.current_level, "low")
        self.assertEqual(conversation.current_base, "gemini-4-neon")
        calls = self.record_calls(resumed)
        conversation.apply_model(resumed, "gemini-4-neon", "high")
        self.assertEqual(calls, [("set_model", "gemini-4-neon-high")])
        self.assertEqual(resumed.config_value("thought_level"), "high")

    def test_the_restored_state_arms_the_guard_without_a_rewrite(self) -> None:
        self.set_env(AGY_STUB_PUSH_DURING_SET_MODEL="1")
        conversation = self.conversation(key="resume-conflict-quiet", args=self.payload())
        session = conversation.ensure_session()
        conversation.apply_model(session, "gemini-4-neon", "high")
        resumed = self.resume(conversation)
        # The report said low: an effort-less turn agrees with it, so it is quiet.
        calls = self.record_calls(resumed)
        conversation.apply_model(resumed, "gemini-4-neon", "low")
        self.assertEqual(calls, [])

    def test_a_server_that_moved_models_resets_the_selection(self) -> None:
        import json

        conversation = self.conversation(key="resume-moved-model")
        session = self.live_session(conversation)
        conversation.apply_model(session, "gemini-4-neon", "high")
        # The next load reports a different base id and level.
        real_load = conversation.transport.request

        def load(request: str, params: dict, **kwargs):
            result = real_load(request, params, **kwargs)
            if request == "session/load" and isinstance(result, dict):
                options = json.loads(json.dumps(result.get("configOptions") or []))
                for option in options:
                    if option.get("category") == "model":
                        option["currentValue"] = "gemini-3.8-flash"
                    if option.get("category") == "thought_level":
                        option["currentValue"] = "low"
                result["configOptions"] = options
            return result

        conversation.transport.request = load  # type: ignore[method-assign]
        conversation.session = None
        resumed = conversation.ensure_session()
        self.assertEqual(conversation.current_base, "gemini-3.8-flash")
        self.assertEqual(conversation.current_level, "low")
        self.assertEqual(conversation.current_model, "gemini-3.8-flash-low")
        calls = self.record_calls(resumed)
        conversation.apply_model(resumed, "gemini-4-neon", "high")
        self.assertEqual(calls, [("set_model", "gemini-4-neon-high")])


class CatalogStampTest(_AgyFixture):
    """``session/new`` records its catalog under the runtime that reported it."""

    NEON = [("gemini-4-neon", "Gemini 4 Neon")]
    SIBLINGS = [
        ("gemini-4-neon-low", "Gemini 4 Neon (Low)"),
        ("gemini-4-neon-medium", "Gemini 4 Neon (Medium)"),
        ("gemini-4-neon-high", "Gemini 4 Neon (High)"),
        ("gemini-4-argon-xhigh", "Gemini 4 Argon (XHigh)"),
    ]

    def stub_conversation(self, key: str):
        from .acp_stub import RICH_MODEL_OPTION, stub_args

        args = stub_args(RICH_MODEL_OPTION)
        self.args = args
        return self.conversation(key=key, args=args)

    def test_session_new_stamps_the_catalog_for_its_runtime(self) -> None:
        import json

        from agy_bridge_plugin import models
        from agy_bridge_plugin.config import cache_dir

        conversation = self.stub_conversation("stamp-write")
        conversation.ensure_session()
        document = json.loads(
            (cache_dir() / "available_models.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            document["runtime"], models.runtime_identity(sys.executable, self.args)
        )
        self.assertIn("gemini-4-argon-xhigh", [row["id"] for row in document["models"]])

    def test_resume_uses_that_catalog_when_the_probe_cannot_answer(self) -> None:
        from agy_bridge_plugin import models

        from .acp_stub import no_level_session, stub_args

        args = stub_args(
            no_level_session(
                self.NEON,
                [
                    ("gemini-4-neon-medium", "Gemini 4 Neon (Medium)"),
                    ("gemini-4-neon-xhigh", "Gemini 4 Neon (XHigh)"),
                ],
            )
        )
        conversation = self.conversation(key="stamp-resume", args=args)
        session = conversation.ensure_session()
        conversation.apply_model(session, "gemini-4-neon", "medium")
        self.assertIn("gemini-4-neon-xhigh", conversation._offered(session))

        # The runtime stops reporting a catalog: a fresh probe would come back
        # empty, so only the stamp written by session/new can carry the resume.
        models.reset_probe_cache()
        self.set_env(AGY_STUB_BLIND="1")
        resumed = self.resume(conversation)
        self.assertEqual(
            conversation._offered(resumed), ["gemini-4-neon-medium", "gemini-4-neon-xhigh"]
        )
        conversation.apply_model(resumed, "gemini-4-neon-xhigh", "")
        self.assertEqual(conversation.current_model, "gemini-4-neon-xhigh")

    def test_an_empty_command_is_refused_by_the_cache_api(self) -> None:
        from agy_bridge_plugin import models

        with self.assertRaises(ValueError):
            models.runtime_identity("", ("acp", "--stdio"))
        with self.assertRaises(ValueError):
            models.record_available_models(
                [{"modelId": "gemini-4-neon-high", "name": "High"}], command=""
            )
        with self.assertRaises(ValueError):
            models.cached_available_models("")


class UpdateDuringSetModelTest(_AgyFixture):
    """An update delivered while ``set_model`` is in flight must not arm the guard."""

    def test_an_explicit_retry_is_sent_after_the_server_moved_mid_request(self) -> None:
        from .acp_stub import level_session, stub_args

        self.set_env(AGY_STUB_PUSH_DURING_SET_MODEL="1")
        args = stub_args(
            level_session(
                [("gemini-4-neon", "Gemini 4 Neon")],
                [
                    ("gemini-4-neon-low", "Gemini 4 Neon (Low)"),
                    ("gemini-4-neon-medium", "Gemini 4 Neon (Medium)"),
                    ("gemini-4-neon-high", "Gemini 4 Neon (High)"),
                ],
            )
        )
        conversation = self.conversation(key="push-during", args=args)
        session = conversation.ensure_session()
        conversation.apply_model(session, "gemini-4-neon", "high")
        # The server pushed low while answering: the snapshot does not confirm high.
        self.assertEqual(session.config_value("thought_level"), "low")
        self.assertEqual(conversation.current_model, "gemini-4-neon-high")
        calls = self.record_calls(session)
        conversation.apply_model(session, "gemini-4-neon", "high")
        self.assertEqual(calls, [("set_model", "gemini-4-neon-high")])

    def test_a_confirmation_still_arms_the_guard(self) -> None:
        from .acp_stub import level_session, stub_args

        args = stub_args(
            level_session(
                [("gemini-4-neon", "Gemini 4 Neon")],
                [
                    ("gemini-4-neon-medium", "Gemini 4 Neon (Medium)"),
                    ("gemini-4-neon-high", "Gemini 4 Neon (High)"),
                ],
            )
        )
        conversation = self.conversation(key="push-quiet", args=args)
        session = conversation.ensure_session()
        conversation.apply_model(session, "gemini-4-neon", "high")
        self.assertEqual(session.config_value("thought_level"), "high")
        calls = self.record_calls(session)
        conversation.apply_model(session, "gemini-4-neon", "high")
        self.assertEqual(calls, [])


class SessionConfigSyncTest(_AgyFixture):
    """``set_model`` answers empty; the local option snapshot follows it, not the other way round."""

    def test_a_composite_selection_is_folded_into_the_snapshot(self) -> None:
        conversation = self.conversation(key="sync-local")
        session = self.live_session(conversation)
        generation = session.config_generation
        self.assertTrue(session.set_model("gemini-4-neon-xhigh"))
        session.sync_model_selection(base="gemini-4-neon", level="xhigh", generation=generation)
        self.assertEqual(session.config_value("model"), "gemini-4-neon")
        self.assertEqual(session.config_value("thought_level"), "xhigh")
        self.assertGreater(session.config_generation, generation)

    def test_a_server_option_update_wins_over_the_local_fold_in(self) -> None:
        import json

        conversation = self.conversation(key="sync-server")
        session = self.live_session(conversation)
        generation = session.config_generation
        options = json.loads(json.dumps(session.config_options))
        for option in options:
            if option.get("category") == "model":
                option["currentValue"] = "gemini-3.8-flash"
            if option.get("category") == "thought_level":
                option["currentValue"] = "low"
        session.handle_notification(
            {
                "params": {
                    "sessionId": session.session_id,
                    "update": {"sessionUpdate": "config_option_update", "configOptions": options},
                }
            }
        )
        session.sync_model_selection(base="gemini-4-neon", level="xhigh", generation=generation)
        self.assertEqual(session.config_value("model"), "gemini-3.8-flash")
        self.assertEqual(session.config_value("thought_level"), "low")


class TransportKwargsTest(_AgyFixture):
    """The whole Hermes wire path: profile kwargs -> create() -> the server's level."""

    def test_transport_kwargs_select_xhigh_on_the_server(self) -> None:
        from agent.transports.chat_completions import ChatCompletionsTransport

        from agy_bridge_plugin.client import AgyClient, _REGISTRY

        kwargs = ChatCompletionsTransport().build_kwargs(
            "gemini-4-neon",
            [{"role": "user", "content": "say XANTH-9"}],
            None,
            provider_profile=PLUGIN.agy,
            provider_name="agy",
            base_url="acp://agy",
            reasoning_config={"enabled": True, "effort": "xhigh"},
            supports_reasoning=True,
        )
        self.assertEqual(kwargs["model"], "gemini-4-neon")
        self.assertEqual(kwargs["reasoning_effort"], "xhigh")
        self.assertNotIn("extra_body", kwargs)

        os.environ["FAKE_AGY_ECHO_PROMPT"] = "1"
        client = AgyClient(command=sys.executable, args=[FAKE], acp_cwd=str(ROOT))
        response = client.chat.completions.create(**kwargs, stream=False)
        self.assertIn("say XANTH-9", response.choices[0].message.content)
        conversation = _REGISTRY.snapshot()[0]
        self.assertEqual(conversation.current_model, "gemini-4-neon-xhigh")
        # Proof it rode the whole way: medium is the fake's opening level, and the
        # server itself reports the composite that was selected.
        self.assertEqual(self.server_state(conversation.session), ("gemini-4-neon", "xhigh"))


class ClientRoundTripTest(_AgyFixture):
    def test_base_model_with_effort_returns_text(self) -> None:
        from agy_bridge_plugin.client import AgyClient, _REGISTRY

        os.environ["FAKE_AGY_ECHO_PROMPT"] = "1"
        client = AgyClient(command=sys.executable, args=[FAKE], acp_cwd=str(ROOT))
        self.addCleanup(_REGISTRY.close)
        response = client.chat.completions.create(
            model="gemini-4-neon",
            messages=[{"role": "user", "content": "say COBALT-7731"}],
            reasoning_effort="medium",
            stream=False,
        )
        text = response.choices[0].message.content
        self.assertIn("say COBALT-7731", text)
        self.assertEqual(response.choices[0].finish_reason, "stop")
        conversation = _REGISTRY.snapshot()[0]
        self.assertEqual(conversation.current_model, "gemini-4-neon-medium")


if __name__ == "__main__":
    unittest.main()

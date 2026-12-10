from __future__ import annotations

import os
import sys
import unittest

from . import PLUGIN, ROOT as PLUGIN_ROOT
from .acp_stub import NO_MODEL_OPTION, stub_args


def fallback_ids() -> list[str]:
    from agy_bridge_plugin.models import fallback_rows

    return [row["id"] for row in fallback_rows()]


class ProviderRegistrationTest(unittest.TestCase):
    def setUp(self) -> None:
        import os
        import tempfile

        from agy_bridge_plugin import models

        self._home = tempfile.TemporaryDirectory()
        self._previous_home = os.environ.get("HERMES_HOME")
        os.environ["HERMES_HOME"] = self._home.name
        models.reset_probe_cache()
        self.addCleanup(models.reset_probe_cache)

    def tearDown(self) -> None:
        import os

        if self._previous_home is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = self._previous_home
        self._home.cleanup()

    def test_profile_registers(self) -> None:
        profile = PLUGIN.agy
        self.assertEqual(profile.name, "agy")
        self.assertEqual(profile.api_mode, "chat_completions")
        self.assertEqual(profile.auth_type, "external_process")
        self.assertEqual(profile.process_command, "agy")
        self.assertEqual(tuple(profile.process_args), ("acp", "--stdio"))
        self.assertTrue(profile.supports_streaming)

    def test_context_length_hook_follows_agy(self) -> None:
        import os
        import tempfile

        from agy_bridge_plugin import models

        with tempfile.TemporaryDirectory() as home:
            previous = os.environ.get("HERMES_HOME")
            os.environ["HERMES_HOME"] = home
            models.reset_context_cache()
            try:
                self.assertIsNone(PLUGIN.agy.get_model_context_length("gemini-4-neon-high"))
                models.record_context_size(1_048_576, "gemini-4-neon-high")
                self.assertEqual(
                    PLUGIN.agy.get_model_context_length("gemini-4-neon-high"), 1_048_576
                )
            finally:
                models.reset_context_cache()
                if previous is None:
                    os.environ.pop("HERMES_HOME", None)
                else:
                    os.environ["HERMES_HOME"] = previous

    def test_fallback_catalog_lists_the_base_models(self) -> None:
        from agy_bridge_plugin.models import FALLBACK_MODELS

        ids = [model_id for model_id, _label in FALLBACK_MODELS]
        self.assertEqual(
            ids,
            [
                "gemini-4-carbon",
                "gemini-4-neon",
                "gemini-4-hydrogen",
                "gemini-4-argon",
                "gemini-3.8-flash",
                "gemini-3.7-flash",
                "gemini-3.6-flash",
                "gemini-3.1-pro",
                "gemini-pro-orchestrator",
            ],
        )
        # The cold-start floor is base-only, like the live catalog.
        self.assertEqual(len(ids), 9)
        self.assertNotIn("gemini-4-neon-high", ids)

    def test_profile_surfaces_base_ids(self) -> None:
        ids = self.fake_profile().fetch_models()
        # The two base ids the fake's ``model`` option offers, no composite.
        self.assertEqual(ids, ["gemini-4-neon", "gemini-3.8-flash"])
        for model_id in ids or []:
            self.assertFalse(model_id.endswith(("-low", "-medium", "-high", "-xhigh")), model_id)

    def test_live_catalog_is_not_merged_with_the_fallback(self) -> None:
        """Hermes merges ``fallback_models`` into a *successful* live catalog."""
        from hermes_cli.models import merge_profile_catalog

        # The mergeable field stays empty: the floor is served by the hooks, so a
        # server offering two models lists two, not nine.
        self.assertEqual(PLUGIN.agy.fallback_models, ())
        profile = self.fake_profile()
        live = profile.fetch_models()
        self.assertEqual(live, ["gemini-4-neon", "gemini-3.8-flash"])
        merged = list(merge_profile_catalog("agy", profile, live) or [])
        self.assertEqual(merged, ["gemini-4-neon", "gemini-3.8-flash"])
        self.assertEqual(len(merged), 2)
        self.assertNotIn("gemini-4-neon-high", merged)
        self.assertNotIn("gemini-4-hydrogen", merged)

    def test_discovery_hooks_fall_to_the_floor_when_the_server_is_unavailable(self) -> None:
        dead = self.replace_process(sys.executable, ("-c", "import sys; sys.exit(1)"))
        self.assertEqual([row["id"] for row in dead.discover_models() or []], fallback_ids())
        self.assertEqual(dead.fetch_models(), fallback_ids())

    def test_setup_status_accepts_a_live_catalog_without_a_model_option(self) -> None:
        from agy_bridge_plugin import models

        stub = self.replace_process(sys.executable, tuple(stub_args(NO_MODEL_OPTION)))
        status = stub.setup_status()
        # The server answered with availableModels only: signed in, no picker rows.
        self.assertTrue(status["available"])
        self.assertTrue(status["logged_in"])
        self.assertEqual(status["detail"], "")
        # The picker still gets the verified floor, because the server listed no
        # base model, and that floor is not what proved the login.
        self.assertEqual(stub.fetch_models(), fallback_ids())
        self.assertEqual(models.cached_picker_rows(), models.fallback_rows())

    def test_setup_status_rechecks_a_runtime_that_stopped_answering(self) -> None:
        """Discovery's success may not stand in for a status check five minutes later."""
        from .acp_stub import RICH_MODEL_OPTION, stub_args

        runtime = self.replace_process(sys.executable, tuple(stub_args(RICH_MODEL_OPTION)))
        # Discovery (and the first status render) sees a live server, and caches
        # that probe for the picker's use.
        self.assertTrue(runtime.setup_status()["logged_in"])
        self.assertEqual(runtime.fetch_models(), ["gemini-4-neon"])

        os.environ["AGY_STUB_SILENT"] = "1"
        self.addCleanup(os.environ.pop, "AGY_STUB_SILENT")
        # Same command and argv, so an in-process cache would answer from the
        # earlier success. Status must ask the runtime again.
        status = runtime.setup_status()
        self.assertTrue(status["available"])
        self.assertFalse(status["logged_in"])
        self.assertIn("did not answer", status["detail"])

    def test_setup_status_is_not_proved_by_cached_rows(self) -> None:
        import json
        import sys
        import time

        from agy_bridge_plugin.config import cache_dir

        # A full, fresh picker cache on disk says nothing about this server.
        path = cache_dir() / "models.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "version": 2,
                    "fetched_at": time.time(),
                    "models": [{"id": "gemini-4-neon", "label": "Gemini 4 Neon"}],
                }
            ),
            encoding="utf-8",
        )
        dead = self.replace_process(sys.executable, ("-c", "import sys; sys.exit(1)"))
        status = dead.setup_status()
        self.assertTrue(status["available"])
        self.assertFalse(status["logged_in"])
        self.assertIn("did not answer", status["detail"])

    def replace_process(self, command: str, args: tuple[str, ...]):
        import dataclasses

        from agy_bridge_plugin import models

        models.reset_probe_cache()
        self.addCleanup(models.reset_probe_cache)
        return dataclasses.replace(PLUGIN.agy, process_command=command, process_args=args)

    def fake_profile(self):
        return self.replace_process(sys.executable, (str(PLUGIN_ROOT / "tests" / "fake_agy.py"),))

    def test_reasoning_effort_reaches_the_client_kwargs(self) -> None:
        profile = PLUGIN.agy
        # A Hermes effort setting rides top-level as reasoning_effort.
        self.assertEqual(
            profile.build_api_kwargs_extras(reasoning_config={"enabled": True, "effort": "medium"}),
            ({}, {"reasoning_effort": "medium"}),
        )
        # The thinking toggle off is an explicit request, not "no opinion".
        self.assertEqual(
            profile.build_api_kwargs_extras(reasoning_config={"enabled": False, "effort": "high"}),
            ({}, {"reasoning_effort": "none"}),
        )
        # Unset (None) and effort-less configs send nothing.
        self.assertEqual(profile.build_api_kwargs_extras(reasoning_config=None), ({}, {}))
        self.assertEqual(
            profile.build_api_kwargs_extras(reasoning_config={"enabled": True}), ({}, {})
        )

    def test_setup_reasoning_efforts_is_declared(self) -> None:
        # ``setup_reasoning_efforts`` is a dataclass field: a subclass method of
        # the same name would be shadowed by the generated __init__.
        picker = PLUGIN.agy.setup_reasoning_efforts
        self.assertTrue(callable(picker))
        self.assertEqual(picker("gemini-4-neon"), ("low", "medium", "high", "xhigh"))
        self.assertEqual(picker("gemini-3.1-pro-high"), ("low", "high"))
        self.assertEqual(picker("gemini-3.8-flash"), ("low", "medium", "high"))
        self.assertEqual(picker("gemini-pro-orchestrator"), ("low", "medium", "high"))


if __name__ == "__main__":
    unittest.main()

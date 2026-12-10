from __future__ import annotations

import json
import sys
import time
import unittest

from . import ROOT
from .acp_stub import MIXED_MODEL_OPTION, NO_MODEL_OPTION, stub_args

FAKE = str(ROOT / "tests" / "fake_agy.py")


class ModelCatalogTest(unittest.TestCase):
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

    def write_cache(self, document: dict, *, stale: bool = False) -> None:
        """Drop a raw ``models.json`` into the plugin cache (a legacy, un-versioned write)."""
        import os
        import time

        from agy_bridge_plugin.config import cache_dir

        path = cache_dir() / "models.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        body = {"fetched_at": time.time() - (9999.0 if stale else 0.0), **document}
        path.write_text(json.dumps(body), encoding="utf-8")
        os.chmod(path, 0o600)

    def test_discovery_lists_base_models_only(self) -> None:
        from agy_bridge_plugin.models import discover_models

        rows = discover_models(sys.executable, [FAKE], cwd=str(ROOT), use_cache=False)
        ids = [row["id"] for row in rows]
        # The two base ids the fake's ``model`` config option offers …
        self.assertEqual(ids, ["gemini-4-neon", "gemini-3.8-flash"])
        self.assertEqual([row["label"] for row in rows], ["Gemini 4 Neon", "Gemini 3.8 Flash"])
        # … and none of the composite siblings it publishes in availableModels.
        for composite in (
            "gemini-4-neon-high",
            "gemini-4-neon-medium",
            "gemini-4-neon-xhigh",
            "gemini-3.8-flash-high",
            "gemini-3.8-flash-low",
        ):
            self.assertNotIn(composite, ids)

    def test_discovery_drops_a_composite_the_server_lists(self) -> None:
        from agy_bridge_plugin.models import discover_models

        rows = discover_models(
            sys.executable, stub_args(MIXED_MODEL_OPTION), cwd=str(ROOT), use_cache=False
        )
        # A base row and its own sibling are one model at two thinking levels.
        self.assertEqual([row["id"] for row in rows], ["gemini-4-neon"])

    def test_legacy_composite_cache_is_never_a_picker_source(self) -> None:
        from agy_bridge_plugin.models import discover_models, fallback_rows

        legacy = {
            "models": [
                {"id": "gemini-4-neon-high", "label": "Gemini 4 Neon (High)"},
                {"id": "gemini-4-neon", "label": "Gemini 4 Neon"},
            ]
        }
        # Fresh: a version-1 document is a cache miss, so the live base list wins
        # and the legacy composite never reaches the picker.
        self.write_cache(legacy)
        rows = discover_models(sys.executable, [FAKE], cwd=str(ROOT))
        self.assertEqual([row["id"] for row in rows], ["gemini-4-neon", "gemini-3.8-flash"])
        # Stale: a server that lists no base model falls to the verified floor,
        # never to the legacy composites on disk.
        self.write_cache(legacy, stale=True)
        self.assertEqual(
            discover_models(
                sys.executable, stub_args(NO_MODEL_OPTION), cwd=str(ROOT), fallback=False
            ),
            [],
        )
        rows = discover_models(sys.executable, stub_args(NO_MODEL_OPTION), cwd=str(ROOT))
        self.assertEqual([row["id"] for row in rows], [row["id"] for row in fallback_rows()])

    def test_cache_documents_split_picker_rows_from_verified_siblings(self) -> None:
        from agy_bridge_plugin import models
        from agy_bridge_plugin.config import cache_dir

        rows = models.discover_models(sys.executable, [FAKE], cwd=str(ROOT), use_cache=False)
        picker = json.loads((cache_dir() / "models.json").read_text(encoding="utf-8"))
        self.assertEqual(picker["version"], 2)
        self.assertEqual([row["id"] for row in picker["models"]], [row["id"] for row in rows])
        # The server's composite siblings are cached in their own document, so a
        # resume can honour an explicit -xhigh without the picker listing it.
        available = json.loads((cache_dir() / "available_models.json").read_text(encoding="utf-8"))
        self.assertEqual(available["version"], 2)
        self.assertIn("gemini-4-neon-xhigh", [row["id"] for row in available["models"]])
        self.assertEqual(
            [row["id"] for row in models.cached_available_models(sys.executable, [FAKE])],
            [row["id"] for row in available["models"]],
        )
        self.assertEqual(
            [row["id"] for row in models.cached_picker_rows()], [row["id"] for row in rows]
        )

    def test_available_catalog_is_scoped_to_the_runtime_that_reported_it(self) -> None:
        import os

        from agy_bridge_plugin import models
        from agy_bridge_plugin.config import cache_dir

        models.record_available_models(
            [{"modelId": "gemini-4-neon-xhigh", "name": "Gemini 4 Neon (XHigh)"}],
            command="agy-a",
            args=("acp", "--stdio"),
        )
        document = json.loads((cache_dir() / "available_models.json").read_text(encoding="utf-8"))
        self.assertEqual(
            document["runtime"], models.runtime_identity("agy-a", ("acp", "--stdio"))
        )
        # Same runtime: a hit.
        self.assertEqual(
            [row["id"] for row in models.cached_available_models("agy-a", ["acp", "--stdio"])],
            ["gemini-4-neon-xhigh"],
        )
        # A different binary (AGY_BIN switch) or a different argv: a miss, so the
        # resume probes that runtime instead of trusting a foreign catalog.
        self.assertEqual(models.cached_available_models("agy-b", ("acp", "--stdio")), [])
        self.assertEqual(models.cached_available_models("agy-a", ("acp",)), [])
        self.assertEqual(models.cached_available_models("agy-a", ()), [])
        self.assertNotEqual(
            models.runtime_identity("agy-a", ("acp",)), models.runtime_identity("agy-b", ("acp",))
        )
        # An unversioned (legacy, unscoped) document is a miss too.
        (cache_dir() / "available_models.json").write_text(
            json.dumps(
                {
                    "version": 2,
                    "fetched_at": time.time(),
                    "models": [{"id": "gemini-4-neon-high", "label": "High"}],
                }
            ),
            encoding="utf-8",
        )
        os.chmod(cache_dir() / "available_models.json", 0o600)
        self.assertEqual(models.cached_available_models("agy-a", ("acp", "--stdio")), [])

    def test_server_without_a_model_option_falls_back_to_the_base_floor(self) -> None:
        from agy_bridge_plugin.models import discover_models, fallback_rows

        rows = discover_models(
            sys.executable, stub_args(NO_MODEL_OPTION), cwd=str(ROOT), use_cache=False
        )
        self.assertEqual([row["id"] for row in rows], [row["id"] for row in fallback_rows()])
        self.assertNotIn("gemini-4-neon-high", [row["id"] for row in rows])
        # ``fallback=False`` is how a login probe tells the floor from a live answer.
        self.assertEqual(
            discover_models(
                sys.executable,
                stub_args(NO_MODEL_OPTION),
                cwd=str(ROOT),
                use_cache=False,
                fallback=False,
            ),
            [],
        )

    def test_composite_resolution(self) -> None:
        from agy_bridge_plugin.models import resolve_model

        offered = ["gemini-4-neon-high", "gemini-4-neon-medium", "gemini-3.8-flash-low"]
        self.assertEqual(resolve_model("gemini-4-neon-high", offered), "gemini-4-neon-high")
        self.assertEqual(resolve_model("gemini-4-neon-medium", offered), "gemini-4-neon-medium")
        self.assertEqual(resolve_model("gemini-4-neon", offered), "gemini-4-neon-high")
        self.assertEqual(resolve_model("gemini-4-neon", offered, effort="medium"), "gemini-4-neon-medium")
        self.assertEqual(resolve_model("gemini-4-neon", offered, effort="high"), "gemini-4-neon-high")
        self.assertEqual(resolve_model("gemini-3.8-flash-low", offered), "gemini-3.8-flash-low")
        self.assertEqual(resolve_model("gemini-3-8-flash-low", offered), "gemini-3.8-flash-low")
        self.assertEqual(resolve_model("nope", offered), "")

    def test_base_plus_level_resolves_to_the_exact_composite(self) -> None:
        from agy_bridge_plugin.models import resolve_model

        offered = [
            "gemini-4-neon-low",
            "gemini-4-neon-medium",
            "gemini-4-neon-high",
            "gemini-4-neon-xhigh",
        ]
        self.assertEqual(resolve_model("gemini-4-neon", offered, effort="low"), "gemini-4-neon-low")
        self.assertEqual(
            resolve_model("gemini-4-neon", offered, effort="medium"), "gemini-4-neon-medium"
        )
        self.assertEqual(
            resolve_model("gemini-4-neon", offered, effort="high"), "gemini-4-neon-high"
        )
        self.assertEqual(
            resolve_model("gemini-4-neon", offered, effort="xhigh"), "gemini-4-neon-xhigh"
        )
        # The dot/dash spelling of a base id is the same model.
        self.assertEqual(
            resolve_model("gemini-4.neon", offered, effort="xhigh"), "gemini-4-neon-xhigh"
        )

    def test_a_base_row_beside_its_siblings_does_not_mask_them(self) -> None:
        from agy_bridge_plugin.models import resolve_model

        # A catalog that mixes the base row with one sibling (a resumed session
        # seeded from a picker cache, a server that lists both):
        # base + xhigh must reach the sibling, not the masked base row.
        offered = ["gemini-4-neon", "gemini-4-neon-xhigh"]
        self.assertEqual(resolve_model("gemini-4-neon", offered, effort="xhigh"), "gemini-4-neon-xhigh")
        self.assertEqual(resolve_model("gemini-4-neon", offered, effort="high"), "gemini-4-neon-xhigh")
        self.assertEqual(resolve_model("gemini-4-neon", offered), "gemini-4-neon")
        self.assertEqual(resolve_model("gemini-4-neon-xhigh", offered), "gemini-4-neon-xhigh")
        # A composite the server omits resolves inside its own family.
        self.assertEqual(resolve_model("gemini-4-neon-medium", offered), "gemini-4-neon-xhigh")

    def test_unoffered_level_falls_back_to_the_nearest(self) -> None:
        from agy_bridge_plugin.models import resolve_model

        # gemini-3.1-pro only ships -low/-high: an unoffered level takes the
        # closest one, and an equal gap goes to the lower level.
        pro = ["gemini-3.1-pro-low", "gemini-3.1-pro-high"]
        self.assertEqual(resolve_model("gemini-3.1-pro", pro, effort="medium"), "gemini-3.1-pro-low")
        self.assertEqual(resolve_model("gemini-3.1-pro", pro, effort="xhigh"), "gemini-3.1-pro-high")
        # The flash family stops at high.
        flash = ["gemini-3.8-flash-low", "gemini-3.8-flash-medium", "gemini-3.8-flash-high"]
        self.assertEqual(
            resolve_model("gemini-3.8-flash", flash, effort="xhigh"), "gemini-3.8-flash-high"
        )
        self.assertEqual(
            resolve_model("gemini-3.8-flash", flash, effort="low"), "gemini-3.8-flash-low"
        )
        # A single-sibling family has one answer.
        self.assertEqual(
            resolve_model("gemini-4-carbon", ["gemini-4-carbon-high"], effort="low"),
            "gemini-4-carbon-high",
        )

    def test_reasoning_levels_per_family(self) -> None:
        from agy_bridge_plugin.models import reasoning_levels_for

        self.assertEqual(
            reasoning_levels_for("gemini-4-neon"), ("low", "medium", "high", "xhigh")
        )
        self.assertEqual(
            reasoning_levels_for("gemini-4-carbon-high"), ("low", "medium", "high", "xhigh")
        )
        self.assertEqual(reasoning_levels_for("gemini-3.8-flash"), ("low", "medium", "high"))
        self.assertEqual(reasoning_levels_for("gemini-3.7-flash"), ("low", "medium", "high"))
        self.assertEqual(reasoning_levels_for("gemini-3.6-flash-low"), ("low", "medium", "high"))
        self.assertEqual(reasoning_levels_for("gemini-3.1-pro"), ("low", "high"))
        self.assertEqual(reasoning_levels_for("gemini-3-1-pro-high"), ("low", "high"))
        # An id that merely starts with the Pro family is not the Pro model.
        self.assertEqual(reasoning_levels_for("gemini-3.1-proxy"), ("low", "medium", "high"))
        self.assertEqual(reasoning_levels_for("gemini-3.1-proxy-high"), ("low", "medium", "high"))
        self.assertEqual(reasoning_levels_for("gemini-3.1-production"), ("low", "medium", "high"))
        self.assertEqual(reasoning_levels_for("gemini-pro-orchestrator"), ("low", "medium", "high"))
        self.assertEqual(reasoning_levels_for(""), ("low", "medium", "high"))
        self.assertEqual(reasoning_levels_for("some-new-model"), ("low", "medium", "high"))

    def test_split_level(self) -> None:
        from agy_bridge_plugin.models import split_level

        self.assertEqual(split_level("gemini-4-neon-xhigh"), ("gemini-4-neon", "xhigh"))
        self.assertEqual(split_level("gemini-pro-orchestrator"), ("", ""))


if __name__ == "__main__":
    unittest.main()


class ContextLengthTest(unittest.TestCase):
    def setUp(self) -> None:
        import os
        import tempfile

        from agy_bridge_plugin import models

        self._home = tempfile.TemporaryDirectory()
        self._previous_home = os.environ.get("HERMES_HOME")
        os.environ["HERMES_HOME"] = self._home.name
        models.reset_context_cache()

    def tearDown(self) -> None:
        import os

        from agy_bridge_plugin import models

        models.reset_context_cache()
        if self._previous_home is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = self._previous_home
        self._home.cleanup()

    def test_unreported_window_is_none_not_guessed(self) -> None:
        from agy_bridge_plugin.models import context_length_for

        self.assertIsNone(context_length_for("gemini-4-neon-high"))

    def test_reported_size_is_used_and_persisted(self) -> None:
        from agy_bridge_plugin import models

        models.record_context_size(1_048_576, "gemini-4-neon-high")
        self.assertEqual(models.context_length_for("gemini-4-neon-high"), 1_048_576)
        self.assertIsNone(models.context_length_for("gemini-3.8-flash-low"))
        # A fresh process reloads the same value from disk.
        models.reset_context_cache()
        self.assertEqual(models.context_length_for("gemini-4-neon-high"), 1_048_576)

    def test_base_id_finds_a_composite_sibling_window(self) -> None:
        from agy_bridge_plugin import models

        models.record_context_size(1_048_576, "gemini-4-neon-high")
        self.assertEqual(models.context_length_for("gemini-4-neon"), 1_048_576)

    def test_zero_and_blank_are_ignored(self) -> None:
        from agy_bridge_plugin import models

        models.record_context_size(0, "gemini-4-neon-high")
        models.record_context_size(1_048_576, "")
        self.assertIsNone(models.context_length_for("gemini-4-neon-high"))

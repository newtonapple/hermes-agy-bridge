"""Test package bootstrap: make the Hermes runtime modules importable.

The plugin is loaded by Hermes from ``$HERMES_HOME/plugins/model-providers``;
unit tests import the same ``providers`` seam directly.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_AGENT_DIR = os.environ.get("HERMES_AGENT_DIR", "").strip() or str(Path.home() / ".hermes" / "hermes-agent")
if Path(_AGENT_DIR).is_dir() and _AGENT_DIR not in sys.path:
    sys.path.insert(0, _AGENT_DIR)

import importlib.util  # noqa: E402


def load_plugin():
    name = "agy_bridge_plugin"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


PLUGIN = load_plugin()

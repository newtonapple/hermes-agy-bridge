#!/usr/bin/env python3
"""Quota-light live check of the agy provider without Hermes.

Tests one text turn and (optionally) a second turn on the same native
session. Bridge tools need the Hermes host loop, so they are exercised through
`hermes --provider agy ...` instead.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = Path(os.environ.get("HERMES_AGENT_DIR") or (Path.home() / ".hermes" / "hermes-agent"))


def _load():
    if AGENT_DIR.is_dir() and str(AGENT_DIR) not in sys.path:
        sys.path.insert(0, str(AGENT_DIR))
    spec = importlib.util.spec_from_file_location(
        "agy_bridge_plugin", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["agy_bridge_plugin"] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemini-3.8-flash-low")
    parser.add_argument("--prompt", default="Reply with exactly: AGY_OK")
    parser.add_argument("--second", default="", help="optional second-turn prompt")
    parser.add_argument(
        "--restart",
        action="store_true",
        help="drop the warm child between turns so turn 2 must session/load",
    )
    parser.add_argument("--cwd", default=str(ROOT))
    args = parser.parse_args()

    _load()
    from agy_bridge_plugin.client import AgyClient

    client = AgyClient(command="agy", args=["acp", "--stdio"], acp_cwd=args.cwd)
    messages = [{"role": "user", "content": args.prompt}]
    started = time.time()
    first = client.chat.completions.create(model=args.model, messages=messages, stream=False)
    text = first.choices[0].message.content
    usage = first.usage
    print(f"turn1 {time.time() - started:.1f}s finish={first.choices[0].finish_reason}")
    print(f"text={text!r}")
    print(
        "usage="
        + str(
            {
                "input": getattr(usage, "prompt_tokens", 0),
                "output": getattr(usage, "completion_tokens", 0),
                "cached": getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0),
            }
        )
    )
    if args.second and args.restart:
        from agy_bridge_plugin.client import _REGISTRY

        _REGISTRY.close()
        print("registry closed; turn 2 must resume via session/load")
    if args.second:
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": args.second})
        started = time.time()
        second = client.chat.completions.create(model=args.model, messages=messages, stream=False)
        print(f"turn2 {time.time() - started:.1f}s finish={second.choices[0].finish_reason}")
        print(f"text2={second.choices[0].message.content!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""A stub ``agy acp`` server whose replies are supplied as data.

Discovery, resume and login status all need a server that answers *something
specific: a base-model option, a composite catalog, no option at all. Writing
one Python file per shape would bury the point of each test, so the stub reads
its ``session/new`` payload from argv and the tests pass dicts.
"""

from __future__ import annotations

import json
from typing import Any

_STUB_SCRIPT = """
import json, os, sys

if os.environ.get("AGY_STUB_SILENT") == "1":
    # Present, but answers nothing: the shape of a signed-out runtime.
    sys.exit(1)

BLIND = os.environ.get("AGY_STUB_BLIND") == "1"
PUSH = os.environ.get("AGY_STUB_PUSH_DURING_SET_MODEL") == "1"
NEW = json.loads(sys.argv[1])
OPTIONS = json.loads(json.dumps(NEW.get("configOptions") or []))
LEVELS = ("xhigh", "high", "medium", "low")
SESSION_ID = str(NEW.get("sessionId") or "stub-1")


def send(payload):
    print(json.dumps(payload), flush=True)


def update(options):
    send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": SESSION_ID,
          "update": {"sessionUpdate": "config_option_update", "configOptions": options}}})


def set_current(name, value):
    # A runtime may not expose the option at all; then it records nothing.
    for option in OPTIONS:
        if option.get("id") == name or option.get("category") == name:
            option["currentValue"] = value


while True:
    line = sys.stdin.readline()
    if not line:
        break
    try:
        message = json.loads(line)
    except ValueError:
        continue
    request_id, method = message.get("id"), message.get("method")
    params = message.get("params") or {}
    if method == "initialize":
        answer = {"protocolVersion": 1}
    elif method == "session/new":
        # BLIND: the runtime answers, and reports neither catalog nor options.
        answer = {"sessionId": SESSION_ID} if BLIND else NEW
    elif method == "session/load":
        # Like agy: a resume reports options, never availableModels.
        answer = {"sessionId": str(params.get("sessionId") or SESSION_ID),
                  "configOptions": OPTIONS}
    elif method == "session/set_model":
        requested = str(params.get("modelId") or "")
        chosen = requested
        for level in LEVELS:
            if requested.endswith("-" + level):
                chosen = requested[: -(len(level) + 1)]
                set_current("model", chosen)
                set_current("thought_level", level)
                break
        else:
            set_current("model", requested)
        if PUSH:
            # The server moves the selection on its own while the request is in
            # flight, and its answer carries no options to confirm the ask. Once:
            # a retry after that is expected to stick.
            moved = json.loads(json.dumps(OPTIONS))
            for option in moved:
                if option.get("category") == "model":
                    option["currentValue"] = chosen
                if option.get("category") == "thought_level":
                    option["currentValue"] = "low"
            update(moved)
            set_current("thought_level", "low")
            PUSH = False
        answer = {}
    elif method == "session/set_config_option":
        config_id = str(params.get("configId") or "")
        value = str(params.get("value") or "")
        if config_id == "thought_level" and value == "xhigh":
            send({"jsonrpc": "2.0", "id": request_id,
                  "error": {"code": -32602, "message": "Thinking level xhigh is not offered"}})
            continue
        if config_id in ("model", "thought_level", "mode"):
            set_current(config_id, value)
        answer = {"configOptions": OPTIONS}
    elif method == "session/close":
        answer = {}
    else:
        continue
    send({"jsonrpc": "2.0", "id": request_id, "result": answer})
"""


def stub_args(new_result: dict[str, Any]) -> list[str]:
    """Process args for a stub whose ``session/new`` answer is exactly *new_result*."""
    return ["-c", _STUB_SCRIPT, json.dumps(new_result, ensure_ascii=True)]


def model(id_: str, name: str) -> dict[str, str]:
    """One ``models.availableModels`` entry."""
    return {"modelId": id_, "name": name}


def model_option(values: list[tuple[str, str]], current: str = "") -> dict[str, Any]:
    """The session's ``model`` config option, the picker's only source."""
    return {
        "id": "model",
        "name": "Model",
        "category": "model",
        "type": "select",
        "currentValue": current or (values[0][0] if values else ""),
        "options": [{"value": value, "name": label} for value, label in values],
    }


def level_option(values: list[tuple[str, str]], current: str = "medium") -> dict[str, Any]:
    """The session's ``thought_level`` config option."""
    return {
        "id": "thought_level",
        "name": "Thinking Level",
        "category": "thought_level",
        "type": "select",
        "currentValue": current,
        "options": [{"value": value, "name": label} for value, label in values],
    }


def mode_option(current: str = "default") -> dict[str, Any]:
    return {
        "id": "mode",
        "name": "Mode",
        "category": "mode",
        "type": "select",
        "currentValue": current,
        "options": [{"value": "default", "name": "Default"}],
    }


def base_only_session(values: list[tuple[str, str]], *, with_level: bool = True) -> dict[str, Any]:
    """A runtime whose catalog lists base rows and no composite sibling at all."""
    options = [model_option(values), mode_option()]
    if with_level:
        options.insert(
            1,
            level_option(
                [("low", "Low"), ("medium", "Medium"), ("high", "High")], current="medium"
            ),
        )
    return {
        "sessionId": "stub-4",
        "models": {"availableModels": [model(value, label) for value, label in values]},
        "configOptions": options,
    }


def no_level_session(values: list[tuple[str, str]], siblings: list[tuple[str, str]]) -> dict[str, Any]:
    """A runtime that exposes no ``thought_level`` option, only composite ids."""
    return {
        "sessionId": "stub-5",
        "models": {
            "availableModels": [model(sibling, name) for sibling, name in siblings],
            "currentModelId": values[0][0],
        },
        "configOptions": [model_option(values), mode_option()],
    }


def level_session(
    values: list[tuple[str, str]],
    siblings: list[tuple[str, str]],
    *,
    levels: list[tuple[str, str]] | None = None,
    current: str = "medium",
) -> dict[str, Any]:
    """A runtime with both axes: composite siblings and a ``thought_level`` option."""
    return {
        "sessionId": "stub-6",
        "models": {
            "availableModels": [model(sibling, name) for sibling, name in siblings],
            "currentModelId": values[0][0],
        },
        "configOptions": [
            model_option(values),
            level_option(levels or [("low", "Low"), ("medium", "Medium"), ("high", "High")], current=current),
            mode_option(),
        ],
    }


#: A server that answers composite siblings and no ``model`` option: nothing to
#: list, yet a live answer (login evidence).
NO_MODEL_OPTION: dict[str, Any] = {
    "sessionId": "stub-1",
    "models": {"availableModels": [model("gemini-4-neon-high", "Gemini 4 Neon (High)")]},
    "configOptions": [],
}

#: A runtime with both axes: a base-model option and composite siblings, with an
#: id no other runtime publishes.
RICH_MODEL_OPTION: dict[str, Any] = {
    "sessionId": "stub-3",
    "models": {
        "availableModels": [
            model("gemini-4-neon-low", "Gemini 4 Neon (Low)"),
            model("gemini-4-neon-medium", "Gemini 4 Neon (Medium)"),
            model("gemini-4-neon-high", "Gemini 4 Neon (High)"),
            model("gemini-4-argon-xhigh", "Gemini 4 Argon (XHigh)"),
        ]
    },
    "configOptions": [model_option([("gemini-4-neon", "Gemini 4 Neon")])],
}


def base_only_option(values: list[tuple[str, str]]) -> dict[str, Any]:
    """A session that lists base rows and no composite sibling at all."""
    return {
        "sessionId": "stub-4",
        "models": {"availableModels": [model(value, label) for value, label in values]},
        "configOptions": [model_option(values)],
    }

#: A server that mixes a composite into its base-model option.
MIXED_MODEL_OPTION: dict[str, Any] = {
    "sessionId": "stub-2",
    "models": {
        "availableModels": [
            model("gemini-4-neon", "Gemini 4 Neon"),
            model("gemini-4-neon-xhigh", "Gemini 4 Neon (XHigh)"),
        ]
    },
    "configOptions": [
        model_option(
            [("gemini-4-neon", "Gemini 4 Neon"), ("gemini-4-neon-xhigh", "Gemini 4 Neon (XHigh)")]
        )
    ],
}

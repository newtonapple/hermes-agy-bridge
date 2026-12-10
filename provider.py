"""Provider profile for the official `agy` ACP runtime.

The plugin registers exactly one profile, ``agy``. It launches only the
installed ``agy`` binary, never reads credential files, and never calls a
Google endpoint directly.
"""

from __future__ import annotations

import os
import shutil
from typing import Any

from providers.base import ProviderProfile

from . import models as model_catalog


def _vision_capabilities() -> dict[str, dict[str, bool]]:
    """Per-model vision for Hermes' image routing.

    The provider-wide ``supports_vision`` flag is not consulted for user
    attachments. ``model_capabilities`` is the seam that reaches
    ``agent/models_dev`` and makes ``image_input_mode: auto`` choose native
    image parts instead of the text describe path.
    """
    capabilities: dict[str, dict[str, bool]] = {}
    for model_id, _label in model_catalog.FALLBACK_MODELS:
        capabilities[model_id] = {"supports_vision": True}
        for level in ("low", "medium", "high", "xhigh"):
            capabilities[f"{model_id}-{level}"] = {"supports_vision": True}
    return capabilities


def _binary() -> str:
    return os.environ.get("AGY_BIN", "").strip() or "agy"


def _setup_reasoning_efforts(model: str) -> tuple[str, ...]:
    """Levels the ``hermes model`` effort picker offers for *model*.

    A field, not a method: ``ProviderProfile`` declares ``setup_reasoning_efforts``
    as a dataclass field, so its generated ``__init__`` assigns the instance
    attribute and shadows a subclass method of the same name.
    """
    return model_catalog.reasoning_levels_for(model)


class AgyProfile(ProviderProfile):
    def create_client(self, **client_kwargs: Any) -> Any:
        from .client import AgyClient

        if not client_kwargs.get("command"):
            client_kwargs["command"] = self.process_command
        if not client_kwargs.get("args"):
            client_kwargs["args"] = list(self.process_args)
        if not client_kwargs.get("base_url"):
            client_kwargs["base_url"] = self.base_url
        return AgyClient(**client_kwargs)

    def get_model_context_length(self, model: str) -> int | None:
        """agy's own reported window for this model, or None before it reports one."""
        return model_catalog.context_length_for(model)

    def live_context_length(self, model: str, *, api_key: str = "", base_url: str = "") -> int | None:
        del api_key, base_url
        return model_catalog.context_length_for(model)

    def discover_models(self, **kwargs: Any) -> list[dict[str, Any]] | None:
        """Base ids for the picker: the live server's list, else the verified floor.

        The floor is served from here rather than declared as ``fallback_models``,
        because Hermes merges that field into a *successful* live catalog: nine
        curated ids would reappear beside a server that offers two, and any
        legacy composite among them would put the thinking levels back in the
        list this picker is meant to hide.
        """
        try:
            rows = model_catalog.discover_models(self.process_command, self.process_args)
        except Exception:  # noqa: BLE001 - a cold/absent CLI degrades to the floor
            rows = []
        return rows or model_catalog.fallback_rows()

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 20.0,
    ) -> list[str] | None:
        del api_key, base_url, timeout
        rows = self.discover_models()
        if not rows:
            return None
        return [str(row.get("id") or "").strip() for row in rows if row.get("id")] or None

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict[str, Any] | None = None,
        **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Hermes' thinking control rides top-level as ``reasoning_effort``.

        The ACP facade has no extra_body, so the split here is the one the
        transport merges straight into ``create(...)``; the client maps the
        effort onto the model's composite sibling / thinking level.
        ``enabled is False`` is an explicit off request: agy has no "no
        thinking" level, so it reaches the client as ``none`` and lands on the
        floor level there.
        """
        if not isinstance(reasoning_config, dict):
            return {}, {}
        if reasoning_config.get("enabled") is False:
            return {}, {"reasoning_effort": "none"}
        effort = str(reasoning_config.get("effort") or "").strip().lower()
        return {}, ({"reasoning_effort": effort} if effort else {})

    def setup_status(self, **kwargs: Any) -> dict[str, Any] | None:
        binary = self.process_command
        found = shutil.which(binary) or (
            str((os.path.expanduser("~/.local/bin") + "/" + binary))
            if os.path.isfile(os.path.expanduser(f"~/.local/bin/{binary}"))
            else None
        )
        if not found:
            return {
                "available": False,
                "logged_in": False,
                "plan": "",
                "detail": "The official `agy` CLI is not installed; install it from antigravity.google/cli.",
            }
        try:
            # Login evidence is a live answer, never a cached or curated picker
            # list: a server that reports ``availableModels`` without a ``model``
            # option is signed in, and the floor is only a floor. ``allow_cache``
            # stays off: discovery's probe may not stand in for a status check of
            # a runtime that has stopped answering.
            catalog = model_catalog.probe_models(binary, self.process_args, allow_cache=False)
            logged_in = catalog.answered
        except Exception:  # noqa: BLE001 - status surface must not raise
            logged_in = False
        return {
            "available": True,
            "logged_in": logged_in,
            "plan": "",
            "detail": "" if logged_in else "The official `agy` runtime did not answer; run `agy` once to sign in.",
        }


agy = AgyProfile(
    name="agy",
    # The pre-existing antigravity-acp plugin also claims the `agy` alias.
    # This self-alias, registered after that plugin (install dir sorts last),
    # makes `agy` resolve here. Keep `antigravity-acp` reachable by its own name.
    aliases=("agy",),
    display_name="Antigravity (agy)",
    description="Google Antigravity through the official `agy acp` runtime",
    api_mode="chat_completions",
    env_vars=(),
    base_url="acp://agy",
    auth_type="external_process",
    supports_streaming=True,
    # User images ride ACP image blocks. Tool-result images are not forwarded.
    supports_vision=True,
    supports_vision_tool_messages=False,
    model_capabilities=_vision_capabilities(),
    process_command=_binary(),
    process_args=("acp", "--stdio"),
    process_command_env_vars=("AGY_BIN",),
    # Per-model thinking ladder for the setup picker (see _setup_reasoning_efforts).
    setup_reasoning_efforts=_setup_reasoning_efforts,
    # Deliberately no argv env override: production always launches
    # `agy acp --stdio`, keeping the official-runtime boundary pinned.
    # ``fallback_models`` stays empty for the same reason: Hermes merges it into a
    # successful live catalog, and ``discover_models`` serves the verified floor
    # itself when the live answer is unavailable.
    fallback_models=(),
)

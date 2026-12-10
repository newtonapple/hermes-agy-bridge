"""Hermes model-provider plugin: Google Antigravity via the official `agy acp`."""

from __future__ import annotations

from providers import register_provider

from .provider import agy

register_provider(agy)

__all__ = ["agy"]

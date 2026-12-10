"""Live model discovery and selection for the ``agy`` runtime.

The picker lists the server's own base models, the ``model`` entry of
``session.configOptions`` from one ``session/new``, and Hermes' thinking level
picks the composite ``-low/-medium/-high/-xhigh`` sibling inside
``models.availableModels``, exactly like ``agy`` itself does. Composite ids stay
accepted when they are requested explicitly (old configs, resumed sessions),
they are just no longer listed. Nothing is invented.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .acp.session import AcpSession, INITIALIZE_PARAMS
from .acp.transport import AcpError, AcpTransport
from .config import cache_dir

#: The 9 base models agy 1.5.27 lists, verified against its own picker. Only a
#: picker floor for a cold/offline start; a live discovery result replaces it.
FALLBACK_MODELS: tuple[tuple[str, str], ...] = (
    ("gemini-4-carbon", "Gemini 4 Carbon"),
    ("gemini-4-neon", "Gemini 4 Neon"),
    ("gemini-4-hydrogen", "Gemini 4 Hydrogen"),
    ("gemini-4-argon", "Gemini 4 Argon"),
    ("gemini-3.8-flash", "Gemini 3.8 Flash"),
    ("gemini-3.7-flash", "Gemini 3.7 Flash"),
    ("gemini-3.6-flash", "Gemini 3.6 Flash"),
    ("gemini-3.1-pro", "Gemini 3.1 Pro"),
    ("gemini-pro-orchestrator", "Orchestrator"),
)

_CACHE_TTL_SECONDS = 300.0
#: The level ``agy`` opens a fresh session with when it reports none. Its
#: ``thought_level`` option carries it, and a runtime that exposes no such
#: option still starts here, never on the family's strongest sibling.
DEFAULT_THOUGHT_LEVEL = "medium"
#: Cache-document version. Version 1 (the pre base-picker format) cached the
#: server's composite ``availableModels`` as the picker list, so a version-1
#: document is a miss for both caches, never a source of picker rows.
_CACHE_VERSION = 2
_PICKER_CACHE_FILE = "models.json"
_AVAILABLE_CACHE_FILE = "available_models.json"
_LEVELS = ("low", "medium", "high", "xhigh")
#: Ordering for "nearest offered level": the rank gap decides, a tie goes low.
_LEVEL_RANK = {level: index for index, level in enumerate(_LEVELS)}

# The thinking levels each family publishes as composite siblings.
_GEMINI_4_LEVELS = ("low", "medium", "high", "xhigh")
_PRO_LEVELS = ("low", "high")
_STANDARD_LEVELS = ("low", "medium", "high")

# agy does not publish a context window in ``session/new`` or ``agy models``.
# Its only authoritative source is the ``usage_update.size`` frame emitted
# during a turn (1,048,576 on agy 1.5.27). Cache that per model, persisted, so
# Hermes' compaction follows what agy actually reports and never invents a
# window before the server has spoken.
_context_cache: dict[str, int] | None = None
_context_lock = threading.Lock()

# The last successful live probe, shared process-wide and keyed by the exact
# command it answered (see probe_models).
_probe: tuple[tuple[str, tuple[str, ...]], LiveCatalog] | None = None
_probe_at = 0.0
_probe_lock = threading.Lock()
_PROBE_TTL_SECONDS = 300.0


def _context_path() -> Path:
    return cache_dir() / "context.json"


def _load_context_cache() -> dict[str, int]:
    global _context_cache
    if _context_cache is not None:
        return _context_cache
    data: dict[str, int] = {}
    try:
        raw = json.loads(_context_path().read_text(encoding="utf-8"))
        models = raw.get("models") if isinstance(raw, dict) else None
        if isinstance(models, dict):
            for key, value in models.items():
                if isinstance(key, str) and isinstance(value, int) and value > 0:
                    data[key] = value
    except (OSError, ValueError):
        pass
    _context_cache = data
    return data


def reset_context_cache() -> None:
    """Drop the in-process view (tests and a profile home switch)."""
    global _context_cache
    with _context_lock:
        _context_cache = None


def record_context_size(size: object, model: str = "") -> None:
    """Persist the ACP ``usage_update.size`` agy reported for *model*."""
    global _context_cache
    try:
        value = int(size or 0)
    except (TypeError, ValueError):
        return
    key = str(model or "").strip()
    if value <= 0 or not key:
        return
    with _context_lock:
        cache = dict(_load_context_cache())
        if cache.get(key) == value:
            return
        cache[key] = value
        _context_cache = cache
        path = _context_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"updated_at": time.time(), "models": cache}, ensure_ascii=True),
                encoding="utf-8",
            )
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
        except OSError:
            pass


def context_length_for(model: str) -> int | None:
    """The window agy reported for *model*, or None before agy has reported one."""
    cache = _load_context_cache()
    key = str(model or "").strip()
    if key in cache:
        return cache[key]
    folded = normalize_model_id(key)
    for candidate in (folded, folded.replace("-", ".")):
        if candidate in cache:
            return cache[candidate]
    # The agent may ask for the base id while the session selected a composite
    # sibling (``gemini-4-neon`` vs ``gemini-4-neon-high``); the window is the
    # same family value agy reported.
    if folded:
        for candidate, value in cache.items():
            if normalize_model_id(candidate).startswith(folded + "-"):
                return value
    return None


def _cache_path(name: str) -> Path:
    return cache_dir() / name


def _picker_path() -> Path:
    return _cache_path(_PICKER_CACHE_FILE)


def _available_path() -> Path:
    return _cache_path(_AVAILABLE_CACHE_FILE)


def _clean_rows(rows: object, *, base_only: bool) -> list[dict[str, str]]:
    """Usable ``{id,label}`` rows; composites drop out of a base-only list.

    A stale composite in a picker list is not cosmetic: Hermes would offer
    ``gemini-4-neon-high`` next to ``gemini-4-neon``, and the pair is one model
    at two thinking levels.
    """
    if not isinstance(rows, list):
        return []
    clean: list[dict[str, str]] = []
    seen: set[str] = set()
    for entry in rows:
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("id") or "").strip()
        if not model_id or model_id in seen:
            continue
        if base_only and split_level(model_id)[1]:
            continue
        seen.add(model_id)
        clean.append({"id": model_id, "label": str(entry.get("label") or model_id).strip()})
    return clean


def _read_rows(
    path: Path,
    *,
    base_only: bool,
    allow_stale: bool = False,
    expect_runtime: str = "",
) -> list[dict[str, str]] | None:
    """Rows from a versioned cache document; any other version is a cache miss.

    ``expect_runtime`` also requires the document to have been reported by that
    command/argv; a foreign runtime is a miss, not a fallback.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict) or raw.get("version") != _CACHE_VERSION:
        return None
    if expect_runtime and str(raw.get("runtime") or "") != expect_runtime:
        return None
    fetched_at = raw.get("fetched_at")
    rows = raw.get("models")
    if not isinstance(fetched_at, (int, float)) or not isinstance(rows, list):
        return None
    if not allow_stale and time.time() - float(fetched_at) > _CACHE_TTL_SECONDS:
        return None
    return _clean_rows(rows, base_only=base_only) or None


def _write_rows(path: Path, rows: list[dict[str, str]], *, runtime: str = "") -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        document: dict[str, Any] = {
            "version": _CACHE_VERSION,
            "fetched_at": time.time(),
            "models": rows,
        }
        if runtime:
            document["runtime"] = runtime
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(document, ensure_ascii=True), encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except OSError:
        pass


def runtime_identity(command: str, args: Sequence[str] | tuple[str, ...] = ()) -> str:
    """Stable id for one ``agy`` runtime: its command and argv, hashed.

    A catalog is a property of the binary that reported it. ``AGY_BIN`` can
    point at a different install (a nightly, a second account's CLI), and that
    runtime's siblings are not this one's, so the identity is stamped on the
    catalog and a mismatch reads as a cache miss. An empty command is refused:
    a catalog stamped by nothing is a catalog every runtime misses, and the
    writer that produced it silently overwrites a valid one.
    """
    binary = str(command or "").strip()
    if not binary:
        raise ValueError("agy catalog cache needs the runtime command that reported it")
    material = json.dumps([binary, [str(item) for item in args]], ensure_ascii=True)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


def _read_picker_cache(allow_stale: bool = False) -> list[dict[str, str]] | None:
    return _read_rows(_picker_path(), base_only=True, allow_stale=allow_stale)


def record_available_models(
    entries: object, *, command: str, args: Sequence[str] | tuple[str, ...] = ()
) -> None:
    """Persist the composite siblings a live ``session/new`` reported, for that runtime.

    ``session/load`` omits ``availableModels``, so the verified siblings are kept
    apart from the picker rows: the picker must stay base-only, and a resume
    needs the composites to honour an explicit ``-xhigh`` request. Accepts the
    server's ``{modelId,name}`` frames and the plugin's own ``{id,label}`` rows.
    """
    if not isinstance(entries, list):
        return
    rows: list[dict[str, str]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("modelId") or entry.get("value") or entry.get("id") or "").strip()
        if not model_id:
            continue
        label = entry.get("name") or entry.get("label") or model_id
        rows.append({"id": model_id, "label": str(label).strip()})
    clean = _clean_rows(rows, base_only=False)
    if clean:
        _write_rows(_available_path(), clean, runtime=runtime_identity(command, args))


def cached_available_models(
    command: str, args: Sequence[str] | tuple[str, ...] = ()
) -> list[dict[str, str]]:
    """The verified ``availableModels`` of *this* runtime; [] for any other, stale included.

    A catalog stamped by a different command/argv is a miss, not a fallback: the
    siblings ``agy`` A published may not exist on ``agy`` B, and an invented
    sibling is a selection the server will refuse.
    """
    return _read_rows(
        _available_path(),
        base_only=False,
        allow_stale=True,
        expect_runtime=runtime_identity(command, args),
    ) or []


def _rows_from_session(session: AcpSession) -> list[dict[str, str]]:
    """The base models from the session's ``model`` config option, in server order.

    Composites are dropped even if a server lists them: they are the
    thinking-level axis Hermes owns, and a composite next to its base id is the
    same model twice.
    """
    rows: list[dict[str, str]] = []
    for option in session.config_options:
        if not isinstance(option, dict):
            continue
        category = str(option.get("category") or "").strip().lower()
        config_id = str(option.get("id") or "").strip().lower()
        if category != "model" and config_id != "model":
            continue
        entries = option.get("options")
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            model_id = str(entry.get("value") or "").strip()
            if not model_id:
                continue
            rows.append({"id": model_id, "label": str(entry.get("name") or model_id).strip()})
    return _clean_rows(rows, base_only=True)


def _available_rows_from_session(session: AcpSession) -> list[dict[str, str]]:
    """The server's ``models.availableModels``, composite siblings included."""
    rows: list[dict[str, str]] = []
    for entry in session.models:
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("modelId") or entry.get("value") or "").strip()
        if not model_id:
            continue
        rows.append({"id": model_id, "label": str(entry.get("name") or model_id).strip()})
    return _clean_rows(rows, base_only=False)


@dataclass(frozen=True)
class LiveCatalog:
    """What one live ``initialize`` + ``session/new`` answered.

    ``base_rows`` is the picker's list; ``available_rows`` is the full sibling
    catalog. Either one alone is proof the server answered: a runtime that
    reports ``availableModels`` without a ``model`` option is signed in.
    """

    base_rows: list[dict[str, str]] = field(default_factory=list)
    available_rows: list[dict[str, str]] = field(default_factory=list)

    @property
    def answered(self) -> bool:
        return bool(self.base_rows or self.available_rows)


def probe_models(
    command: str,
    args: list[str] | tuple[str, ...] = (),
    *,
    cwd: str | None = None,
    timeout: float = 60.0,
    allow_cache: bool = True,
) -> LiveCatalog:
    """One ``initialize`` + ``session/new``; never a prompt.

    A successful probe is cached in-process for ``_PROBE_TTL_SECONDS``: status
    surfaces render repeatedly and every cold probe spawns the CLI. A failed
    probe is never cached, so the sign-in wizard re-checks immediately.
    """
    global _probe, _probe_at
    key = (str(command), tuple(str(item) for item in args))
    if allow_cache:
        with _probe_lock:
            entry = _probe
            if (
                entry is not None
                and entry[0] == key
                and time.time() - _probe_at <= _PROBE_TTL_SECONDS
            ):
                return entry[1]
    transport = AcpTransport(command, args, cwd=cwd or os.getcwd())
    try:
        transport.start()
        transport.request("initialize", INITIALIZE_PARAMS, timeout=timeout)
        session = AcpSession.new(transport, cwd=cwd or os.getcwd(), timeout=timeout)
        catalog = LiveCatalog(
            base_rows=_rows_from_session(session),
            available_rows=_available_rows_from_session(session),
        )
        try:
            session.close(timeout=5.0)
        except AcpError:
            pass
    finally:
        transport.close()
    if not catalog.answered:
        return catalog
    with _probe_lock:
        _probe, _probe_at = (key, catalog), time.time()
    if catalog.base_rows:
        _write_rows(_picker_path(), catalog.base_rows)
    record_available_models(catalog.available_rows, command=command, args=args)
    return catalog


def reset_probe_cache() -> None:
    """Drop the in-process probe cache (tests, a profile home switch)."""
    global _probe, _probe_at
    with _probe_lock:
        _probe, _probe_at = None, 0.0


def discover_models(
    command: str,
    args: list[str] | tuple[str, ...] = (),
    *,
    cwd: str | None = None,
    timeout: float = 60.0,
    use_cache: bool = True,
    fallback: bool = True,
) -> list[dict[str, str]]:
    """The picker's base models only; never a composite sibling.

    ``fallback`` supplies the verified floor when the server listed no ``model``
    option, so the picker is never empty. Pass ``fallback=False`` to tell a live
    answer apart from the floor.
    """
    if use_cache:
        cached = _read_picker_cache()
        if cached:
            return cached
    catalog = probe_models(command, args, cwd=cwd, timeout=timeout, allow_cache=use_cache)
    if catalog.base_rows:
        return catalog.base_rows
    stale = _read_picker_cache(allow_stale=True)
    if stale:
        return stale
    return fallback_rows() if fallback else []


def fallback_rows() -> list[dict[str, str]]:
    return [{"id": model_id, "label": label} for model_id, label in FALLBACK_MODELS]


def cached_picker_rows() -> list[dict[str, str]]:
    """Last known live base catalog (stale allowed), else the verified floor."""
    return _read_picker_cache(allow_stale=True) or fallback_rows()


def normalize_model_id(value: str) -> str:
    """Fold the picker's dash/dot spellings onto agy's ids."""
    folded = str(value or "").strip().lower().replace("_", "-").replace(".", "-")
    while "--" in folded:
        folded = folded.replace("--", "-")
    return folded


def _aliases(model_id: str) -> set[str]:
    raw = str(model_id or "").strip()
    folded = normalize_model_id(raw)
    return {raw, folded, folded.replace("-", "."), folded.replace(".", "-")}


def _siblings(offered: list[str], base: str) -> dict[str, str]:
    """``{level: offered id}`` for the composite siblings of *base*."""
    found: dict[str, str] = {}
    for candidate in offered:
        folded = normalize_model_id(candidate)
        if not folded.startswith(base + "-"):
            continue
        sibling_base, level = split_level(folded)
        if level and sibling_base == base:
            found.setdefault(level, candidate)
    return found


def _nearest_level(levels: dict[str, str], wanted: str) -> str:
    """The offered level closest to *wanted*; an equal gap resolves to the lower one."""
    ranked = [level for level in levels if level in _LEVEL_RANK]
    if not ranked:
        return ""
    gap = _LEVEL_RANK[wanted]
    return min(ranked, key=lambda level: (abs(_LEVEL_RANK[level] - gap), _LEVEL_RANK[level]))


def resolve_model(requested: str, available: list[str], *, effort: str = "") -> str:
    """Pick the exact offered id for a request, or ``""``.

    Priority, in order: an exact composite request wins as written; a base id
    (or a composite the server does not list) plus a level resolves to that
    family's sibling at the **nearest offered level**, an equal gap going to the
    lower level; only then the base id itself, so a catalog that mixes a base id
    with its siblings never masks the level that was asked for.
    """
    offered = [str(item).strip() for item in available if str(item).strip()]
    wanted = str(requested or "").strip()
    if not offered or not wanted:
        return ""
    wanted_folded = normalize_model_id(wanted)
    wanted_base, wanted_level = split_level(wanted_folded)
    if wanted_level:
        for candidate in offered:
            if normalize_model_id(candidate) == wanted_folded:
                return candidate
        # An exact composite the server does not list: resolve its own level
        # against the family, ignoring an effort the request already answered.
        base, level = wanted_base, wanted_level
    else:
        base, level = wanted_folded, str(effort or "").strip().lower()
    siblings = _siblings(offered, base)
    if level in _LEVELS:
        if level in siblings:
            return siblings[level]
        nearest = _nearest_level(siblings, level)
        if nearest:
            return siblings[nearest]
    for candidate in offered:
        if normalize_model_id(candidate) == base:
            return candidate
    for level_name in ("high", "xhigh", "medium", "low"):
        if level_name in siblings:
            return siblings[level_name]
    return ""


def reasoning_levels_for(model: str) -> tuple[str, ...]:
    """The thinking levels to offer for *model* (base id, composite id or alias)."""
    folded = normalize_model_id(model)
    base, _level = split_level(folded)
    family = base or folded
    if family.startswith("gemini-4-"):
        return _GEMINI_4_LEVELS
    if family == "gemini-3-1-pro":
        return _PRO_LEVELS
    return _STANDARD_LEVELS


def split_level(model_id: str) -> tuple[str, str]:
    """``gemini-4-neon-high`` -> ``("gemini-4-neon", "high")``; no level -> ("", "")."""
    folded = normalize_model_id(model_id)
    for level in sorted(_LEVELS, key=len, reverse=True):
        if folded.endswith("-" + level):
            return folded[: -(len(level) + 1)], level
    return "", ""


def effort_to_level(effort: Any) -> str:
    value = str(effort or "").strip().lower()
    return {
        "none": "low",
        "minimal": "low",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "xhigh": "xhigh",
        "max": "xhigh",
        "ultra": "xhigh",
    }.get(value, "")

"""Configuration loading.

Configs are plain YAML so they can be diffed and version-controlled, but they
are accessed through a small wrapper that supports dotted lookup with defaults
(``cfg.get("ball.kalman.process_noise", 12.0)``). That keeps call sites readable
and means an optional key missing from a user's config is not a crash.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import yaml

from cricketvision.constants import CONFIG_DIR, PROJECT_ROOT

_MISSING = object()


class Config(Mapping):
    """Mapping with dotted-path access and safe defaults."""

    __slots__ = ("_data", "_source")

    def __init__(self, data: dict[str, Any] | None = None, source: Path | None = None):
        self._data: dict[str, Any] = data or {}
        self._source = source

    # --- Mapping protocol ---------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        value = self.get(key, _MISSING)
        if value is _MISSING:
            raise KeyError(key)
        return value

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        origin = self._source.name if self._source else "<dict>"
        return f"Config({origin}, keys={sorted(self._data)})"

    # --- Dotted access ------------------------------------------------------
    def get(self, path: str, default: Any = None) -> Any:
        """Look up a dotted path, e.g. ``cfg.get("tracking.roles.enabled", True)``."""
        node: Any = self._data
        for part in path.split("."):
            if isinstance(node, Config):
                node = node._data
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return Config(node) if isinstance(node, dict) else node

    def section(self, path: str) -> Config:
        """Return a sub-config; an empty Config if the path is absent."""
        node = self.get(path, {})
        if isinstance(node, Config):
            return node
        return Config(node if isinstance(node, dict) else {})

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def merged(self, other: Mapping[str, Any]) -> Config:
        """Return a new Config with ``other`` deep-merged on top of this one."""
        return Config(_deep_merge(self.to_dict(), dict(other)), self._source)

    @property
    def source(self) -> Path | None:
        return self._source


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(name_or_path: str | Path) -> Config:
    """Load a YAML config by name (``"inference"``) or by path.

    Bare names resolve against ``configs/``; the ``.yaml`` suffix is optional.
    """
    path = Path(name_or_path)
    if not path.suffix:
        path = path.with_suffix(".yaml")
    if not path.is_absolute() and not path.exists():
        candidate = CONFIG_DIR / path.name
        if candidate.exists():
            path = candidate
        elif (PROJECT_ROOT / path).exists():
            path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(
            f"Config not found: {name_or_path!r} (looked in {CONFIG_DIR} and {PROJECT_ROOT})"
        )
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must contain a YAML mapping at the top level")
    return Config(data, path)


def resolve_path(value: str | Path | None, *, must_exist: bool = False) -> Path | None:
    """Resolve a config path against the project root.

    Relative paths in configs are always relative to the project root, not the
    process working directory -- otherwise ``make api`` and
    ``python scripts/run_pipeline.py`` would disagree about where ``models/`` is.
    """
    if value in (None, "", "null"):
        return None
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if must_exist and not path.exists():
        raise FileNotFoundError(f"Required path does not exist: {path}")
    return path


def env_override(cfg: Config, mapping: Mapping[str, str]) -> Config:
    """Overlay environment variables onto a config.

    ``mapping`` maps env var name -> dotted config path, e.g.
    ``{"CV_DETECTOR_WEIGHTS": "detection.weights"}``.
    """
    overrides: dict[str, Any] = {}
    for env_name, dotted in mapping.items():
        raw = os.environ.get(env_name)
        if raw in (None, ""):
            continue
        node = overrides
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _coerce(raw)
    return cfg.merged(overrides) if overrides else cfg


def _coerce(raw: str) -> Any:
    lowered = raw.strip().lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    if lowered in {"none", "null", ""}:
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw

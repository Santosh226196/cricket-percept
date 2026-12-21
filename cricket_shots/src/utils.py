"""Small shared helpers used across the cricket_shots package."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


def project_root() -> Path:
    """Return the repository root (the parent of ``cricket_shots``)."""
    return Path(__file__).resolve().parents[2]


def package_root() -> Path:
    """Return the ``cricket_shots`` package directory."""
    return Path(__file__).resolve().parents[1]


def config_path(name: str) -> Path:
    """Resolve a config filename inside ``cricket_shots/configs``."""
    return package_root() / "configs" / name


def clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` into the inclusive ``[low, high]`` range."""
    return max(low, min(high, value))


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide, returning ``default`` when the denominator is effectively zero."""
    if not math.isfinite(float(denominator)) or abs(float(denominator)) < 1e-9:
        return default
    return float(numerator) / float(denominator)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection-over-union for two ``[x1, y1, x2, y2]`` boxes."""
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1, iy1 = max(ax1, bx1), max(ay1, ay2)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    union += max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union -= inter
    return safe_div(inter, union)


def read_jsonl(path: str | Path) -> list[dict]:
    """Read a JSON Lines file, returning one dictionary per non-empty line."""
    import json

    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    """Write dictionaries as JSON Lines, creating parent directories."""
    import json

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def temporal_iou(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    """Temporal IoU between two shot windows, in seconds."""
    inter = max(0.0, min(end_a, end_b) - max(start_a, start_b))
    union = max(0.0, end_a - start_a) + max(0.0, end_b - start_b) - inter
    return safe_div(inter, union)


def normalise_vector(vec: Sequence[float]) -> np.ndarray:
    """Return a finite float32 vector; NaNs and infinities become zeroes."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    arr[~np.isfinite(arr)] = 0.0
    return arr

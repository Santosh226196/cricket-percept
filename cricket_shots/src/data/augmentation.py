"""Feature-space augmentation for temporal keypoint sequences."""

from __future__ import annotations

from typing import Optional

import numpy as np


def jitter(matrix: np.ndarray, scale: float = 0.01, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Add small Gaussian noise to a feature matrix."""
    random = rng or np.random.default_rng()
    out = np.asarray(matrix, dtype=np.float32).copy()
    noise = random.normal(0.0, float(scale), size=out.shape).astype(np.float32)
    return out + noise


def time_warp(matrix: np.ndarray, strength: float = 0.1, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Warp the time axis while keeping the frame count fixed."""
    random = rng or np.random.default_rng()
    frames = len(matrix)
    if frames < 4 or strength <= 0:
        return matrix
    positions = np.linspace(0.0, 1.0, frames)
    warp = random.uniform(-float(strength), float(strength), size=frames)
    warp[0] = warp[-1] = 0.0
    warped = np.clip(positions + np.cumsum(warp) / frames, 0.0, 1.0) * (frames - 1)
    return np.stack([
        np.interp(warped, positions, matrix[:, column]) for column in range(matrix.shape[1])
    ], axis=1).astype(np.float32)


def random_crop(matrix: np.ndarray, fraction: float = 0.15, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Randomly remove a short segment and resample back to the original length."""
    random = rng or np.random.default_rng()
    frames = len(matrix)
    if frames < 8 or fraction <= 0:
        return matrix
    crop = max(1, int(frames * min(0.5, float(fraction))))
    start = int(random.integers(0, frames - crop + 1))
    kept = np.concatenate([matrix[:start], matrix[start + crop:]], axis=0)
    positions = np.linspace(0, len(kept) - 1, frames)
    source = np.arange(len(kept))
    return np.stack([
        np.interp(positions, source, kept[:, column]) for column in range(kept.shape[1])
    ], axis=1).astype(np.float32)


def rotate_scale(
    matrix: np.ndarray,
    rotation_deg: float = 5.0,
    scale: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply a small global rotation/scale to the first 34 keypoint coordinates."""
    random = rng or np.random.default_rng()
    out = matrix.copy()
    if out.shape[1] < 34:
        return out
    angle = float(np.radians(random.uniform(-rotation_deg, rotation_deg)))
    factor = float(1.0 + random.uniform(-scale, scale))
    matrix2d = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) * factor
    keypoints = out[:, :34].reshape(-1, 17, 2)
    out[:, :34] = (keypoints @ matrix2d.T).reshape(-1, 34)
    return out.astype(np.float32)


def augment(matrix: np.ndarray, config: dict, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Apply the configured augmentation pipeline (no label flip by default)."""
    random = rng or np.random.default_rng()
    out = np.asarray(matrix, dtype=np.float32).copy()
    if float(config.get("jitter", 0)) > 0:
        out = jitter(out, float(config["jitter"]), random)
    if float(config.get("time_warp", 0)) > 0:
        out = time_warp(out, float(config["time_warp"]), random)
    if float(config.get("random_crop", 0)) > 0:
        out = random_crop(out, float(config["random_crop"]), random)
    if float(config.get("rotation_deg", 0)) > 0 or float(config.get("scale", 0)) > 0:
        out = rotate_scale(out, float(config.get("rotation_deg", 0)), float(config.get("scale", 0)), random)
    return out

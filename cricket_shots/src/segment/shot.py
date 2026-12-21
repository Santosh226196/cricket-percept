"""Automatic shot boundary detection from swing energy."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Optional, Sequence

import numpy as np

from ..features.keypoints import FeatureClip
from ..utils import clamp


@dataclass(frozen=True)
class ShotWindow:
    """One detected shot window in frame indices and seconds."""

    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    peak_frame: int
    confidence: float


def normalise_energy(energy: Sequence[float]) -> np.ndarray:
    """Scale swing energy into ``[0, 1]``; a flat signal becomes all zeroes."""
    values = np.nan_to_num(np.asarray(energy, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    values[values < 0] = 0.0
    peak = float(values.max()) if values.size else 0.0
    if peak <= 1e-8:
        return np.zeros_like(values)
    return values / peak


def detect_shots(
    energy: Sequence[float],
    fps: float = 30.0,
    min_shot_s: float = 0.35,
    max_shot_s: float = 4.0,
    gap_s: float = 0.8,
    threshold: float = 0.18,
) -> List[ShotWindow]:
    """Find backlift-to-follow-through windows around swing-energy peaks."""
    values = normalise_energy(energy)
    if values.size == 0:
        return []
    fps = max(1e-3, float(fps))
    active = values >= float(threshold)
    min_frames = max(2, int(round(min_shot_s * fps)))
    max_frames = max(min_frames, int(round(max_shot_s * fps)))
    merge_frames = max(1, int(round(gap_s * fps)))

    runs: List[tuple[int, int]] = []
    start: Optional[int] = None
    last_active = -merge_frames - 1
    for index, on in enumerate(active):
        if not on:
            continue
        if start is None:
            start = index
        elif index - last_active > merge_frames and start is not None:
            runs.append((start, last_active + 1))
            start = index
        last_active = index
    if start is not None:
        runs.append((start, len(values)))

    windows: List[ShotWindow] = []
    for raw_start, raw_end in runs:
        peak_frame = int(raw_start + np.argmax(values[raw_start:raw_end]))
        peak = float(values[peak_frame])
        low = peak * 0.35
        start_frame = peak_frame
        end_frame = peak_frame
        while start_frame > 0 and values[start_frame - 1] >= low:
            start_frame -= 1
            if peak_frame - start_frame >= max_frames:
                break
        while end_frame < len(values) - 1 and values[end_frame + 1] >= low:
            end_frame += 1
            if end_frame - peak_frame >= max_frames:
                break
        end_frame = min(len(values), max(end_frame + 1, start_frame + min_frames))
        start_frame = max(0, end_frame - max_frames)
        if end_frame - start_frame < min_frames:
            continue
        confidence = clamp(peak, 0.0, 1.0)
        windows.append(ShotWindow(
            start_frame=int(start_frame),
            end_frame=int(end_frame),
            start_s=float(start_frame / fps),
            end_s=float(end_frame / fps),
            peak_frame=peak_frame,
            confidence=confidence,
        ))

    # Windows can touch after boundary expansion; keep a one-frame gap so a
    # single swing is never counted twice in the output log.
    windows.sort(key=lambda item: item.start_frame)
    trimmed: List[ShotWindow] = []
    previous_end = -1
    for window in windows:
        if window.start_frame <= previous_end:
            new_start = min(window.peak_frame, previous_end + 1)
            new_start = min(new_start, max(previous_end + 1, window.end_frame - 1))
            window = replace(window, start_frame=int(new_start), start_s=float(new_start / fps))
        trimmed.append(window)
        previous_end = window.end_frame
    return trimmed


def slice_feature_clip(clip: FeatureClip, window: ShotWindow, pad_frames: int = 4) -> FeatureClip:
    """Slice a :class:`FeatureClip` around a shot window."""
    start = max(0, window.start_frame - pad_frames)
    end = min(len(clip.poses), window.end_frame + pad_frames)
    return FeatureClip(
        poses=list(clip.poses[start:end]),
        handedness=clip.handedness,
        foot=clip.foot,
        fps=clip.fps,
        keypoints=clip.keypoints[start:end],
        velocity=clip.velocity[start:end],
        acceleration=clip.acceleration[start:end],
        angles=clip.angles[start:end],
        bat=clip.bat[start:end],
        scalars=clip.scalars[start:end],
    )

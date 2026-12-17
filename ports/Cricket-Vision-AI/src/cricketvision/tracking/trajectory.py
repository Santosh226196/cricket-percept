"""Trajectory utilities shared by player and ball tracking (spec section 19).

Smoothing, resampling, speed profiles and distance-covered calculations. All
outputs are in pixel units; converting them to metres requires the homography
from ``cricketvision.ball.calibration``, and every function that produces a
physical-looking quantity returns an ``Estimate`` that records whether that
conversion actually happened.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from cricketvision.robust import robust_cutoff
from cricketvision.schema import Estimate, Track, TrackPoint

Point = tuple[float, float]

#: The fastest humans reach about 12.4 m/s over open ground, and a batsman
#: turning for a second run does not. A step implying more than this is not a
#: player moving; it is the tracker having put the box somewhere else.
MAX_PLAUSIBLE_PLAYER_M_S = 13.0


def moving_average(values: list[float], window: int) -> list[float]:
    """Centred moving average that keeps the output the same length as the input.

    Edges use the largest symmetric window that fits, so the first and last
    samples are smoothed less rather than being distorted by zero-padding.
    """
    if window <= 1 or len(values) < 3:
        return list(values)
    half = window // 2
    out: list[float] = []
    for i in range(len(values)):
        span = min(half, i, len(values) - 1 - i)
        chunk = values[i - span : i + span + 1] if span else [values[i]]
        out.append(sum(chunk) / len(chunk))
    return out


def savitzky_golay(values: list[float], window: int = 9, order: int = 2) -> list[float]:
    """Savitzky-Golay smoothing, preserving peaks better than a box filter.

    Peak preservation matters for ball trajectories: a moving average flattens
    the velocity reversal at a bounce, which is the very feature bounce
    detection keys on.
    """
    n = len(values)
    if n < window or window < 3:
        return moving_average(values, min(window, 5))
    if window % 2 == 0:
        window += 1
    try:
        import numpy as np
        from scipy.signal import savgol_filter

        return list(np.asarray(savgol_filter(values, window, order), dtype=float))
    except Exception:  # noqa: BLE001 - SciPy is optional at runtime
        return moving_average(values, window)


def smooth_track(track: Track, window: int = 5) -> Track:
    """Return a copy of the track with its positions smoothed."""
    if track.length < 3:
        return track
    xs = savitzky_golay([p.x for p in track.points], window)
    ys = savitzky_golay([p.y for p in track.points], window)
    smoothed = Track(
        track_id=track.track_id,
        class_id=track.class_id,
        role=track.role,
        role_confidence=track.role_confidence,
        points=[
            TrackPoint(
                frame=p.frame,
                timestamp=p.timestamp,
                x=x,
                y=y,
                width=p.width,
                height=p.height,
                confidence=p.confidence,
            )
            for p, x, y in zip(track.points, xs, ys, strict=True)
        ],
    )
    return smoothed


def interpolate_gaps(points: list[TrackPoint], max_gap: int = 8) -> list[TrackPoint]:
    """Fill short frame gaps by linear interpolation.

    Gaps longer than ``max_gap`` are left alone: past a certain length the
    interpolation is fiction, and it is more honest to show a broken track.
    """
    if len(points) < 2:
        return list(points)
    out: list[TrackPoint] = [points[0]]
    for prev, curr in zip(points, points[1:], strict=False):
        gap = curr.frame - prev.frame
        if 1 < gap <= max_gap:
            for step in range(1, gap):
                t = step / gap
                out.append(
                    TrackPoint(
                        frame=prev.frame + step,
                        timestamp=prev.timestamp + (curr.timestamp - prev.timestamp) * t,
                        x=prev.x + (curr.x - prev.x) * t,
                        y=prev.y + (curr.y - prev.y) * t,
                        width=prev.width + (curr.width - prev.width) * t,
                        height=prev.height + (curr.height - prev.height) * t,
                        # Interpolated samples are marked by a reduced
                        # confidence so downstream consumers can weight them.
                        confidence=min(prev.confidence, curr.confidence) * 0.5,
                    )
                )
        out.append(curr)
    return out


@dataclass
class MotionProfile:
    """Speed and distance summary for one track."""

    track_id: int
    label: str
    n_points: int
    duration_s: float
    distance_px: float
    mean_speed_px_s: float
    max_speed_px_s: float
    #: Set only when a calibration was supplied.
    distance_m: float | None = None
    mean_speed_m_s: float | None = None
    max_speed_m_s: float | None = None
    calibrated: bool = False
    #: Steps dropped as tracking errors rather than movement, and how many
    #: there were in total. A track needing many of them did not hold its
    #: identity, and its distance is a lower bound.
    steps_rejected: int = 0
    steps_total: int = 0

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "track_id": self.track_id,
            "label": self.label,
            "n_points": self.n_points,
            "duration_s": round(self.duration_s, 2),
            "distance": Estimate(
                self.distance_m if self.calibrated else self.distance_px,
                "m" if self.calibrated else "px",
                calibrated=self.calibrated,
            ).to_dict(),
            "mean_speed": Estimate(
                self.mean_speed_m_s if self.calibrated else self.mean_speed_px_s,
                "m/s" if self.calibrated else "px/s",
                calibrated=self.calibrated,
            ).to_dict(),
            "max_speed": Estimate(
                self.max_speed_m_s if self.calibrated else self.max_speed_px_s,
                "m/s" if self.calibrated else "px/s",
                calibrated=self.calibrated,
            ).to_dict(),
        }
        return payload


def motion_profile(
    track: Track,
    fps: float = 30.0,
    *,
    smoothing_window: int = 9,
    min_step_px: float = 1.0,
    homography=None,
) -> MotionProfile:
    """Distance covered and speed profile for a track (spec section 39).

    Uses the bounding box's bottom-centre (the player's feet) rather than its
    centre, because box height fluctuates as a player crouches or dives and
    would otherwise register as vertical "movement".

    ``min_step_px`` suppresses detector jitter: without it, a stationary
    fielder accumulates hundreds of pixels of fictitious distance over a long
    video purely from box noise.

    There is a ceiling as well as a floor, and it matters more. An identity
    swap moves the box across the frame and back, which enters the sum as two
    steps of several hundred pixels each — and unlike jitter, which is small
    and averages out, a single one of those outweighs everything a player
    genuinely did. On the calibrated ``cover_0006`` clip six such steps put
    "distance covered" at 103 m over 2.5 seconds, a pace no human reaches.

    Rejected steps are counted rather than discarded quietly, because a track
    that needed many of them removed is a track whose identity did not hold,
    and the distance that survives is a lower bound on a path that was never
    coherently observed.
    """
    if track.length < 2:
        return MotionProfile(track.track_id, track.label, track.length, 0.0, 0.0, 0.0, 0.0)

    feet = [(p.x, p.y + p.height / 2.0) for p in track.points]
    xs = savitzky_golay([p[0] for p in feet], smoothing_window)
    ys = savitzky_golay([p[1] for p in feet], smoothing_window)

    if homography is not None:
        projected = [homography.to_world(x, y) for x, y in zip(xs, ys, strict=True)]
        xs = [p[0] for p in projected]
        ys = [p[1] for p in projected]
        min_step = 0.02  # 2 cm in world units
    else:
        min_step = min_step_px

    raw: list[tuple[float, float]] = []
    for i in range(1, len(xs)):
        dt = max(1e-6, track.points[i].timestamp - track.points[i - 1].timestamp)
        raw.append((math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]), dt))

    ceiling = _step_ceiling(raw, calibrated=homography is not None)

    total = 0.0
    speeds: list[float] = []
    rejected = 0
    for step, dt in raw:
        if step < min_step:
            continue
        if ceiling is not None and step / dt > ceiling:
            rejected += 1
            continue
        total += step
        speeds.append(step / dt)

    duration = track.points[-1].timestamp - track.points[0].timestamp
    mean_speed = total / duration if duration > 0 else 0.0
    max_speed = max(speeds) if speeds else 0.0

    if homography is not None:
        return MotionProfile(
            track_id=track.track_id,
            label=track.label,
            n_points=track.length,
            duration_s=duration,
            distance_px=0.0,
            mean_speed_px_s=0.0,
            max_speed_px_s=0.0,
            distance_m=total,
            mean_speed_m_s=mean_speed,
            max_speed_m_s=max_speed,
            calibrated=True,
            steps_rejected=rejected,
            steps_total=len(raw),
        )
    return MotionProfile(
        track_id=track.track_id,
        label=track.label,
        n_points=track.length,
        duration_s=duration,
        distance_px=total,
        mean_speed_px_s=mean_speed,
        max_speed_px_s=max_speed,
        steps_rejected=rejected,
        steps_total=len(raw),
    )


def _step_ceiling(steps: list[tuple[float, float]], *, calibrated: bool) -> float | None:
    """The speed above which a step is an association error, or ``None``.

    With a calibration the bound is physical and absolute: metres per second,
    against what a human can run. Without one there is no such anchor — a pixel
    is a different distance at each depth in the frame — so the cut is relative
    to the track's own typical step instead, which catches the frame-crossing
    jump without assuming any particular scale.
    """
    if calibrated:
        return MAX_PLAUSIBLE_PLAYER_M_S
    return robust_cutoff([step / dt for step, dt in steps])


def average_position(track: Track) -> Point:
    """Mean foot position: a fielder's nominal fielding position."""
    if not track.points:
        return (0.0, 0.0)
    xs = [p.x for p in track.points]
    ys = [p.y + p.height / 2.0 for p in track.points]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def movement_direction(track: Track) -> float:
    """Net movement direction in degrees, 0 = right, 90 = down (image space)."""
    if track.length < 2:
        return 0.0
    dx = track.points[-1].x - track.points[0].x
    dy = track.points[-1].y - track.points[0].y
    return math.degrees(math.atan2(dy, dx))


def resample(points: list[TrackPoint], step: int = 1) -> list[TrackPoint]:
    """Take every ``step``-th point, always keeping the first and last."""
    if step <= 1 or len(points) <= 2:
        return list(points)
    sampled = points[::step]
    if sampled[-1] is not points[-1]:
        sampled.append(points[-1])
    return sampled

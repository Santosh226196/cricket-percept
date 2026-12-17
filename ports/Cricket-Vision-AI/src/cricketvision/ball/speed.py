"""Ball speed and bounce estimation (spec sections 21, 23, 38).

The spec is unambiguous about the honesty requirement here: *"raw pixel
velocity is not physical km/h"*. So the default output is an image-plane
velocity in px/s, explicitly labelled as such, and a km/h figure is produced
**only** when a camera calibration is supplied. Every returned value is an
``Estimate`` carrying its unit and a ``calibrated`` flag, which makes it
structurally impossible for an uncalibrated pixel number to reach the dashboard
wearing a km/h label.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from cricketvision.config import Config, load_config
from cricketvision.logging_utils import get_logger
from cricketvision.robust import robust_cutoff
from cricketvision.schema import BallPoint, BallTrajectory, Estimate

log = get_logger(__name__)

#: The fastest deliveries ever recorded sit just above 161 km/h, and a ball
#: struck by a bat leaves it faster still. The bound is set well clear of both:
#: it exists to catch a projection that has stopped describing a cricket ball,
#: not to arbitrate between plausible readings.
MAX_PLAUSIBLE_BALL_KMH = 200.0


@dataclass
class SpeedProfile:
    """Speed over one ball trajectory."""

    trajectory_id: int
    n_samples: int
    mean_speed_px_s: float
    max_speed_px_s: float
    #: Speed over the release phase, which is the number a bowling analyst
    #: actually wants -- the ball decelerates after pitching.
    release_speed_px_s: float
    mean_speed_kmh: float | None = None
    max_speed_kmh: float | None = None
    release_speed_kmh: float | None = None
    calibrated: bool = False
    #: Set when a calibration was supplied but its ground-plane projection
    #: produced a physically impossible speed, so no km/h figure is published.
    #: Kept rather than discarded so the refusal can be explained with the
    #: number that caused it.
    implausible_kmh: float | None = None
    #: Per-frame speeds, for plotting the velocity profile.
    samples: list[float] = None  # type: ignore[assignment]

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "trajectory_id": self.trajectory_id,
            "n_samples": self.n_samples,
            "calibrated": self.calibrated,
            "mean_speed": self._estimate(self.mean_speed_px_s, self.mean_speed_kmh).to_dict(),
            "max_speed": self._estimate(self.max_speed_px_s, self.max_speed_kmh).to_dict(),
            "release_speed": self._estimate(
                self.release_speed_px_s, self.release_speed_kmh
            ).to_dict(),
        }
        if self.implausible_kmh is not None:
            payload["calibration_rejected"] = {
                "reason": "ground_plane_projection_implausible",
                "kmh": round(self.implausible_kmh, 1),
                "limit_kmh": MAX_PLAUSIBLE_BALL_KMH,
            }
        return payload

    def _estimate(self, px_value: float, kmh_value: float | None) -> Estimate:
        if self.calibrated and kmh_value is not None:
            return Estimate(kmh_value, "km/h", calibrated=True, confidence=0.75,
                            note="Derived from a pitch homography; single-camera estimate")
        if self.implausible_kmh is not None:
            return Estimate(
                px_value,
                "px/s",
                calibrated=False,
                confidence=0.6,
                note=(
                    "Image-plane velocity. A calibration was supplied, but projecting "
                    "this trajectory onto the ground plane implied "
                    f"{self.implausible_kmh:.0f} km/h — above what a cricket ball "
                    "reaches — so no km/h figure is reported for it."
                ),
            )
        return Estimate(
            px_value,
            "px/s",
            calibrated=False,
            confidence=0.6,
            note="Image-plane velocity. Not km/h — calibrate the camera for physical units.",
        )


def _steps(
    points: list[BallPoint],
    *,
    skip_interpolated: bool = True,
    project=None,
) -> list[tuple[int, float, float]]:
    """``(frame, speed, dt)`` for each consecutive pair of usable points.

    ``dt`` travels with the speed because the ball is not observed on a regular
    cadence — a step spanning an eight-frame occlusion gap and a step spanning
    one frame are not equally weighted evidence about the ball's speed, and
    averaging them as though they were skews the result towards whichever
    happened to be sampled more often.

    ``project`` maps image pixels to another space; pass a homography's
    ``to_world`` for metres, or leave it ``None`` for image pixels.
    """
    usable = [p for p in points if not (skip_interpolated and p.interpolated)]
    steps: list[tuple[int, float, float]] = []
    for prev, curr in zip(usable, usable[1:], strict=False):
        dt = curr.timestamp - prev.timestamp
        if dt <= 0:
            continue
        if project is None:
            distance = math.hypot(curr.x - prev.x, curr.y - prev.y)
        else:
            x0, y0 = project(prev.x, prev.y)
            x1, y1 = project(curr.x, curr.y)
            if not all(map(math.isfinite, (x0, y0, x1, y1))):
                continue
            distance = math.hypot(x1 - x0, y1 - y0)
        steps.append((curr.frame, distance / dt, dt))
    return steps


def frame_speeds(points: list[BallPoint], *, skip_interpolated: bool = True) -> list[tuple[int, float]]:
    """Per-frame speed in px/s, as ``(frame, speed)`` pairs.

    Interpolated points are skipped by default: their positions were invented
    by the gap filler, so speeds computed across them measure the interpolation,
    not the ball.
    """
    return [(frame, speed) for frame, speed, _ in _steps(points, skip_interpolated=skip_interpolated)]


def _release_window(steps: list[tuple[int, float, float]], release_fraction: float) -> float:
    """Mean speed over the fastest sustained stretch of the trajectory.

    The obvious implementation — average the first few samples — assumes the
    trajectory *begins* at the moment of release. It does not. The tracker
    picks the ball up wherever it first becomes visible, which for a
    front-on camera is in the bowler's hand during the delivery stride, and
    a ball held in a hand is close to stationary in the image. On the
    calibrated ``cover_0006`` clip that made the first two steps 0.5 px and
    11 px, and the "release speed" came out at **2.9 km/h**.

    So the release phase is located rather than assumed: the ball is fastest
    when it leaves the hand and sheds speed through the air and again at the
    bounce, so the fastest sustained window *is* the release. A window mean
    rather than the single maximum keeps one mis-associated detection from
    defining the number, and the mean is time-weighted so a step spanning an
    occlusion gap does not count the same as a step spanning one frame.
    """
    if not steps:
        return 0.0
    width = max(2, int(len(steps) * release_fraction))
    if width >= len(steps):
        return _time_weighted_mean(steps)
    return max(
        _time_weighted_mean(steps[i : i + width])
        for i in range(len(steps) - width + 1)
    )


def _time_weighted_mean(steps: list[tuple[int, float, float]]) -> float:
    total_time = sum(dt for _, _, dt in steps)
    if total_time <= 0:
        return 0.0
    return sum(speed * dt for _, speed, dt in steps) / total_time


def estimate_speed(
    trajectory: BallTrajectory,
    *,
    homography=None,
    release_fraction: float = 0.35,
) -> SpeedProfile:
    """Compute a speed profile for one ball trajectory."""
    steps = _steps(trajectory.points)
    if not steps:
        return SpeedProfile(trajectory.trajectory_id, 0, 0.0, 0.0, 0.0, samples=[])

    values = [speed for _, speed, _ in steps]
    # A single mis-associated detection produces an enormous spurious speed;
    # trimming the extreme tail keeps the mean and max meaningful.
    trimmed = _trim_steps(steps)
    kept = [speed for _, speed, _ in trimmed]

    profile = SpeedProfile(
        trajectory_id=trajectory.trajectory_id,
        n_samples=len(trimmed),
        mean_speed_px_s=_time_weighted_mean(trimmed),
        max_speed_px_s=max(kept),
        release_speed_px_s=_release_window(trimmed, release_fraction),
        samples=values,
    )

    if homography is not None:
        world = _trim_steps(_steps(trajectory.points, project=homography.to_world))
        if world:
            release_kmh = _to_kmh(_release_window(world, release_fraction))
            max_kmh = _to_kmh(max(speed for _, speed, _ in world))
            if release_kmh > MAX_PLAUSIBLE_BALL_KMH:
                # Refuse rather than publish. A ground-plane homography
                # projects an airborne ball as though it were rolling along
                # the pitch, so a ball high in the air reads as travelling far
                # further than it did; past a certain point that is not a
                # noisy measurement of the ball's speed but evidence that the
                # ground-plane assumption does not hold for this trajectory.
                # The px/s estimate survives, because it is a statement about
                # the image and remains true.
                log.warning(
                    "Trajectory %d: ground-plane projection gives %.0f km/h, above the "
                    "%.0f km/h a cricket ball reaches — the ball was airborne or the "
                    "trajectory is not one coherent flight. Reporting px/s instead.",
                    trajectory.trajectory_id, release_kmh, MAX_PLAUSIBLE_BALL_KMH,
                )
                profile.implausible_kmh = release_kmh
            else:
                profile.calibrated = True
                profile.mean_speed_kmh = _to_kmh(_time_weighted_mean(world))
                profile.max_speed_kmh = max_kmh
                profile.release_speed_kmh = release_kmh
                log.info(
                    "Trajectory %d: release %.1f km/h (calibrated)",
                    trajectory.trajectory_id, profile.release_speed_kmh,
                )
    else:
        log.info(
            "Trajectory %d: release %.0f px/s (uncalibrated image-plane estimate)",
            trajectory.trajectory_id, profile.release_speed_px_s,
        )
    return profile


def _trim_steps(
    steps: list[tuple[int, float, float]], quantile: float = 0.95, *, mad_scale: float = 6.0
) -> list[tuple[int, float, float]]:
    """``_trim_outliers`` over ``(frame, speed, dt)`` triples, keeping ``dt``.

    The cut is decided on the speeds alone and then applied to whole steps, so
    the survivors keep the durations the time-weighted means need.
    """
    cutoff = robust_cutoff([speed for _, speed, _ in steps], quantile, mad_scale=mad_scale)
    if cutoff is None:
        return list(steps)
    return [step for step in steps if step[1] <= cutoff]


def _trim_outliers(
    values: list[float], quantile: float = 0.95, *, mad_scale: float = 6.0
) -> list[float]:
    """Drop association-error speeds, which are the dominant failure mode."""
    cutoff = robust_cutoff(values, quantile, mad_scale=mad_scale)
    if cutoff is None:
        return list(values)
    return [v for v in values if v <= cutoff]


def _to_kmh(m_per_s: float) -> float:
    return m_per_s * 3.6


# ---------------------------------------------------------------------------
# Bounce detection (spec sections 21, 38)
# ---------------------------------------------------------------------------


def detect_bounces(
    trajectory: BallTrajectory,
    *,
    min_velocity_flip: float = 2.0,
    min_prominence_px: float = 6.0,
    cfg: Config | None = None,
) -> list[int]:
    """Find frames where the ball appears to pitch.

    In image space a bounce is a local *maximum* in y (the lowest point on
    screen) where the vertical velocity flips from downward to upward. Two
    guards keep noise out:

    * ``min_velocity_flip`` — the reversal must be a real change of direction,
      not a one-pixel wobble;
    * ``min_prominence_px`` — the turning point must stand clear of the
      surrounding trajectory, so a flat, slowly-descending path does not
      register a bounce every few frames.

    Interpolated points are excluded, because a gap-filled straight line
    cannot contain a genuine turning point.
    """
    if cfg is not None:
        section = cfg.section("ball.bounce")
        min_velocity_flip = float(section.get("min_velocity_flip", min_velocity_flip))
        min_prominence_px = float(section.get("min_prominence_px", min_prominence_px))

    points = [p for p in trajectory.points if not p.interpolated]
    if len(points) < 5:
        return []

    bounces: list[int] = []
    for i in range(2, len(points) - 2):
        before = points[i - 1]
        curr = points[i]
        after = points[i + 1]

        vy_in = curr.y - before.y
        vy_out = after.y - curr.y
        # Descending then ascending, on screen.
        if not (vy_in > min_velocity_flip and vy_out < -min_velocity_flip):
            continue

        window = points[max(0, i - 4) : i + 5]
        prominence = curr.y - min(p.y for p in window)
        if prominence < min_prominence_px:
            continue

        # Suppress duplicates from the same bounce.
        if bounces and curr.frame - bounces[-1] < 5:
            continue
        bounces.append(curr.frame)

    trajectory.bounce_frames = bounces
    if bounces:
        log.info("Trajectory %d: %d bounce(s) at frames %s",
                 trajectory.trajectory_id, len(bounces), bounces)
    return bounces


def bounce_positions(trajectory: BallTrajectory) -> list[tuple[int, float, float]]:
    """``(frame, x, y)`` for each detected bounce — the pitch-map input."""
    by_frame = {p.frame: p for p in trajectory.points}
    return [
        (frame, by_frame[frame].x, by_frame[frame].y)
        for frame in trajectory.bounce_frames
        if frame in by_frame
    ]


def analyse_trajectory(
    trajectory: BallTrajectory,
    *,
    homography=None,
    cfg: Config | None = None,
) -> dict[str, Any]:
    """Full ball analysis for one trajectory: speed, bounces and quality."""
    cfg = cfg or load_config("inference")
    detect_bounces(trajectory, cfg=cfg)
    profile = estimate_speed(trajectory, homography=homography)
    return {
        "trajectory_id": trajectory.trajectory_id,
        "start_frame": trajectory.start_frame,
        "end_frame": trajectory.end_frame,
        "n_points": len(trajectory.points),
        "detection_rate": round(trajectory.detection_rate, 3),
        # The path itself travels with the analysis. Without it the chart
        # renderer and the dashboard have a trajectory's *summary* but no
        # trajectory to draw, which is the one thing spec section 22 asks for.
        # Each point keeps its `interpolated` flag so reconstructed segments
        # stay visually distinct from observed ones.
        "points": [p.to_dict() for p in trajectory.points],
        "bounces": [
            {"frame": f, "x": round(x, 1), "y": round(y, 1)}
            for f, x, y in bounce_positions(trajectory)
        ],
        "speed": profile.to_dict(),
    }

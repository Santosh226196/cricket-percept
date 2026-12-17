"""Bowling analytics and the pitch map (spec sections 37, 38).

Delivery counts, speed distribution, and where the ball pitched. The line and
length classification depends entirely on whether the camera was calibrated:
with a homography, bounce points become metres from the stumps and map onto the
standard length bands; without one, only normalised image positions are
available, and the module says so rather than inventing a "good length" label
from pixels.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from cricketvision.ball.calibration import PitchCalibration, pitch_map_coordinates
from cricketvision.ball.speed import estimate_speed
from cricketvision.logging_utils import get_logger
from cricketvision.schema import BallTrajectory, Delivery, Estimate

log = get_logger(__name__)


@dataclass
class BowlingSummary:
    """Everything the dashboard shows for one bowler."""

    track_id: int | None
    label: str
    deliveries: int
    #: Speed statistics across deliveries. Units depend on calibration.
    mean_speed: Estimate | None = None
    max_speed: Estimate | None = None
    speed_samples: list[float] = field(default_factory=list)
    calibrated: bool = False
    #: Whether the *speeds* are calibrated, which is not the same question as
    #: whether a calibration was supplied. A homography maps the ground plane,
    #: so a trajectory whose projection implies a speed no cricket ball reaches
    #: is refused (see ``ball.speed``) and this summary falls back to px/s —
    #: with the unit that goes with it. Line and length still come from the
    #: homography, because a bounce really is on the ground.
    speed_calibrated: bool = False
    #: Trajectories whose ground-plane projection was refused.
    speeds_rejected: int = 0
    length_distribution: dict[str, int] = field(default_factory=dict)
    line_distribution: dict[str, int] = field(default_factory=dict)
    pitch_map: list[dict[str, Any]] = field(default_factory=list)
    #: Run-dependent, only when runs were supplied.
    dot_balls: int | None = None
    boundaries_conceded: int | None = None
    runs_conceded: int | None = None
    economy: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "deliveries": self.deliveries,
            "calibrated": self.calibrated,
            "speed_calibrated": self.speed_calibrated,
            "speeds_rejected": self.speeds_rejected,
            "mean_speed": self.mean_speed.to_dict() if self.mean_speed else None,
            "max_speed": self.max_speed.to_dict() if self.max_speed else None,
            "speed_samples": [round(v, 2) for v in self.speed_samples],
            "length_distribution": self.length_distribution,
            "line_distribution": self.line_distribution,
            "pitch_map": self.pitch_map,
            "dot_balls": self.dot_balls,
            "boundaries_conceded": self.boundaries_conceded,
            "runs_conceded": self.runs_conceded,
            "economy": round(self.economy, 2) if self.economy is not None else None,
            "note": self._note(),
        }


    def _note(self) -> str | None:
        if not self.calibrated:
            return (
                "Uncalibrated camera: speeds are image-plane estimates and "
                "line/length classification is unavailable. Supply a pitch "
                "calibration for physical units."
            )
        if not self.speed_calibrated and self.speeds_rejected:
            return (
                f"Line and length are calibrated. Speed is not: every one of the "
                f"{self.speeds_rejected} trajectory(s) projected onto the ground "
                "plane at a speed above what a cricket ball reaches, which means "
                "the ball was airborne rather than that it was fast, so the "
                "image-plane px/s figure is reported instead."
            )
        if self.speeds_rejected:
            return (
                f"{self.speeds_rejected} trajectory(s) were left out of the speed "
                "average: projected onto the ground plane they implied a speed no "
                "cricket ball reaches, which the ground-plane assumption cannot "
                "distinguish from a ball high in the air."
            )
        return None


def bowling_summary(
    trajectories: list[BallTrajectory],
    deliveries: list[Delivery] | None = None,
    *,
    calibration: PitchCalibration | None = None,
    frame_shape: tuple[int, int] | None = None,
    track_id: int | None = None,
    label: str = "Bowler",
) -> BowlingSummary:
    """Build the bowling summary from ball trajectories."""
    deliveries = deliveries or []
    summary = BowlingSummary(
        track_id=track_id,
        label=label,
        deliveries=len(deliveries) or len(trajectories),
        calibrated=calibration is not None,
    )

    # --- speed --------------------------------------------------------------
    # Two lists, not one. A trajectory always yields a px/s release speed, and
    # yields km/h only when its ground-plane projection was believable. Mixing
    # the two into a single list and labelling it by whether a calibration
    # *exists* is how a 2,736 px/s ball came to be published as 2,736 km/h.
    kmh: list[float] = []
    pixels: list[float] = []
    rejected = 0
    for trajectory in trajectories:
        profile = estimate_speed(trajectory, homography=calibration)
        if profile.n_samples == 0:
            continue
        pixels.append(profile.release_speed_px_s)
        if profile.release_speed_kmh is not None:
            kmh.append(profile.release_speed_kmh)
        elif profile.implausible_kmh is not None:
            rejected += 1

    summary.speeds_rejected = rejected
    summary.speed_calibrated = calibration is not None and bool(kmh)
    release_speeds = kmh if summary.speed_calibrated else pixels

    if release_speeds:
        summary.speed_samples = release_speeds
        unit = "km/h" if summary.speed_calibrated else "px/s"
        note = "" if summary.speed_calibrated else (
            "Image-plane velocity: pixels per second, not km/h."
        )
        summary.mean_speed = Estimate(
            sum(release_speeds) / len(release_speeds),
            unit,
            calibrated=summary.speed_calibrated,
            confidence=0.7 if summary.speed_calibrated else 0.5,
            note=note,
        )
        summary.max_speed = Estimate(
            max(release_speeds),
            unit,
            calibrated=summary.speed_calibrated,
            confidence=0.6 if summary.speed_calibrated else 0.45,
            note=note,
        )

    # --- pitch map ----------------------------------------------------------
    bounce_points: list[tuple[float, float]] = []
    for delivery in deliveries:
        if delivery.bounce_x is not None and delivery.bounce_y is not None:
            bounce_points.append((delivery.bounce_x, delivery.bounce_y))
    if not bounce_points:
        for trajectory in trajectories:
            by_frame = {p.frame: p for p in trajectory.points}
            for frame in trajectory.bounce_frames:
                point = by_frame.get(frame)
                if point:
                    bounce_points.append((point.x, point.y))

    summary.pitch_map = pitch_map_coordinates(bounce_points, calibration, frame_shape)
    if calibration is not None:
        summary.length_distribution = dict(
            Counter(p["length"] for p in summary.pitch_map if p.get("length"))
        )
        summary.line_distribution = dict(
            Counter(p["line"] for p in summary.pitch_map if p.get("line"))
        )

    # --- run-dependent ------------------------------------------------------
    scored = [d for d in deliveries if d.runs is not None]
    if scored:
        runs = sum(d.runs for d in scored)  # type: ignore[misc]
        summary.runs_conceded = runs
        summary.dot_balls = sum(1 for d in scored if d.runs == 0)
        summary.boundaries_conceded = sum(1 for d in scored if d.runs >= 4)
        # Economy per six-ball over, computed from the deliveries we have runs
        # for; with a handful of balls this is indicative, not an over rate.
        summary.economy = 6.0 * runs / len(scored)

    log.info(
        "Bowling: %d deliver%s, %d bounce point(s), %s",
        summary.deliveries, "y" if summary.deliveries == 1 else "ies",
        len(bounce_points),
        "calibrated" if calibration else "uncalibrated (image-plane only)",
    )
    return summary


def speed_distribution(speeds: list[float], n_bins: int = 8) -> list[dict[str, Any]]:
    """Histogram of delivery speeds for the dashboard chart."""
    if not speeds:
        return []
    lo, hi = min(speeds), max(speeds)
    if hi - lo < 1e-9:
        return [{"bin_start": round(lo, 1), "bin_end": round(hi, 1), "count": len(speeds)}]
    width = (hi - lo) / n_bins
    bins = [0] * n_bins
    for speed in speeds:
        index = min(n_bins - 1, int((speed - lo) / width))
        bins[index] += 1
    return [
        {
            "bin_start": round(lo + i * width, 1),
            "bin_end": round(lo + (i + 1) * width, 1),
            "count": count,
        }
        for i, count in enumerate(bins)
    ]


def consistency_score(speeds: list[float]) -> dict[str, Any]:
    """How consistent the bowler's pace was.

    Reported as a coefficient of variation, which is unit-free and therefore
    meaningful even from uncalibrated px/s values -- one of the few physical
    comparisons that survives without calibration, since the pixel scale
    cancels out.
    """
    if len(speeds) < 3:
        return {"available": False, "reason": "Fewer than 3 deliveries measured"}
    mean = sum(speeds) / len(speeds)
    if mean <= 0:
        return {"available": False, "reason": "Non-positive mean speed"}
    variance = sum((s - mean) ** 2 for s in speeds) / (len(speeds) - 1)
    cv = (variance**0.5) / mean
    return {
        "available": True,
        "coefficient_of_variation": round(cv, 4),
        "consistency_pct": round(max(0.0, 100.0 * (1.0 - cv * 2.5)), 1),
        "n_deliveries": len(speeds),
        "note": (
            "Unit-free: valid even without camera calibration, because the pixel "
            "scale cancels between the standard deviation and the mean."
        ),
    }

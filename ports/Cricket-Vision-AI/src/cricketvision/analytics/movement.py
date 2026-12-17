"""Player movement analytics (spec section 39).

Distance covered, average fielding position, movement speed and direction for
every tracked player.

The spec's own caveat is enforced here: *"These numbers should be clearly
labeled as estimates unless the camera is calibrated."* Without a homography
every distance is in pixels, and a pixel means a different number of metres at
the near and far ends of the ground, so a fielder at deep third covering the
same ground as one at mid-off will register a much smaller pixel distance. The
output therefore carries the unit and the calibration flag on every value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from cricketvision.ball.calibration import PitchCalibration
from cricketvision.constants import PERSON_CLASSES
from cricketvision.logging_utils import get_logger
from cricketvision.schema import Estimate, Track
from cricketvision.tracking.trajectory import (
    average_position,
    motion_profile,
    movement_direction,
)

log = get_logger(__name__)


@dataclass
class PlayerMovement:
    """Movement summary for one tracked player."""

    track_id: int
    label: str
    display_name: str
    frames_tracked: int
    duration_s: float
    distance: Estimate
    mean_speed: Estimate
    max_speed: Estimate
    average_position: tuple[float, float]
    direction_deg: float
    calibrated: bool
    #: Position heat data: (x, y) samples for the movement map.
    positions: list[tuple[float, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "display_name": self.display_name,
            "frames_tracked": self.frames_tracked,
            "duration_s": round(self.duration_s, 2),
            "distance": self.distance.to_dict(),
            "mean_speed": self.mean_speed.to_dict(),
            "max_speed": self.max_speed.to_dict(),
            "average_position": [round(v, 1) for v in self.average_position],
            "direction_deg": round(self.direction_deg, 1),
            "calibrated": self.calibrated,
            "positions": [[round(x, 1), round(y, 1)] for x, y in self.positions],
        }


def _rejection_note(profile) -> tuple[str, float]:
    """How to describe a track that needed steps discarded, and how far to
    discount it.

    The penalty is proportional rather than a threshold: one bad frame in
    ninety is a track worth trusting, and thirty are a track that never held
    one identity, and the difference between them should show up in the
    confidence rather than in a footnote nobody reads.
    """
    if not profile.steps_rejected or not profile.steps_total:
        return "", 1.0
    share = profile.steps_rejected / profile.steps_total
    note = (
        f"{profile.steps_rejected} of {profile.steps_total} steps were discarded as "
        "tracking errors rather than movement, so this is a lower bound."
    )
    return note, max(0.2, 1.0 - 2.0 * share)


def analyse_movement(
    tracks: list[Track],
    fps: float = 30.0,
    *,
    calibration: PitchCalibration | None = None,
    smoothing_window: int = 9,
    min_speed_px: float = 1.0,
    max_position_samples: int = 300,
) -> list[PlayerMovement]:
    """Compute movement analytics for every person track."""
    results: list[PlayerMovement] = []

    for track in tracks:
        if track.class_name not in PERSON_CLASSES and track.label not in PERSON_CLASSES:
            continue
        if track.length < 3:
            continue

        profile = motion_profile(
            track,
            fps,
            smoothing_window=smoothing_window,
            min_step_px=min_speed_px,
            homography=calibration,
        )
        calibrated = profile.calibrated

        base_note = (
            ""
            if calibrated
            else "Pixel distance. Not comparable between players at different "
                 "depths in the frame — calibrate the camera for metres."
        )
        # A track that needed steps discarded lost real ground along with the
        # bad ones — the player kept moving while the box was elsewhere — so
        # what survives is a lower bound, and saying so is the difference
        # between a repaired number and a number presented as complete.
        discard_note, discard_penalty = _rejection_note(profile)
        distance = Estimate(
            profile.distance_m if calibrated else profile.distance_px,
            "m" if calibrated else "px",
            calibrated=calibrated,
            confidence=(0.7 if calibrated else 0.45) * discard_penalty,
            note=" ".join(part for part in (base_note, discard_note) if part),
        )
        mean_speed = Estimate(
            profile.mean_speed_m_s if calibrated else profile.mean_speed_px_s,
            "m/s" if calibrated else "px/s",
            calibrated=calibrated,
            confidence=0.7 if calibrated else 0.45,
        )
        max_speed = Estimate(
            profile.max_speed_m_s if calibrated else profile.max_speed_px_s,
            "m/s" if calibrated else "px/s",
            calibrated=calibrated,
            confidence=0.6 if calibrated else 0.4,
        )

        # Subsample the path for the movement map: 3000 points per player would
        # bloat the API payload without adding anything visible.
        step = max(1, track.length // max_position_samples)
        positions = [(p.x, p.y + p.height / 2.0) for p in track.points[::step]]

        results.append(
            PlayerMovement(
                track_id=track.track_id,
                label=track.label,
                display_name=track.display_name,
                frames_tracked=track.length,
                duration_s=profile.duration_s,
                distance=distance,
                mean_speed=mean_speed,
                max_speed=max_speed,
                average_position=average_position(track),
                direction_deg=movement_direction(track),
                calibrated=calibrated,
                positions=positions,
            )
        )

    results.sort(key=lambda m: m.distance.value, reverse=True)
    if results:
        unit = results[0].distance.unit
        log.info(
            "Movement: %d player(s) analysed, most active %s covered %.0f %s",
            len(results), results[0].display_name, results[0].distance.value, unit,
        )
    return results


def fielding_positions(movements: list[PlayerMovement]) -> list[dict[str, Any]]:
    """Nominal fielding positions for the field-placement map."""
    return [
        {
            "track_id": m.track_id,
            "label": m.label,
            "display_name": m.display_name,
            "x": round(m.average_position[0], 1),
            "y": round(m.average_position[1], 1),
            "activity": round(m.distance.value, 1),
            "unit": m.distance.unit,
        }
        for m in movements
        if m.label in {"fielder", "wicket_keeper"}
    ]


def movement_heatmap(
    movements: list[PlayerMovement],
    frame_shape: tuple[int, int],
    *,
    grid: int = 24,
) -> dict[str, Any]:
    """Occupancy grid over the frame, for the player-movement heat map."""
    height, width = frame_shape[:2]
    cells = [[0 for _ in range(grid)] for _ in range(grid)]
    total = 0
    for movement in movements:
        for x, y in movement.positions:
            col = min(grid - 1, max(0, int(x / max(1, width) * grid)))
            row = min(grid - 1, max(0, int(y / max(1, height) * grid)))
            cells[row][col] += 1
            total += 1

    peak = max((max(row) for row in cells), default=0)
    return {
        "grid": grid,
        "frame_width": width,
        "frame_height": height,
        "total_samples": total,
        "peak_cell": peak,
        # Normalised so the frontend can colour-map directly.
        "cells": [[round(v / peak, 4) if peak else 0.0 for v in row] for row in cells],
    }


def team_movement_summary(
    movements: list[PlayerMovement], *, n_shots: int = 1
) -> dict[str, Any]:
    """Aggregate movement across all tracked players.

    ``n_shots`` is how many scenes the video contains. It changes what these
    numbers *mean*, not how they are computed: a track cannot cross a cut, and
    people are deliberately not re-identified across one, so on edited footage
    each row is a track rather than a person and someone appearing in three
    scenes is counted three times. Reporting "92 players" for a fifteen-scene
    reel would be a straightforwardly false claim about how many people were
    seen.
    """
    if not movements:
        return {"n_players": 0, "n_tracks": 0, "n_shots": n_shots}
    calibrated = all(m.calibrated for m in movements)
    distances = [m.distance.value for m in movements]
    speeds = [m.mean_speed.value for m in movements]
    unit = movements[0].distance.unit
    edited = n_shots > 1

    notes = []
    if not calibrated:
        notes.append(
            "Pixel-space totals: not physically comparable across players at "
            "different distances from the camera."
        )
    if edited:
        notes.append(
            f"This video contains {n_shots} scenes. Tracks do not cross a cut and "
            "people are not re-identified across one, so each row is a track, not "
            "a person, and anyone appearing in several scenes is counted several "
            "times. The totals aggregate unrelated scenes and are not a team's "
            "workload."
        )

    return {
        # `n_players` is kept for the existing API contract, but it is only a
        # player count when the video is a single continuous scene.
        "n_players": len(movements) if not edited else None,
        "n_tracks": len(movements),
        "n_shots": n_shots,
        "edited": edited,
        "calibrated": calibrated,
        "unit": unit,
        "total_distance": round(sum(distances), 1),
        "mean_distance": round(sum(distances) / len(distances), 1),
        "max_distance": round(max(distances), 1),
        "mean_speed": round(sum(speeds) / len(speeds), 2),
        "most_active": movements[0].display_name,
        "note": " ".join(notes) or None,
    }

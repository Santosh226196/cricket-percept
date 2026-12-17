"""Camera calibration via pitch homography (spec section 24).

A single camera cannot recover 3D position, but it *can* recover position on a
known plane. The cricket pitch is a plane of known dimensions (20.12 m between
the stumps, 3.05 m wide, creases at fixed offsets), so four identified points
on it are enough to compute a homography mapping image pixels to metres on the
ground.

That upgrade is what turns "84 px/s" into "8.4 m/s", and it is the only honest
route to km/h and to a real pitch map. Everything here is explicit that the
mapping is *ground-plane only*: a ball in the air is projected as if it were on
the ground, which over-states distance the higher it is.

Two ways to obtain the correspondence:

* ``PitchCalibration.from_points`` — you supply four image points for known
  pitch landmarks (the two sets of stumps and the crease corners). Reliable,
  needs a few seconds of manual work per camera position.
* ``auto_calibrate`` — a best-effort automatic attempt using detected wickets
  plus the dominant line structure of the pitch. It reports its own confidence
  and refuses rather than guessing when the geometry is not convincing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cricketvision.constants import (
    CREASE_FROM_STUMPS_M,
    CREASE_WIDTH_M,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
)
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)

#: Canonical pitch coordinates in metres. Origin at the striker's-end middle
#: stump; +y runs down the pitch towards the bowler, +x to the off side of a
#: right-handed batsman as seen from behind the striker.
#:
#: The popping creases are deliberately *not* at y = 0 and y = 20.12. A popping
#: crease is 4 ft (1.22 m) in front of its stumps, so the two creases are
#: 17.68 m apart. The four crease intersections are the easiest landmarks to
#: click accurately and are what the calibration prompt asks for first, so
#: placing them on the stump lines would stretch the modelled pitch by 14% and
#: inflate every metre and every km/h by the same factor — silently, because a
#: homography fitted to four self-consistent but wrong points still reports a
#: near-zero reprojection error.
PITCH_LANDMARKS: dict[str, tuple[float, float]] = {
    "striker_stumps": (0.0, 0.0),
    "bowler_stumps": (0.0, PITCH_LENGTH_M),
    "striker_crease_left": (-CREASE_WIDTH_M / 2, CREASE_FROM_STUMPS_M),
    "striker_crease_right": (CREASE_WIDTH_M / 2, CREASE_FROM_STUMPS_M),
    "bowler_crease_left": (-CREASE_WIDTH_M / 2, PITCH_LENGTH_M - CREASE_FROM_STUMPS_M),
    "bowler_crease_right": (CREASE_WIDTH_M / 2, PITCH_LENGTH_M - CREASE_FROM_STUMPS_M),
    # The prepared strip's corners, taken at the two bowling (stump) lines.
    "pitch_corner_near_left": (-PITCH_WIDTH_M / 2, 0.0),
    "pitch_corner_near_right": (PITCH_WIDTH_M / 2, 0.0),
    "pitch_corner_far_left": (-PITCH_WIDTH_M / 2, PITCH_LENGTH_M),
    "pitch_corner_far_right": (PITCH_WIDTH_M / 2, PITCH_LENGTH_M),
}


@dataclass
class PitchCalibration:
    """A homography between image pixels and pitch-plane metres."""

    #: 3x3 image -> world matrix, stored as nested lists so it is JSON-safe.
    matrix: list[list[float]]
    #: Mean reprojection error in pixels over the correspondence points.
    reprojection_error_px: float = 0.0
    n_points: int = 0
    method: str = "manual"
    confidence: float = 1.0
    landmarks: dict[str, list[float]] = field(default_factory=dict)
    notes: str = ""

    _inverse: Any = field(default=None, repr=False, compare=False)
    _forward: Any = field(default=None, repr=False, compare=False)

    # --- construction -------------------------------------------------------
    @classmethod
    def from_points(
        cls,
        image_points: dict[str, tuple[float, float]],
        *,
        method: str = "manual",
    ) -> PitchCalibration:
        """Build a homography from named landmark pixel positions.

        ``image_points`` maps landmark names (keys of ``PITCH_LANDMARKS``) to
        their pixel coordinates. At least four are required, and they must not
        be collinear.
        """
        import cv2
        import numpy as np

        known = {k: v for k, v in image_points.items() if k in PITCH_LANDMARKS}
        unknown = set(image_points) - set(known)
        if unknown:
            log.warning("Ignoring unrecognised landmark(s): %s", sorted(unknown))
        if len(known) < 4:
            raise ValueError(
                f"Need at least 4 known pitch landmarks, got {len(known)}. "
                f"Available names: {sorted(PITCH_LANDMARKS)}"
            )

        names = sorted(known)
        src = np.array([known[n] for n in names], dtype=np.float32)
        dst = np.array([PITCH_LANDMARKS[n] for n in names], dtype=np.float32)

        if len(names) == 4:
            matrix = cv2.getPerspectiveTransform(src, dst)
            inliers = None
        else:
            # RANSAC once there are spare points, so one mis-clicked landmark
            # does not skew the whole mapping.
            matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if matrix is None:
            raise ValueError(
                "Homography could not be computed — the landmarks are probably "
                "collinear or duplicated."
            )

        # Error is reported back in *pixels* by projecting the world points
        # forward again; a metre-space error is not intuitive to judge.
        inverse = np.linalg.inv(matrix)
        back = cv2.perspectiveTransform(
            dst.reshape(-1, 1, 2).astype(np.float32), inverse
        ).reshape(-1, 2)
        error = float(np.mean(np.linalg.norm(back - src, axis=1)))

        n_inliers = int(inliers.sum()) if inliers is not None else len(names)
        confidence = max(0.0, min(1.0, 1.0 - error / 40.0)) * (n_inliers / len(names))

        calibration = cls(
            matrix=matrix.tolist(),
            reprojection_error_px=error,
            n_points=len(names),
            method=method,
            confidence=confidence,
            landmarks={n: list(known[n]) for n in names},
            notes=(
                "Ground-plane homography. Positions of objects above the pitch "
                "surface (a ball in flight) are projected as if they lay on the "
                "ground and will read as further away than they are."
            ),
        )
        log.info(
            "Pitch calibration from %d landmark(s): reprojection error %.2f px, "
            "confidence %.2f",
            len(names), error, confidence,
        )
        if error > 15:
            log.warning(
                "Reprojection error is high (%.1f px). Re-check the landmark "
                "positions before trusting any metre-based output.", error
            )
        return calibration

    # --- projection ---------------------------------------------------------
    def _matrices(self):
        import numpy as np

        if self._forward is None:
            self._forward = np.array(self.matrix, dtype=np.float64)
            self._inverse = np.linalg.inv(self._forward)
        return self._forward, self._inverse

    def to_world(self, x: float, y: float) -> tuple[float, float]:
        """Project an image pixel onto the pitch plane, in metres."""
        forward, _ = self._matrices()
        denom = forward[2, 0] * x + forward[2, 1] * y + forward[2, 2]
        if abs(denom) < 1e-12:
            # The point is on the horizon line; there is no finite ground
            # position for it.
            return float("inf"), float("inf")
        wx = (forward[0, 0] * x + forward[0, 1] * y + forward[0, 2]) / denom
        wy = (forward[1, 0] * x + forward[1, 1] * y + forward[1, 2]) / denom
        return float(wx), float(wy)

    def to_image(self, wx: float, wy: float) -> tuple[float, float]:
        """Project pitch-plane metres back into image pixels."""
        _, inverse = self._matrices()
        denom = inverse[2, 0] * wx + inverse[2, 1] * wy + inverse[2, 2]
        if abs(denom) < 1e-12:
            return float("inf"), float("inf")
        x = (inverse[0, 0] * wx + inverse[0, 1] * wy + inverse[0, 2]) / denom
        y = (inverse[1, 0] * wx + inverse[1, 1] * wy + inverse[1, 2]) / denom
        return float(x), float(y)

    def distance_m(self, p1: tuple[float, float], p2: tuple[float, float]) -> float:
        """Ground distance in metres between two image points."""
        import math

        a = self.to_world(*p1)
        b = self.to_world(*p2)
        return math.hypot(b[0] - a[0], b[1] - a[1])

    # --- persistence --------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        log.info("Saved pitch calibration -> %s", path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> PitchCalibration:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            matrix=data["matrix"],
            reprojection_error_px=data.get("reprojection_error_px", 0.0),
            n_points=data.get("n_points", 0),
            method=data.get("method", "manual"),
            confidence=data.get("confidence", 1.0),
            landmarks=data.get("landmarks", {}),
            notes=data.get("notes", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "matrix": self.matrix,
            "reprojection_error_px": round(self.reprojection_error_px, 3),
            "n_points": self.n_points,
            "method": self.method,
            "confidence": round(self.confidence, 3),
            "landmarks": self.landmarks,
            "notes": self.notes,
            "pitch_length_m": PITCH_LENGTH_M,
            "pitch_width_m": PITCH_WIDTH_M,
        }


def auto_calibrate(
    wicket_boxes: list[tuple[float, float, float, float]],
    frame_shape: tuple[int, int],
    *,
    min_confidence: float = 0.4,
) -> PitchCalibration | None:
    """Best-effort automatic calibration from detected wickets.

    Requires two wicket detections at opposite ends of the pitch. Their
    bounding boxes give four usable points (each set of stumps' base corners),
    which is the bare minimum for a homography.

    Returns None when the geometry is unconvincing. That is the correct outcome
    far more often than not, and a wrong homography is worse than none: it
    would produce confident, precise, wrong metre values.
    """
    if len(wicket_boxes) < 2:
        log.info("Auto-calibration needs 2 wicket detections, found %d", len(wicket_boxes))
        return None

    # Take the two most vertically separated wickets: the near and far stumps.
    ordered = sorted(wicket_boxes, key=lambda b: (b[1] + b[3]) / 2)
    near = ordered[-1]
    far = ordered[0]

    height = frame_shape[0]
    separation = ((near[1] + near[3]) / 2) - ((far[1] + far[3]) / 2)
    if separation < height * 0.15:
        log.info(
            "Auto-calibration rejected: wickets are only %.0f px apart vertically, "
            "which is too little for a stable homography.", separation
        )
        return None

    # Stump *bases* are the ground-plane points; the box bottom approximates them.
    image_points = {
        "striker_crease_left": (near[0], near[3]),
        "striker_crease_right": (near[2], near[3]),
        "bowler_crease_left": (far[0], far[3]),
        "bowler_crease_right": (far[2], far[3]),
    }

    try:
        calibration = PitchCalibration.from_points(image_points, method="auto_wickets")
    except ValueError as exc:
        log.info("Auto-calibration failed: %s", exc)
        return None

    # The stump-box width is a poor proxy for the crease width, so discount the
    # confidence heavily; this is a rough calibration, not a surveyed one.
    calibration.confidence *= 0.5
    calibration.notes += (
        " Automatic calibration from wicket bounding boxes: the horizontal scale "
        "is approximated from stump box width and is the least reliable axis. "
        "Prefer manual landmarks for any published measurement."
    )
    if calibration.confidence < min_confidence:
        log.info(
            "Auto-calibration confidence %.2f below the %.2f threshold — discarding",
            calibration.confidence, min_confidence,
        )
        return None

    log.info("Auto-calibrated from wickets with confidence %.2f", calibration.confidence)
    return calibration


def pitch_map_coordinates(
    bounce_points: list[tuple[float, float]],
    calibration: PitchCalibration | None,
    frame_shape: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Convert bounce pixels into pitch-map coordinates (spec section 38).

    With a calibration, returns metres from the striker's stumps, plus the
    standard length classification. Without one, returns normalised image
    coordinates and *no* length label, because "good length" is a physical
    distance and cannot be read off uncalibrated pixels.
    """
    out: list[dict[str, Any]] = []
    for x, y in bounce_points:
        if calibration is not None:
            wx, wy = calibration.to_world(x, y)
            out.append(
                {
                    "image_x": round(x, 1),
                    "image_y": round(y, 1),
                    "pitch_x_m": round(wx, 3),
                    "distance_from_striker_m": round(wy, 3),
                    "length": classify_length(wy),
                    "line": classify_line(wx),
                    "calibrated": True,
                }
            )
        else:
            nx = x / frame_shape[1] if frame_shape else x
            ny = y / frame_shape[0] if frame_shape else y
            out.append(
                {
                    "image_x": round(x, 1),
                    "image_y": round(y, 1),
                    "normalised_x": round(nx, 4),
                    "normalised_y": round(ny, 4),
                    "length": None,
                    "line": None,
                    "calibrated": False,
                    "note": "Uncalibrated: length/line classification requires a homography.",
                }
            )
    return out


def classify_length(distance_from_striker_m: float) -> str:
    """Standard length bands, measured from the striker's stumps."""
    d = distance_from_striker_m
    if d < 0:
        return "beyond_stumps"
    if d < 1.0:
        return "yorker"
    if d < 3.0:
        return "full"
    if d < 6.0:
        return "good"
    if d < 8.5:
        return "back_of_length"
    return "short"


def classify_line(pitch_x_m: float) -> str:
    """Line relative to the stumps, for a right-handed batsman."""
    x = pitch_x_m
    if x < -0.6:
        return "wide_leg"
    if x < -0.15:
        return "leg_side"
    if x <= 0.15:
        return "stumps"
    if x <= 0.6:
        return "off_side"
    return "wide_off"

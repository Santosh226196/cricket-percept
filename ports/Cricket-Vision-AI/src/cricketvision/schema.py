"""Shared data structures for the analysis pipeline.

Every stage (detection -> tracking -> ball -> pose -> shots -> events ->
analytics) consumes and produces these types. Keeping them in one module means
the JSON written to disk, the rows written to Postgres and the payloads served
by the API all describe the same objects, and a change to the contract shows up
as a single diff rather than five drifting dictionaries.

All coordinates are in **pixels in the original video frame**, with the origin
at the top-left. Anything derived from pixels without camera calibration is an
estimate; see ``Estimate`` and spec sections 23, 39 and 57.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from cricketvision.constants import CLASS_NAMES

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BBox:
    """Axis-aligned bounding box in absolute pixel coordinates (xyxy)."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        # Normalise inverted boxes rather than propagating negative areas.
        if self.x2 < self.x1:
            self.x1, self.x2 = self.x2, self.x1
        if self.y2 < self.y1:
            self.y1, self.y2 = self.y2, self.y1

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def centre(self) -> tuple[float, float]:
        return self.cx, self.cy

    @property
    def foot(self) -> tuple[float, float]:
        """Bottom-centre point: the best single-point proxy for where a person
        stands on the ground, and therefore what movement analytics should use."""
        return self.cx, self.y2

    def as_xyxy(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2

    def as_xywh(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.width, self.height

    def as_cxcywh(self) -> tuple[float, float, float, float]:
        return self.cx, self.cy, self.width, self.height

    def to_yolo(self, img_w: int, img_h: int) -> tuple[float, float, float, float]:
        """Normalised (cx, cy, w, h) as written in a YOLO label file."""
        return (
            self.cx / img_w,
            self.cy / img_h,
            self.width / img_w,
            self.height / img_h,
        )

    @classmethod
    def from_yolo(
        cls, cx: float, cy: float, w: float, h: float, img_w: int, img_h: int
    ) -> BBox:
        half_w, half_h = w * img_w / 2.0, h * img_h / 2.0
        return cls(cx * img_w - half_w, cy * img_h - half_h, cx * img_w + half_w, cy * img_h + half_h)

    def iou(self, other: BBox) -> float:
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def distance_to(self, other: BBox) -> float:
        """Euclidean distance between box centres."""
        return math.hypot(self.cx - other.cx, self.cy - other.cy)

    def clipped(self, img_w: int, img_h: int) -> BBox:
        return BBox(
            max(0.0, min(self.x1, img_w - 1.0)),
            max(0.0, min(self.y1, img_h - 1.0)),
            max(0.0, min(self.x2, img_w - 1.0)),
            max(0.0, min(self.y2, img_h - 1.0)),
        )

    def expanded(self, ratio: float, img_w: int | None = None, img_h: int | None = None) -> BBox:
        """Grow the box by ``ratio`` on every side (0.2 => 20% larger)."""
        dw, dh = self.width * ratio, self.height * ratio
        box = BBox(self.x1 - dw, self.y1 - dh, self.x2 + dw, self.y2 + dh)
        return box.clipped(img_w, img_h) if img_w and img_h else box


# ---------------------------------------------------------------------------
# Detection & tracking
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Detection:
    """One detected object in one frame."""

    frame: int
    class_id: int
    confidence: float
    bbox: BBox
    track_id: int | None = None
    #: Role refined after tracking (e.g. a COCO "person" promoted to "batsman").
    role: str | None = None

    @property
    def class_name(self) -> str:
        if 0 <= self.class_id < len(CLASS_NAMES):
            return CLASS_NAMES[self.class_id]
        return f"class_{self.class_id}"

    @property
    def label(self) -> str:
        """Role if one was assigned, otherwise the raw detector class."""
        return self.role or self.class_name

    def to_dict(self) -> dict[str, Any]:
        x1, y1, x2, y2 = self.bbox.as_xyxy()
        return {
            "frame": self.frame,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "track_id": self.track_id,
            "bbox": [round(v, 2) for v in (x1, y1, x2, y2)],
        }


@dataclass(slots=True)
class TrackPoint:
    """One sample of a track's state at one frame (spec section 19)."""

    frame: int
    timestamp: float
    x: float
    y: float
    width: float
    height: float
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "timestamp": round(self.timestamp, 3),
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "width": round(self.width, 2),
            "height": round(self.height, 2),
            "confidence": round(self.confidence, 4),
        }


@dataclass(slots=True)
class Track:
    """A persistent object identity across frames."""

    track_id: int
    class_id: int
    points: list[TrackPoint] = field(default_factory=list)
    role: str | None = None
    #: How often the majority role won, in [0, 1]. Low values mean the role
    #: label is unreliable and should be shown as "player" instead.
    role_confidence: float = 0.0

    @property
    def class_name(self) -> str:
        if 0 <= self.class_id < len(CLASS_NAMES):
            return CLASS_NAMES[self.class_id]
        return f"class_{self.class_id}"

    @property
    def label(self) -> str:
        return self.role or self.class_name

    @property
    def display_name(self) -> str:
        return f"{self.label.replace('_', ' ').title()} #{self.track_id}"

    @property
    def first_frame(self) -> int:
        return self.points[0].frame if self.points else -1

    @property
    def last_frame(self) -> int:
        return self.points[-1].frame if self.points else -1

    @property
    def length(self) -> int:
        return len(self.points)

    def xy(self) -> list[tuple[float, float]]:
        return [(p.x, p.y) for p in self.points]

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "label": self.label,
            "role": self.role,
            "role_confidence": round(self.role_confidence, 3),
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "length": self.length,
            "points": [p.to_dict() for p in self.points],
        }


# ---------------------------------------------------------------------------
# Ball
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BallPoint:
    """One ball position (spec section 22)."""

    frame: int
    timestamp: float
    x: float
    y: float
    confidence: float
    #: True when this point was filled in by interpolation/Kalman prediction
    #: rather than observed. The dashboard draws these hollow, so a viewer can
    #: tell reconstructed trajectory from measured trajectory.
    interpolated: bool = False
    radius: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "timestamp": round(self.timestamp, 3),
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "confidence": round(self.confidence, 4),
            "interpolated": self.interpolated,
            "radius": round(self.radius, 2),
        }


@dataclass(slots=True)
class BallTrajectory:
    """A contiguous ball flight: one delivery, or one shot's outgoing path."""

    trajectory_id: int
    points: list[BallPoint] = field(default_factory=list)
    #: Frame indices at which the ball appears to bounce (spec section 21).
    bounce_frames: list[int] = field(default_factory=list)

    @property
    def start_frame(self) -> int:
        return self.points[0].frame if self.points else -1

    @property
    def end_frame(self) -> int:
        return self.points[-1].frame if self.points else -1

    @property
    def observed_count(self) -> int:
        return sum(1 for p in self.points if not p.interpolated)

    @property
    def detection_rate(self) -> float:
        """Fraction of the trajectory that was actually observed, not filled in.
        This is the honest quality metric for ball tracking (spec section 50)."""
        return self.observed_count / len(self.points) if self.points else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "n_points": len(self.points),
            "observed_points": self.observed_count,
            "detection_rate": round(self.detection_rate, 3),
            "bounce_frames": self.bounce_frames,
            "points": [p.to_dict() for p in self.points],
        }


# ---------------------------------------------------------------------------
# Pose
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Keypoint:
    name: str
    x: float
    y: float
    confidence: float

    @property
    def visible(self) -> bool:
        return self.confidence >= 0.3

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "confidence": round(self.confidence, 3),
        }


@dataclass(slots=True)
class PoseFrame:
    """Keypoints for one person in one frame, plus derived joint angles."""

    frame: int
    track_id: int | None
    keypoints: list[Keypoint] = field(default_factory=list)
    angles: dict[str, float] = field(default_factory=dict)

    def keypoint(self, name: str) -> Keypoint | None:
        for kp in self.keypoints:
            if kp.name == name:
                return kp
        return None

    @property
    def mean_confidence(self) -> float:
        if not self.keypoints:
            return 0.0
        return sum(kp.confidence for kp in self.keypoints) / len(self.keypoints)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "track_id": self.track_id,
            "mean_confidence": round(self.mean_confidence, 3),
            "keypoints": [kp.to_dict() for kp in self.keypoints],
            "angles": {k: round(v, 1) for k, v in self.angles.items()},
        }


# ---------------------------------------------------------------------------
# Shots & events
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ShotPrediction:
    """A classified batting shot over a frame window (spec section 30)."""

    shot_id: int
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    shot_type: str
    confidence: float
    #: Full probability vector, so the dashboard can show the top-5 breakdown.
    probabilities: dict[str, float] = field(default_factory=dict)
    track_id: int | None = None

    @property
    def top_k(self) -> list[tuple[str, float]]:
        return sorted(self.probabilities.items(), key=lambda kv: kv[1], reverse=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shot_id": self.shot_id,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_time": round(self.start_time, 3),
            "end_time": round(self.end_time, 3),
            "shot_type": self.shot_type,
            "confidence": round(self.confidence, 4),
            "track_id": self.track_id,
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
        }


@dataclass(slots=True)
class CricketEvent:
    """An inferred cricket event (spec section 32).

    Events carry a confidence because a single uncalibrated camera cannot
    resolve all of them reliably; the spec is explicit that this must be
    surfaced rather than hidden.
    """

    event_id: int
    event_type: str
    frame: int
    timestamp: float
    confidence: float
    #: Free-form supporting evidence, e.g. the ball speed that triggered it.
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "frame": self.frame,
            "timestamp": round(self.timestamp, 3),
            "confidence": round(self.confidence, 3),
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class Delivery:
    """One delivery: the analytical unit that ties everything together
    (spec section 33)."""

    delivery_id: int
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    bowler_track_id: int | None = None
    batsman_track_id: int | None = None
    shot_type: str | None = None
    shot_confidence: float | None = None
    ball_trajectory_id: int | None = None
    #: Image-plane speed in px/s; km/h only when a calibration was supplied.
    ball_speed_px_s: float | None = None
    ball_speed_kmh: float | None = None
    bounce_x: float | None = None
    bounce_y: float | None = None
    contact_frame: int | None = None
    #: Runs are only known if the user supplies them; the vision system does
    #: not attempt to read a scoreboard. Kept nullable, never guessed.
    runs: int | None = None
    outcome: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Estimates
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Estimate:
    """A physical quantity together with how much to trust it.

    The spec is emphatic (sections 23, 39, 55, 57) that uncalibrated pixel
    measurements must not be presented as physical truth. Wrapping them in this
    type makes the caveat structural: the value cannot reach the dashboard
    without its unit and its ``calibrated`` flag.
    """

    value: float
    unit: str
    calibrated: bool = False
    confidence: float = 1.0
    note: str = ""

    @property
    def is_physical(self) -> bool:
        """True only when the number means what its unit says it means."""
        return self.calibrated

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": round(self.value, 3),
            "unit": self.unit,
            "calibrated": self.calibrated,
            "confidence": round(self.confidence, 3),
            "note": self.note or (
                "" if self.calibrated else "Uncalibrated image-plane estimate"
            ),
        }


@dataclass(slots=True)
class VideoMeta:
    """Properties of the source video."""

    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    codec: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "frame_count": self.frame_count,
            "duration": round(self.duration, 3),
            "resolution": f"{self.width}x{self.height}",
            "codec": self.codec,
        }

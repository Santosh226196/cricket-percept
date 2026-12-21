"""Person/bat detection and batter selection.

The batter is chosen from person boxes using three signals: a visible bat,
proximity to the batting crease band, and swing activity. The bat detector has
a pose-based fallback because COCO detectors do not expose a "bat" class.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..pose.base import (
    L_ANKLE,
    L_ELBOW,
    L_HIP,
    L_SHOULDER,
    L_WRIST,
    R_ANKLE,
    R_ELBOW,
    R_HIP,
    R_SHOULDER,
    R_WRIST,
    PoseFrame,
)
from ..utils import clamp, iou


@dataclass
class Detection:
    """A generic detection box."""

    bbox: Tuple[float, float, float, float]
    confidence: float
    label: str = "person"
    class_id: int = 0
    track_id: Optional[int] = None


class PersonDetector(ABC):
    """Interface for person detection."""

    @abstractmethod
    def infer(self, frame: np.ndarray) -> List[Detection]:
        """Return person detections for one frame."""
        raise NotImplementedError


class YoloPersonDetector(PersonDetector):
    """Ultralytics YOLO person detector (optional dependency)."""

    def __init__(self, model: str = "yolov8n.pt", confidence: float = 0.35) -> None:
        """Load a YOLO checkpoint."""
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise ImportError("Install ultralytics to use YoloPersonDetector") from exc
        self.model = YOLO(model)
        self.confidence = float(confidence)

    def infer(self, frame: np.ndarray) -> List[Detection]:
        """Return detections whose class name is ``person``."""
        results = self.model(frame, conf=self.confidence, verbose=False)
        if not results:
            return []
        names = results[0].names or {}
        boxes = results[0].boxes
        if boxes is None:
            return []
        detections: List[Detection] = []
        for box in boxes:
            class_id = int(box.cls.item())
            label = str(names.get(class_id, class_id)).lower()
            if label != "person":
                continue
            xyxy = tuple(float(v) for v in box.xyxy[0].cpu().tolist())
            detections.append(
                Detection(bbox=xyxy, confidence=float(box.conf.item()), label=label, class_id=class_id)
            )
        return detections


@dataclass
class BatObservation:
    """A bat line inferred from the batter's wrists/elbows."""

    wrist: np.ndarray
    tip: np.ndarray
    confidence: float
    hand: str
    source: str = "pose"


class BatDetector(ABC):
    """Interface for bat observation."""

    @abstractmethod
    def infer(self, frame: np.ndarray, pose: Optional[PoseFrame], bbox: Sequence[float]) -> Optional[BatObservation]:
        """Return a bat observation for a person pose."""
        raise NotImplementedError


class PoseBatDetector(BatDetector):
    """Estimate the bat segment from the arm holding the bat.

    The lower/faster wrist is used as the grip; the forearm direction is
    extrapolated by roughly one body-width to estimate the bat tip.
    """

    def __init__(self, min_confidence: float = 0.2, length_scale: float = 1.35) -> None:
        """Configure detection thresholds."""
        self.min_confidence = float(min_confidence)
        self.length_scale = float(length_scale)

    def infer(self, frame: np.ndarray, pose: Optional[PoseFrame], bbox: Sequence[float]) -> Optional[BatObservation]:
        """Return a bat line from wrist/elbow geometry."""
        if pose is None or pose.keypoints.shape[0] < 17:
            return None
        points = pose.xy()
        conf = pose.keypoints[:, 2]
        sides = [
            ("left", L_WRIST, L_ELBOW, L_SHOULDER, L_HIP),
            ("right", R_WRIST, R_ELBOW, R_SHOULDER, R_HIP),
        ]
        core = points[[L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]]
        torso = core.mean(axis=0)
        candidates = []
        for hand, wrist_i, elbow_i, shoulder_i, hip_i in sides:
            visible = min(conf[wrist_i], conf[elbow_i], conf[shoulder_i], conf[hip_i])
            if visible < self.min_confidence:
                continue
            wrist = points[wrist_i]
            elbow = points[elbow_i]
            direction = wrist - elbow
            norm = float(np.linalg.norm(direction))
            if norm < 1e-3:
                continue
            # The hand further from the torso and nearer the blade is the grip.
            score = float(np.linalg.norm(wrist - np.asarray(torso))) + 0.35 * float(wrist[1])
            candidates.append((score, hand, wrist, direction / norm, visible))

        if not candidates:
            return None
        _, hand, wrist, direction, visible = max(candidates, key=lambda item: item[0])
        shoulder_span = float(np.linalg.norm(points[L_SHOULDER] - points[R_SHOULDER]))
        hip_span = float(np.linalg.norm(points[L_HIP] - points[R_HIP]))
        body_scale = max(shoulder_span, hip_span, 20.0)
        # Extrapolate the forearm; cap the bat length to a plausible body-relative span.
        length = clamp(body_scale * self.length_scale, body_scale * 0.8, body_scale * 2.2)
        tip = wrist + direction * length
        return BatObservation(wrist=wrist.astype(np.float32), tip=tip.astype(np.float32),
                              confidence=float(visible), hand=hand)


@dataclass
class BatterResult:
    """The selected batter for one frame."""

    detection: Detection
    pose: Optional[PoseFrame]
    bat: Optional[BatObservation]
    score: float
    handedness: str = "unknown"
    foot: str = "unknown"
    reasons: List[str] = field(default_factory=list)


class BatterSelector:
    """Select the person who is actually taking the batting shot."""

    def __init__(
        self,
        crease_band: Optional[Sequence[float]] = None,
        activity_weight: float = 0.35,
        bat_weight: float = 0.40,
        crease_weight: float = 0.25,
    ) -> None:
        """Configure the three selection weights."""
        self.crease_band = tuple(map(float, crease_band)) if crease_band else None
        self.activity_weight = float(activity_weight)
        self.bat_weight = float(bat_weight)
        self.crease_weight = float(crease_weight)
        self.bat_detector = PoseBatDetector()

    def select(
        self,
        detections: Sequence[Detection],
        poses: Optional[Sequence[Optional[PoseFrame]]] = None,
        frame_shape: Optional[Sequence[int]] = None,
        activity: Optional[Sequence[float]] = None,
    ) -> Optional[BatterResult]:
        """Return the highest-scoring batter candidate, or ``None``."""
        if not detections:
            return None
        height = float(frame_shape[0]) if frame_shape else 1.0
        results: List[BatterResult] = []
        for index, detection in enumerate(detections):
            pose = poses[index] if poses is not None and index < len(poses) else None
            bat = self.bat_detector.infer(np.empty((1, 1, 3), dtype=np.uint8), pose, detection.bbox)
            reasons: List[str] = []

            bat_score = 0.0
            if bat is not None:
                bat_score = bat.confidence
                if self._point_in_box(bat.wrist, detection.bbox):
                    bat_score += 0.5
                else:
                    bat_score *= 0.4
                reasons.append(f"bat:{bat.hand}:{bat_score:.2f}")

            crease_score = self._crease_score(detection.bbox, height)
            if crease_score > 0:
                reasons.append(f"crease:{crease_score:.2f}")

            activity_score = float(activity[index]) if activity is not None and index < len(activity) else 0.0
            activity_score = clamp(activity_score, 0.0, 1.0)
            if activity_score > 0:
                reasons.append(f"activity:{activity_score:.2f}")

            score = (
                self.bat_weight * bat_score
                + self.crease_weight * crease_score
                + self.activity_weight * activity_score
            )
            score += 0.05 * detection.confidence
            handedness = self._handedness(pose, bat)
            foot = self._foot(pose)
            results.append(BatterResult(detection, pose, bat, score, handedness, foot, reasons))

        return max(results, key=lambda item: item.score)

    @staticmethod
    def _point_in_box(point: np.ndarray, box: Sequence[float]) -> bool:
        x1, y1, x2, y2 = map(float, box)
        return bool(x1 - 8 <= point[0] <= x2 + 8 and y1 - 8 <= point[1] <= y2 + 8)

    def _crease_score(self, box: Sequence[float], frame_height: float) -> float:
        if not self.crease_band or frame_height <= 1:
            return 0.0
        low, high = self.crease_band
        center_y = (float(box[1]) + float(box[3])) * 0.5 / frame_height
        if low <= center_y <= high:
            return 1.0
        distance = min(abs(center_y - low), abs(center_y - high))
        return clamp(1.0 - distance / 0.35, 0.0, 1.0)

    @staticmethod
    def _handedness(pose: Optional[PoseFrame], bat: Optional[BatObservation]) -> str:
        if bat is None or pose is None:
            return "unknown"
        points = pose.xy()
        center_x = (points[R_SHOULDER, 0] + points[L_SHOULDER, 0]) * 0.5
        # Lower-hand side relative to the torso is a weak handedness cue.
        if bat.hand == "left":
            return "right" if bat.wrist[0] < center_x else "left"
        return "left" if bat.wrist[0] > center_x else "right"

    @staticmethod
    def _foot(pose: Optional[PoseFrame]) -> str:
        if pose is None:
            return "unknown"
        points = pose.xy()
        left = points[L_ANKLE]
        right = points[R_ANKLE]
        hip_center = (points[L_HIP] + points[R_HIP]) * 0.5
        stride = left - right
        if float(np.linalg.norm(stride)) < 8.0:
            return "neutral"
        forward = left if stride[1] < right[1] else right
        return "front" if forward[1] < hip_center[1] else "back"

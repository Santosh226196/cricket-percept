"""Ultralytics YOLO-pose backend (optional dependency)."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .base import PoseBackend, PoseFrame


class YoloPoseBackend(PoseBackend):
    """Use a YOLOv8/11-pose checkpoint as the pose estimator."""

    name = "yolo"

    def __init__(self, model: str = "yolo11n-pose.pt", confidence: float = 0.5) -> None:
        """Load a pose checkpoint; Ultralytics may download it if missing."""
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise ImportError("Install ultralytics to use the YOLO pose backend") from exc
        self.model = YOLO(model)
        self.confidence = float(confidence)

    def infer(self, frame: np.ndarray, bbox: Optional[Sequence[float]] = None) -> Optional[PoseFrame]:
        """Infer a COCO-17 pose, optionally restricted to a person crop."""
        source = frame
        offset_x = offset_y = 0.0
        if bbox:
            x1, y1, x2, y2 = map(float, bbox)
            offset_x, offset_y = x1, y1
            source = frame[int(y1):int(y2), int(x1):int(x2)]
        if source.size == 0:
            return None
        results = self.model(source, conf=self.confidence, classes=[0], verbose=False)
        if not results or results[0].keypoints is None:
            return None
        result = results[0]
        keypoints = result.keypoints.xy
        conf = result.keypoints.conf
        if keypoints is None or len(keypoints) == 0:
            return None
        scores = np.asarray(conf[0].cpu(), dtype=np.float32) if conf is not None else np.ones(17)
        best = int(np.argmax(scores.mean(axis=1))) if scores.ndim == 2 else 0
        xy = np.asarray(keypoints[best].cpu(), dtype=np.float32)
        xy[:, 0] += offset_x
        xy[:, 1] += offset_y
        person_conf = float(scores[best].mean()) if scores.ndim == 2 else float(scores.mean())
        points = np.column_stack([xy, np.full(len(xy), person_conf, dtype=np.float32)])
        if points.shape[0] != 17:
            return None
        boxes = result.boxes.xyxy
        chosen_box = np.asarray(boxes[best].cpu(), dtype=np.float32) if boxes is not None and len(boxes) else None
        if chosen_box is not None:
            chosen_box[[0, 2]] += offset_x
            chosen_box[[1, 3]] += offset_y
        return PoseFrame(keypoints=points, bbox=chosen_box, source=self.name)

"""MediaPipe Pose backend (optional dependency)."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .base import PoseBackend, PoseFrame, mediapipe_to_coco


class MediaPipePoseBackend(PoseBackend):
    """Wrap ``mediapipe.solutions.pose.Pose`` behind the shared interface."""

    name = "mediapipe"

    def __init__(self, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5) -> None:
        """Create the MediaPipe pose graph."""
        try:
            import mediapipe as mp
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise ImportError("Install mediapipe to use the MediaPipe pose backend") from exc

        self._mp = mp
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            min_detection_confidence=float(min_detection_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
            model_complexity=1,
        )

    def infer(self, frame: np.ndarray, bbox: Optional[Sequence[float]] = None) -> Optional[PoseFrame]:
        """Infer COCO-17 keypoints for the dominant person in ``frame``."""
        import cv2

        x1, y1, x2, y2 = (map(float, bbox) if bbox else
                          (0.0, 0.0, float(frame.shape[1]), float(frame.shape[0])))
        crop = frame[int(y1):int(y2), int(x1):int(x2)]
        if crop.size == 0:
            return None
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)
        if not result or not result.pose_landmarks:
            return None
        raw = np.array(
            [[point.x, point.y, point.visibility] for point in result.pose_landmarks.landmark],
            dtype=np.float32,
        )
        raw[:, 0] = raw[:, 0] * (x2 - x1) + x1
        raw[:, 1] = raw[:, 1] * (y2 - y1) + y1
        return PoseFrame(keypoints=mediapipe_to_coco(raw), bbox=bbox, source=self.name)

    def close(self) -> None:
        """Close the MediaPipe graph."""
        self.pose.close()

"""Pose backend interface and COCO-17 keypoint convention."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

# COCO-17 ordering used by every feature module.
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW = 5, 6, 7, 8
L_WRIST, R_WRIST, L_HIP, R_HIP = 9, 10, 11, 12
L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 13, 14, 15, 16

KEYPOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)

# MediaPipe Pose (33 points) -> COCO-17 indices. Missing face points reuse nose.
MEDIAPIPE_TO_COCO = [0, 2, 5, 3, 6, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


@dataclass
class PoseFrame:
    """One person's 2D pose in pixel coordinates.

    ``keypoints`` has shape ``(17, 3)``: ``x``, ``y`` and confidence.
    """

    keypoints: np.ndarray
    bbox: Optional[Sequence[float]] = None
    source: str = "unknown"
    frame_index: int = -1

    def __post_init__(self) -> None:
        """Coerce keypoints to a finite float32 array."""
        arr = np.asarray(self.keypoints, dtype=np.float32).reshape(-1, 3)
        arr[~np.isfinite(arr)] = 0.0
        self.keypoints = arr

    @property
    def confidence(self) -> float:
        """Mean keypoint confidence."""
        return float(np.mean(self.keypoints[:, 2])) if self.keypoints.size else 0.0

    def xy(self) -> np.ndarray:
        """Return the ``(17, 2)`` x/y coordinate array."""
        return self.keypoints[:, :2]

    def is_valid(self, min_confidence: float = 0.2) -> bool:
        """Whether enough keypoints were observed to be useful."""
        if self.keypoints.shape[0] != 17:
            return False
        visible = self.keypoints[:, 2] >= min_confidence
        required = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_WRIST, R_WRIST]
        return bool(visible[required].sum() >= 4) and self.confidence >= min_confidence * 0.5


def mediapipe_to_coco(points: np.ndarray) -> np.ndarray:
    """Convert 33-point MediaPipe output to COCO-17."""
    arr = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if arr.shape[0] == 17:
        return arr
    if arr.shape[0] < 33:
        raise ValueError(f"Expected 33 MediaPipe points, got {arr.shape[0]}")
    return arr[MEDIAPIPE_TO_COCO]


class PoseBackend(ABC):
    """Swappable pose estimator interface."""

    name = "base"

    @abstractmethod
    def infer(self, frame: np.ndarray, bbox: Optional[Sequence[float]] = None) -> Optional[PoseFrame]:
        """Estimate one or more poses and return the best pose for ``frame``."""
        raise NotImplementedError

    def close(self) -> None:
        """Release backend resources. Override when needed."""
        return None

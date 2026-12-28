"""Skeleton, bat and label overlay drawing for annotated output videos."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ..detect.person import BatObservation, Detection
from ..models.rule_based import ClassificationResult
from ..pose.base import PoseFrame

SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)


def _cv2():
    """Import OpenCV lazily."""
    import cv2

    return cv2


def draw_pose(frame: np.ndarray, pose: Optional[PoseFrame], colour: tuple[int, int, int] = (90, 230, 120)) -> np.ndarray:
    """Draw COCO-17 skeleton lines and keypoints in place."""
    if pose is None:
        return frame
    cv2 = _cv2()
    points = pose.xy()
    conf = pose.keypoints[:, 2]
    for start, end in SKELETON:
        if conf[start] < 0.15 or conf[end] < 0.15:
            continue
        p1 = tuple(map(int, points[start]))
        p2 = tuple(map(int, points[end]))
        cv2.line(frame, p1, p2, colour, 2, cv2.LINE_AA)
    for point, score in zip(points, conf):
        if score >= 0.15:
            cv2.circle(frame, tuple(map(int, point)), 3, colour, -1, cv2.LINE_AA)
    return frame


def draw_bat(frame: np.ndarray, bat: Optional[BatObservation]) -> np.ndarray:
    """Draw the inferred bat segment in place."""
    if bat is None:
        return frame
    cv2 = _cv2()
    cv2.line(frame, tuple(map(int, bat.wrist)), tuple(map(int, bat.tip)), (30, 180, 255), 3, cv2.LINE_AA)
    cv2.circle(frame, tuple(map(int, bat.tip)), 5, (30, 180, 255), -1, cv2.LINE_AA)
    return frame


def draw_batter_box(frame: np.ndarray, detection: Optional[Detection]) -> np.ndarray:
    """Draw the selected batter box in place."""
    if detection is None:
        return frame
    cv2 = _cv2()
    x1, y1, x2, y2 = map(int, detection.bbox)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 220, 130), 2)
    cv2.putText(frame, "BATTER", (x1, max(16, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (70, 220, 130), 2, cv2.LINE_AA)
    return frame


def draw_label(frame: np.ndarray, result: ClassificationResult, start_s: float, end_s: float) -> np.ndarray:
    """Draw the shot name, confidence and time window in place."""
    cv2 = _cv2()
    text = f"{result.label} {result.confidence:.0%} [{start_s:.2f}-{end_s:.2f}s]"
    if result.family_fallback:
        text += " (family)"
    cv2.rectangle(frame, (8, 8), (min(frame.shape[1] - 1, 620), 42), (12, 22, 30), -1)
    cv2.putText(frame, text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68,
                (235, 245, 255), 2, cv2.LINE_AA)
    return frame

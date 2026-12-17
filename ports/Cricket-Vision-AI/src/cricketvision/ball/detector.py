"""Ball-specific detection helpers (spec section 20).

The generic detector already emits ball boxes; what this module adds is the
recovery of balls the detector *missed*, which is the dominant failure mode.
A cricket ball at broadcast resolution is often 5-10 px across and heavily
motion-blurred, so it falls below the detector's confidence floor on a large
fraction of frames.

`refine_ball_candidates` searches a small region around the motion model's
prediction using classical CV — frame differencing plus a circularity test —
and proposes a candidate the neural detector did not find. Candidates from
this path are given a deliberately low confidence so that a real detection
always wins the association, and so their contribution is visible in the
trajectory's detection rate.
"""

from __future__ import annotations

from dataclasses import dataclass

from cricketvision.logging_utils import get_logger

log = get_logger(__name__)


@dataclass
class MotionCandidate:
    x: float
    y: float
    radius: float
    score: float


def find_motion_candidates(
    prev_gray,
    curr_gray,
    *,
    roi: tuple[int, int, int, int] | None = None,
    min_radius: float = 1.5,
    max_radius: float = 14.0,
    min_area: int = 4,
    max_area: int = 900,
) -> list[MotionCandidate]:
    """Propose ball candidates from inter-frame motion inside an ROI.

    Deliberately simple and fast: threshold the absolute frame difference,
    then keep blobs that are small, compact and roughly circular. A cricket
    ball satisfies all three; a moving arm or a panning background does not.
    """
    import cv2
    import numpy as np

    if prev_gray is None or curr_gray is None:
        return []

    if roi is not None:
        x0, y0, x1, y1 = (int(v) for v in roi)
        x0, y0 = max(0, x0), max(0, y0)
        x1 = min(curr_gray.shape[1], x1)
        y1 = min(curr_gray.shape[0], y1)
        if x1 <= x0 or y1 <= y0:
            return []
        prev_crop = prev_gray[y0:y1, x0:x1]
        curr_crop = curr_gray[y0:y1, x0:x1]
    else:
        x0 = y0 = 0
        prev_crop, curr_crop = prev_gray, curr_gray

    diff = cv2.absdiff(curr_crop, prev_crop)
    diff = cv2.GaussianBlur(diff, (3, 3), 0)
    _, mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[MotionCandidate] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        if radius < min_radius or radius > max_radius:
            continue
        # Circularity: a ball's blob fills most of its enclosing circle even
        # when blurred; a limb or a shadow edge does not.
        circularity = area / (np.pi * radius * radius + 1e-6)
        if circularity < 0.35:
            continue
        candidates.append(
            MotionCandidate(
                x=float(cx + x0),
                y=float(cy + y0),
                radius=float(radius),
                score=float(circularity),
            )
        )

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[:5]


def prediction_roi(
    predicted: tuple[float, float], frame_shape: tuple[int, int], size: int = 160
) -> tuple[int, int, int, int]:
    """A search window centred on the motion model's prediction."""
    px, py = predicted
    half = size // 2
    h, w = frame_shape[:2]
    return (
        max(0, int(px) - half),
        max(0, int(py) - half),
        min(w, int(px) + half),
        min(h, int(py) + half),
    )

"""Video overlay rendering (spec sections 17, 22, 41).

Draws detections, track IDs, the ball trail, pose skeletons, events and a HUD
onto each frame. This is the output people actually judge the system by, so a
few choices are deliberate:

* **The ball gets a ring, not a box.** At 6 px across, a bounding box is
  invisible; a ring drawn at a fixed minimum radius is not.
* **Interpolated trail points are hollow.** A viewer can see at a glance which
  part of the trajectory was measured and which was reconstructed.
* **Labels never run off-frame.** Text is clamped inside the image, because a
  half-cut label on the frame edge is the most common cosmetic failure in
  annotated sports footage.
* **The trail fades.** Older positions are drawn progressively dimmer and
  thinner, so direction of travel is readable from a single still frame.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cricketvision.constants import CLASS_COLOURS, SHOT_DISPLAY_NAMES
from cricketvision.logging_utils import get_logger
from cricketvision.pose.estimator import COCO_KEYPOINTS, SKELETON
from cricketvision.schema import BallPoint, CricketEvent, Detection, PoseFrame

log = get_logger(__name__)

FONT = 0  # cv2.FONT_HERSHEY_SIMPLEX
_HUD_BG = (28, 28, 28)
_HUD_FG = (238, 238, 238)
_ACCENT = (0, 220, 255)


def _colour_for(label: str) -> tuple[int, int, int]:
    return CLASS_COLOURS.get(label, (190, 190, 190))


def _put_label(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    colour: tuple[int, int, int],
    *,
    scale: float = 0.5,
    thickness: int = 1,
    text_colour: tuple[int, int, int] | None = None,
) -> None:
    """Draw a filled label chip, clamped to stay inside the frame."""
    import cv2

    h, w = img.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    pad = 4
    box_w, box_h = tw + pad * 2, th + baseline + pad

    x = max(0, min(x, w - box_w))
    y = max(box_h, min(y, h - 1))

    cv2.rectangle(img, (x, y - box_h), (x + box_w, y), colour, -1)
    luminance = 0.114 * colour[0] + 0.587 * colour[1] + 0.299 * colour[2]
    fg = text_colour or ((0, 0, 0) if luminance > 140 else (255, 255, 255))
    cv2.putText(img, text, (x + pad, y - pad - baseline // 2), FONT, scale, fg, thickness,
                cv2.LINE_AA)


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    *,
    show_labels: bool = True,
    show_track_ids: bool = True,
    show_confidence: bool = True,
    thickness: int = 2,
) -> np.ndarray:
    """Draw bounding boxes with class/role labels and track IDs."""
    import cv2

    for det in detections:
        label = det.label
        colour = _colour_for(label)
        x1, y1, x2, y2 = (int(v) for v in det.bbox.as_xyxy())

        if label == "ball":
            # A ring at a readable minimum radius; the true box is far too small.
            radius = max(9, int(max(det.bbox.width, det.bbox.height) / 2) + 4)
            centre = (int(det.bbox.cx), int(det.bbox.cy))
            cv2.circle(frame, centre, radius, colour, 2, cv2.LINE_AA)
            cv2.circle(frame, centre, 2, colour, -1, cv2.LINE_AA)
            if show_labels:
                _put_label(frame, f"ball {det.confidence:.2f}", centre[0] - 20,
                           centre[1] - radius - 4, colour, scale=0.45)
            continue

        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thickness)
        if not show_labels:
            continue

        parts = [label.replace("_", " ").title()]
        if show_track_ids and det.track_id is not None:
            parts.append(f"#{det.track_id}")
        if show_confidence:
            parts.append(f"{det.confidence:.2f}")
        _put_label(frame, " ".join(parts), x1, y1, colour)

    return frame


def draw_ball_trail(
    frame: np.ndarray,
    trail: list[BallPoint],
    *,
    max_length: int = 45,
    colour: tuple[int, int, int] = (0, 220, 255),
) -> np.ndarray:
    """Draw the ball's recent path, fading with age (spec section 22)."""
    import cv2

    if len(trail) < 2:
        return frame

    points = trail[-max_length:]
    n = len(points)
    for i in range(1, n):
        prev, curr = points[i - 1], points[i]
        age = i / n  # 0 = oldest, 1 = newest
        faded = tuple(int(c * (0.25 + 0.75 * age)) for c in colour)
        thickness = max(1, int(1 + 3 * age))
        cv2.line(
            frame,
            (int(prev.x), int(prev.y)),
            (int(curr.x), int(curr.y)),
            faded,
            thickness,
            cv2.LINE_AA,
        )

    for i, point in enumerate(points):
        age = (i + 1) / n
        radius = max(2, int(2 + 3 * age))
        if point.interpolated:
            # Hollow: reconstructed, not observed.
            cv2.circle(frame, (int(point.x), int(point.y)), radius, colour, 1, cv2.LINE_AA)
        else:
            faded = tuple(int(c * (0.4 + 0.6 * age)) for c in colour)
            cv2.circle(frame, (int(point.x), int(point.y)), radius, faded, -1, cv2.LINE_AA)

    return frame


def draw_bounce_markers(
    frame: np.ndarray, bounces: list[tuple[int, float, float]], current_frame: int
) -> np.ndarray:
    """Mark where the ball pitched, persisting after the bounce frame."""
    import cv2

    for bounce_frame, x, y in bounces:
        if bounce_frame > current_frame:
            continue
        age = current_frame - bounce_frame
        # Expanding ring for the first half-second, then a static marker.
        if age < 15:
            cv2.circle(frame, (int(x), int(y)), 10 + age * 2, (60, 60, 255),
                       2, cv2.LINE_AA)
        cv2.drawMarker(frame, (int(x), int(y)), (60, 60, 255), cv2.MARKER_CROSS, 16, 2)
        _put_label(frame, "bounce", int(x) + 10, int(y) - 8, (60, 60, 255), scale=0.42)
    return frame


def draw_pose(
    frame: np.ndarray,
    poses: list[PoseFrame],
    *,
    min_confidence: float = 0.3,
    colour: tuple[int, int, int] = (255, 200, 0),
    show_angles: bool = True,
) -> np.ndarray:
    """Draw skeletons and, optionally, the key joint angles."""
    import cv2

    for pose in poses:
        keypoints = pose.keypoints
        if not keypoints:
            continue
        by_index = {i: kp for i, kp in enumerate(keypoints) if i < len(COCO_KEYPOINTS)}

        for a, b in SKELETON:
            kp_a, kp_b = by_index.get(a), by_index.get(b)
            if not kp_a or not kp_b:
                continue
            if kp_a.confidence < min_confidence or kp_b.confidence < min_confidence:
                continue
            cv2.line(frame, (int(kp_a.x), int(kp_a.y)), (int(kp_b.x), int(kp_b.y)),
                     colour, 2, cv2.LINE_AA)

        for kp in keypoints:
            if kp.confidence < min_confidence:
                continue
            cv2.circle(frame, (int(kp.x), int(kp.y)), 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (int(kp.x), int(kp.y)), 3, colour, 1, cv2.LINE_AA)

        if show_angles and pose.angles:
            anchor = _pose_anchor(pose)
            if anchor:
                x, y = anchor
                for i, (name, value) in enumerate(sorted(pose.angles.items())[:3]):
                    _put_label(
                        frame,
                        f"{name.replace('_', ' ')}: {value:.0f}",
                        int(x) + 12,
                        int(y) + i * 18,
                        (40, 40, 40),
                        scale=0.42,
                        text_colour=(230, 230, 230),
                    )
    return frame


def _pose_anchor(pose: PoseFrame) -> tuple[float, float] | None:
    for name in ("right_shoulder", "left_shoulder", "nose"):
        kp = pose.keypoint(name)
        if kp and kp.confidence >= 0.3:
            return kp.x, kp.y
    return None


def draw_events(
    frame: np.ndarray, events: list[CricketEvent], current_frame: int, *, window: int = 30
) -> np.ndarray:
    """Flash recent events in the corner, with their confidence."""
    recent = [e for e in events if 0 <= current_frame - e.frame <= window]
    if not recent:
        return frame

    h, w = frame.shape[:2]
    for i, event in enumerate(recent[-3:]):
        age = (current_frame - event.frame) / window
        text = f"{event.event_type.replace('_', ' ').upper()}  {event.confidence:.0%}"
        colour = (
            int(60 + 60 * age),
            int(200 * (1 - age) + 40),
            int(255 * (1 - age) + 40),
        )
        _put_label(frame, text, w - 320, 90 + i * 28, colour, scale=0.55, thickness=1)
    return frame


def draw_hud(
    frame: np.ndarray,
    info: dict[str, Any],
    *,
    height: int = 74,
) -> np.ndarray:
    """Draw the top status bar: frame, time, counts and current shot."""
    import cv2

    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, height), _HUD_BG, -1)
    # Semi-transparent so the action underneath is not fully hidden.
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    cv2.putText(frame, "CricketVision AI", (16, 28), FONT, 0.7, _ACCENT, 2, cv2.LINE_AA)

    left = 16
    line2 = (
        f"Frame {info.get('frame', 0)}/{info.get('total_frames', 0)}   "
        f"t={info.get('time', 0.0):.2f}s   "
        f"{info.get('fps_processing', 0.0):.1f} FPS"
    )
    cv2.putText(frame, line2, (left, 54), FONT, 0.5, _HUD_FG, 1, cv2.LINE_AA)

    counts = info.get("counts") or {}
    if counts:
        text = "   ".join(f"{k}: {v}" for k, v in counts.items() if v)
        cv2.putText(frame, text, (330, 54), FONT, 0.5, (190, 190, 190), 1, cv2.LINE_AA)

    shot = info.get("current_shot")
    if shot:
        label = SHOT_DISPLAY_NAMES.get(shot.get("shot_type", ""), shot.get("shot_type", ""))
        text = f"SHOT: {label}  {shot.get('confidence', 0) * 100:.1f}%"
        _put_label(frame, text, w - 340, 34, _ACCENT, scale=0.6, thickness=2)

    if info.get("fallback_detector"):
        # Never let a viewer mistake COCO-fallback output for a trained
        # cricket detector.
        _put_label(
            frame,
            "PRETRAINED FALLBACK DETECTOR - roles inferred geometrically",
            16,
            h - 12,
            (0, 140, 220),
            scale=0.48,
        )
    if info.get("uncalibrated") and info.get("show_calibration_notice", True):
        _put_label(
            frame,
            "Uncalibrated camera: speeds/distances are image-plane estimates",
            16,
            h - 34 if info.get("fallback_detector") else h - 12,
            (60, 60, 60),
            scale=0.44,
            text_colour=(210, 210, 210),
        )
    return frame


def draw_shot_panel(
    frame: np.ndarray, probabilities: dict[str, float], *, top_k: int = 5
) -> np.ndarray:
    """Draw the top-k shot probability bars (spec section 30)."""
    import cv2

    if not probabilities:
        return frame

    ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    h, w = frame.shape[:2]
    panel_w, row_h = 300, 26
    x0 = w - panel_w - 16
    y0 = 100
    panel_h = row_h * len(ranked) + 34

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), _HUD_BG, -1)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
    cv2.putText(frame, "Top predictions", (x0 + 12, y0 + 22), FONT, 0.5, _ACCENT, 1,
                cv2.LINE_AA)

    for i, (name, probability) in enumerate(ranked):
        y = y0 + 34 + i * row_h
        bar_w = int((panel_w - 150) * probability)
        cv2.rectangle(frame, (x0 + 130, y), (x0 + 130 + bar_w, y + 14),
                      _ACCENT if i == 0 else (110, 110, 110), -1)
        label = SHOT_DISPLAY_NAMES.get(name, name)
        cv2.putText(frame, label[:16], (x0 + 12, y + 12), FONT, 0.42, _HUD_FG, 1, cv2.LINE_AA)
        cv2.putText(frame, f"{probability * 100:.1f}%", (x0 + panel_w - 52, y + 12),
                    FONT, 0.42, _HUD_FG, 1, cv2.LINE_AA)
    return frame


def annotate_frame(
    frame: np.ndarray,
    *,
    detections: list[Detection] | None = None,
    ball_trail: list[BallPoint] | None = None,
    bounces: list[tuple[int, float, float]] | None = None,
    poses: list[PoseFrame] | None = None,
    events: list[CricketEvent] | None = None,
    hud: dict[str, Any] | None = None,
    shot_probabilities: dict[str, float] | None = None,
    draw_config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Apply every enabled overlay to one frame, in draw order."""
    config = draw_config or {}
    if detections and config.get("boxes", True):
        draw_detections(
            frame,
            detections,
            show_labels=config.get("labels", True),
            show_track_ids=config.get("track_ids", True),
        )
    if ball_trail and config.get("ball_trail", True):
        draw_ball_trail(frame, ball_trail, max_length=int(config.get("trail_length", 45)))
    if bounces and hud:
        draw_bounce_markers(frame, bounces, int(hud.get("frame", 0)))
    if poses and config.get("pose", True):
        draw_pose(frame, poses)
    if events and hud and config.get("events", True):
        draw_events(frame, events, int(hud.get("frame", 0)))
    if shot_probabilities:
        draw_shot_panel(frame, shot_probabilities)
    if hud and config.get("hud", True):
        draw_hud(frame, hud)
    return frame

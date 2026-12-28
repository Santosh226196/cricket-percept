"""Unified local vision: only cricket things that matter, tracked smoothly.

The service deliberately reports only the objects the Match Centre needs:

* batsman and bowler (the only two people classes);
* ball and bat;
* wickets on both ends (when visible) and a pitch line between them;
* 17-point pose bones stay attached to those two players, not to fielders.

Fielders, wicket keepers, chairs, rackets, goalposts and every other COCO class
are dropped before the result leaves this module. Detections are chosen once
per sampled frame and interpolated on the client so they move smoothly.
"""

from __future__ import annotations

import math
import os
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from config import role_config
from turbo import CREW, crew, give_way, open_video, own, use_cores
from features.pose_detection.refinement import (
    MAX_POSE_REFINEMENTS_PER_FRAME,
    POSE_CROP_MAX_H,
    POSE_CROP_TARGET_H,
    POSE_MODEL_SIZE,
    pose_quality,
    should_refine_pose,
)

MODELS_DIR = Path(__file__).resolve().parent / "models"
POSE_MODEL = MODELS_DIR / "yolo11n-pose.pt"
OBJECT_MODEL = MODELS_DIR / "yolo11n.pt"
BAT_MODEL = MODELS_DIR / "cricket-bat-yolov8.pt"

# COCO/YOLO pose order, used by CricPose360 notebooks and the main app's
# MediaPipe swing helper. Keeping names here makes the overlay self-describing.
JOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# Skeleton edges drawn as "bones" on the video.
BONES = [
    [0, 1], [0, 2], [1, 3], [2, 4],           # head
    [5, 6], [5, 11], [6, 12],                 # shoulders / torso
    [5, 7], [7, 9], [6, 8], [8, 10],          # arms
    [11, 12], [11, 13], [13, 15],             # hips / left leg
    [12, 14], [14, 16],                       # right leg
]

BALL_LONG_SIDE = int(os.getenv("VISION_BALL_SIDE", "1600"))
ROLES = ["batsman", "bowler"]
CLASSES = ROLES + ["ball", "bat", "wicket"]

_model = None
_model_error = ""
_object_model = None
_object_error = ""
_bat_model = None
_bat_error = ""


def _pose_path():
    configured = os.getenv("POSE_MODEL", "").strip()
    if configured.lower() == "off":
        return None
    if configured:
        return configured if os.path.exists(configured) else None
    for name in ("yolo11n-pose.pt", "yolo11s-pose.pt", "yolov8n-pose.pt"):
        path = MODELS_DIR / name
        if path.exists():
            return str(path)
    return None


def _load_pose():
    global _model, _model_error
    if _model is not None or _model_error:
        return own(_model)
    path = _pose_path()
    if not path:
        _model_error = "pose model not found (service/models/yolo11n-pose.pt)"
        return None
    try:
        from ultralytics import YOLO

        _model = YOLO(path)
        return own(_model)
    except Exception as exc:  # noqa: BLE001 - optional backend
        _model_error = f"cannot load pose model: {exc}"
        return None


def _object_path():
    configured = os.getenv("OBJECT_MODEL", "").strip()
    if configured.lower() == "off":
        return None
    if configured:
        return configured if os.path.exists(configured) else None
    for name in ("yolo11n.pt", "yolov8n.pt"):
        path = MODELS_DIR / name
        if path.exists():
            return str(path)
    return None


def _load_object():
    """COCO detector for person / sports ball / baseball bat boxes."""
    global _object_model, _object_error
    if _object_model is not None or _object_error:
        return own(_object_model)
    path = _object_path()
    if not path:
        _object_error = "object model not found (service/models/yolo11n.pt)"
        return None
    try:
        from ultralytics import YOLO

        _object_model = YOLO(path)
        return own(_object_model)
    except Exception as exc:  # noqa: BLE001 - optional backend
        _object_error = f"cannot load object model: {exc}"
        return None


def _bat_path():
    configured = os.getenv("BAT_MODEL", "").strip()
    if configured.lower() == "off":
        return None
    if configured:
        return configured if os.path.exists(configured) else None
    return str(BAT_MODEL) if BAT_MODEL.exists() else None


def _load_bat():
    """Fine-tuned small YOLO for cricket bats (single class: cricket_bat)."""
    global _bat_model, _bat_error
    if _bat_model is not None or _bat_error:
        return own(_bat_model)
    path = _bat_path()
    if not path:
        _bat_error = "bat model not found (service/models/cricket-bat-yolov8.pt)"
        return None
    try:
        from ultralytics import YOLO

        _bat_model = YOLO(path)
        return own(_bat_model)
    except Exception as exc:  # noqa: BLE001 - optional backend
        _bat_error = f"cannot load bat model: {exc}"
        return None


def info():
    """Health summary for /health and the main UI."""
    object_path = _object_path()
    object_available = object_path is not None and _load_object() is not None
    bat_path = _bat_path()
    bat_available = bat_path is not None and _load_bat() is not None
    return {
        "available": _pose_path() is not None and _load_pose() is not None,
        "path": _pose_path(),
        "error": _model_error or None,
        "joints": JOINTS,
        "bones": BONES,
        "roles": ROLES,
        "classes": CLASSES,
        "objectModel": {
            "available": object_available,
            "path": object_path,
            "error": _object_error or None,
        },
        "batModel": {
            "available": bat_available,
            "path": bat_path,
            "error": _bat_error or None,
            "classes": ["cricket_bat"],
        },
    }


def _xyxy(box):
    return [round(float(v), 1) for v in box[:4]]


def _score(box, fallback=0.0):
    try:
        return round(float(box[4]), 3) if len(box) > 4 else round(float(fallback), 3)
    except (TypeError, ValueError):
        return round(float(fallback), 3)


def _name(names, cls):
    try:
        return str(names.get(int(cls), int(cls))).lower()
    except (AttributeError, TypeError, ValueError):
        return str(cls).lower()


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def _overlap_ratio(box, inner):
    """Fraction of `inner` that lies inside `box`."""
    ix1, iy1 = max(box[0], inner[0]), max(box[1], inner[1])
    ix2, iy2 = min(box[2], inner[2]), min(box[3], inner[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def _centre(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _expand(box, fraction=0.2):
    cx, cy = _centre(box)
    hw = (box[2] - box[0]) / 2.0
    hh = (box[3] - box[1]) / 2.0
    return [cx - hw * (1 + fraction), cy - hh * (1 + fraction),
            cx + hw * (1 + fraction), cy + hh * (1 + fraction)]


def _inside(point, box):
    return box[0] <= point["u"] <= box[2] and box[1] <= point["v"] <= box[3]


def _runs(mask):
    """Contiguous True runs in a 1-D mask, as (start, end) pairs."""
    out = []
    start = None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        elif not value and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def _pitch_box(frame):
    """Bounding box of a large beige pitch region, or None.

    Guards the whole-frame stump fallback: white bars outside a pitch are much
    more likely to be a goalpost, fence or sign than cricket stumps.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    beige = ((hue >= 8) & (hue <= 32) & (sat >= 25) & (sat <= 140) & (val >= 120)).astype(np.uint8)
    beige = cv2.morphologyEx(beige, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    beige = cv2.morphologyEx(beige, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(beige, 8)
    if count < 2:
        return None
    x, y, w, h, area = [int(v) for v in stats[1 + int(np.argmax(stats[1:, 4]))]]
    if area < 0.15 * frame.shape[0] * frame.shape[1] or w < 0.15 * frame.shape[1] or h < 0.3 * frame.shape[0]:
        return None
    # A pitch strip is markedly taller than it is wide. A broad beige rectangle
    # is a court, a dirty patch or a warm-coloured outfield, not a pitch.
    if h < 1.2 * w:
        return None
    return [x, y, x + w, y + h]


def _visible_stumps(frame, zone=None, t=0.0):
    """Find three painted/wooden stumps, not only lit LED stumps.

    With a pitch-view zone the search is limited to the far end of the strip.
    Without one, a green field plus three evenly spaced vertical bars is still
    enough to call stumps. Fence posts fail the spacing/height tests.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (((hue >= 35) & (hue <= 90) & (sat >= 50)) |
             ((hue >= 26) & (hue < 35) & (sat >= 145))) & (val >= 50)
    if zone is not None:
        x0, y0, x1, y1 = [int(v) for v in zone[:4]]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        min_bars = 2
        threshold = 0.32
    else:
        if green.mean() < 0.25:
            return None
        x0, y0, x1, y1 = int(w * 0.18), int(h * 0.08), int(w * 0.82), int(h * 0.92)
        min_bars = 3
        threshold = 0.45
    if x1 - x0 < 20 or y1 - y0 < 40:
        return None

    crop = hsv[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    v = crop[..., 2].astype(np.int16)
    s = crop[..., 1]
    background = cv2.GaussianBlur(v.astype(np.uint8), (0, 0), max(3, cw / 12.0)).astype(np.int16)
    white = ((v > 150) & (s < 105)).astype(np.uint8)
    contrast = ((v - background > 18) & (v > 105) & (s < 150)).astype(np.uint8)
    mask = cv2.max(white, contrast)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 2), np.uint8))
    columns = mask.mean(axis=0)

    bars = []
    for a, b in _runs(columns > threshold):
        bar_width = b - a + 1
        if bar_width < 2 or bar_width > max(8, cw * 0.16):
            continue
        rows = np.where(mask[:, a:b + 1].mean(axis=1) > 0.22)[0]
        span = rows[-1] - rows[0] + 1
        if len(rows) < max(12, ch * 0.35) or span < ch * 0.4 or span < bar_width * 2:
            continue
        if float(white[:, a:b + 1].mean()) < 0.35:
            continue
        bars.append((a, b, int(rows[0]), int(rows[-1]), float(columns[a:b + 1].max())))
    if len(bars) < min_bars:
        return None
    heights = [r1 - r0 + 1 for _, _, r0, r1, _ in bars]
    widths = [b - a + 1 for a, b, _, _, _ in bars]
    if max(heights) > min(heights) * 1.8:
        return None

    centres = [(a + b) / 2.0 for a, b, _, _, _ in bars]
    gaps = [b - a for a, b in zip(centres, centres[1:])]
    if gaps and (min(gaps) <= 0 or max(gaps) > min(gaps) * 2.2):
        return None
    # Three thick posts packed into a tall narrow group are signage, fencing or
    # a window frame. Real stumps are separated by at least their own width and
    # are not many times taller than the gap between them.
    if gaps and min(gaps) < max(widths) * 1.2:
        return None
    if gaps and max(heights) > min(gaps) * 6:
        return None
    xs0 = [a for a, _, _, _, _ in bars]
    xs1 = [b for _, b, _, _, _ in bars]
    ys0 = [r0 for _, _, r0, _, _ in bars]
    ys1 = [r1 for _, _, _, r1, _ in bars]
    box = [x0 + min(xs0), y0 + min(ys0), x0 + max(xs1) + 1, y0 + max(ys1) + 1]
    confidence = min(0.92, 0.46 + 0.08 * len(bars) + 0.2 * float(np.mean([b[4] for b in bars])))
    return {
        "kind": "stumps",
        "cue": "visible stumps",
        "t": round(float(t), 3),
        "box": [int(v) for v in box],
        "confidence": round(confidence, 2),
        "bars": len(bars),
    }


def _infer_bat_from_pose(frame, person):
    """Bat-like box from the wrists, elbow direction and wood/tape pixels.

    YOLO's COCO classes do not include a cricket bat. When pose gives us the
    hands and a visible wood/coloured strip beyond them, that is enough to draw
    a bat box without inventing one from pose alone.
    """
    points = person.get("keypoints") or []
    pbox = person.get("box") or []
    if len(points) < 17 or len(pbox) < 4:
        return []
    h, w = frame.shape[:2]
    person_h = max(10.0, float(pbox[3]) - float(pbox[1]))
    out = []
    for elbow_i, wrist_i in ((7, 9), (8, 10)):
        elbow, wrist = points[elbow_i], points[wrist_i]
        if len(elbow) < 3 or len(wrist) < 3 or min(float(elbow[2]), float(wrist[2])) < 0.25:
            continue
        ex, ey = float(elbow[0]), float(elbow[1])
        wx, wy = float(wrist[0]), float(wrist[1])
        dx, dy = wx - ex, wy - ey
        norm = math.hypot(dx, dy)
        if norm < 6:
            continue
        ux, uy = dx / norm, dy / norm
        length = max(24.0, min(person_h * 1.15, norm * 3.2))
        tx, ty = wx + ux * length, wy + uy * length
        half = max(4.0, person_h * 0.055)
        nx, ny = -uy * half, ux * half
        corners = [(wx + nx, wy + ny), (tx + nx, ty + ny),
                   (tx - nx, ty - ny), (wx - nx, wy - ny)]
        x0 = int(max(0, min(p[0] for p in corners)))
        x1 = int(min(w - 1, max(p[0] for p in corners)))
        y0 = int(max(0, min(p[1] for p in corners)))
        y1 = int(min(h - 1, max(p[1] for p in corners)))
        if x1 - x0 < 8 or y1 - y0 < 6:
            continue
        # Only the strip beyond the wrist: converting a whole 4K frame per
        # person per frame cost more than the pose model itself.
        crop = cv2.cvtColor(frame[y0:y1 + 1, x0:x1 + 1], cv2.COLOR_BGR2HSV)
        ch, cs, cv = crop[..., 0], crop[..., 1], crop[..., 2]
        # Willow measured at hue 7-16, saturation 54-112 (IMG_3235). Hue up to
        # 35 took in the fluorescent yellow (hue 30, saturation 255)
        # plastic stumps of a backyard net (IMG_3235: a bat box on a stump).
        wood = ((ch >= 5) & (ch <= 26) & (cs >= 35) & (cs <= 210) & (cv >= 90))
        tape = (cs <= 70) & (cv >= 150)
        green = (ch >= 35) & (ch <= 90) & (cs >= 50)
        mask = (wood | tape) & ~green
        # Hands, arms and shirt sit inside the body box; only wood beyond the
        # wrist counts as a bat. This keeps skin tones from becoming bats.
        gy, gx = np.ogrid[y0:y1 + 1, x0:x1 + 1]
        mask[(gx >= pbox[0]) & (gx <= pbox[2]) & (gy >= pbox[1]) & (gy <= pbox[3])] = False
        fraction = float(mask.mean())
        if fraction < 0.10:
            continue
        ys, xs = np.where(mask)
        if len(xs) < 12:
            continue
        mw = int(xs.max() - xs.min() + 1)
        mh = int(ys.max() - ys.min() + 1)
        if max(mw, mh) / max(1, min(mw, mh)) < 2.0:
            continue
        along = (xs - wx) * ux + (ys - wy) * uy
        across = (xs - wx) * -uy + (ys - wy) * ux
        along_span = float(along.max() - along.min())
        across_span = float(across.max() - across.min())
        if along_span < length * 0.35 or along_span < across_span * 2.2:
            continue
        box = [x0 + int(xs.min()), y0 + int(ys.min()),
               x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1]
        out.append({
            "box": [round(float(v), 1) for v in box],
            "score": round(min(0.9, 0.32 + fraction * 1.2), 3),
            "source": "pose-wood",
        })
    return out[:2]


def _bat_class_ids(model):
    names = getattr(model, "names", {}) or {}
    ids = [k for k, v in names.items() if any(tok in str(v).lower() for tok in ("bat", "cricket"))]
    if not ids and len(names) <= 1:
        ids = list(names.keys()) or [0]
    return ids or None


def _bat_crops(frame, people, striker_end, cfg):
    """Crops where a small bat can be found: striker-end band + person crops."""
    h, w = frame.shape[:2]
    crops = []
    band = _roi_band(frame, striker_end)
    x0, y0, x1, y1 = band
    if x1 - x0 >= 24 and y1 - y0 >= 32:
        crops.append((x0, y0, x1, y1))
    order = sorted(people, key=lambda p: -_striker_end_score(p.get("box"), w, h, striker_end))
    for person in order[:3]:
        box = person.get("box") or []
        if len(box) < 4:
            continue
        bx1, by1, bx2, by2 = [float(v) for v in box[:4]]
        bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
        cx0 = int(max(0, bx1 - 1.1 * bw))
        cy0 = int(max(0, by1 - 0.55 * bh))
        cx1 = int(min(w, bx2 + 1.1 * bw))
        cy1 = int(min(h, by2 + 0.25 * bh))
        if cx1 - cx0 < 32 or cy1 - cy0 < 32:
            continue
        # Skip a person crop that is almost the same region as the ROI band.
        if any(_iou([cx0, cy0, cx1, cy1], c) > 0.80 for c in crops):
            continue
        crops.append((cx0, cy0, cx1, cy1))
    return crops


def _detect_bats_with_model(frame, people, striker_end, cfg):
    """Run the fine-tuned bat model on the striker ROI, then on person crops.

    The far bat is ~15-40 px in a 4K frame, so it is invisible at whole-frame
    input. Crops are inferred at bat_imgsz; boxes are mapped back to full-frame
    pixels. NMS IoU and confidence come from RoleConfig. If the ROI already
    found a bat, person crops are skipped to keep the overlay fast.
    """
    model = _load_bat()
    if model is None:
        return []
    h, w = frame.shape[:2]
    out = []
    classes = _bat_class_ids(model)
    for x0, y0, x1, y1 in _bat_crops(frame, people, striker_end, cfg):
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        try:
            results = model.predict(crop, conf=cfg.bat_conf, imgsz=cfg.bat_imgsz,
                                    iou=cfg.bat_iou, classes=classes, verbose=False)
        except Exception:  # noqa: BLE001 - bat evidence is optional
            continue
        ch, cw = crop.shape[:2]
        for res in results:
            names = getattr(res, "names", {}) or {}
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            xyxy = getattr(boxes, "xyxy", None)
            confs = getattr(boxes, "conf", None)
            clss = getattr(boxes, "cls", None)
            for i in range(len(xyxy) if xyxy is not None else 0):
                label = _name(names, int(clss[i]) if clss is not None else 0).lower()
                if classes is not None and "bat" not in label and "cricket" not in label:
                    continue
                bx1, by1, bx2, by2 = [float(v) for v in xyxy[i]]
                bx1, by1 = max(0.0, bx1), max(0.0, by1)
                bx2, by2 = min(float(cw), bx2), min(float(ch), by2)
                if bx2 - bx1 < 3 or by2 - by1 < 3:
                    continue
                score = float(confs[i]) if confs is not None else cfg.bat_conf
                item = {
                    "box": _xyxy((bx1 + x0, by1 + y0, bx2 + x0, by2 + y0)),
                    "score": round(score, 3), "source": "bat-model",
                }
                if any(_iou(item["box"], other["box"]) > 0.45 for other in out):
                    continue
                out.append(item)
        if out:
            break
    out.sort(key=lambda item: -item["score"])
    return out[:4]


def _bat_axis(bbox):
    """Two ends of the bat's long axis: (handle candidate, tip candidate)."""
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    if (y2 - y1) >= (x2 - x1):
        return (cx, y1), (cx, y2)
    return (x1, cy), (x2, cy)


def _holding_score(person, bat, width, height, cfg=None):
    """Score one (bat, person) pair as "this person holds this bat".

    Wrist keypoints near the bat handle are the strongest cue, box overlap /
    proximity is weaker, and forearm-to-bat alignment is the smallest cue.
    Without wrist keypoints the score is capped below hold_threshold so a box
    alone cannot name a batsman.
    """
    cfg = cfg or role_config()
    pbox = person.get("box") or []
    bbox = bat.get("box") or []
    if len(pbox) < 4 or len(bbox) < 4:
        return 0.0, {}
    bh = max(1.0, float(pbox[3]) - float(pbox[1]))
    points = person.get("keypoints") or []
    wrists, forearms = [], []
    if len(points) >= 11:
        for elbow_i, wrist_i in ((7, 9), (8, 10)):
            wrist = points[wrist_i]
            if len(wrist) >= 3 and float(wrist[2]) >= 0.25:
                wrists.append((float(wrist[0]), float(wrist[1])))
                elbow = points[elbow_i]
                if len(elbow) >= 3 and float(elbow[2]) >= 0.25:
                    forearms.append((float(wrist[0]) - float(elbow[0]),
                                     float(wrist[1]) - float(elbow[1])))
    end_a, end_b = _bat_axis(bbox)
    if wrists:
        dist_a = min(math.hypot(wx - end_a[0], wy - end_a[1]) for wx, wy in wrists)
        dist_b = min(math.hypot(wx - end_b[0], wy - end_b[1]) for wx, wy in wrists)
        handle, tip, handle_dist = (end_a, end_b, dist_a) if dist_a <= dist_b else (end_b, end_a, dist_b)
        hand_fit = _clamp01(1.0 - handle_dist / (0.55 * bh))
    else:
        handle, tip = end_a, end_b
        hand_fit = 0.0
    overlap = _overlap_ratio(pbox, bbox)
    bcx, bcy = _centre(bbox)
    dx = max(float(pbox[0]) - bcx, 0.0, bcx - float(pbox[2]))
    dy = max(float(pbox[1]) - bcy, 0.0, bcy - float(pbox[3]))
    near = _clamp01(1.0 - math.hypot(dx, dy) / (0.8 * bh))
    box_fit = max(overlap, 0.75 * near)
    bdx, bdy = tip[0] - handle[0], tip[1] - handle[1]
    blen = math.hypot(bdx, bdy)
    orient = 0.0
    if forearms and blen > 1.0:
        ux, uy = bdx / blen, bdy / blen
        best = 0.0
        for fx, fy in forearms:
            flen = math.hypot(fx, fy)
            if flen > 1.0:
                best = max(best, abs((ux * fx + uy * fy) / flen))
        orient = _clamp01((best - 0.15) / 0.65)
    else:
        # No arm direction: a bat whose centre is outside the body box is more
        # likely held out from the hands than one centred on the torso.
        orient = 0.35 if not _inside({"u": bcx, "v": bcy}, _expand(pbox, 0.15)) else 0.0
    if wrists:
        score = (cfg.hold_weight_hand * hand_fit + cfg.hold_weight_box * box_fit
                 + cfg.hold_weight_orient * orient)
    else:
        score = min(0.45, 0.65 * box_fit + 0.35 * 0.5 * orient)
    detail = {
        "hand": round(hand_fit, 2), "box": round(box_fit, 2),
        "orient": round(orient, 2), "source": bat.get("source", ""),
    }
    return round(_clamp01(score), 3), detail


def _detect_objects(frame, conf=0.22, max_people=6):
    """Generic COCO boxes: person, sports ball and baseball bat (cricket bat)."""
    out = {"people": [], "balls": [], "bats": []}
    model = _load_object()
    if model is None:
        return out
    try:
        for res in model.predict(frame, conf=conf, imgsz=640, verbose=False):
            names = getattr(res, "names", {}) or {}
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                label = _name(names, getattr(box, "cls", [-1])[0] if getattr(box, "cls", None) is not None else -1)
                score = float(box.conf[0]) if getattr(box, "conf", None) is not None else conf
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                if "ball" in label:
                    if len(out["balls"]) >= 8:
                        continue
                    out["balls"].append({
                        "u": round((x1 + x2) / 2.0, 1), "v": round((y1 + y2) / 2.0, 1),
                        "d": round(max(x2 - x1, y2 - y1), 1),
                        "conf": round(score, 3), "source": "coco",
                    })
                elif "bat" in label or "racket" in label:
                    if len(out["bats"]) >= 6:
                        continue
                    out["bats"].append({
                        "box": _xyxy((x1, y1, x2, y2)), "score": round(score, 3),
                        "source": "coco",
                    })
                elif "person" in label:
                    if len(out["people"]) >= max_people:
                        continue
                    out["people"].append({
                        "box": _xyxy((x1, y1, x2, y2)), "score": round(score, 3),
                        "keypoints": [], "source": "coco",
                    })
    except Exception as exc:  # noqa: BLE001 - never fail the whole clip
        _object_error = f"object inference failed: {exc}"
    return out


def _pose_on_crop(model, frame, box, conf=0.25):
    """17 keypoints in frame pixels for one small person, or None."""
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    bw, bh = x2 - x1, y2 - y1
    if bh <= 8 or not should_refine_pose(frame, box, []):
        return None
    fh, fw = frame.shape[:2]
    cx0, cy0 = int(max(0, x1 - 0.6 * bw)), int(max(0, y1 - 0.25 * bh))
    cx1, cy1 = int(min(fw, x2 + 0.6 * bw)), int(min(fh, y2 + 0.15 * bh))
    crop = frame[cy0:cy1, cx0:cx1]
    if crop.size == 0:
        return None
    k = POSE_CROP_TARGET_H / max(1.0, bh)
    big = cv2.resize(crop, (max(8, int(crop.shape[1] * k)), max(8, int(crop.shape[0] * k))), interpolation=cv2.INTER_CUBIC)
    try:
        res = next(iter(model.predict(big, conf=conf, imgsz=max(320, (max(big.shape[:2]) + 31) // 32 * 32), verbose=False)), None)
    except Exception:  # noqa: BLE001 - extra evidence only
        return None
    kps = getattr(getattr(res, "keypoints", None), "data", None)
    boxes = getattr(getattr(res, "boxes", None), "xyxy", None)
    if kps is None or boxes is None or not len(boxes):
        return None
    # The person nearest the crop centre is the one we zoomed on.
    ccx, ccy = big.shape[1] / 2.0, big.shape[0] / 2.0
    i = min(range(len(boxes)), key=lambda j: math.hypot(float(boxes[j][0] + boxes[j][2]) / 2 - ccx,
                                                       float(boxes[j][1] + boxes[j][3]) / 2 - ccy))
    return [[round(cx0 + float(x) / k, 1), round(cy0 + float(y) / k, 1), round(float(c), 3)]
            for x, y, c in np.asarray(kps[i]).tolist()]


def _roi_band(frame, striker_end="far", wickets=None):
    """Crop region around the striker end, in full-frame pixels."""
    cfg = role_config()
    h, w = frame.shape[:2]
    if wickets:
        with_box = [wk for wk in wickets if wk.get("box") and len(wk.get("box")) == 4]
        picked = [wk for wk in with_box if wk.get("end") == striker_end]
        if not picked and with_box:
            ordered = sorted(with_box, key=lambda wk: (wk["box"][1] + wk["box"][3]) / 2.0)
            picked = [ordered[0] if striker_end == "far" else ordered[-1]]
        if picked:
            b = picked[0]["box"]
            cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            hw = max(w * 0.18, (b[2] - b[0]) * 3.0)
            hh = max(h * 0.10, (b[3] - b[1]) * 2.5)
            x0, y0 = int(max(0, cx - hw)), int(max(0, cy - hh))
            x1, y1 = int(min(w, cx + hw)), int(min(h, cy + hh))
            if x1 - x0 >= 24 and y1 - y0 >= 32:
                return [x0, y0, x1, y1]
    band = cfg.roi_near_band if striker_end == "near" else cfg.roi_far_band
    return [0, int(h * band[0]), w, int(h * band[1])]


def _roi_people(frame, model, striker_end, existing, cfg, max_add=3, wickets=None):
    """Second person pass on an upscaled striker-end crop.

    The far batsman is ~30-50 px wide in a 4K frame and disappears when the
    whole frame is resized to 640 px for the detector. On a crop of the
    striker-end band he is found at >0.8 confidence. Boxes and keypoints are
    mapped back to full-frame pixels; boxes that are fragments of an already
    detected person are dropped.
    """
    band = _roi_band(frame, striker_end, wickets)
    x0, y0, x1, y1 = band
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0 or crop.shape[1] < 24 or crop.shape[0] < 24:
        return []
    try:
        results = model.predict(crop, conf=cfg.roi_conf, imgsz=cfg.roi_imgsz, verbose=False)
    except Exception:  # noqa: BLE001 - extra pass only
        return []
    out = []
    ch, cw = crop.shape[:2]
    for res in results:
        boxes = getattr(res, "boxes", None)
        keypoints = getattr(res, "keypoints", None)
        kps = getattr(keypoints, "data", None)
        xyxy = getattr(boxes, "xyxy", None)
        scores = getattr(boxes, "conf", None)
        for i in range(len(xyxy) if xyxy is not None else 0):
            bx1, by1, bx2, by2 = [float(v) for v in xyxy[i]]
            if bx1 < -1 or by1 < -1 or bx2 > cw + 1 or by2 > ch + 1:
                continue
            box = [round(bx1 + x0, 1), round(by1 + y0, 1), round(bx2 + x0, 1), round(by2 + y0, 1)]
            bw, bh = box[2] - box[0], box[3] - box[1]
            if bw < 4 or bh < 8:
                continue
            if any(_iou(box, e["box"]) > 0.35 or _overlap_ratio(e["box"], box) > 0.55 for e in existing):
                continue
            # A box cut by two crop edges is a fragment of a person whose full
            # body is already in the whole-frame pass (e.g. the near bowler).
            touches = (bx1 <= 1) + (by1 <= 1) + (bx2 >= cw - 1) + (by2 >= ch - 1)
            if touches >= 2:
                continue
            points = []
            if kps is not None and i < len(kps):
                for x, y, c in np.asarray(kps[i]).tolist():
                    points.append([round(float(x) + x0, 1), round(float(y) + y0, 1), round(float(c), 3)])
            person = {
                "box": box,
                "score": round(float(scores[i]) if scores is not None else cfg.roi_conf, 3),
                "keypoints": points,
                "source": "pose-roi",
            }
            if any(_iou(box, e["box"]) > 0.35 for e in out):
                continue
            out.append(person)
            if len(out) >= max_add:
                return out
    return out


def detect_frame(frame, ball_detector=None, conf=None, max_people=None, striker_end=None):
    """Detect all people with pose, plus ball, bat and role evidence in one frame."""
    cfg = role_config()
    conf = cfg.person_conf if conf is None else conf
    max_people = cfg.max_people if max_people is None else max_people
    striker_end = striker_end if striker_end in ("far", "near") else cfg.striker_end
    people = []
    model = _load_pose()
    if model is not None:
        try:
            for res in model.predict(frame, conf=conf, imgsz=cfg.person_imgsz, verbose=False):
                boxes = getattr(res, "boxes", None)
                keypoints = getattr(res, "keypoints", None)
                kps = getattr(keypoints, "data", None)
                xyxy = getattr(boxes, "xyxy", None)
                scores = getattr(boxes, "conf", None)
                for i in range(min(len(xyxy) if xyxy is not None else 0, max_people)):
                    x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
                    points = []
                    if kps is not None and i < len(kps):
                        for x, y, c in np.asarray(kps[i]).tolist():
                            points.append([round(float(x), 1), round(float(y), 1), round(float(c), 3)])
                    people.append({
                        "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        "score": round(float(scores[i]) if scores is not None else conf, 3),
                        "keypoints": points,
                        "source": "pose",
                    })
        except Exception as exc:  # noqa: BLE001 - never fail the whole clip
            _model_error = f"pose inference failed: {exc}"

    objects = _detect_objects(frame, conf=max(0.15, conf * 0.8), max_people=max_people)
    if model is None:
        people = objects["people"][:max_people]
    else:
        # Second pass: recover small/far people at the striker end that the
        # whole-frame 640 px pass cannot see. Runs before role assignment so
        # every candidate person is kept and classified afterwards.
        for p in _roi_people(frame, model, striker_end, people, cfg):
            if len(people) >= max_people:
                break
            people.append(p)

        refinements = 0
        for person in people:
            if refinements >= MAX_POSE_REFINEMENTS_PER_FRAME:
                break
            if not should_refine_pose(frame, person["box"], person["keypoints"]):
                continue
            refinements += 1
            refined = _pose_on_crop(model, frame, person["box"], conf)
            if refined is not None and pose_quality(refined) > pose_quality(person["keypoints"]):
                person["keypoints"] = refined
                person["source"] = "pose-crop"

        known = [p["box"] for p in people]
        for p in objects["people"]:
            if len(people) >= max_people:
                break
            if not any(_iou(p["box"], box) > 0.5 for box in known):
                # A far player (the batsman at the other end of a net seen
                # from behind the bowler) is ~50 px tall to the pose model at
                # 640 px: no skeleton, so no wrist or bat-arm evidence and the
                # bowler won "batsman". Pose the zoomed crop instead.
                p = {**p, "keypoints": _pose_on_crop(model, frame, p["box"], conf) or [], }
                if p["keypoints"]:
                    p["source"] = "pose-crop"
                people.append(p)

    balls = []
    if ball_detector is not None and getattr(ball_detector, "available", False):
        # The ball model keeps the frame's own size, so a 4K frame ran at
        # 3840 px (~0.9 s each). 1600 px keeps a 26 px 4K ball at ~11 px.
        fh, fw = frame.shape[:2]
        k = min(1.0, BALL_LONG_SIDE / max(fh, fw))
        small = cv2.resize(frame, (int(round(fw * k)), int(round(fh * k))), interpolation=cv2.INTER_AREA) if k < 1 else frame
        for c in ball_detector.detect(small)[:8]:
            balls.append({
                "u": round(float(c["u"]) / k, 1), "v": round(float(c["v"]) / k, 1),
                "d": round(float(c.get("d", 0)) / k, 1),
                "conf": round(float(c.get("conf", 0)), 3),
                "source": "ball-model",
            })
    for candidate in objects["balls"]:
        if len(balls) >= 8:
            break
        if not any(math.hypot(candidate["u"] - b["u"], candidate["v"] - b["v"]) < 14 for b in balls):
            balls.append(candidate)

    bats = []
    if _bat_path() is not None and _load_bat() is not None:
        # Fine-tuned bat model is the only bat source when present: the
        # pose-wood guess made false boxes on raised arms, and an absolute
        # "bat holder = batsman" rule cannot tolerate a false bat.
        bats = _detect_bats_with_model(frame, people, striker_end, cfg)
    else:
        bats = list(objects["bats"])
        if len(bats) < 3 and people:
            try:
                from features.batter_detection import detect_bat_near

                for person in people[:3]:
                    for box in detect_bat_near(frame, person["box"], conf=0.15):
                        item = {"box": _xyxy(box), "score": _score(box, 0.15), "source": "bat-crop"}
                        if not any(_iou(item["box"], existing["box"]) > 0.6 for existing in bats):
                            bats.append(item)
                    if len(bats) >= 4:
                        break
            except Exception:  # noqa: BLE001 - bat evidence is optional
                pass
            if len(bats) < 4:
                for person in people[:4]:
                    for inferred in _infer_bat_from_pose(frame, person):
                        if not any(_iou(inferred["box"], bat["box"]) > 0.5 for bat in bats):
                            bats.append(inferred)
                    if len(bats) >= 4:
                        break

    return {
        "people": people[:max_people],
        "balls": balls[:8],
        "bats": bats[:6],
    }


def _track_people(frames, width, height):
    """Give each stable person a track id across the sampled window."""
    tracks = []
    for frame_index, frame in enumerate(frames):
        for person in frame.get("people", []):
            box = person["box"]
            cx, cy = _centre(box)
            best = None
            best_cost = None
            bh = max(1.0, box[3] - box[1])
            bw = max(1.0, box[2] - box[0])
            for track in tracks:
                if frame_index - track["last"] > 3:
                    continue
                # A near bowler and a far batsman can sit on the same line of
                # sight; never merge boxes of very different size into one
                # track (the far batsman track used to absorb the moving
                # fielder and pick up his motion/bowler cues).
                th = max(1.0, track["box"][3] - track["box"][1])
                tw = max(1.0, track["box"][2] - track["box"][0])
                if max(bh, th) / min(bh, th) > 1.8 or max(bw, tw) / min(bw, tw) > 2.2:
                    continue
                tx, ty = _centre(track["box"])
                distance = math.hypot((cx - tx) / width, (cy - ty) / height)
                cost = distance - _iou(box, track["box"]) * 0.4
                if best_cost is None or cost < best_cost:
                    best, best_cost = track, cost
            if best is not None and best["last"] == frame_index:
                # Pose and COCO can both describe the same player in one frame.
                # Never attach two boxes to one track; give the second detection
                # its own track and let the draw stage merge duplicates.
                best = None
            if best is not None and best_cost is not None and best_cost < 0.22:
                # Smooth the box across sampled frames; raw YOLO boxes jitter by
                # a few pixels even when the player is standing still.
                smoothed = [round(best["box"][i] * 0.45 + box[i] * 0.55, 1) for i in range(4)]
                best["box"] = smoothed
                person["box"] = list(smoothed)
                best["last"] = frame_index
                best["samples"].append((frame_index, person))
                person["trackId"] = best["id"]
            else:
                track_id = len(tracks) + 1
                person["trackId"] = track_id
                tracks.append({
                    "id": track_id, "box": box, "last": frame_index,
                    "samples": [(frame_index, person)],
                })
    return tracks


def _clamp01(value):
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _near_camera_score(box, width, height):
    """0 = far from the lens, 1 = large, bottom-anchored, edge-cropped person."""
    if not box or len(box) < 4:
        return 0.0
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    bottom = y2 / max(1.0, height)
    height_frac = max(1.0, y2 - y1) / max(1.0, height)
    width_frac = max(1.0, x2 - x1) / max(1.0, width)
    edge = x1 <= 0.02 * width or x2 >= 0.98 * width or y2 >= 0.98 * height
    score = (0.45 * _clamp01((bottom - 0.55) / 0.35)
             + 0.35 * _clamp01((height_frac - 0.20) / 0.25)
             + 0.20 * _clamp01((width_frac - 0.08) / 0.15)
             + (0.05 if edge else 0.0))
    return _clamp01(score)


def _striker_end_score(box, width, height, striker_end):
    """How well a box sits at the configured striker end (far/near)."""
    if not box or len(box) < 4:
        return 0.0
    bottom = float(box[3]) / max(1.0, height)
    height_frac = max(1.0, float(box[3]) - float(box[1])) / max(1.0, height)
    if striker_end == "near":
        return _clamp01(0.55 * _clamp01((bottom - 0.45) / 0.35)
                        + 0.45 * _clamp01((height_frac - 0.12) / 0.25))
    return _clamp01(0.55 * _clamp01((0.80 - bottom) / 0.30)
                    + 0.45 * _clamp01((0.30 - height_frac) / 0.24))


def _stump_proximity(box, wickets, wicket_zone, striker_end, width, height):
    """1 = person stands at the striker-end stumps, 0 = far from them."""
    target = None
    if wickets:
        with_box = [wk for wk in wickets if wk.get("box") and len(wk.get("box")) == 4]
        picked = [wk for wk in with_box if wk.get("end") == striker_end]
        if not picked and with_box:
            ordered = sorted(with_box, key=lambda wk: (wk["box"][1] + wk["box"][3]) / 2.0)
            picked = [ordered[0] if striker_end == "far" else ordered[-1]]
        if picked:
            target = picked[0]["box"]
    if target is None and wicket_zone and len(wicket_zone) >= 4:
        target = wicket_zone
    if not target or len(target) < 4:
        return 0.0
    cx = (float(target[0]) + float(target[2])) / 2.0
    cy = (float(target[1]) + float(target[3])) / 2.0
    fx = (float(box[0]) + float(box[2])) / 2.0
    fy = float(box[3])
    diag = max(1.0, math.hypot(width, height))
    d = math.hypot(fx - cx, fy - cy) / diag
    return _clamp01(1.0 - d / 0.22)


def _stands_behind(track, other):
    """True when `track` is the keeper (or slip) behind `other`, filmed from the bowler's end.

    On flat ground a person further from the camera has feet higher in the
    picture. Judged on the frames that show both, so two detections of one
    person (feet level) never count, and neither does a running bowler.
    """
    if track is other or track.get("holdLock") or other.get("ran") or not other.get("_batsman_ok"):
        return False
    mine = {fi: person["box"] for fi, person in track["samples"]}
    gaps, sides, sizes = [], [], []
    for fi, person in other["samples"]:
        a, b = mine.get(fi), person["box"]
        if a is None:
            continue
        h = max(1.0, b[3] - b[1])
        gaps.append((b[3] - a[3]) / h)
        sides.append(abs((a[0] + a[2]) - (b[0] + b[2])) / 2.0 / h)
        sizes.append(h / max(1.0, a[3] - a[1]))
    if len(gaps) < 2:
        return False
    return (float(np.median(gaps)) > 0.07 and float(np.median(sides)) < 1.0
            and 0.85 <= float(np.median(sizes)) <= 1.7)


# Batters 7 m from the camera score 0.41, those further off more; bowlers and stray arms 0.15 at most.
STRIKER_END_MIN = 0.35
# The bowler lets go of the ball beside their own body: 0 to 0.2 body heights away on
# 17 net clips. A non-striker standing on the other side was 1.05 away.
BOWLER_REACH = 0.6


def _could_have_bowled(samples, start, striker_end, width, height):
    """False for a person too far to the side of where the ball first appeared."""
    if striker_end != "far" or not start or not samples:
        return True
    box = min(samples, key=lambda s: abs(s[0] - start["fi"]))[1]["box"]
    gap = max(box[0] - start["u"], start["u"] - box[2], 0.0)
    # Someone close to the camera is often cut off: an arm alone is no body height.
    return gap <= BOWLER_REACH * max(box[3] - box[1], 0.35 * height)


def _drop_faint_batsmen(tracks):
    """A patch of leaves that looks a little like a person is not the batsman while a clear person is there.

    A tree above the net scored 0.2 and won on "far end of the picture"; the batsman below it scored 0.8.
    """
    def clear(track):
        return float(np.median([float(p.get("score", 0) or 0) for _, p in track["samples"]]))

    pool = [t for t in tracks if len(t["samples"]) >= 3 and t.get("_batsman_ok")]
    if not pool:
        return
    best = max(pool, key=clear)
    head, sure = best["box"][1], clear(best)
    for track in pool:
        # Feet above a clearer person's head: that is up in the trees, not standing on the ground.
        floats = track["box"][3] < head and clear(track) < 0.5 * sure
        if track is not best and not track.get("holdLock") and (floats or clear(track) < min(0.35, 0.5 * sure)):
            track["_batsman_ok"] = False


def _assign_roles(frames, tracks, width, height, wicket_zone=None, wickets=None, striker_end=None, debug=False):
    """Label at most one batsman and one bowler; never fielders or keepers.

    All people are detected first (whole-frame pass plus the striker-end ROI
    pass in detect_frame). Roles are assigned afterwards from combined cues,
    never from the "best" person box alone:
      * bat near the hands/body (COCO bat/racket or pose-wood heuristic),
      * striker-end geometry (far/near, configurable) and stumps,
      * ball release near the hands (bowler) and ball end (batsman),
      * motion over time (bowler runs in, batsman holds his crease),
      * near-camera bowler cue (large, bottom-anchored, edge-cropped).
    A track keeps one role for the whole window. Per-frame evidence is smoothed
    and must lead for lock_frames before a role locks; a locked role switches
    only when another track leads for switch_frames (hysteresis).
    """
    if not tracks:
        return {}
    cfg = role_config()
    striker_end = striker_end if striker_end in ("far", "near") else cfg.striker_end
    ball_points = sorted(
        ({"t": frame["t"], "u": ball["u"], "v": ball["v"], "fi": fi}
         for fi, frame in enumerate(frames) for ball in frame.get("balls", []) if not ball.get("held")),
        key=lambda point: point["t"],
    )
    # A few sightings in a tenth of a second (cric_analysis1: 3 points, all at
    # release) cannot tell the release end from the striker's end: their
    # "late" half landed on the bowler and named him batsman.
    if len(ball_points) < 2 or ball_points[-1]["t"] - ball_points[0]["t"] < 0.25:
        ball_points = []
    start = ball_points[0] if ball_points else None
    end = ball_points[-1] if ball_points else None
    half = max(1, len(ball_points) // 2)
    n_frames = len(frames)

    for track in tracks:
        samples = track["samples"]
        cx, cy = _centre(track["box"])
        bat_flags, near_vals, end_vals, arm_flags = [], [], [], []
        hold_rows, hold_details, hold_model_rows = [], [], []
        wrist_moves = []
        for frame_index, person in samples:
            box = person["box"]
            best_hold, best_detail = 0.0, {}
            for bat in frames[frame_index].get("bats", []):
                if len(bat.get("box") or []) != 4:
                    continue
                hold, detail = _holding_score(person, bat, width, height, cfg)
                if hold > best_hold:
                    best_hold, best_detail = hold, detail
            hold_rows.append(best_hold)
            hold_details.append({**best_detail, "score": best_hold})
            bat_hit = best_hold >= cfg.hold_threshold
            bat_flags.append(1.0 if bat_hit else 0.0)
            # Only the fine-tuned bat model can trigger the absolute
            # bat-holder rule. Geometric/COCO/pose guesses stay as one cue.
            hold_model_rows.append(bool(bat_hit and best_detail.get("source") == "bat-model"))
            near_vals.append(_near_camera_score(box, width, height))
            end_vals.append(_striker_end_score(box, width, height, striker_end))
            points = person.get("keypoints") or []
            arm = 0.0
            if len(points) >= 11:
                # Wrists relative to the body, in body heights: a bowler's
                # whole body running across the frame is not a bat swing,
                # and a far batsman's small swing still counts.
                pcx, pcy = _centre(box)
                ph = max(1.0, box[3] - box[1])
                for joint in (9, 10):
                    point = points[joint]
                    if len(point) >= 3 and float(point[2]) >= 0.25:
                        wrist_moves.append((joint, (float(point[0]) - pcx) / ph, (float(point[1]) - pcy) / ph))
                for shoulder_i, wrist_i in ((5, 9), (6, 10)):
                    sh, wr = points[shoulder_i], points[wrist_i]
                    if len(sh) >= 3 and len(wr) >= 3 and min(float(sh[2]), float(wr[2])) >= 0.25:
                        if float(wr[1]) < float(sh[1]) - 0.02 * ph:
                            arm = 1.0
            arm_flags.append(arm)
        motion = 0.0
        moves = []
        for joint in (9, 10):
            seq = [m for m in wrist_moves if m[0] == joint]
            moves += [math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(seq, seq[1:])]
        if moves:
            motion = min(1.0, float(np.median(moves)) / 0.06)
        # Running along the pitch: the feet travel or the body grows/shrinks
        # (towards/away from the camera). The batsman holds his crease until
        # the ball arrives; the bowler runs in and walks back. Judged on the
        # first 70% of the person's frames, before any run after a shot.
        early = samples[:max(2, int(math.ceil(0.7 * len(samples))))]
        feet = [((p_["box"][0] + p_["box"][2]) / 2.0, p_["box"][3]) for _, p_ in early]
        heights = [max(1.0, p_["box"][3] - p_["box"][1]) for _, p_ in early]
        med_h = float(np.median(heights)) if heights else 1.0
        travel = (math.hypot(max(f[0] for f in feet) - min(f[0] for f in feet),
                             max(f[1] for f in feet) - min(f[1] for f in feet)) / med_h) if feet else 0.0
        scale_change = (max(heights) / min(heights)) if heights else 1.0
        # Feet must travel: crouching into a stance changes the box height by
        # 1.6x on its own (IMG_3209), with the feet moving 0.4 body heights.
        # Measured: bowlers 1.0-1.1, batsmen holding the crease 0.1-0.54.
        ran = len(early) >= 3 and (travel > 0.8 or (scale_change > 1.5 and travel > 0.6))
        motion_cue = _clamp01(travel / 1.2)
        static_cue = 1.0 - motion_cue
        # Each ball sighting against this person's box in the SAME frame (or
        # the nearest within 2 samples), with room above the head for a
        # bowling arm or a raised bat. The clip-averaged box missed a bowler
        # whose release point is above his running box.
        by_frame = {fi: person["box"] for fi, person in samples}
        by_person = {fi: person for fi, person in samples}

        def box_at(fi):
            for off in (0, -1, 1, -2, 2):
                if fi + off in by_frame:
                    return by_frame[fi + off]
            return None

        def hit(point):
            bx = box_at(point["fi"])
            if bx is None:
                return False
            bh = bx[3] - bx[1]
            zone = _expand(bx, 0.2)
            zone = [zone[0], zone[1] - 0.3 * bh, zone[2], zone[3]]
            return _inside(point, zone)

        def hand_score(point):
            """1 = a hand/wrist keypoint is on the ball, 0 = far away."""
            person = by_person.get(point["fi"])
            if person is None:
                for off in (-1, 1, -2, 2):
                    if point["fi"] + off in by_person:
                        person = by_person[point["fi"] + off]
                        break
            if person is None:
                return 0.0
            kp = person.get("keypoints") or []
            if len(kp) < 11:
                return 0.0
            bh = max(1.0, person["box"][3] - person["box"][1])
            best = None
            for j in (5, 6, 7, 8, 9, 10):
                p = kp[j]
                if len(p) >= 3 and float(p[2]) >= 0.25:
                    d = math.hypot(float(p[0]) - point["u"], float(p[1]) - point["v"]) / bh
                    best = d if best is None else min(best, d)
            return 0.0 if best is None else _clamp01(1.0 - best / 3.0)

        early_hits = sum(1 for point in ball_points[:half] if hit(point))
        late_hits = sum(1 for point in ball_points[half:] if hit(point))
        ball_start_frame, ball_end_frame = {}, {}
        for point in ball_points[:half]:
            val = max(1.0 if hit(point) else 0.0, hand_score(point))
            if val > 0:
                ball_start_frame[point["fi"]] = max(ball_start_frame.get(point["fi"], 0.0), val)
        for point in ball_points[half:]:
            val = max(1.0 if hit(point) else 0.0, hand_score(point))
            if val > 0:
                ball_end_frame[point["fi"]] = max(ball_end_frame.get(point["fi"], 0.0), val)
        freq = len(samples) / max(1, n_frames)
        # Bat evidence as a share of this person's frames: a raw count let
        # anyone in view all clip pile up hits from stumps and loose boxes.
        bat_hits = sum(1 for value in hold_rows if value >= cfg.hold_threshold)
        hold_run = run = 0
        for value in hold_rows:
            if value >= cfg.hold_threshold:
                run += 1
                hold_run = max(hold_run, run)
            else:
                run = 0
        model_run = m_run = 0
        for is_model in hold_model_rows:
            if is_model:
                m_run += 1
                model_run = max(model_run, m_run)
            else:
                m_run = 0
        # Persistence: 5 frames in a row by default. A 1-frame track can never
        # lock, and a short clip needs every frame of that track to agree.
        hold_need = (cfg.hold_min_frames if len(hold_rows) >= cfg.hold_min_frames
                     else max(2, len(hold_rows)))
        hold_persist = hold_run >= hold_need
        hold_lock = model_run >= hold_need
        hold_mean = float(np.mean(hold_rows)) if hold_rows else 0.0
        bat_frac = bat_hits / max(1, len(samples))
        diagonal = max(1.0, math.hypot(width, height))
        start_distance = (math.hypot(cx - start["u"], cy - start["v"]) / diagonal) if start else 1.0
        end_distance = (math.hypot(cx - end["u"], cy - end["v"]) / diagonal) if end else 1.0
        start_prox = _clamp01(1.0 - start_distance / 0.55) if start else 0.0
        end_prox = _clamp01(1.0 - end_distance / 0.55) if end else 0.0
        early_frac = early_hits / max(1, half) if ball_points else 0.0
        late_frac = late_hits / max(1, len(ball_points) - half) if ball_points else 0.0
        stump = _stump_proximity(track["box"], wickets, wicket_zone, striker_end, width, height)
        near_max = max(near_vals) if near_vals else 0.0
        near_bowler = striker_end == "far" and near_max >= cfg.near_bowler_min

        b_series, w_series = [], []
        for s, (fi, _person) in enumerate(samples):
            bs = max(ball_start_frame.get(fi, 0.0), start_prox, early_frac)
            be = max(ball_end_frame.get(fi, 0.0), end_prox, late_frac)
            b = (cfg.bat_weight * bat_flags[s]
                 + cfg.striker_end_weight * end_vals[s]
                 + cfg.ball_end_weight * be
                 + cfg.static_weight * static_cue
                 + cfg.stump_weight * stump
                 - cfg.near_penalty_batsman * near_vals[s])
            w = (cfg.near_bowler_weight * near_vals[s]
                 + cfg.ball_start_weight * bs
                 + cfg.motion_weight * motion_cue
                 + cfg.arm_weight * arm_flags[s]
                 + cfg.ran_weight * (1.0 if ran else 0.0)
                 - cfg.bat_weight * 0.5 * bat_flags[s]
                 - cfg.striker_end_weight * 0.5 * end_vals[s])
            if ran:
                # cric_analysis1: the bowler running in from the camera was
                # named batsman on arm motion and stray "bat" boxes.
                b -= cfg.ran_weight * 3.0
            b_series.append(b)
            w_series.append(w)
        mean_b = float(np.mean(b_series)) if b_series else 0.0
        mean_w = float(np.mean(w_series)) if w_series else 0.0
        batsman_support = (bat_frac >= 0.2 or late_hits > 0 or end_prox >= 0.35
                           or stump >= 0.4 or max(end_vals or [0.0]) >= STRIKER_END_MIN)
        bowler_support = (near_max >= cfg.near_bowler_min or early_hits > 0
                          or start_prox >= 0.35 or ran or motion_cue >= 0.4
                          or max(arm_flags or [0.0]) >= 1.0)

        track["batterScore"] = round(mean_b, 2)
        track["bowlerScore"] = round(mean_w, 2)
        track["batHits"] = bat_hits
        track["batFrac"] = round(bat_frac, 2)
        track["holdScore"] = round(hold_mean, 2)
        track["holdHits"] = bat_hits
        track["holdRun"] = hold_run
        track["holdPersist"] = hold_persist
        track["holdLock"] = hold_lock
        track["holdRunModel"] = model_run
        track["_holdDetail"] = max(hold_details, key=lambda row: row.get("score", 0.0)) if hold_details else {}
        track["earlyHits"] = early_hits
        track["lateHits"] = late_hits
        track["wristMotion"] = round(motion, 3)
        track["travel"] = round(travel, 2)
        track["scaleChange"] = round(scale_change, 2)
        track["ran"] = ran
        track["startDistance"] = round(start_distance, 3)
        track["endDistance"] = round(end_distance, 3)
        track["nearCamera"] = round(near_max, 2)
        track["stumpProximity"] = round(stump, 2)
        track["roleCues"] = {
            "bat": round(bat_frac, 2),
            "batHold": round(hold_mean, 2),
            "batRun": model_run,
            "batPersist": bool(hold_persist),
            "batLock": bool(hold_lock),
            "strikerEnd": round(float(np.mean(end_vals)) if end_vals else 0.0, 2),
            "stump": round(stump, 2),
            "ballStart": round(max(start_prox, early_frac), 2),
            "ballEnd": round(max(end_prox, late_frac), 2),
            "nearCamera": round(near_max, 2),
            "motion": round(motion_cue, 2),
            "arm": round(float(np.mean(arm_flags)) if arm_flags else 0.0, 2),
            "ran": bool(ran),
            "travel": round(travel, 2),
        }
        track["_role_series"] = {"batsman": b_series, "bowler": w_series,
                                 "frames": [fi for fi, _ in samples]}
        track["_batsman_ok"] = bool(hold_lock or (batsman_support and not ran and not near_bowler))
        track["_bowler_ok"] = bool(bowler_support and _could_have_bowled(samples, start, striker_end, width, height))

    _drop_faint_batsmen(tracks)

    # In a real window, a one-frame person is almost always a flicker or a
    # background object. Require two sightings before naming a player.
    # A person seen in 2 frames out of 48 (a bicycle, a passer-by) was named
    # bowler. Require a fifth of the frames (3+) once there are enough frames;
    # a bowler running in for a third of a 3 s window still qualifies.
    candidates = tracks
    if n_frames >= 6:
        need = max(3, int(math.ceil(0.2 * n_frames)))
        candidates = [t for t in tracks if len(t["samples"]) >= need]

    # Two tracks can describe the same person (pose and ROI passes in the same
    # frame, or a brief split). Keep one track per person so one person can
    # never hold both roles. A small fragment inside a larger person box is
    # dropped for the same reason.
    def _dedupe(pool):
        keep = []
        for t in sorted(pool, key=lambda item: (-len(item["samples"]), -(item["box"][3] - item["box"][1]))):
            tb = t["box"]
            th = max(1.0, tb[3] - tb[1])
            duplicate = False
            for k in keep:
                kb = k["box"]
                kh = max(1.0, kb[3] - kb[1])
                # Only same-size boxes can be two tracks of one person. A
                # small far batsman can sit inside a huge near bowler's box
                # in 2D (IMG_3386) and is a different person, not a duplicate.
                size_similar = max(th, kh) / min(th, kh) <= 1.8
                if _iou(tb, kb) > 0.25 or (size_similar and (
                        _overlap_ratio(kb, tb) > 0.6 or _overlap_ratio(tb, kb) > 0.6)):
                    duplicate = True
                    break
            if not duplicate:
                keep.append(t)
        return keep

    # The wicketkeeper crouches right behind the batsman, is as tall in the
    # picture and stands where the ball ends up, so he wins on those cues.
    if striker_end == "far":
        keepers = {t["id"] for t in candidates if any(_stands_behind(t, o) for o in candidates)}
        for t in candidates:
            t["behindBatsman"] = t["id"] in keepers
        candidates = [t for t in candidates if t["id"] not in keepers]

    candidates = _dedupe(candidates)

    # Bat-primary rule: the person HOLDING a detected bat is the Batsman.
    # A bat holder must persist for hold_min_frames (default 5) and is picked
    # from deduped candidates; when no track holds a bat, the striker-end /
    # stumps / ball / hysteresis logic below is the fallback.
    holders = [t for t in candidates if t.get("holdLock")]
    if not holders:
        # Narrow exception: a real bat holder seen in at least two frames is
        # still the batsman even if the minimum-sighting filter dropped him.
        # A one-frame flicker must never override the filtered candidate pool.
        holders = [t for t in tracks if t.get("holdLock") and len(t["samples"]) >= 2]
    holders.sort(key=lambda t: (-int(t.get("holdRunModel", 0)), -float(t.get("holdScore", 0.0)),
                                -len(t["samples"])))
    bat_holder = holders[0] if holders else None
    # Only a holder that actually survived selection may exclude other roles.
    holder_ids = {t["id"] for t in holders}

    def _pick(role, pool, exclude_ids):
        key = role
        ok_key = "_batsman_ok" if role == "batsman" else "_bowler_ok"
        eligible = [t for t in pool if t.get(ok_key) and t["id"] not in exclude_ids]
        if not eligible:
            return None, {"switches": 0, "stability": 0.0, "reason": "no eligible candidate"}

        def mean_score(t):
            series = t["_role_series"][key]
            return float(np.mean(series)) if series else 0.0

        short = n_frames < max(6, cfg.lock_frames * 2)
        if short:
            ranked = sorted(eligible, key=lambda t: -mean_score(t))
            best = ranked[0]
            if mean_score(best) < cfg.min_role_score:
                return None, {"switches": 0, "stability": 0.0, "reason": "weak score"}
            return best, {"switches": 0, "stability": 1.0, "reason": "short window"}

        # Per-frame EMA evidence, then lock/switch with hysteresis.
        per_frame = {}
        for t in eligible:
            ema = None
            vals = {}
            for fi, val in zip(t["_role_series"]["frames"], t["_role_series"][key]):
                ema = val if ema is None else 0.5 * ema + 0.5 * val
                vals[fi] = ema
            per_frame[t["id"]] = vals
        current = None
        pending = None
        streak = 0
        switches = 0
        history = []
        for fi in range(n_frames):
            scored = [(tid, vals[fi]) for tid, vals in per_frame.items() if fi in vals]
            scored = [(tid, sc) for tid, sc in scored if sc >= cfg.min_role_score]
            scored.sort(key=lambda x: -x[1])
            lead = None
            if scored:
                best_id, best_sc = scored[0]
                second_sc = scored[1][1] if len(scored) > 1 else 0.0
                if best_sc - second_sc >= cfg.switch_margin:
                    lead = best_id
            if lead is None:
                history.append(current)
                continue
            if current is None:
                if pending == lead:
                    streak += 1
                else:
                    pending, streak = lead, 1
                if streak >= cfg.lock_frames:
                    current, pending, streak = lead, None, 0
            elif lead != current:
                if pending == lead:
                    streak += 1
                else:
                    pending, streak = lead, 1
                if streak >= cfg.switch_frames:
                    current, switches, pending, streak = lead, switches + 1, None, 0
            else:
                pending, streak = None, 0
            history.append(current)
        if current is None:
            # The window was too short for the lock to complete (e.g. the ball
            # is only seen in the last frames): use the aggregate winner.
            ranked = sorted(eligible, key=lambda t: -mean_score(t))
            if mean_score(ranked[0]) >= cfg.min_role_score:
                current = ranked[0]["id"]
        stability = (sum(1 for h in history if h == current) / max(1, len(history))) if current is not None else 0.0
        return next((t for t in eligible if t["id"] == current), None), {
            "switches": switches, "stability": round(stability, 2), "reason": "hysteresis",
        }

    if bat_holder is not None:
        batter = bat_holder
        batter_info = {"switches": 0, "stability": 1.0, "reason": "bat-holder"}
    else:
        batter, batter_info = _pick("batsman", candidates, set())
        if batter is not None:
            batter_info = {**batter_info,
                           "reason": "no bat-holder; fallback: " + str(batter_info.get("reason", ""))}
    exclude = {batter["id"]} if batter is not None else set()
    if bat_holder is not None:
        # A person who holds a bat is never named bowler; nobody else is
        # named batsman while the bat holder exists.
        exclude |= holder_ids
    bowler, bowler_info = _pick("bowler", candidates, exclude)
    # Final guard: one person cannot be both roles. This includes two tracks
    # of the same person (same box): never show a batsman and a bowler on the
    # same body.
    if batter is not None and bowler is not None:
        same_track = batter["id"] == bowler["id"]
        bh = max(1.0, batter["box"][3] - batter["box"][1])
        wh = max(1.0, bowler["box"][3] - bowler["box"][1])
        size_similar = max(bh, wh) / min(bh, wh) <= 1.8
        same_body = (_iou(batter["box"], bowler["box"]) > 0.25
                     or (size_similar and (
                         _overlap_ratio(batter["box"], bowler["box"]) > 0.6
                         or _overlap_ratio(bowler["box"], batter["box"]) > 0.6)))
        if same_track or same_body:
            bowler = None

    roles = {}
    for track in tracks:
        role = "batsman" if track is batter else ("bowler" if track is bowler else None)
        track["role"] = role
        info = batter_info if track is batter else bowler_info if track is bowler else {}
        track["roleDebug"] = {
            "id": track["id"], "role": role,
            "box": [round(float(v), 1) for v in track["box"]],
            "scores": {"batsman": track["batterScore"], "bowler": track["bowlerScore"]},
            "holding": {"score": track.get("holdScore", 0.0),
                        "frames": track.get("holdHits", 0),
                        "run": track.get("holdRunModel", track.get("holdRun", 0)),
                        "persisted": bool(track.get("holdPersist")),
                        "locked": bool(track.get("holdLock")),
                        "detail": track.get("_holdDetail", {})},
            "cues": track.get("roleCues", {}),
            "eligible": {"batsman": track.get("_batsman_ok"), "bowler": track.get("_bowler_ok")},
            "stability": info.get("stability", 0.0),
            "switches": info.get("switches", 0),
            "reason": info.get("reason", ""),
        }
        if role:
            roles[str(track["id"])] = role
        for _, person in track["samples"]:
            person["role"] = role
            person["roleCues"] = track.get("roleCues", {})
            person["roleReason"] = info.get("reason", "")
            person["roleScore"] = (track["batterScore"] if role == "batsman"
                                   else track["bowlerScore"] if role == "bowler" else None)

    if cfg.multi_player:
        for track in candidates:
            if track.get("role") is not None:
                continue
            b = track.get("batterScore", 0.0)
            w = track.get("bowlerScore", 0.0)
            role = ("batsman" if track.get("_batsman_ok") and b >= w and b >= cfg.min_role_score
                    else "bowler" if track.get("_bowler_ok") and w >= cfg.min_role_score else None)
            if role:
                track["role"] = role
                roles[str(track["id"])] = role
                for _, person in track["samples"]:
                    person["role"] = role
    return roles


def _pitch_evidence(colors, times):
    """One pitch region: a trapezoid in a pitch view, else a beige strip box."""
    try:
        from broadcast_video import pitch_view

        views = []
        for i, frame in enumerate(colors):
            view = pitch_view(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
            if view is None:
                continue
            # A pitch seen down the barrel narrows strongly towards the far end.
            # A near-parallel strip is usually a sideline or painted rectangle.
            if float(view["topWidth"]) >= float(view["botWidth"]) * 0.6:
                continue
            views.append((i, view))
        if views and (len(views) >= 2 or len(colors) < 4):
            i, view = views[0]
            top, bot = int(view["top"]), int(view["bot"])
            half_top = float(view["topWidth"]) / 2.0
            half_bot = float(view["botWidth"]) / 2.0
            cx = float(view["topCentre"])
            polygon = [
                [round(cx - half_top, 1), top], [round(cx + half_top, 1), top],
                [round(cx + half_bot, 1), bot], [round(cx - half_bot, 1), bot],
            ]
            box = [min(p[0] for p in polygon), top, max(p[0] for p in polygon), bot]
            return {
                "kind": "pitch", "box": [round(float(v), 1) for v in box],
                "polygon": polygon, "t": round(float(times[i] if i < len(times) else 0), 3),
                "confidence": 0.9, "source": "pitch-view",
            }
        strips = [(i, _pitch_box(frame)) for i, frame in enumerate(colors)]
        strips = [(i, box) for i, box in strips if box is not None]
        if strips and (len(strips) >= 2 or len(colors) < 4):
            i, box = strips[0]
            x0, y0, x1, y1 = box
            return {
                "kind": "pitch", "box": [float(v) for v in box],
                "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                "t": round(float(times[i] if i < len(times) else 0), 3),
                "confidence": 0.7, "source": "beige-strip",
            }
    except Exception:  # noqa: BLE001 - pitch evidence is optional
        pass
    return None


def _select_ball(frames, width, height):
    """Keep one confident ball per frame and follow it with light smoothing."""
    max_jump = max(40.0, math.hypot(width, height) * 0.22)
    # A "ball" sitting still in many frames is a mark on a wall, a bollard or
    # a cone: the ball in play moves. Drop spots seen at one place in at
    # least a quarter of the frames (and 4+ frames).
    diag = math.hypot(width, height)
    near = max(6.0, diag * 0.006)
    spots = []
    for fi, frame in enumerate(frames):
        for b in frame.get("balls", []):
            for spot in spots:
                if math.hypot(b["u"] - spot["u"], b["v"] - spot["v"]) <= near:
                    spot["frames"].add(fi)
                    break
            else:
                spots.append({"u": b["u"], "v": b["v"], "frames": {fi}})
    static = [sp for sp in spots if len(sp["frames"]) >= max(4, 0.25 * len(frames))]
    last = None
    misses = 0
    for frame in frames:
        candidates = [b for b in frame.get("balls", [])
                      if math.isfinite(float(b.get("u", 0))) and math.isfinite(float(b.get("v", 0)))
                      # 500+ px "sports balls" on the test clips were heads and helmets
                      and float(b.get("d", 0) or 0) <= 0.08 * diag
                      and not any(math.hypot(b["u"] - sp["u"], b["v"] - sp["v"]) <= near for sp in static)]
        chosen = None
        if candidates:
            # A fresh track needs a real detector, not a single noisy fleck.
            if last is None:
                candidates = [b for b in candidates if float(b.get("conf", 0)) >= 0.28]
            if candidates:
                if last:
                    nearest = min(candidates, key=lambda b: math.hypot(b["u"] - last["u"], b["v"] - last["v"]))
                    if math.hypot(nearest["u"] - last["u"], nearest["v"] - last["v"]) <= max_jump:
                        chosen = nearest
                if chosen is None:
                    chosen = max(candidates, key=lambda b: float(b.get("conf", 0)))
                if last:
                    # Position stays as detected: blending with the last frame
                    # dragged the mark ~150 px behind a fast ball. Only the
                    # size (noisy, slow-changing) is smoothed.
                    chosen = {
                        **chosen,
                        "d": round(float(last.get("d", chosen.get("d", 8))) * 0.35
                                   + float(chosen.get("d", 8)) * 0.65, 1),
                    }
                last = dict(chosen)
                misses = 0
        if chosen is None and last is not None and misses < 2:
            chosen = {**last, "held": True, "conf": round(float(last.get("conf", 0)) * 0.7, 3)}
            misses += 1
        elif chosen is None:
            last = None
        frame["balls"] = [{**chosen, "trackId": 1}] if chosen else []


def _drop_implausible_ball_runs(frames, width, height):
    """Remove ball runs that do not move like a ball in play.

    A ball in flight moves smoothly: the change in its step between samples is
    no bigger than the step itself (measured 0.9-1.0 on real tracks). Noise
    hopping between marks on a wall scored 40 while going nowhere (42 px in a
    second). Short runs need a confident detector.
    """
    diag = max(1.0, math.hypot(width, height))
    # A run ends at an empty frame, a leap across the frame, or a size jump
    # (2x): back-to-back sightings of two different things are judged apart.
    runs, cur = [], []
    for i, frame in enumerate(frames):
        balls = frame.get("balls") or []
        if not balls:
            if cur:
                runs.append(cur)
                cur = []
            continue
        if cur:
            a, b = frames[cur[-1]]["balls"][0], balls[0]
            da, db = float(a.get("d", 10) or 10), float(b.get("d", 10) or 10)
            if (math.hypot(b["u"] - a["u"], b["v"] - a["v"]) > 0.12 * diag
                    or max(da, db) > 2.0 * max(1.0, min(da, db))):
                runs.append(cur)
                cur = []
        cur.append(i)
    if cur:
        runs.append(cur)
    for run in runs:
        real = [(i, frames[i]["balls"][0]) for i in run if not frames[i]["balls"][0].get("held")]
        if not real:
            drop = True
        elif len(real) < 3:
            drop = float(np.mean([b.get("conf", 0) for _, b in real])) < 0.5
        else:
            P = np.array([[b["u"], b["v"]] for _, b in real], dtype=float)
            d = float(np.median([b.get("d", 10) or 10 for _, b in real]))
            step = float(np.median(np.linalg.norm(np.diff(P, axis=0), axis=1)))
            jerk = float(np.median(np.linalg.norm(np.diff(P, 2, axis=0), axis=1))) if len(P) >= 3 else 0.0
            ratio = jerk / max(1.0, step)
            conf = float(np.mean([b.get("conf", 0) for _, b in real]))
            span = float(frames[real[-1][0]]["t"]) - float(frames[real[0][0]]["t"])
            net = float(np.linalg.norm(P[-1] - P[0]))
            drop = (ratio > 2.5 or (ratio > 1.5 and conf < 0.4)
                    or (span >= 0.3 and net < max(3 * d, 0.01 * diag)))
        if drop:
            for i in run:
                frames[i]["balls"] = []


def _select_bat(frames, width, height):
    """Keep one bat, only while it is near the named batsman."""
    last = None
    misses = 0
    for frame in frames:
        candidates = [b for b in frame.get("bats", []) if len(b.get("box") or []) == 4]
        batter = next((p for p in frame.get("people", []) if p.get("role") == "batsman"), None)
        if batter and candidates:
            bx, by = _centre(batter["box"])
            # The bat is held: it reaches about one body height from the
            # batsman's centre. A fixed share of a 4K frame (960 px) let a
            # stump 3 m in front of him through.
            bh = max(1.0, batter["box"][3] - batter["box"][1])
            barea = max(1.0, (batter["box"][2] - batter["box"][0]) * bh)
            limit = min(0.25 * max(1, width, height), 1.1 * bh)
            candidates = [b for b in candidates
                          if float(b.get("score", 0)) >= 0.15
                          and math.hypot(_centre(b["box"])[0] - bx, _centre(b["box"])[1] - by) <= limit
                          and (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]) <= 1.2 * barea]
            candidates = sorted(candidates, key=lambda b: -(
                _iou(b["box"], batter["box"]) * 2 + float(b.get("score", 0))))
        else:
            # A bat away from a named batsman is a racket, sign or false crop.
            candidates = []
        chosen = candidates[0] if candidates else None
        if chosen is not None:
            # No blending with the last box: a bat swings fast and the blend
            # left the box behind the bat.
            last = dict(chosen)
            misses = 0
        elif last is not None and misses < 2 and batter is not None:
            chosen = {**last, "held": True}
            misses += 1
        else:
            last = None
        frame["bats"] = [{**chosen, "trackId": 1}] if chosen else []


def _smooth_keypoints(frames):
    """EMA-smooth keypoints per tracked person for stable frame-by-frame posture."""
    last = {}
    for frame in frames:
        for person in frame.get("people", []):
            tid = person.get("trackId")
            pts = person.get("keypoints") or []
            if tid is None or len(pts) < 17:
                continue
            prev = last.get(tid)
            if prev and len(prev) == len(pts):
                smoothed = []
                for i, point in enumerate(pts):
                    pxp = prev[i]
                    if not (isinstance(point, (list, tuple)) and len(point) >= 3 and isinstance(pxp, (list, tuple)) and len(pxp) >= 3):
                        smoothed.append(point)
                        continue
                    x, y, c = float(point[0]), float(point[1]), float(point[2])
                    px, py, pc = float(pxp[0]), float(pxp[1]), float(pxp[2])
                    # If either point is low confidence, don't smear bad coordinates.
                    if c < 0.2 or pc < 0.2:
                        smoothed.append([round(x, 1), round(y, 1), round(c, 3)])
                        continue
                    smoothed.append([
                        round(px * 0.35 + x * 0.65, 1),
                        round(py * 0.35 + y * 0.65, 1),
                        round(max(c, pc * 0.9), 3),
                    ])
                person["keypoints"] = smoothed
            last[tid] = [list(p) for p in (person.get("keypoints") or [])]


def _filter_players(frames):
    """Keep only batsman/bowler, merging pose+COCO boxes for the same player."""
    for frame in frames:
        candidates = sorted(
            (p for p in frame.get("people", []) if p.get("role") in ROLES),
            key=lambda p: (len(p.get("keypoints") or []), float(p.get("score", 0))),
            reverse=True,
        )
        kept = []
        for person in candidates:
            if any(_iou(person.get("box") or [0, 0, 0, 0], other.get("box") or [0, 0, 0, 0]) > 0.6
                   for other in kept):
                continue
            kept.append(person)
            if len(kept) == 2:
                break
        frame["people"] = kept
    _smooth_keypoints(frames)


WICKET_LONG_SIDE = 1280
WICKET_FRAMES = 10


def _wicket_small(frame):
    """(small copy, its scale): 120 whole 4K frames took 3 GB of memory."""
    h, w = frame.shape[:2]
    k = min(1.0, WICKET_LONG_SIDE / max(h, w))
    return (cv2.resize(frame, (int(round(w * k)), int(round(h * k))), interpolation=cv2.INTER_AREA) if k < 1 else frame), k


def _wicket_evidence(colors, times, k=None):
    """Stumps and pitch line from a few small frames, in full-frame pixels.

    The stump tests are tuned for ~720p pixels (bars 2+ px wide, 12+ rows) and
    stumps do not move, so up to WICKET_FRAMES evenly spaced frames at most
    WICKET_LONG_SIDE px are enough. Run on every 4K frame this took ~4.4 s a
    frame, nine tenths of the whole overlay pass.
    """
    if not colors:
        return None, [], None
    # Every frame (small) for the lit-bails detector, which looks for change
    # over consecutive frames; the painted-stump scan strides inside.
    # k given: the pictures were made small while the clip was read.
    small = colors
    if k is None:
        small, k = [_wicket_small(c)[0] for c in colors], _wicket_small(colors[0])[1]
    zone, wickets, line = _wicket_evidence_raw(small, list(times))
    if k >= 1:
        return zone, wickets, line
    up = lambda box: [int(round(v / k)) for v in box] if box else box
    for wk in wickets:
        if wk.get("box"):
            wk["box"] = up(wk["box"])
    if line:
        line = {**line, **{key: round(line[key] / k, 1) for key in ("x1", "y1", "x2", "y2")}}
    return up(zone), wickets, line


def _wicket_evidence_raw(colors, times):
    """Detect visible wickets/stumps on both ends when possible.

    Returns (zone, wickets, pitch_line). `wickets` is a list (0-2 items) so the
    overlay can show both ends. `pitch_line` connects the two wickets.
    """
    zone = None
    pitch_box = None
    wickets = []
    try:
        from broadcast_video import detect_wicket, pitch_view, stumps_box

        for frame in colors:
            view = pitch_view(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
            if view is not None:
                zone = [int(v) for v in stumps_box(view)]
                pitch_box = [int(v) for v in view.get("box", [])] if view.get("box") else None
                break
        if pitch_box is None:
            for frame in colors:
                pb = _pitch_box(frame)
                if pb is not None:
                    pitch_box = [int(v) for v in pb]
                    break

        # 1) existing lit-stump detector (gives one strong cue)
        primary = detect_wicket(colors, times, ())
        if primary is not None:
            primary = {**primary, "box": [int(v) for v in primary.get("box", [])], "end": "near"}
            wickets.append(primary)

        # 2) visible-stump scan across frames; keep best candidates by location.
        found = []
        n = len(colors)
        scan = sorted({int(round(j * (n - 1) / max(1, WICKET_FRAMES - 1))) for j in range(min(n, WICKET_FRAMES))})
        for i in scan:
            frame = colors[i]
            zones = []
            if zone is not None:
                zones.append(zone)
            pb = _pitch_box(frame) if pitch_box is None else pitch_box
            if pb is not None:
                x0, y0, x1, y1 = [int(v) for v in pb]
                ph = max(1, y1 - y0)
                # search near top and bottom of pitch strip for two ends
                zones.append([x0, y0, x1, y0 + int(ph * 0.45)])
                zones.append([x0, y0 + int(ph * 0.55), x1, y1])
            if not zones and search_zone_default(frame) is not None:
                zones.append(search_zone_default(frame))
            for z in zones:
                candidate = _visible_stumps(frame, z, times[i] if i < len(times) else 0.0)
                if candidate is not None and candidate.get("bars", 0) >= 3:
                    found.append({**candidate, "box": [int(v) for v in candidate.get("box", [])]})

        # Deduplicate/cluster by vertical position (top/bottom wicket ends).
        def centre_y(item):
            b=item.get("box") or [0,0,0,0]; return (float(b[1])+float(b[3]))/2.0
        found = sorted(found, key=lambda item: (-float(item.get("confidence", 0)), -int(item.get("bars", 0))))
        clusters = []
        for cand in found:
            cy = centre_y(cand)
            placed = False
            for cluster in clusters:
                if abs(cy - cluster["cy"]) < max(20, frame_h_guess(colors) * 0.12):
                    cluster["items"].append(cand)
                    placed = True
                    break
            if not placed:
                clusters.append({"cy": cy, "items": [cand]})
        # pick best per cluster
        picked = []
        for cluster in clusters:
            best = max(cluster["items"], key=lambda item: (int(item.get("bars",0)), float(item.get("confidence",0))))
            picked.append(best)
        # prefer primary if it exists; merge with picked by proximity
        merged = []
        for cand in ([primary] if primary else []) + picked:
            if not cand: continue
            b = cand.get("box") or []
            if len(b) != 4: continue
            cy = centre_y(cand)
            if any(abs(cy - centre_y(m)) < max(20, frame_h_guess(colors) * 0.12) for m in merged):
                continue
            merged.append(cand)
        # sort top->bottom and label ends
        merged = sorted(merged, key=centre_y)
        if len(merged) >= 2:
            merged = [merged[0], merged[-1]]
            merged[0]["end"] = "far"
            merged[1]["end"] = "near"
        elif len(merged) == 1:
            # infer end by vertical position
            h = frame_h_guess(colors)
            merged[0]["end"] = "far" if centre_y(merged[0]) < h * 0.45 else "near"
        wickets = merged[:2]
    except Exception:  # noqa: BLE001
        wickets = wickets[:2]

    pitch_line = None
    if len(wickets) == 2:
        a, b = wickets[0]["box"], wickets[1]["box"]
        pitch_line = {
            "x1": round((a[0]+a[2])/2, 1), "y1": round((a[1]+a[3])/2, 1),
            "x2": round((b[0]+b[2])/2, 1), "y2": round((b[1]+b[3])/2, 1),
            "confidence": round(min(float(wickets[0].get("confidence",0.6)), float(wickets[1].get("confidence",0.6))), 2),
        }
    elif len(wickets) == 1 and pitch_box and len(pitch_box) == 4:
        # fallback: connect detected wicket to opposite pitch edge center
        x0,y0,x1,y1 = pitch_box
        wb = wickets[0]["box"]
        wcx, wcy = (wb[0]+wb[2])/2, (wb[1]+wb[3])/2
        top = ( (x0+x1)/2, y0 )
        bot = ( (x0+x1)/2, y1 )
        # choose the farther end as opposite
        other = top if abs(wcy-top[1]) > abs(wcy-bot[1]) else bot
        pitch_line = {"x1": round(wcx,1), "y1": round(wcy,1), "x2": round(other[0],1), "y2": round(other[1],1), "confidence": 0.45, "estimated": True}

    return zone, wickets, pitch_line


def search_zone_default(frame):
    h, w = frame.shape[:2]
    return [int(w*0.2), int(h*0.05), int(w*0.8), int(h*0.95)]


def frame_h_guess(colors):
    if colors:
        return int(colors[0].shape[0])
    return 720


def analyze_video(video_path, start_seconds=0.0, end_seconds=None, max_frames=120, ball_detector=None,
                  striker_end=None, debug=False, stop=None):
    """Sample the selected window and return per-frame detections/bones.

    stop: an Event set when nobody waits for the answer any more. While a clip
    analysis runs, this one pauses: the marks may come later, the result may not."""
    use_cores()
    cfg = role_config()
    striker_end = striker_end if striker_end in ("far", "near") else cfg.striker_end
    debug = bool(debug or cfg.debug)
    cap = open_video(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = (total / fps) if total and fps > 0 else None
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        start = max(0.0, float(start_seconds or 0.0))
        end = float(end_seconds) if end_seconds is not None else (duration if duration else None)
        if end is not None and end <= start:
            raise ValueError("Selected window has no frames.")

        start_frame = int(start * fps)
        end_frame = int(end * fps) if end is not None else (total - 1 if total else start_frame + 1)
        if total:
            end_frame = min(end_frame, total - 1)
        frame_idxs = list(range(start_frame, end_frame + 1))
        if len(frame_idxs) > max_frames:
            step = len(frame_idxs) / float(max_frames)
            frame_idxs = [frame_idxs[min(len(frame_idxs) - 1, int(i * step))] for i in range(max_frames)]
        frame_idxs = sorted(set(frame_idxs))
        if not frame_idxs:
            raise ValueError("No frames decoded from selected video window.")

        frames = []
        colors = []
        times = []
        people_seen, small_k = 0, None
        wanted = set(frame_idxs)
        _load_pose()                                   # once, before several workers ask for it
        waiting = deque()

        def look(frame):
            return detect_frame(frame, ball_detector=ball_detector, striker_end=striker_end), _wicket_small(frame)

        def take():
            nonlocal people_seen, small_k
            t, job = waiting.popleft()
            seen, (small, small_k) = job.result()
            people_seen = max(people_seen, len(seen["people"]))
            frames.append({"t": round(float(t), 3), **seen})
            colors.append(small)
            times.append(float(t))
        # Seek once, then decode in order. A seek per sample costs ~0.45 s on
        # 4K HEVC phone video (a keyframe decode each time) against ~13 ms for
        # the next frame, which is what kept the overlay down to a few frames.
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idxs[0])
        idx = frame_idxs[0]
        while idx <= frame_idxs[-1]:
            give_way()
            if stop is not None and stop.is_set():
                raise ValueError("Stopped: the page no longer needs this.")
            if idx not in wanted:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            # Presentation time of this frame from its index: the overlay maps
            # it straight onto video.currentTime.
            t = idx / fps
            idx += 1
            # A few frames at a time, taken back in order. Never many: a 4K frame is 25 MB.
            waiting.append((t, crew(look, frame)))
            if len(waiting) > CREW + 1:
                take()
        while waiting:
            take()
    finally:
        cap.release()

    if not frames:
        raise ValueError("No frames decoded from selected video window.")

    tracks = _track_people(frames, max(1, width), max(1, height))
    wicket_zone, wickets, pitch_line = _wicket_evidence(colors, times, small_k)
    # keep old single-wicket field for compatibility
    wicket = wickets[0] if len(wickets) == 1 else (wickets[-1] if wickets else None)
    # One clean ball track first: roles are read from where the ball starts
    # (release: bowler) and ends (bat: batsman), and every raw candidate in
    # every frame (kit, shoes, cones) moved both ends.
    _select_ball(frames, max(1, width), max(1, height))
    _drop_implausible_ball_runs(frames, max(1, width), max(1, height))
    roles = _assign_roles(frames, tracks, max(1, width), max(1, height), wicket_zone,
                          wickets=wickets, striker_end=striker_end, debug=debug)
    debug_people = [[{**p} for p in frame.get("people", [])] for frame in frames] if debug else None
    _filter_players(frames)
    _select_bat(frames, max(1, width), max(1, height))
    if debug_people is not None:
        for frame, people in zip(frames, debug_people):
            frame["debugCandidates"] = people
    bat_count = sum(len(frame.get("bats", [])) for frame in frames)
    ball_count = sum(len(frame.get("balls", [])) for frame in frames)
    bone_frames = sum(
        1 for frame in frames
        for person in frame.get("people", [])
        if person.get("role") in ROLES and len(person.get("keypoints") or []) >= 17
    )
    player_ids = {p.get("trackId") for f in frames for p in f.get("people", []) if p.get("trackId")}
    model_info = info()
    return {
        "ok": True,
        "engine": "YOLO pose + local ball detector (cricket classes)",
        "model": model_info.get("path"),
        "available": model_info.get("available", False),
        "joints": JOINTS,
        "bones": BONES,
        "roles": ROLES,
        "classes": CLASSES,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frameCount": len(frames),
        "peopleSeen": len(player_ids),
        "batCount": bat_count,
        "ballCount": ball_count,
        "boneFrames": bone_frames,
        "wicket": wicket,
        "wickets": wickets,
        "pitchLine": pitch_line,
        "wicketZone": wicket_zone,
        "roleTracks": roles,
        "strikerEnd": striker_end,
        "roleCandidates": [t.get("roleDebug") for t in tracks] if debug else None,
        "debug": debug,
        "objectModel": model_info.get("objectModel"),
        "frames": frames,
        "window": {"startSeconds": start, "endSeconds": end},
    }

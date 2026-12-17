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
from pathlib import Path

import cv2
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent / "models"
POSE_MODEL = MODELS_DIR / "yolo11n-pose.pt"
OBJECT_MODEL = MODELS_DIR / "yolo11n.pt"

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
        return _model
    path = _pose_path()
    if not path:
        _model_error = "pose model not found (service/models/yolo11n-pose.pt)"
        return None
    try:
        from ultralytics import YOLO

        _model = YOLO(path)
        return _model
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
        return _object_model
    path = _object_path()
    if not path:
        _object_error = "object model not found (service/models/yolo11n.pt)"
        return None
    try:
        from ultralytics import YOLO

        _object_model = YOLO(path)
        return _object_model
    except Exception as exc:  # noqa: BLE001 - optional backend
        _object_error = f"cannot load object model: {exc}"
        return None


def info():
    """Health summary for /health and the main UI."""
    object_path = _object_path()
    object_available = object_path is not None and _load_object() is not None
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


POSE_CROP_MAX_H = 220      # people shorter than this (px) get a zoomed pose pass
POSE_CROP_TARGET_H = 320


def _pose_on_crop(model, frame, box, conf=0.25):
    """17 keypoints in frame pixels for one small person, or None."""
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    bw, bh = x2 - x1, y2 - y1
    if bh <= 8 or bh > POSE_CROP_MAX_H:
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


def detect_frame(frame, ball_detector=None, conf=0.25, max_people=6):
    """Detect people with pose, plus ball, bat and role evidence in one frame."""
    people = []
    model = _load_pose()
    if model is not None:
        try:
            for res in model.predict(frame, conf=conf, imgsz=640, verbose=False):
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

    bats = list(objects["bats"])
    if len(bats) < 3 and people:
        try:
            from players import detect_bat_near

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
            for track in tracks:
                if frame_index - track["last"] > 3:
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


def _assign_roles(frames, tracks, width, height, wicket_zone=None):
    """Label at most one batsman and one bowler; never fielders or keepers."""
    if not tracks:
        return {}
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

    for track in tracks:
        cx, cy = _centre(track["box"])
        bottom = cy / max(1.0, height)
        bat_hits = 0
        wrist_moves = []
        for frame_index, person in track["samples"]:
            for bat in frames[frame_index].get("bats", []):
                if _overlap_ratio(person["box"], bat["box"]) >= 0.15:
                    bat_hits += 1
            points = person.get("keypoints") or []
            if len(points) >= 11:
                # Wrists relative to the body, in body heights: a bowler's
                # whole body running across the frame is not a bat swing,
                # and a far batsman's small swing still counts.
                pcx, pcy = _centre(person["box"])
                ph = max(1.0, person["box"][3] - person["box"][1])
                for joint in (9, 10):
                    point = points[joint]
                    if len(point) >= 3 and float(point[2]) >= 0.25:
                        wrist_moves.append((joint, (float(point[0]) - pcx) / ph, (float(point[1]) - pcy) / ph))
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
        early = track["samples"][:max(2, int(math.ceil(0.7 * len(track["samples"]))))]
        feet = [((p_["box"][0] + p_["box"][2]) / 2.0, p_["box"][3]) for _, p_ in early]
        heights = [max(1.0, p_["box"][3] - p_["box"][1]) for _, p_ in early]
        med_h = float(np.median(heights))
        travel = (math.hypot(max(f[0] for f in feet) - min(f[0] for f in feet),
                             max(f[1] for f in feet) - min(f[1] for f in feet)) / med_h) if feet else 0.0
        scale_change = (max(heights) / min(heights)) if heights else 1.0
        # Feet must travel: crouching into a stance changes the box height by
        # 1.6x on its own (IMG_3209), with the feet moving 0.4 body heights.
        # Measured: bowlers 1.0-1.1, batsmen holding the crease 0.1-0.54.
        ran = len(early) >= 3 and (travel > 0.8 or (scale_change > 1.5 and travel > 0.6))
        # Each ball sighting against this person's box in the SAME frame (or
        # the nearest within 2 samples), with room above the head for a
        # bowling arm or a raised bat. The clip-averaged box missed a bowler
        # whose release point is above his running box.
        by_frame = {fi: person["box"] for fi, person in track["samples"]}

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

        early_hits = sum(1 for point in ball_points[:half] if hit(point))
        late_hits = sum(1 for point in ball_points[half:] if hit(point))
        freq = len(track["samples"]) / max(1, len(frames))
        # Bat evidence as a share of this person's frames: a raw count let
        # anyone in view all clip pile up hits from stumps and loose boxes.
        bat_frac = bat_hits / max(1, len(track["samples"]))

        diagonal = max(1.0, math.hypot(width, height))
        start_distance = (math.hypot(cx - start["u"], cy - start["v"]) / diagonal) if start else 1.0
        end_distance = (math.hypot(cx - end["u"], cy - end["v"]) / diagonal) if end else 1.0

        batter_score = bat_frac * 10 + late_hits * 8 + motion * 5 + freq * 2
        bowler_score = early_hits * 8 + freq * 2 - bat_frac * 6
        if ran:
            # cric_analysis1: the bowler (#10) running in from the camera was
            # named batsman on arm motion and stray "bat" boxes.
            batter_score -= 8
            bowler_score += 2
        if start and end:
            # Ball end is where the bat/striker is; ball start is release end.
            batter_score += 5 * (1 - end_distance) - 2 * (1 - start_distance)
            bowler_score += 5 * (1 - start_distance) - 2 * (1 - end_distance)
            # A bowler should be materially closer to release than to ball end.
            if start_distance + 0.08 < end_distance:
                bowler_score += 3
            if end_distance + 0.08 < start_distance:
                batter_score += 3
        else:
            # Without ball evidence keep position influence weak.
            batter_score += (1 - bottom) * 1.5
            bowler_score += bottom * 1.5

        if wicket_zone and _overlap_ratio(wicket_zone, track["box"]) > 0.1:
            # Wicket is usually at striker's end; don't call that person bowler.
            bowler_score -= 8
            batter_score += 2

        track["batterScore"] = round(batter_score, 2)
        track["bowlerScore"] = round(bowler_score, 2)
        track["batHits"] = bat_hits
        track["batFrac"] = round(bat_frac, 2)
        track["earlyHits"] = early_hits
        track["lateHits"] = late_hits
        track["wristMotion"] = round(motion, 3)
        track["travel"] = round(travel, 2)
        track["scaleChange"] = round(scale_change, 2)
        track["ran"] = ran
        track["startDistance"] = round(start_distance, 3)
        track["endDistance"] = round(end_distance, 3)

    # In a real window, a one-frame person is almost always a flicker or a
    # background object. Require two sightings before naming a player.
    # A person seen in 2 frames out of 48 (a bicycle, a passer-by) was named
    # bowler. Require a fifth of the frames (3+) once there are enough frames;
    # a bowler running in for a third of a 3 s window still qualifies.
    candidates = tracks
    if len(frames) >= 6:
        need = max(3, int(math.ceil(0.2 * len(frames))))
        candidates = [t for t in tracks if len(t["samples"]) >= need]
    by_batter = sorted(candidates, key=lambda track: -track["batterScore"])
    by_bowler = sorted(candidates, key=lambda track: -track["bowlerScore"])

    def near_wicket(track):
        return bool(wicket_zone) and _overlap_ratio(wicket_zone, track["box"]) > 0.05

    def looks_like_batsman(track):
        # Bat/ball-end evidence is decisive. Wrist motion alone is not enough
        # because bowlers and non-strikers also move arms.
        if track["lateHits"]:
            return True
        if track["ran"]:
            # Someone running along the pitch before the ball arrives is the
            # bowler or a fielder, whatever stray bat boxes touch him.
            return False
        if track["batFrac"] >= 0.3:
            return True
        if not (start and end):
            # No ball seen: a player holding his ground who swings (relative
            # to his own body) with a bat seen on him at least twice.
            return track["wristMotion"] > 0.35 or (track["wristMotion"] > 0.15 and track["batHits"] >= 2)
        # With ball trajectory, striker must be meaningfully closer to ball end.
        if track["endDistance"] + 0.08 < track["startDistance"]:
            # A person at striker end with any bat/wrist cue is batsman.
            if track["wristMotion"] > 0.2 or near_wicket(track):
                return True
            # If this is the closest person to ball end, accept as batsman.
            closest_end = min(candidates, key=lambda t: t["endDistance"])
            if track["id"] == closest_end["id"] and track["endDistance"] <= 0.35:
                return True
        return False

    def looks_like_bowler(track):
        if near_wicket(track):
            # Striker-end person (including non-striker) is not the bowler.
            return False
        if track["earlyHits"]:
            # A person right at ball end with bat evidence is the striker, not bowler.
            if start and end and track["endDistance"] + 0.08 < track["startDistance"] and (track["batFrac"] >= 0.3 or track["lateHits"]):
                return False
            # Early ball near someone far from striker end is a real release cue.
            if start and end:
                return track["startDistance"] + 0.08 < track["endDistance"]
            return True
        if not (start and end):
            # No ball seen: only the one who ran along the pitch (run-up /
            # walk back) while a batsman was found holding his crease.
            return bool(track["ran"]) and track["scaleChange"] > 1.3 and batter is not None
        # Release-side cue: close to ball start and clearly not the striker end.
        return (track["startDistance"] <= 0.45
                and track["startDistance"] + 0.08 < track["endDistance"]
                and track["bowlerScore"] >= 4)

    # Never name a player from position alone: a bat or ball-end/start cue must
    # back it up. Prefer a batter who is not also the best bowler candidate.
    batter = next((t for t in by_batter if looks_like_batsman(t)), None)
    bowler = next((t for t in by_bowler if t is not batter and looks_like_bowler(t)), None)

    # If the selected batter is actually the release-side player and another
    # plausible batsman exists near the ball end, swap.
    if batter and start and end and batter["startDistance"] + 0.08 < batter["endDistance"]:
        alt = next((t for t in by_batter if t is not batter and looks_like_batsman(t)
                    and t["endDistance"] + 0.05 < t["startDistance"]), None)
        # Never hand the role from a player holding a bat in most frames to
        # one with no bat: IMG_3209's last ball points were still specks by
        # the right edge, and the bystander there took the batsman's role.
        if alt is not None and batter["batFrac"] >= 0.3 and alt["batFrac"] < 0.3:
            alt = None
        if alt is not None:
            if bowler is None and looks_like_bowler(batter):
                bowler = batter
            batter = alt

    # If we found bowler but missed batsman, pick the best striker-end candidate.
    if batter is None and start and end:
        alt = next((t for t in by_batter if t is not bowler and looks_like_batsman(t)), None)
        if alt is not None:
            batter = alt

    # Don't label a non-striker/bystander as bowler when no real release cue.
    if bowler is not None and not looks_like_bowler(bowler):
        bowler = None

    # Final guard: one person cannot be both roles.
    if batter is not None and bowler is not None and batter["id"] == bowler["id"]:
        bowler = None

    roles = {}
    for track in tracks:
        role = "batsman" if track is batter else ("bowler" if track is bowler else None)
        track["role"] = role
        if role:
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


def _wicket_evidence(colors, times):
    """Stumps and pitch line from a few small frames, in full-frame pixels.

    The stump tests are tuned for ~720p pixels (bars 2+ px wide, 12+ rows) and
    stumps do not move, so up to WICKET_FRAMES evenly spaced frames at most
    WICKET_LONG_SIDE px are enough. Run on every 4K frame this took ~4.4 s a
    frame, nine tenths of the whole overlay pass.
    """
    if not colors:
        return None, [], None
    h, w = colors[0].shape[:2]
    k = min(1.0, WICKET_LONG_SIDE / max(h, w))
    # Every frame (small) for the lit-bails detector, which looks for change
    # over consecutive frames; the painted-stump scan strides inside.
    small = [cv2.resize(c, (int(round(w * k)), int(round(h * k))), interpolation=cv2.INTER_AREA) if k < 1 else c
             for c in colors]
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


def analyze_video(video_path, start_seconds=0.0, end_seconds=None, max_frames=120, ball_detector=None):
    """Sample the selected window and return per-frame detections/bones."""
    cap = cv2.VideoCapture(str(video_path))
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
        people_seen = 0
        wanted = set(frame_idxs)
        # Seek once, then decode in order. A seek per sample costs ~0.45 s on
        # 4K HEVC phone video (a keyframe decode each time) against ~13 ms for
        # the next frame, which is what kept the overlay down to a few frames.
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idxs[0])
        idx = frame_idxs[0]
        while idx <= frame_idxs[-1]:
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
            seen = detect_frame(frame, ball_detector=ball_detector)
            people_seen = max(people_seen, len(seen["people"]))
            frames.append({"t": round(float(t), 3), **seen})
            colors.append(frame)
            times.append(float(t))
    finally:
        cap.release()

    if not frames:
        raise ValueError("No frames decoded from selected video window.")

    tracks = _track_people(frames, max(1, width), max(1, height))
    wicket_zone, wickets, pitch_line = _wicket_evidence(colors, times)
    # keep old single-wicket field for compatibility
    wicket = wickets[0] if len(wickets) == 1 else (wickets[-1] if wickets else None)
    # One clean ball track first: roles are read from where the ball starts
    # (release: bowler) and ends (bat: batsman), and every raw candidate in
    # every frame (kit, shoes, cones) moved both ends.
    _select_ball(frames, max(1, width), max(1, height))
    _drop_implausible_ball_runs(frames, max(1, width), max(1, height))
    roles = _assign_roles(frames, tracks, max(1, width), max(1, height), wicket_zone)
    _filter_players(frames)
    _select_bat(frames, max(1, width), max(1, height))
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
        "objectModel": model_info.get("objectModel"),
        "frames": frames,
        "window": {"startSeconds": start, "endSeconds": end},
    }

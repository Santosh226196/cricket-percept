"""Find the batter in the frame, then confirm where the ball met the bat.

Order of work, like a TV ball-tracking operator:
  1. detect people in the frames around the delivery,
  2. pick the batter (the person the ball travels to),
  3. accept bat contact only where the ball is inside the batter's area AND its
     path turns sharply or speeds up. A turn anywhere else is a bounce, a
     tracking jump or a fielder — never a shot.

People detection uses OpenCV's built-in HOG pedestrian model (no download); on
builds without it (OpenCV 5), moving shapes after camera-motion removal. If
PERSON_MODEL points at Ultralytics YOLO weights (e.g. yolo11n.pt with the COCO
"person" class) and ultralytics is installed, that is used instead.
"""
import math
import os

import cv2
import numpy as np

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'yolo11n.pt')
_hog = None
_yolo = None
_yolo_error = ''


def _hog_detector():
    """OpenCV's pedestrian model; None on builds without it (OpenCV 5 dropped HOG)."""
    global _hog
    if _hog is None:
        if not hasattr(cv2, 'HOGDescriptor'):
            _hog = False
        else:
            _hog = cv2.HOGDescriptor()
            _hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return _hog or None


def moving_people(frame, background, min_frac=0.004):
    """Model-free fallback: large, upright shapes that differ from the background."""
    h, w = frame.shape[:2]
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    diff = cv2.absdiff(g, background)
    mask = (diff > 28).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 5), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = [int(v) for v in st[i]]
        if area < w * h * min_frac or bh < bw * 1.1 or bh < h * 0.08:
            continue                                   # too small or not upright: not a person
        out.append([float(x), float(y), float(x + bw), float(y + bh), min(1.0, area / (w * h * 0.05))])
    return out


def _gray(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f


class Stabiliser:
    """Frame-to-frame change with the camera's own pan, zoom and shake removed.

    A hand-held phone moves a few pixels every frame; a plain frame difference
    then lights up every edge in the picture. Each previous frame is warped onto
    the current one (ORB features, similarity transform) before differencing,
    so only things that really moved remain: the batter, the bat, the bowler.
    """

    def __init__(self, colors):
        self.colors = colors
        self._g, self._d = {}, {}
        self._orb = cv2.ORB_create(600)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def gray(self, i):
        if i not in self._g:
            self._g[i] = cv2.GaussianBlur(_gray(self.colors[i]), (5, 5), 0)
        return self._g[i]

    def diff(self, i):
        """|frame i - aligned frame i-1|, uint8; None for the first frame."""
        if i <= 0 or i >= len(self.colors):
            return None
        if i not in self._d:
            prev, cur = self.gray(i - 1), self.gray(i)
            warped = prev
            try:
                k1, d1 = self._orb.detectAndCompute(prev, None)
                k2, d2 = self._orb.detectAndCompute(cur, None)
                if d1 is not None and d2 is not None:
                    m = self._bf.match(d1, d2)
                    if len(m) >= 12:
                        a = np.float32([k1[x.queryIdx].pt for x in m])
                        b = np.float32([k2[x.trainIdx].pt for x in m])
                        M, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0)
                        if M is not None:
                            warped = cv2.warpAffine(prev, M, (cur.shape[1], cur.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            except cv2.error:
                pass
            self._d[i] = cv2.absdiff(cur, warped)
        return self._d[i]


def _merge_boxes(boxes):
    """Join pieces of one body (a still torso splits the moving parts in two)."""
    boxes = [list(b) for b in boxes]
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                gap = max(a[3] - a[1], b[3] - b[1]) * 0.25
                if a[0] - gap <= b[2] and b[0] - gap <= a[2] and a[1] - gap <= b[3] and b[1] - gap <= a[3]:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), max(a[4], b[4])]
                    boxes.pop(j)
                    merged = True
                    break
            if merged:
                break
    return boxes


def stabilised_people(stab, i, span=3, min_frac=0.0015):
    """Model-free people: shapes that moved over the last few frames, camera motion removed."""
    h, w = stab.colors[i].shape[:2]
    hits = None
    for k in range(max(1, i - span + 1), i + 1):
        d = stab.diff(k)
        if d is None:
            continue
        m = (d > 22).astype(np.uint8)
        hits = m if hits is None else hits + m
    if hits is None:
        return []
    mask = (hits >= 2).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    parts = []
    for c in range(1, n):
        x, y, bw, bh, area = [int(v) for v in st[c]]
        if area < w * h * min_frac:
            continue
        parts.append([float(x), float(y), float(x + bw), float(y + bh), min(1.0, area / (w * h * 0.03))])
    out = []
    for b in _merge_boxes(parts):
        bw, bh = b[2] - b[0], b[3] - b[1]
        edges = (b[0] <= 1) + (b[2] >= w - 1) + (b[3] >= h - 1)
        if bw * bh > w * h * 0.2 or bh < h * 0.04 or edges >= 2:
            continue                       # whole-frame change or a player half out of shot
        out.append(b)
    return out


def _yolo_person():
    """Optional YOLO person model; None when not configured or not installed."""
    global _yolo, _yolo_error
    # PERSON_MODEL wins; otherwise the weights in service/models/ when present.
    # PERSON_MODEL=off turns the model off.
    path = os.getenv('PERSON_MODEL', '').strip()
    if path.lower() == 'off':
        return None
    if not path and os.path.exists(DEFAULT_MODEL):
        path = DEFAULT_MODEL
    if not path or _yolo_error:
        return None
    if _yolo is None:
        try:
            from ultralytics import YOLO  # optional dependency
            _yolo = YOLO(path)
        except Exception as exc:  # noqa: BLE001 - optional backend
            _yolo_error = str(exc)
            return None
    return _yolo


COCO_PERSON, COCO_BAT = 0, 34     # COCO "baseball bat" is the nearest class to a cricket bat


def detect_people(frame, bats=None):
    """Person boxes [x1, y1, x2, y2, score] in frame pixels.

    With the YOLO model, bat boxes are appended to `bats` (a list) when given.
    """
    model = _yolo_person()
    if model is not None:
        out = []
        classes = [COCO_PERSON, COCO_BAT] if bats is not None else [COCO_PERSON]
        for res in model.predict(frame, conf=0.25, classes=classes, verbose=False):
            for box in getattr(res, 'boxes', []) or []:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                cls = int(box.cls[0]) if getattr(box, 'cls', None) is not None else COCO_PERSON
                (bats if cls == COCO_BAT and bats is not None else out).append([x1, y1, x2, y2, float(box.conf[0])])
        return out, 'yolo'
    hog = _hog_detector()
    if hog is None:
        return [], 'none'
    h, w = frame.shape[:2]
    scale = 480.0 / w if w > 480 else 1.0
    small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale != 1.0 else frame
    rects, weights = hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
    out = []
    for (x, y, bw, bh), wt in zip(rects, np.ravel(weights) if len(rects) else []):
        if float(wt) < 0.3:
            continue
        out.append([x / scale, y / scale, (x + bw) / scale, (y + bh) / scale, float(wt)])
    return out, 'hog'


def detect_bat_near(frame, batter_box, conf=0.15):
    """Bat boxes [x1, y1, x2, y2, score] found in a close-up around the batter.

    The bat is a few pixels wide in a whole frame, too small for the model; a
    crop around the batter, enlarged to the model's input size, makes it visible.
    Returns [] without the YOLO model.
    """
    model = _yolo_person()
    if model is None or not batter_box:
        return []
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = batter_box[:4]
    bw, bh = x2 - x1, y2 - y1
    cx1, cy1 = int(max(0, x1 - bw * 0.8)), int(max(0, y1 - bh * 0.4))
    cx2, cy2 = int(min(w, x2 + bw * 0.8)), int(min(h, y2 + bh * 0.1))
    if cx2 - cx1 < 16 or cy2 - cy1 < 16:
        return []
    out = []
    for res in model.predict(frame[cy1:cy2, cx1:cx2], conf=conf, classes=[COCO_BAT], imgsz=640, verbose=False):
        for box in getattr(res, 'boxes', []) or []:
            bx1, by1, bx2, by2 = [float(v) for v in box.xyxy[0]]
            if (bx2 - bx1) * (by2 - by1) > (cx2 - cx1) * (cy2 - cy1) * 0.5:
                continue                                   # half the close-up is not a bat
            out.append([bx1 + cx1, by1 + cy1, bx2 + cx1, by2 + cy1, float(box.conf[0])])
    return out


POSE_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'yolo11s-pose.pt')
_pose = None
_pose_error = ''
BAT_LEN_M = 0.86          # blade + handle
PERSON_M = 1.6            # batter in stance, helmet to boots (as in the web app)
L_ELB, R_ELB, L_WRI, R_WRI = 7, 8, 9, 10


def _pose_model():
    """YOLO pose model (wrists and elbows); None when absent. POSE_MODEL=off disables."""
    global _pose, _pose_error
    path = os.getenv('POSE_MODEL', '').strip()
    if path.lower() == 'off':
        return None
    path = path or POSE_MODEL
    if _pose_error or not os.path.exists(path):
        return None
    if _pose is None:
        try:
            from ultralytics import YOLO  # optional dependency
            _pose = YOLO(path)
        except Exception as exc:  # noqa: BLE001
            _pose_error = str(exc)
            return None
    return _pose


def _crop_box(frame, batter_box):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = batter_box[:4]
    bw, bh = x2 - x1, y2 - y1
    return (int(max(0, x1 - bw * 0.8)), int(max(0, y1 - bh * 0.4)),
            int(min(w, x2 + bw * 0.8)), int(min(h, y2 + bh * 0.1)))


def batter_hands(frame, batter_box, min_conf=0.3):
    """Hands and forearm direction of the batter from the pose model.

    Returns {'u','v','du','dv','conf'} in frame pixels (du, dv: unit vector from
    the elbows to the wrists, the way the bat handle points), or None.
    """
    model = _pose_model()
    if model is None or not batter_box:
        return None
    cx1, cy1, cx2, cy2 = _crop_box(frame, batter_box)
    if cx2 - cx1 < 16 or cy2 - cy1 < 16:
        return None
    bcx, bcy = (batter_box[0] + batter_box[2]) / 2 - cx1, (batter_box[1] + batter_box[3]) / 2 - cy1
    best = None
    for res in model.predict(frame[cy1:cy2, cx1:cx2], conf=0.25, imgsz=640, verbose=False):
        kps = getattr(res, 'keypoints', None)
        if kps is None or kps.data is None or not len(kps.data):
            continue
        for k, box in zip(kps.data.tolist(), res.boxes.xyxy.tolist()):
            # The batter is the person nearest the middle of the batter box.
            d = math.hypot((box[0] + box[2]) / 2 - bcx, (box[1] + box[3]) / 2 - bcy)
            if best is None or d < best[0]:
                best = (d, k)
    if best is None:
        return None
    k = best[1]
    wr = [k[i] for i in (L_WRI, R_WRI) if k[i][2] >= min_conf]
    if not wr:
        return None
    hu, hv = sum(p[0] for p in wr) / len(wr), sum(p[1] for p in wr) / len(wr)
    du = dv = 0.0
    for e, wi in ((L_ELB, L_WRI), (R_ELB, R_WRI)):
        if k[e][2] >= min_conf and k[wi][2] >= min_conf:
            du += k[wi][0] - k[e][0]
            dv += k[wi][1] - k[e][1]
    n = math.hypot(du, dv)
    return {'u': hu + cx1, 'v': hv + cy1, 'du': du / n if n > 1e-6 else 0.0, 'dv': dv / n if n > 1e-6 else 0.0,
            'conf': round(sum(p[2] for p in wr) / len(wr), 2)}


def bat_from_hands(hands, bat_box, batter_box):
    """Middle of the bat from the hands: along a detected bat box (to its corner
    farthest from the hands), else along the forearms, half a bat length out.
    Returns (u, v) or None."""
    pxm = (batter_box[3] - batter_box[1]) / PERSON_M
    half = BAT_LEN_M / 2 * pxm
    if bat_box is not None:
        x1, y1, x2, y2 = bat_box[:4]
        toe = max(((x1, y1), (x2, y1), (x1, y2), (x2, y2)),
                  key=lambda c: math.hypot(c[0] - hands['u'], c[1] - hands['v']))
        du, dv = toe[0] - hands['u'], toe[1] - hands['v']
        n = math.hypot(du, dv)
        if n > pxm * 0.25:                      # a bat box that reaches away from the hands
            return hands['u'] + du / n * half, hands['v'] + dv / n * half
    if hands['du'] == 0 and hands['dv'] == 0:
        return None
    return hands['u'] + hands['du'] * half, hands['v'] + hands['dv'] * half


def _expand(box, k=0.35):
    x1, y1, x2, y2 = box[:4]
    dw, dh = (x2 - x1) * k, (y2 - y1) * k * 0.5
    return [x1 - dw, y1 - dh, x2 + dw, y2 + dh]


def _inside(p, box):
    return box[0] <= p['u'] <= box[2] and box[1] <= p['v'] <= box[3]


def pick_batter(people_by_time, ball_pts):
    """The batter is the person whose (widened) box the ball reaches last.

    people_by_time: [(t, [boxes])]; ball_pts: [{t, u, v}] in the same pixels.
    Returns the median batter box over time, or None.
    """
    if not people_by_time or not ball_pts:
        return None
    late = ball_pts[len(ball_pts) // 2:]
    best, best_hits = None, 0
    chosen = []
    for t, boxes in people_by_time:
        for b in boxes:
            zone = _expand(b)
            hits = sum(1 for p in late if _inside(p, zone))
            if hits > best_hits:
                best_hits, best = hits, b
    if best is None:
        # No overlap: take the person nearest to where the ball ends up.
        end = ball_pts[-1]
        cands = [b for _, boxes in people_by_time for b in boxes]
        if not cands:
            return None
        best = min(cands, key=lambda b: math.hypot((b[0] + b[2]) / 2 - end['u'], (b[1] + b[3]) / 2 - end['v']))
    # Keep the boxes that overlap the chosen one over time and take the median: steadier.
    cx, cy = (best[0] + best[2]) / 2, (best[1] + best[3]) / 2
    for _, boxes in people_by_time:
        for b in boxes:
            if abs((b[0] + b[2]) / 2 - cx) < (best[2] - best[0]) and abs((b[1] + b[3]) / 2 - cy) < (best[3] - best[1]):
                chosen.append(b[:4])
    arr = np.array(chosen or [best[:4]], dtype=float)
    return [float(v) for v in np.median(arr, axis=0)]


def find_contact(ball_pts, batter_box, min_turn_deg=35.0, min_gain=1.4):
    """First sharp change of the ball's path inside the batter's zone.

    Returns {'t','u','v','turnDeg','reached'} or {'reached': bool} without t.
    """
    if not ball_pts or len(ball_pts) < 5 or not batter_box:
        return {'reached': False}
    zone = _expand(batter_box)
    reached = any(_inside(p, zone) for p in ball_pts)
    for i in range(2, len(ball_pts) - 2):
        a, b, c = ball_pts[i - 2], ball_pts[i], ball_pts[i + 2]
        if not _inside(b, zone):
            continue
        v1 = (b['u'] - a['u'], b['v'] - a['v'])
        v2 = (c['u'] - b['u'], c['v'] - b['v'])
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
        turn = math.degrees(math.acos(cos))
        dt1, dt2 = max(1e-6, b['t'] - a['t']), max(1e-6, c['t'] - b['t'])
        gain = (n2 / dt2) / max(1e-6, n1 / dt1)
        if turn >= min_turn_deg or gain >= min_gain:
            return {'reached': True, 't': round(b['t'], 4), 'u': b['u'], 'v': b['v'],
                    'turnDeg': round(turn, 1), 'speedGain': round(gain, 2)}
    return {'reached': reached}


def batter_track(people_by_time, batter_box):
    """The batter's box in every checked frame: footwork over time.

    Follows the person nearest the previous position, starting from the median
    batter box; a jump of more than a body width is another player.
    """
    if not batter_box or not people_by_time:
        return []
    bw = max(1.0, batter_box[2] - batter_box[0])
    out, prev = [], ((batter_box[0] + batter_box[2]) / 2, batter_box[3])
    for t, boxes in sorted(people_by_time, key=lambda x: x[0]):
        best, dist = None, None
        for b in boxes:
            d = math.hypot((b[0] + b[2]) / 2 - prev[0], b[3] - prev[1])
            if dist is None or d < dist:
                best, dist = b, d
        if best is None or dist > bw * 1.2:
            continue
        out.append({'t': round(t, 4), 'box': [float(v) for v in best[:4]]})
        prev = ((best[0] + best[2]) / 2, best[3])
    return out


def swing_track(colors, times, batter_box, centre_t, ball_pts, window=0.4, bats_by_time=None, stab=None, before=None,
                use_pose=False):
    """Where the bat moves around contact, in frame pixels.

    A detected bat box is used when the model gives one. Otherwise the bat is
    the fastest-moving part of the batter: per frame, the centroid of the
    strongest frame-to-frame change inside the batter's (widened) area, with the
    ball itself masked out. Returns [{'t','u','v','src'}].
    """
    if not batter_box or centre_t is None or len(colors) < 3:
        return []
    h, w = colors[0].shape[:2]
    x1, y1, x2, y2 = batter_box[:4]
    bw, bh = x2 - x1, y2 - y1
    zx1, zx2 = int(max(0, x1 - bw * 0.8)), int(min(w, x2 + bw * 0.8))
    zy1, zy2 = int(max(0, y1 - bh * 0.25)), int(min(h, y2))
    if zx2 - zx1 < 4 or zy2 - zy1 < 4:
        return []
    ball_r = max(6, int(bw * 0.12))
    out = []
    for i, t in enumerate(times):
        if i == 0 or t - centre_t > window or centre_t - t > (before if before is not None else window):
            continue
        bat = None
        for bt, boxes in (bats_by_time or []):
            if abs(bt - t) < 1e-3 and boxes:
                bat = max(boxes, key=lambda b: b[4])
        if use_pose:
            hands = batter_hands(colors[i], batter_box)
            mid = bat_from_hands(hands, bat, batter_box) if hands else None
            if mid is not None:
                out.append({'t': round(t, 4), 'u': mid[0], 'v': mid[1], 'src': 'pose',
                            'hands': [hands['u'], hands['v']]})
                continue
        if bat is not None:
            out.append({'t': round(t, 4), 'u': (bat[0] + bat[2]) / 2, 'v': (bat[1] + bat[3]) / 2, 'src': 'model'})
            continue
        if stab is not None:
            diff = stab.diff(i)[zy1:zy2, zx1:zx2].copy()
        else:
            diff = cv2.absdiff(_gray(colors[i])[zy1:zy2, zx1:zx2], _gray(colors[i - 1])[zy1:zy2, zx1:zx2])
        for p in ball_pts:                                     # the ball is not the bat
            if abs(p['t'] - t) < 0.04:
                cv2.circle(diff, (int(p['u'] - zx1), int(p['v'] - zy1)), ball_r, 0, -1)
        mask = diff > 30
        n = int(mask.sum())
        if n < max(12, (zx2 - zx1) * (zy2 - zy1) * 0.002):
            continue
        vals = diff[mask]
        cut = np.percentile(vals, 70)
        ys, xs = np.nonzero(diff >= max(31, cut))
        if not len(xs):
            continue
        out.append({'t': round(t, 4), 'u': float(xs.mean() + zx1), 'v': float(ys.mean() + zy1), 'src': 'motion'})
    return out


def peak_motion_time(stab, times, batter_box, t0, t1):
    """Time of the strongest movement in the batter's area (the swing), or None."""
    h, w = stab.colors[0].shape[:2]
    x1, y1, x2, y2 = batter_box[:4]
    bw, bh = x2 - x1, y2 - y1
    zx1, zx2 = int(max(0, x1 - bw * 0.5)), int(min(w, x2 + bw * 0.5))
    zy1, zy2 = int(max(0, y1 - bh * 0.4)), int(min(h, y2 + bh * 0.1))
    if zx2 - zx1 < 4 or zy2 - zy1 < 4:
        return None
    energy = []
    for i, t in enumerate(times):
        if t0 <= t <= t1 and i > 0:
            d = stab.diff(i)
            energy.append((t, float((d[zy1:zy2, zx1:zx2] > 22).sum())))
    if len(energy) < 3:
        return None
    # Smooth over three frames so one flicker cannot win.
    sm = [(energy[k][0], sum(e for _, e in energy[max(0, k - 1):k + 2])) for k in range(len(energy))]
    t, e = max(sm, key=lambda x: x[1])
    return round(t, 4) if e >= (zx2 - zx1) * (zy2 - zy1) * 0.01 else None


def analyse_players(colors, times, ball_pts, scale=1.0, max_frames=40):
    """Detect people around the delivery, pick the batter, confirm contact.

    colors/times: working-size frames; ball_pts: track in working pixels.
    Returned boxes and points are in clip pixels (multiplied by `scale`).
    """
    if not ball_pts:
        return None
    t0, t1 = ball_pts[0]['t'] - 0.3, ball_pts[-1]['t'] + 0.3
    idx = [i for i, t in enumerate(times) if t0 <= t <= t1]
    if not idx:
        return None
    step = max(1, len(idx) // max_frames)
    people, kind, bats_by_time = [], 'hog', []
    stab = Stabiliser(colors)
    for i in idx[::step]:
        bats = []
        boxes, kind = detect_people(colors[i], bats)
        if bats:
            bats_by_time.append((times[i], bats))
        if kind == 'none':
            # No people model in this OpenCV build: shapes that moved, with the
            # camera's own motion removed (a median background fails on a
            # hand-held phone and when the framing changes between balls).
            boxes, kind = stabilised_people(stab, i), 'motion'
        if boxes:
            people.append((times[i], boxes))
    batter = pick_batter(people, ball_pts)
    contact = find_contact(ball_pts, batter) if batter else {'reached': False}
    sc = lambda b: [round(v * scale, 1) for v in b]  # noqa: E731
    # Footwork and bat swing around the moment of contact (or the ball's
    # arrival at the batter when no contact was confirmed).
    track = batter_track(people, batter) if batter else []
    centre_t = contact.get('t')
    if centre_t is None and batter:
        zone = _expand(batter)
        inside = [p['t'] for p in ball_pts if _inside(p, zone)]
        # A track that STARTS at the batter is the shot leaving the bat: the hit
        # came before the first point, so the ball cannot time the swing.
        centre_t = inside[0] if inside and inside[0] > ball_pts[0]['t'] + 1e-6 else None
    swing_centre = 'contact' if contact.get('t') is not None else 'ball' if centre_t is not None else None
    if centre_t is None and batter:
        # The ball was not seen reaching the batter (a track that starts with
        # the shot): the swing is the batter's biggest movement around the ball.
        centre_t = peak_motion_time(stab, times, batter, ball_pts[0]['t'] - 0.6, ball_pts[0]['t'])
        swing_centre = 'motion' if centre_t is not None else None
    if kind == 'yolo' and batter and centre_t is not None:
        # Bat boxes from close-ups of the batter, every frame of the swing window.
        pre = 0.7 if swing_centre == 'motion' else 0.4
        post = 0.25 if swing_centre == 'motion' else 0.4
        bats_by_time = [(times[i], b) for i, t in enumerate(times) if centre_t - pre <= t <= centre_t + post
                        for b in [detect_bat_near(colors[i], batter)] if b]
    try:
        swing = swing_track(colors, times, batter, centre_t, ball_pts, bats_by_time=bats_by_time, stab=stab,
                            window=0.25 if swing_centre == 'motion' else 0.4,
                            before=0.7 if swing_centre == 'motion' else None,
                            use_pose=kind == 'yolo' and _pose_model() is not None) if batter else []
    except Exception:  # noqa: BLE001 - swing is extra; never lose the batter
        swing = []
    out = {
        'detector': kind,
        'framesChecked': len(idx[::step]),
        'peopleSeen': max((len(b) for _, b in people), default=0),
        'batter': sc(batter) if batter else None,
        'contact': None,
        'ballReachedBatter': bool(contact.get('reached')),
        'batterTrack': [{'t': b['t'], 'box': sc(b['box'])} for b in track],
        'swingCentre': swing_centre,
        'swingT': centre_t,
        'swing': [{'t': p['t'], 'u': round(p['u'] * scale, 1), 'v': round(p['v'] * scale, 1), 'src': p['src'],
                   **({'hands': [round(p['hands'][0] * scale, 1), round(p['hands'][1] * scale, 1)]} if 'hands' in p else {})}
                  for p in swing],
    }
    if 't' in contact:
        out['contact'] = {'t': contact['t'], 'u': round(contact['u'] * scale, 1), 'v': round(contact['v'] * scale, 1),
                          'turnDeg': contact['turnDeg'], 'speedGain': contact['speedGain']}
    return out

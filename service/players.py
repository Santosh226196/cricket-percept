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
import base64
import math
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from ball_colour import CAMERA_M

from bat_track import Moving, follow_bat, shrink

from config import vision_config
from turbo import Together, hand, on_chip, own, still_wanted

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'yolo11n.pt')
# The bundled pose weights also emit person boxes (COCO class 0). Use them when
# the plain detector weights are absent so batter picking still has a real
# person model instead of falling back to motion blobs.
POSE_FALLBACK_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'yolo11n-pose.pt')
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
    """Optional YOLO person model; None when not configured or not installed.

    PERSON_MODEL wins, but a missing/broken path must not silently downgrade the
    engine to motion blobs: the bundled pose weights also emit COCO person boxes
    and are tried next. PERSON_MODEL=off is the only way to disable the model.
    """
    global _yolo, _yolo_error
    path = os.getenv('PERSON_MODEL', '').strip()
    if path.lower() == 'off':
        return None
    candidates = []
    if path:
        candidates.append(path)
    elif os.path.exists(DEFAULT_MODEL):
        candidates.append(DEFAULT_MODEL)
    if os.path.exists(POSE_FALLBACK_MODEL) and POSE_FALLBACK_MODEL not in candidates:
        candidates.append(POSE_FALLBACK_MODEL)
    if not candidates or _yolo_error:
        return None
    if _yolo is None:
        try:
            from ultralytics import YOLO  # optional dependency
        except Exception as exc:  # noqa: BLE001 - optional backend
            _yolo_error = str(exc)
            return None
        last_error = ''
        for candidate in candidates:
            try:
                _yolo = YOLO(candidate)
                return own(_yolo)
            except Exception as exc:  # noqa: BLE001 - try the bundled weights next
                last_error = str(exc)
        _yolo_error = last_error
        return None
    return own(_yolo)


COCO_PERSON, COCO_BAT = 0, 34     # COCO "baseball bat" is the nearest class to a cricket bat
# Backyard and net clips often use a racket-shaped bat (tennis-ball cricket
# with a swatter or racket); COCO's "tennis racket" finds it where "baseball
# bat" does not (10 of 16 batter crops against 2 of 16 on the test clips).
COCO_RACKET = 38
BAT_CLASSES = [COCO_BAT, COCO_RACKET]


def detect_people(frame, bats=None):
    """Person boxes [x1, y1, x2, y2, score] in frame pixels.

    With the YOLO model, bat boxes are appended to `bats` (a list) when given.
    The far-end batter is only ~1/4 the height of the near bowler in a front-on
    phone clip, so a 0.25 threshold misses him; 0.12 keeps those real boxes and
    the cluster/flicker filters below still reject one-off noise.
    """
    still_wanted()
    model = _yolo_person()
    if model is not None:
        out = []
        classes = [COCO_PERSON] + BAT_CLASSES if bats is not None else [COCO_PERSON]
        conf = vision_config().person_conf
        for res in model.predict(frame, conf=conf, classes=classes, verbose=False):
            for box in getattr(res, 'boxes', []) or []:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                cls = int(box.cls[0]) if getattr(box, 'cls', None) is not None else COCO_PERSON
                (bats if cls in BAT_CLASSES and bats is not None else out).append([x1, y1, x2, y2, float(box.conf[0])])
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
    for res in model.predict(frame[cy1:cy2, cx1:cx2], conf=conf, classes=BAT_CLASSES, imgsz=640, verbose=False):
        for box in getattr(res, 'boxes', []) or []:
            bx1, by1, bx2, by2 = [float(v) for v in box.xyxy[0]]
            if (bx2 - bx1) * (by2 - by1) > (cx2 - cx1) * (cy2 - cy1) * 0.5:
                continue                                   # half the close-up is not a bat
            out.append([bx1 + cx1, by1 + cy1, bx2 + cx1, by2 + cy1, float(box.conf[0])])
    return out


BAT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'yolov8s-worldv2.pt')
_bat_model = None
_bat_error = ''


def _bats_model():
    """The larger model that sees the bat in a full-size close-up, or None."""
    global _bat_model, _bat_error
    path = os.getenv('BAT_MODEL', '').strip() or BAT_MODEL
    if path.lower() == 'off' or _bat_error or not os.path.exists(path):
        return None
    if _bat_model is None:
        try:
            from ultralytics import YOLO  # optional dependency
            _bat_model = YOLO(path)
        except Exception as exc:  # noqa: BLE001
            _bat_error = str(exc)
    return _bat_model


class SwingReader:
    """Hands and bat boxes in the close-ups of one swing. Everything here runs on one thread.

    For the bat each close-up is read whole, and again the part a bat in these hands can
    reach. The part looks larger to the model, so a blurred or end-on bat is found that it
    misses in the whole; a blade above the shoulder is found better in the whole. Most
    boxes are weak: follow_bat() decides which ones are the bat.
    """

    def __init__(self, metre, conf=0.03):
        """metre: pixels of a close-up."""
        self.metre, self.hands, self.found = metre, {}, {}
        self.poses = Together(self._posed, _pose_model(), **POSE_SETTINGS)
        model = _bats_model()
        self.bats = model and Together(self._boxes, model, conf=conf, classes=BAT_CLASSES, imgsz=640)

    def frame(self, i, picture, batter_box):
        self.hands[i], self.found[i] = None, [[], []]
        x0, y0, x1, y1 = _crop_box(picture, batter_box)
        if x1 - x0 >= 16 and y1 - y0 >= 16:
            self.poses.add((i, picture, batter_box, x0, y0), picture[y0:y1, x0:x1])

    def _posed(self, tag, res):
        i, picture, batter_box, x0, y0 = tag
        found = self.hands[i] = _hands_in([res], batter_box, x0, y0)
        if found is None or self.bats is None:
            return
        self.bats.add((i, 0, 0, 0), picture)
        h, w = picture.shape[:2]
        r = 1.15 * self.metre
        x0, y0 = int(max(0, found['u'] - r)), int(max(0, found['v'] - r))
        x1, y1 = int(min(w, found['u'] + r)), int(min(h, found['v'] + r))
        if x1 - x0 >= 32 and y1 - y0 >= 32:
            self.bats.add((i, 1, x0, y0), np.ascontiguousarray(picture[y0:y1, x0:x1]))

    def _boxes(self, tag, res):
        i, which, x0, y0 = tag
        self.found[i][which] = [[b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0, b[4]] for b in _boxes_of(res)]

    def finish(self):
        """{frame: (hands or None, bat boxes)}"""
        self.poses.finish()
        if self.bats is not None:
            self.bats.finish()
        return {i: (self.hands[i], whole + part) for i, (whole, part) in self.found.items()}


def _boxes_of(res):
    boxes = getattr(res, 'boxes', None)
    return [] if boxes is None or not len(boxes) else [[*q[:4], q[4]] for q in boxes.data.tolist()]


_chip_jobs = ThreadPoolExecutor(max_workers=1)


class PeopleReader:
    """detect_people() with the bats, for many pictures: read(tag, picture) for each, then finish()."""

    def __init__(self):
        self.found, self.jobs = {}, []
        self.reader = Together(self._done, _yolo_person(), conf=vision_config().person_conf, classes=[COCO_PERSON] + BAT_CLASSES)

    @staticmethod
    def ready():
        """True when the graphics chip can do it; else the workers are quicker."""
        return on_chip(_yolo_person())

    def _done(self, tag, res):
        out, bats = [], []
        for box, cls in zip(_boxes_of(res), res.boxes.cls.tolist()):
            (bats if int(cls) in BAT_CLASSES else out).append(box)
        self.found[tag] = (out, 'yolo', bats)

    def read(self, tag, picture):
        self.jobs.append(hand(_chip_jobs, self.reader.add, tag, picture))

    def finish(self):
        """{tag: (people, 'yolo', bats)}"""
        for job in self.jobs:
            job.result()
        hand(_chip_jobs, self.reader.finish).result()
        return self.found


def closeup_swing(times, batter_box, hires, centre_t, before, after, contact=None, beside=None, ball=None, stills=None):
    """The swing read from source pixels: hands, joints and the bat itself.

    Same rows as swing_track(), or [] when the batter's hands were not found.
    'bat' says where the direction came from: 'seen', 'contact', 'between' (one or
    two frames missed between two sightings) or 'arms': the bat was not seen, and the
    direction is only that of the forearms. 'reach' is how far from the hands the bat
    is seen to end, in metres. ball: tracked points, so the ball is not taken for a bat.
    stills: a dict that receives swing_stills().
    beside: somebody else's wish for frames of the same video, see HiResFrames.closeups().
    """
    at = [i for i, t in enumerate(times) if centre_t - before <= t <= centre_t + after]
    x1, y1, x2, y2 = batter_box[:4]
    h, cx = y2 - y1, (x1 + x2) / 2
    rows, boxes, jobs, small, shots, reader = [], [], {}, [], [], None

    def look(i, shot):
        # Hands and bat are read while the next frame is still being decoded.
        nonlocal reader
        pic, ox, oy, k = shot
        if pic.size:
            reader = reader or SwingReader(h / PERSON_M * k)
            box = [(x1 - ox) * k, (y1 - oy) * k, (x2 - ox) * k, (y2 - oy) * k]
            jobs[i] = (hand(_chip_jobs, reader.frame, i, pic, box), ox, oy, k, shrink(pic, h / PERSON_M * k),
                       shrink(pic, h / PERSON_M * k, STILL_METRE) if stills is not None else None)

    hires.closeups(at, (cx - h, y1 - h * 0.55, cx + h, y2 + h * 0.15), look, beside)
    for job in jobs.values():
        job[0].result()
    read = hand(_chip_jobs, reader.finish).result() if reader else {}
    for i in at:
        if i not in jobs:
            continue
        _, ox, oy, k, tiny, shown = jobs[i]
        hands, bats = read[i]
        if hands is None:
            continue
        back = lambda p, k=k, ox=ox, oy=oy: [p[0] / k + ox, p[1] / k + oy]  # noqa: E731
        u, v = back((hands['u'], hands['v']))
        rows.append({'t': times[i], 'hands': {**hands, 'u': u, 'v': v, 'joints': [j and back(j) for j in hands['joints']]}})
        boxes.append([[*back(b[:2]), *back(b[2:4]), b[4]] for b in bats])
        small.append((tiny[0], ox, oy, k * tiny[1]))
        shots.append(shown and (shown[0], ox, oy, k * shown[1]))
    if len(rows) < 6:
        return []
    path = follow_bat([r['t'] for r in rows], [(r['hands']['u'], r['hands']['v']) for r in rows], boxes, h, contact,
                      [r['hands']['joints'] for r in rows], [ball_at(ball, r['t']) for r in rows], Moving(small))
    half, out, pictures = BAT_LEN_M / 2 * h / PERSON_M, [], []
    for n, r in enumerate(rows):
        hd, seen = r['hands'], path[n] if path else None
        if seen:
            mid = (hd['u'] + math.cos(seen[0]) * half, hd['v'] + math.sin(seen[0]) * half)
        else:
            mid = bat_from_hands(hd, None, batter_box)
        if mid is not None:
            row = {'t': round(r['t'], 4), 'u': mid[0], 'v': mid[1], 'src': 'pose', 'hands': [hd['u'], hd['v']],
                   'joints': hd['joints'], 'bat': seen[1] if seen else 'arms'}
            if seen and seen[2]:
                row['reach'] = round(min(0.9, seen[2] / (h / PERSON_M)), 3)
            out.append(row)
            pictures.append(shots[n])
    if stills is not None and path:
        stills.update(swing_stills(out, pictures, centre_t, h / PERSON_M) or {})
    return out


STILL_MS = (-300, -200, -120, -60, -30, 0, 30, 100, 200)      # moments of the swing shown as pictures
STILL_PX = 320
STILL_METRE = 190


def swing_stills(rows, shots, middle, metre):
    """Pictures of the swing, cut from the video, for the frames where the bat was seen.

    {'box': [x1, y1, x2, y2] in working pixels, 'frames': [{'t', 'img'}]} or None. All show the
    same part of the frame, so a point is at the same place in each. shots: per row
    (picture, x, y, scale), a working point p being at (p - (x, y)) * scale.
    """
    seen = [n for n, r in enumerate(rows) if r['bat'] in ('seen', 'contact')]
    picks = []
    for ms in STILL_MS:
        n = min(seen, key=lambda k: abs(rows[k]['t'] - middle - ms / 1000), default=None)
        if n is not None and abs(rows[n]['t'] - middle - ms / 1000) <= 0.05 and n not in picks:
            picks.append(n)
    if len(picks) < 3 or len({shots[n][0].shape for n in picks}) != 1:
        return None
    around = []
    for n in picks:
        r = rows[n]
        long = (r.get('reach') or BAT_LEN_M) / (BAT_LEN_M / 2)
        around += [j for j in r['joints'] if j] + [r['hands'], [r['hands'][0] + (r['u'] - r['hands'][0]) * long, r['hands'][1] + (r['v'] - r['hands'][1]) * long]]
    pic, x, y, k = shots[picks[0]]
    pad, h, w = 0.18 * metre, pic.shape[0], pic.shape[1]
    x1, y1 = [max(0, int((min(p[a] for p in around) - pad - o) * k)) for a, o in ((0, x), (1, y))]
    x2, y2 = [min(lim, int((max(p[a] for p in around) + pad - o) * k)) for a, o, lim in ((0, x, w), (1, y, h))]
    if x2 - x1 < 40 or y2 - y1 < 40:
        return None
    small = min(1.0, STILL_PX / max(x2 - x1, y2 - y1))
    frames = []
    for n in sorted(picks):
        part = cv2.resize(shots[n][0][y1:y2, x1:x2], None, fx=small, fy=small, interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode('.jpg', part, [cv2.IMWRITE_JPEG_QUALITY, 60])
        if ok:
            frames.append({'t': rows[n]['t'], 'img': 'data:image/jpeg;base64,' + base64.b64encode(data.tobytes()).decode('ascii')})
    return {'box': [x1 / k + x, y1 / k + y, x2 / k + x, y2 / k + y], 'frames': frames}


def ball_at(points, t):
    """(u, v) of the tracked ball at time t, or None when it was not seen then."""
    p = min(points or [], key=lambda q: abs(q['t'] - t), default=None)
    return (p['u'], p['v']) if p and abs(p['t'] - t) < 0.012 else None


def batting_hand(rows, batter_box, centre_t, camera_end='bowler'):
    """Right- or left-hander, from the way the batter faces while waiting.

    A batter stands side-on: seen from the bowler's end a right-hander faces the
    left of the picture and a left-hander the right. Nose against ears, hands
    against hips, shoulders against hips and bent knees each say which way; the
    pose model's own left/right labels are not used (it swaps them side-on).
    Returns {'hand', 'confidence', 'frames', 'cues'} or None when they disagree.
    """
    if not rows or not batter_box or centre_t is None or camera_end not in (None, 'bowler', 'batter'):
        return None
    h = max(1.0, batter_box[3] - batter_box[1])
    cues = {'face': [], 'hands': [], 'lean': [], 'knees': []}
    frames = 0
    for r in rows:
        j = r.get('joints')
        if not j or r['t'] > centre_t - 0.08:          # the swing turns the body round
            continue
        frames += 1
        mid = lambda a, b: (np.mean([j[i][0] for i in (a, b) if j[i]]) if j[a] or j[b] else None)  # noqa: E731, B023
        ears, shoulders, hips, knees, ankles = mid(3, 4), mid(5, 6), mid(11, 12), mid(13, 14), mid(15, 16)
        for name, front, back in (('face', j[0] and j[0][0], ears), ('hands', r['hands'][0], hips), ('lean', shoulders, hips),
                                  ('knees', knees, None if hips is None or ankles is None else (hips + ankles) / 2)):
            if front is not None and back is not None:
                cues[name].append((front - back) / h)
    votes = {}
    for name, vals in cues.items():
        if len(vals) >= 6 and abs(np.median(vals)) > 0.01:
            left = float(np.mean([v < 0 for v in vals]))
            if max(left, 1 - left) >= 0.7:
                votes[name] = 'left' if left >= 0.5 else 'right'
    faces = set(votes.values())
    if len(votes) < 3 or len(faces) != 1:
        return None
    hand = 'right' if (faces == {'left'}) == (camera_end != 'batter') else 'left'
    return {'hand': hand, 'confidence': 'high' if len(votes) == 4 else 'medium', 'frames': frames, 'cues': sorted(votes)}


POSE_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'yolo11n-pose.pt')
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
    return own(_pose)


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
    return _hands_in(model.predict(frame[cy1:cy2, cx1:cx2], verbose=False, **POSE_SETTINGS), batter_box, cx1, cy1, min_conf)


POSE_SETTINGS = {'conf': 0.25, 'imgsz': 640}


def _hands_in(results, batter_box, cx1, cy1, min_conf=0.3):
    """batter_hands() from the pose model's results for a cut-out that starts at (cx1, cy1)."""
    bcx, bcy = (batter_box[0] + batter_box[2]) / 2 - cx1, (batter_box[1] + batter_box[3]) / 2 - cy1
    best = None
    for res in results:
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
            'conf': round(sum(p[2] for p in wr) / len(wr), 2),
            # Every joint the model was sure of, for replaying the batter's movement.
            'joints': [[p[0] + cx1, p[1] + cy1] if p[2] >= min_conf else None for p in k]}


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


def _camera_proximity(box, frame_h, frame_w):
    """0 = far end of the pitch, 1 = right in front of the camera.

    A person near the lens is large, anchored to the bottom of the frame and
    often cut by it; the far-end player is small and high in the picture. Used
    as a soft prior for *which* of two detected people is the batter: the app
    always knows which end filmed the clip, and ball evidence alone cannot tell
    when a shot leaves the frame (both ends then look like the ball's origin).
    """
    if not box or len(box) < 4:
        return 0.5
    _, y1, _, y2 = [float(v) for v in box[:4]]
    bw, bh = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
    bottom = y2 / max(1.0, frame_h)
    height = bh / max(1.0, frame_h)
    width = bw / max(1.0, frame_w)
    return (0.60 * min(1.0, bottom / 0.85)
            + 0.25 * min(1.0, height / 0.40)
            + 0.15 * min(1.0, width / 0.25))


def _is_near_camera_bowler(box, frame_h, frame_w):
    """True for a person standing between the camera and the pitch (the bowler's
    end on a front-on view): large, bottom-anchored and running out of frame.

    Used to keep a ball track from being scored along the bowler's body, which
    is the loudest moving object in a net clip."""
    if not box or len(box) < 4:
        return False
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    bottom = y2 / max(1.0, frame_h)
    height = bh / max(1.0, frame_h)
    return bottom >= 0.62 and height >= 0.28 and bw / max(1.0, frame_w) >= 0.10


def _inside(p, box):
    return box[0] <= p['u'] <= box[2] and box[1] <= p['v'] <= box[3]


def _box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    bb = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + bb - inter + 1e-6)


def _box_center(box):
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def _box_dist_to_point(box, u, v):
    """Distance from a point to a box; 0 when the point is inside."""
    du = max(box[0] - u, 0.0, u - box[2])
    dv = max(box[1] - v, 0.0, v - box[3])
    return math.hypot(du, dv)


def _dedupe_boxes(boxes):
    """One model pass can put two near-identical boxes on the same person."""
    out = []
    for b in sorted((b for b in boxes if len(b) >= 4), key=lambda x: -(x[4] if len(x) > 4 else 0.0)):
        if all(_box_iou(b, o) < 0.6 for o in out):
            out.append(b)
    return out


def _same_person(b, ref):
    """Match score of a box with a known person's box; 0 when it cannot be them."""
    o = _box_iou(b, ref)
    (bx, by), (rx, ry) = _box_center(b), _box_center(ref)
    d = math.hypot(bx - rx, by - ry)
    h = max(16.0, min(ref[3] - ref[1], b[3] - b[1]))
    if o < 0.2 and d > 0.6 * h:
        return 0.0
    feet = abs(b[3] - ref[3]) / h                # two overlapping people differ at the feet
    return o + max(0.0, 1.0 - d / (1.5 * h)) + 0.5 * max(0.0, 1.0 - 8.0 * feet) + 0.001


def _cluster_people(people_by_time):
    """Group detections of the same person across frames into tracks.

    A person is matched to a cluster by box overlap, or by centre distance when
    the model's box jitters between frames (a printed poster does exactly this).
    """
    clusters = []
    for t, boxes in people_by_time:
        boxes = _dedupe_boxes(boxes)
        # One person has one box per frame. Matching each box on its own let a
        # wicketkeeper overlapping the batter fall into the batter's track, and
        # the median box then sat on the keeper.
        pairs = []
        for bi, b in enumerate(boxes):
            for ci, cl in enumerate(clusters):
                s = max(_same_person(b, cl['box']), _same_person(b, cl['det'][-1][1]))
                if s > 0:
                    pairs.append((s, bi, ci))
        pairs.sort(key=lambda p: -p[0])
        used_b, used_c = set(), set()
        for _, bi, ci in pairs:
            if bi in used_b or ci in used_c:
                continue
            used_b.add(bi)
            used_c.add(ci)
            cl = clusters[ci]
            cl['det'].append((t, boxes[bi]))
            arr = np.array([d[1][:4] for d in cl['det']], dtype=float)
            cl['box'] = [float(v) for v in np.median(arr, axis=0)]
        for bi, b in enumerate(boxes):
            if bi not in used_b:
                clusters.append({'box': [float(v) for v in b[:4]], 'det': [(t, b)]})
    return clusters


def _person_like(box, frame_w, frame_h):
    """Reject merged blobs, tiny specks and boxes wider than a standing person."""
    if not box or len(box) < 4:
        return False
    bw, bh = max(1e-6, box[2] - box[0]), max(1e-6, box[3] - box[1])
    if bh < frame_h * 0.035 or bw < 8:
        return False
    if bw / bh > 1.15:                       # wider than tall: two people merged / not a standee
        return False
    if bw * bh > frame_w * frame_h * 0.6:
        return False
    return True


def _normalised_frames(colors, idx):
    """CLAHE + zero-mean/unit-std grey frames, so exposure flicker is not motion."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    out = {}
    for i in idx:
        g = clahe.apply(_gray(colors[i]))
        f = g.astype(np.float32)
        out[i] = (f - f.mean()) / (f.std() + 1e-6)
    return out


def _box_visual_motion(norm_frames, idx, box, frame_w, frame_h):
    """How much the picture inside a fixed box changes over the clip.

    A real person moves (bat, limbs) so consecutive crops differ; a printed
    poster/standee is nearly identical frame to frame even while the camera
    flickers. Returns NCC (1.0 = identical) and mean absolute difference.
    """
    x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame_w, x2), min(frame_h, y2)
    if x2 - x1 < 8 or y2 - y1 < 8 or not idx:
        return None
    crops = [norm_frames[i][y1:y2, x1:x2] for i in idx if i in norm_frames]
    crops = [c for c in crops if c.size]
    if len(crops) < 2:
        return None
    nccs, diffs = [], []
    first = crops[0]
    fa = first - first.mean()
    for c in crops[1:]:
        ca = c - c.mean()
        den = math.sqrt(float((fa * fa).sum()) * float((ca * ca).sum())) + 1e-6
        nccs.append(float((fa * ca).sum()) / den)
        diffs.append(float(np.mean(np.abs(c - first))) / 2.0)
    return {'nccMean': round(float(np.mean(nccs)), 3), 'nccMin': round(float(np.min(nccs)), 3),
            'meanAbs': round(float(np.mean(diffs)), 3)}


def _bat_near_box(colors, frame_i, box, frame_w, frame_h):
    """True when the bat model finds a bat inside/overlapping this person's box.

    The crop is enlarged around the person, so a nearby *other* person's bat can
    also show up; keep only a box that actually overlaps the person's own box.
    """
    try:
        bats = detect_bat_near(colors[frame_i], box)
    except Exception:  # noqa: BLE001 - bat evidence is optional
        return False
    x1, y1, x2, y2 = box[:4]
    area = max(1e-6, (x2 - x1) * (y2 - y1))
    for b in bats:
        ix1, iy1 = max(x1, b[0]), max(y1, b[1])
        ix2, iy2 = min(x2, b[2]), min(y2, b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter >= 0.25 * max(1e-6, (b[2] - b[0]) * (b[3] - b[1])):
            return True
    return False


def _candidate_scores(clusters, norm_frames, idx, ball_pts, frame_w, frame_h, camera_end,
                      colors=None, bats_allowed=False):
    """Score each person track as "the batter", with an explicit reason.

    Evidence, strongest first:
      * the ball's late points land in the box while its early points do not
        (the bowler is where the ball starts, the batter where it ends),
      * the box centre is close to the ball's last point,
      * the person actually moves (a poster is static),
      * the person's box is stable and person-sized.
    """
    cands = []
    total = max(1, len(idx))
    for cl_no, cl in enumerate(clusters):
        box = cl['box']
        if not _person_like(box, frame_w, frame_h):
            continue
        det = cl['det']
        hits = len(det)
        freq = hits / total
        conf = float(np.mean([d[1][4] if len(d[1]) > 4 else 0.0 for d in det]))
        bw, bh = box[2] - box[0], box[3] - box[1]
        aspect = bw / max(1e-6, bh)
        bottom = box[3] / max(1.0, frame_h)
        proximity = _camera_proximity(box, frame_h, frame_w)
        vis = _box_visual_motion(norm_frames, idx, box, frame_w, frame_h) if norm_frames else None
        # A real person changes pixels frame to frame; a printed board does not.
        # This is a weak vote (the ball and bat are stronger) but it stops a
        # static figure from winning when the ball track is short.
        activity = 0.0 if vis is None else max(0.0, min(1.0, (0.95 - vis['nccMean']) / 0.5))
        # jitter of the box centre between detections (px)
        cs = [_box_center(d[1]) for d in det]
        motion_px = float(np.median([math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(cs, cs[1:])])) if len(cs) > 1 else 0.0
        reasons = []
        score = 8.0 * freq + 4.0 * min(1.0, conf) + 12.0 * activity
        # Which end is the batter at is known from the camera, not guessed from
        # the ball: a shot that leaves the frame gives no reliable "end" clue.
        # Behind the bowler the batter is the small, far figure; from behind the
        # batter he is the large near figure. A soft vote (never absolute) that
        # ball/contact evidence can still override.
        if camera_end == 'bowler':
            score += 22.0 * (1.0 - proximity)
            reasons.append(f'far-end prior {1.0 - proximity:.2f}')
        elif camera_end == 'batter':
            score += 22.0 * proximity
            reasons.append(f'near-end prior {proximity:.2f}')

        if ball_pts and len(ball_pts) >= 3:
            zone = _expand(box, 0.18)
            half = max(1, len(ball_pts) // 2)
            late = ball_pts[half:]
            early = ball_pts[:half]
            hr = sum(1 for p in late if _inside(p, zone)) / max(1, len(late))
            er = sum(1 for p in early if _inside(p, zone)) / max(1, len(early))
            score += 50.0 * hr - 15.0 * er
            start, end = ball_pts[0], ball_pts[-1]
            if _inside(start, box):
                # The ball is released at this person: the bowler's end, not the batter.
                score -= 5.0 if camera_end == 'batter' else 40.0
            cx, cy = _box_center(box)
            dc = math.hypot(cx - end['u'], cy - end['v'])
            score += 25.0 - 0.1 * dc
            score -= 8.0 * min(1.0, bh / (0.35 * frame_h))
            if camera_end == 'bowler' and bh > 0.30 * frame_h:
                score -= 10.0                         # front view: the batter is the far, smaller figure
            if camera_end == 'bowler' and _is_near_camera_bowler(box, frame_h, frame_w):
                # The bowler running past a camera behind the stumps: huge,
                # bottom-anchored, cut by the frame. He was picked as the batter
                # on IMG_3235 and every later step keyed off him.
                score -= 60.0
                reasons.append('near-camera bowler (large, bottom-anchored)')
            reasons.append(f'late-hits={hr:.2f} early-hits={er:.2f} end-dist={dc:.0f}px')
        else:
            score += 45.0 * activity + 8.0 * bottom
            if motion_px < 40:
                score += 6.0 * motion_px
            reasons.append(f'visual-motion={activity:.2f} ncc={vis["nccMean"] if vis else None}')
            if camera_end == 'bowler':
                score += 6.0 * (1.0 - bottom)       # front view: the batter is the far figure
                if _is_near_camera_bowler(box, frame_h, frame_w):
                    score -= 60.0
                    reasons.append('near-camera bowler (large, bottom-anchored)')
            elif camera_end == 'batter':
                score += 6.0 * bottom + 5.0 * min(1.0, bh / (0.4 * frame_h))

        bat_seen = False
        if bats_allowed and colors and hits >= 3:
            frame_i = idx[len(idx) // 2]
            bat_seen = _bat_near_box(colors, frame_i, box, frame_w, frame_h)
            if bat_seen:
                score += 25.0
                reasons.append('bat box overlaps this person')

        static = False
        # A printed figure on a board/advert is pixel-identical frame to frame
        # (very high NCC) and, crucially, the detector rarely calls it a person
        # (freq well below 1). A real batter is detected most frames.
        if vis is not None and (vis['nccMean'] >= 0.95 or
                                (vis['nccMean'] >= 0.88 and (aspect >= 0.55 or freq < 0.5))):
            static = True
            reasons.append(f'printed/static figure (ncc={vis["nccMean"]}, aspect={aspect:.2f}, freq={freq:.2f})')

        cands.append({
            'cluster': cl_no, 'box': box, 'score': round(score, 2), 'source': 'yolo', 'conf': round(conf, 2),
            'hits': hits, 'freq': round(freq, 2), 'motionPx': round(motion_px, 1),
            'activity': round(activity, 2), 'proximity': round(proximity, 2),
            'visualMotion': vis, 'aspect': round(aspect, 2), 'bottom': round(bottom, 2),
            'bat': bat_seen, 'static': static, 'reason': '; '.join(reasons),
        })
    return cands


def _in_front_of(best, pool):
    """The batter when `best` may be the wicketkeeper standing behind him.

    Seen from behind the bowler, both are at the far end and often overlap, and
    the ball ends up nearer the keeper. The feet settle it: the batter stands
    closer to the camera, so his feet are lower in the picture.
    """
    while True:
        h = max(1.0, best['box'][3] - best['box'][1])
        front = []
        for c in pool:
            ch = c['box'][3] - c['box'][1]
            lower = (c['box'][3] - best['box'][3]) / h
            apart = max(c['box'][0] - best['box'][2], best['box'][0] - c['box'][2], 0.0) / h
            if (c is not best and not c['static'] and 0.03 < lower < 0.6 and apart < 0.8
                    and 0.75 < ch / h < 1.6 and c['freq'] >= 0.35 * best['freq']):
                front.append(c)
        if not front:
            return best
        best = max(front, key=lambda c: c['box'][3])


def _pick_batter(people_by_time, ball_pts, norm_frames, idx, frame_w, frame_h, camera_end=None,
                 colors=None, bats_allowed=False):
    """Choose the batter, returning (median box in working px, debug dict)."""
    clusters = _cluster_people(people_by_time)
    cands = _candidate_scores(clusters, norm_frames, idx, ball_pts, frame_w, frame_h, camera_end,
                              colors=colors, bats_allowed=bats_allowed)
    if not cands:
        return None, {'chosen': None, 'candidates': [], 'rejected': []}
    accepted = [c for c in cands if not c['static']]

    boundary = vision_config().camera_end_boundary

    def end_match(c):
        """Does this person stand at the end the camera says the batter is at?

        A front-on clip puts the bowler almost against the lens (proximity ~1)
        and the batter around 0.6, not 0: both are low in the portrait frame.
        The boundary is therefore set between those two observed bands, not at
        the midpoint of the scale.
        """
        if camera_end == 'bowler':
            return c.get('proximity', 0.5) < boundary
        if camera_end == 'batter':
            return c.get('proximity', 0.5) >= boundary
        return True

    # Record the frequency evidence for every low-sighting candidate so the
    # diagnosis panel can explain a rejection. Whether it is removed depends on
    # a stable candidate at the SAME end (see below), not on a global count.
    flickers = [c for c in accepted if c['freq'] < vision_config().flicker_floor]
    for c in flickers:
        c['reason'] = (c['reason'] + '; ' if c['reason'] else '') + f"flicker: seen in {c['freq']:.0%} of frames"
    # Match the camera's striker end BEFORE the flicker filter. A far, few-pixel
    # batter is seen in fewer frames than the large near-camera bowler; filtering
    # on frequency first could delete the only real striker and then "refuse"
    # the clip even though his person track exists.
    if camera_end in ('bowler', 'batter'):
        matched = [c for c in accepted if end_match(c)]
        if matched:
            # A detection in 1-2 frames out of dozens is normally a flicker, but
            # only compare frequency against someone at the SAME expected end.
            if any(c['freq'] >= 0.3 for c in matched):
                stable = [c for c in matched if c['freq'] >= vision_config().flicker_floor]
                if stable:
                    matched = stable
            pool = matched
        else:
            # No detected person at the striker end. Calling the near-camera
            # bowler/fielder "the batter" is the reported false positive; say
            # no batter was measured instead of naming him as the striker.
            for c in accepted or cands:
                c['reason'] = (c['reason'] + '; ' if c['reason'] else '') + 'no person at batter end'
            debug = {
                'cameraEnd': camera_end, 'confidence': 0.0, 'margin': 0.0, 'reliable': False,
                'chosen': None, 'candidates': [], 'rejected': cands,
                'reason': 'No person detected at the batter end for the selected camera.',
            }
            return None, debug
    else:
        # No camera end known: the old global filter is the only signal available.
        if any(c['freq'] >= 0.3 for c in accepted):
            accepted = [c for c in accepted if c['freq'] >= vision_config().flicker_floor]
        pool = accepted or cands
    pool.sort(key=lambda c: -c['score'])
    best = pool[0]
    if camera_end == 'bowler':
        striker = _in_front_of(best, pool)
        if striker is not best:
            best['reason'] = (best['reason'] + '; ' if best['reason'] else '') + 'stands behind the batter: wicketkeeper'
            best['role'] = 'keeper'
            striker['reason'] = (striker['reason'] + '; ' if striker['reason'] else '') + 'in front of the keeper'
            best = striker
            pool = [best] + [c for c in pool if c is not best]
    # Confidence is a selection quality signal, NOT a calibrated probability.
    # A clear runner-up gap, repeated detections, bat overlap and visible motion
    # all make the pick less likely to be a bowler/fielder/printed figure.
    margin = max(0.0, float(best['score']) - float(pool[1]['score'] if len(pool) > 1 else 0.0))
    quality = (0.25 * min(1.0, float(best['freq']) / 0.6)
               + (0.20 if best.get('bat') else 0.0)
               + (0.15 if float(best.get('activity') or 0.0) >= 0.3 else 0.0))
    confidence = round(min(0.99, max(0.05, 0.35 + quality + min(0.3, margin / 60.0))), 2)
    reliable = confidence >= 0.55 and not best.get('static')
    debug = {
        'cameraEnd': camera_end,
        'confidence': confidence,
        'margin': round(margin, 2),
        'reliable': reliable,
        'chosen': {'box': best['box'], 'medianBox': best['box'], 'score': best['score'],
                   'source': best['source'], 'reason': best['reason'],
                   'confidence': confidence, 'cluster': best.get('cluster')},
        'candidates': pool,
        'rejected': [c for c in cands if c['static']] + flickers,
    }
    return best['box'], debug


def pick_batter(people_by_time, ball_pts):
    """The batter is the person the ball reaches (kept for the unit tests).

    people_by_time: [(t, [boxes])]; ball_pts: [{t, u, v}] in the same pixels.
    Returns the median batter box over time, or None.
    """
    if not people_by_time or not ball_pts:
        return None
    frame_h = max([b[3] for _, boxes in people_by_time for b in boxes] or [360.0]) * 1.1
    frame_w = max([b[2] for _, boxes in people_by_time for b in boxes] or [640.0]) * 1.1
    idx = list(range(len(people_by_time)))
    box, _debug = _pick_batter(people_by_time, ball_pts, None, idx, frame_w, frame_h, None)
    return box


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
            return {'reached': True, 'kind': 'sharp', 't': round(b['t'], 4), 'u': b['u'], 'v': b['v'],
                    'turnDeg': round(turn, 1), 'speedGain': round(gain, 2)}
    # A dropped bat or a dead push has no sharp turn and no speed gain: the
    # ball simply checks or changes side inside the batter's zone. Still an
    # contact, but report it as soft so downstream UI can distinguish it from a
    # driven shot. A bounce is usually downward-only, so require either a
    # horizontal reversal or a clear direction change as well as slow-down.
    for i in range(2, len(ball_pts) - 1):
        a, b, c = ball_pts[i - 2], ball_pts[i], ball_pts[i + 1]
        if not _inside(b, zone):
            continue
        v1 = (b['u'] - a['u'], b['v'] - a['v'])
        v2 = (c['u'] - b['u'], c['v'] - b['v'])
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        dt1, dt2 = max(1e-6, b['t'] - a['t']), max(1e-6, c['t'] - b['t'])
        gain = (n2 / dt2) / max(1e-6, n1 / dt1)
        cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
        turn = math.degrees(math.acos(cos))
        reversed_side = v1[0] * v2[0] < 0 and abs(v2[0]) > 0.2 * n2
        if gain <= 0.85 and (reversed_side or turn >= 12.0):
            return {'reached': True, 'kind': 'soft', 't': round(b['t'], 4), 'u': b['u'], 'v': b['v'],
                    'turnDeg': round(turn, 1), 'speedGain': round(gain, 2)}
    return {'reached': reached}


def batter_track(people_by_time, batter_box, cluster=None):
    """The batter's box in every checked frame: footwork over time.

    ``cluster`` is the person track chosen by :func:`_pick_batter`. Using it is
    important: re-following the nearest box each frame can jump to a fielder who
    happens to be closer for a frame. Without it we fall back to a conservative
    overlap + centre + size match against the previous box.
    """
    if not batter_box or not people_by_time:
        return []
    records = sorted(people_by_time, key=lambda x: x[0])
    if cluster is not None:
        clusters = _cluster_people(records)
        if 0 <= int(cluster) < len(clusters):
            return [{'t': round(t, 4), 'box': [float(v) for v in b[:4]]}
                    for t, b in sorted(clusters[int(cluster)]['det'], key=lambda x: x[0])]

    bw = max(1.0, batter_box[2] - batter_box[0])
    bh = max(1.0, batter_box[3] - batter_box[1])
    out, prev = [], [float(v) for v in batter_box[:4]]
    for t, boxes in sorted(people_by_time, key=lambda x: x[0]):
        best, best_s = None, -1.0
        for b in boxes:
            overlap = _box_iou(b, prev)
            pcx, pcy = _box_center(prev)
            ccx, ccy = _box_center(b)
            d = math.hypot(ccx - pcx, ccy - pcy)
            size_penalty = abs(math.log(max(1e-3, (b[3] - b[1]) / bh)))
            score = (1.4 * overlap + max(0.0, 1.0 - d / (1.2 * bw))
                     - 0.35 * size_penalty - 0.15 * abs(b[3] - prev[3]) / bh)
            if score > best_s:
                best, best_s = b, score
        # A different player far away is not a missing detection of this batter.
        if best is None or best_s < 0.25:
            continue
        out.append({'t': round(t, 4), 'box': [float(v) for v in best[:4]]})
        prev = [float(v) for v in best[:4]]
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
                            'hands': [hands['u'], hands['v']], 'joints': hands.get('joints'),
                            'bat': 'seen' if bat is not None else 'arms'})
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


def peak_motion_time(stab, times, batter_box, t0, t1, with_energy=False):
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
    if e < (zx2 - zx1) * (zy2 - zy1) * 0.01:
        return None
    return (round(t, 4), e) if with_energy else round(t, 4)


BALL_PER_PERSON = 0.067 / PERSON_M      # ball width as a part of the batter's height


def _passed_batter(ball_pts, batter):
    """The ball was still tracked beyond the batter, so it was not hit.

    At his distance the ball is a known part of his height; smaller than that
    and still going away means it went past. Ending at the bat proves nothing.
    """
    if not batter or len(ball_pts) < 8:
        return False
    at_bat = (batter[3] - batter[1]) * BALL_PER_PERSON
    return float(np.median([p['d'] for p in ball_pts[-6:]])) < 0.8 * at_bat


def pitched_behind(ball_read, ball_pts, batter, scale=1.0):
    """The ball first touched the ground well behind the batter: a full toss that was missed.

    Ground further away lies higher in the picture, and the ball is smaller there.
    Both must say so: a ball at his feet is a yorker.
    """
    t = ball_read.get('bounceT')
    if not batter or t is None or ball_read.get('contact'):
        return False
    tall = (batter[3] - batter[1]) / scale
    near = sorted(ball_pts, key=lambda p: abs(p['t'] - t))[:5]
    if tall <= 0 or len(near) < 5:
        return False
    eye = tall * CAMERA_M / PERSON_M               # his feet lie this far below the horizon
    drop = near[0]['v'] - (batter[3] / scale - eye)
    return 0 < drop < eye / 1.25 and float(np.median([p['d'] for p in near])) < 0.9 * tall * BALL_PER_PERSON


def analyse_players(colors, times, ball_pts, scale=1.0, max_frames=40, camera_end=None, hires=None, ball_read=None,
                    on_batter=None):
    """Detect people around the delivery, pick the batter, confirm contact.

    colors/times: working-size frames; ball_pts: track in working pixels.
    ball_read: what the full ball path already showed (ball_colour.read_delivery):
    its measured contact replaces the search for a kink near the batter.
    Returned boxes and points are in clip pixels (multiplied by `scale`).
    on_batter: called with the part of the answer that says who and when, as soon as it
    is known. What it returns is handed to closeups(): its frames share the swing's pass.
    """
    if not colors or not times:
        return None
    region = None
    if ball_read and ball_pts:
        # Look at the batter's end only, at source resolution, around the time
        # the ball got there: he is ~50 px tall in a whole shrunken frame.
        hit = ball_read.get('contact')
        mid = hit['t'] if hit else (ball_read.get('bounceT') or ball_pts[-1]['t']) + 0.1
        t0, t1 = mid - 0.7, mid + 0.4
        at = min(ball_pts, key=lambda p: abs(p['t'] - mid))
        fh, fw = colors[0].shape[:2]
        region = (max(0.0, at['u'] - 0.25 * fw), max(0.0, at['v'] - 0.26 * fw),
                  min(float(fw), at['u'] + 0.25 * fw), min(float(fh), at['v'] + 0.24 * fw))
    elif ball_pts:
        t0, t1 = ball_pts[0]['t'] - 0.3, ball_pts[-1]['t'] + 0.3
    else:
        t0, t1 = times[0], times[-1]
    idx = [i for i, t in enumerate(times) if t0 <= t <= t1]
    if not idx:
        return None
    step = max(1, math.ceil(len(idx) / max_frames)) if region else max(1, len(idx) // max_frames)
    sample_idx = idx[::step]
    people, kind, bats_by_time = [], 'hog', []
    stab = Stabiliser(colors)
    frame_h, frame_w = colors[0].shape[:2]
    # The ball tracker works at 640 px, but the far batter is only ~1/4 the
    # height of the near bowler and vanishes at that size (IMG_3353: visible at
    # 0.12-0.29 confidence at 2x, invisible at 1x). Detect people on an upscaled
    # copy and map the boxes back to working pixels for every later step.
    up = 2 if frame_w and frame_w < 1200 else 1
    undo = lambda bs: ([[b[0] / up, b[1] / up, b[2] / up, b[3] / up, b[4]] for b in bs] if up > 1 else bs)  # noqa: E731
    # Uploaded clips can supply source-resolution frames (HiResFrames). Upscaling
    # the 640 px working frame cannot recover the far batter; only the original
    # frames show him. Live analysis has no decoder, so it keeps the 2x fallback.
    hi_people = None
    if hires is not None:
        try:
            hi_people = hires.people(sample_idx, region) if region else hires.people(sample_idx)
        except Exception:  # noqa: BLE001 - the optional higher-resolution pass failed
            hi_people = None
    for i in sample_idx:
        bats = []
        if hi_people is not None and i in hi_people:
            boxes, kind, bats = hi_people[i]
        else:
            frame = colors[i]
            if up > 1:
                frame = cv2.resize(frame, (frame_w * up, frame_h * up), interpolation=cv2.INTER_CUBIC)
            boxes, kind = detect_people(frame, bats)
            if up > 1:
                boxes, bats = undo(boxes), undo(bats)
        if bats:
            bats_by_time.append((times[i], bats))
        if kind == 'none':
            # No people model in this OpenCV build: shapes that moved, with the
            # camera's own motion removed (a median background fails on a
            # hand-held phone and when the framing changes between balls).
            boxes, kind = stabilised_people(stab, i), 'motion'
        if boxes:
            people.append((times[i], boxes))
    norm = _normalised_frames(colors, sample_idx) if (kind == 'yolo' and people) else None
    # Only the ball coming in points at the batter: after the hit or a miss it
    # runs on to a fielder, a net or the keeper.
    pick_pts = ball_pts
    if ball_read and ball_pts:
        pick_pts = [p for p in ball_pts if p['t'] <= mid] or ball_pts
    batter, pick = _pick_batter(people, pick_pts, norm, sample_idx, frame_w, frame_h, camera_end,
                                colors=colors, bats_allowed=(kind == 'yolo'))
    missed = False
    if ball_read and ball_pts:
        hit = ball_read.get('contact')
        if hit:
            contact = {'reached': True, 'kind': 'path', 't': hit['t'], 'u': hit['u'], 'v': hit['v'],
                       'turnDeg': None, 'speedGain': None}
        else:
            missed = _passed_batter(ball_pts, batter)
            contact = {'reached': missed or bool(batter and any(_inside(p, _expand(batter)) for p in ball_pts))}
    elif ball_pts:
        contact = find_contact(ball_pts, batter) if batter else {'reached': False}
    else:
        contact = {'reached': None}
    sc = lambda b: [round(v * scale, 1) for v in b]  # noqa: E731
    # Footwork and bat swing around the moment of contact (or the ball's
    # arrival at the batter when no contact was confirmed).
    track = batter_track(people, batter, cluster=(pick.get('chosen') or {}).get('cluster')) if batter else []
    centre_t = contact.get('t')
    if ball_pts and centre_t is None and batter:
        zone = _expand(batter)
        inside = [p['t'] for p in ball_pts if _inside(p, zone)]
        # A track that STARTS at the batter is the shot leaving the bat: the hit
        # came before the first point, so the ball cannot time the swing.
        centre_t = inside[0] if inside and inside[0] > ball_pts[0]['t'] + 1e-6 else None
    if missed or (ball_read and ball_pts and batter and centre_t is None):
        # Played and missed: the swing is the batter's biggest movement around
        # the time the ball went past, not the first frame the ball crossed him.
        past = ball_read.get('bounceT') or ball_pts[-1]['t']
        centre_t = peak_motion_time(stab, times, batter, past - 0.2, past + 0.35) or centre_t
    swing_centre = 'contact' if contact.get('t') is not None else 'ball' if centre_t is not None else None
    if ball_pts and centre_t is None and batter and len(ball_pts) >= 6:
        # The ball never entered the batter's zone. It is either the shot
        # leaving the bat (swing BEFORE the track) or a delivery lost just
        # before it reached him (swing AFTER it: IMG_3235, filmed from behind
        # the bowler, the track ends 0.1 s before the swing). Geometry alone
        # cannot tell them apart there, so search both sides for the batter's
        # biggest movement and let the footage decide.
        t0, t1 = ball_pts[0]['t'], ball_pts[-1]['t']
        bw = max(1.0, batter[2] - batter[0])
        steps = sorted(math.hypot(b_['u'] - a_['u'], b_['v'] - a_['v']) / max(1e-3, b_['t'] - a_['t'])
                       for a_, b_ in zip(ball_pts, ball_pts[1:]))
        sizes = [float(p.get('d') or 0) for p in ball_pts if p.get('d')]
        # A delivery seen along the line of sight crawls across the image
        # (IMG_3235: 2.5 batter widths a second) and does not grow; a shot off
        # the bat crosses it (IMG_3205: 13 widths a second) or, hit back at
        # the camera, grows.
        crawls = steps[len(steps) // 2] < 5.0 * bw
        grows = len(sizes) >= 4 and sizes[-1] > 1.5 * sizes[0]
        before = peak_motion_time(stab, times, batter, t0 - 0.6, t0, with_energy=True)
        after = peak_motion_time(stab, times, batter, t1 - 0.1, t1 + 0.5, with_energy=True)
        late = after is not None and after[0] >= t0 + 0.75 * (t1 - t0)
        if crawls and not grows and late and (not before or after[1] > 1.25 * before[1]):
            centre_t, swing_centre = after[0], 'after-track'
    if centre_t is None and batter:
        # The ball was not seen reaching the batter (a track that starts with
        # the shot, or no ball at all): the swing is the batter's biggest
        # movement. With a ball, look just before it; without, search the window.
        if ball_pts:
            m0, m1 = ball_pts[0]['t'] - 0.6, ball_pts[0]['t']
        else:
            m0, m1 = times[idx[0]], times[idx[-1]]
        centre_t = peak_motion_time(stab, times, batter, m0, m1)
        swing_centre = 'motion' if centre_t is not None else None
    unreliable = (not bool(batter)) or (not pick.get('reliable', True)) or kind == 'motion'
    known = {
        'batter': sc(batter) if batter else None,
        'batterUnreliable': unreliable,
        'contact': None,
        'batterTrack': [{'t': b['t'], 'box': sc(b['box'])} for b in track],
        'swingT': centre_t,
    }
    if 't' in contact:
        known['contact'] = {'t': contact['t'], 'u': round(contact['u'] * scale, 1), 'v': round(contact['v'] * scale, 1),
                            'turnDeg': contact['turnDeg'], 'speedGain': contact['speedGain'],
                            'kind': contact.get('kind', 'sharp')}
    beside = on_batter(known) if on_batter is not None and batter and kind != 'motion' else None
    swing, stills = [], {}
    if hires is not None and kind == 'yolo' and batter and centre_t is not None and _pose_model() is not None:
        by_motion = swing_centre == 'motion'
        try:
            swing = closeup_swing(times, batter, hires, centre_t, 0.7 if by_motion else 0.45, 0.25 if by_motion else 0.45,
                                  (contact['t'], contact['u'], contact['v']) if 't' in contact else None, beside, ball_pts, stills)
        except Exception:  # noqa: BLE001 - fall back to the working frames
            swing = []
    if not swing and kind == 'yolo' and batter and centre_t is not None:
        # Bat boxes from close-ups of the batter, every frame of the swing window.
        pre = 0.7 if swing_centre == 'motion' else 0.4
        post = 0.25 if swing_centre == 'motion' else 0.4
        bats_by_time, tried = [], 0
        for i, t in enumerate(times):
            if not centre_t - pre <= t <= centre_t + post:
                continue
            if tried >= 10 and not bats_by_time:
                break                       # this bat is invisible to the model: do not pay for every frame
            tried += 1
            b = detect_bat_near(colors[i], batter)
            if b:
                bats_by_time.append((t, b))
    try:
        swing = swing or swing_track(colors, times, batter, centre_t, ball_pts, bats_by_time=bats_by_time, stab=stab,
                            window=0.25 if swing_centre == 'motion' else 0.4,
                            before=0.7 if swing_centre == 'motion' else None,
                            use_pose=kind == 'yolo' and _pose_model() is not None) if batter else []
    except Exception:  # noqa: BLE001 - swing is extra; never lose the batter
        swing = []
    pick_debug = {
        'chosen': ({**pick['chosen'], 'box': sc(pick['chosen']['box']), 'medianBox': sc(pick['chosen']['medianBox'])}
                   if pick.get('chosen') else None),
        'candidates': [{**c, 'box': sc(c['box'])} for c in (pick.get('candidates') or [])],
        'rejected': [{**c, 'box': sc(c['box'])} for c in (pick.get('rejected') or [])],
        'cameraEnd': camera_end,
        'confidence': pick.get('confidence'),
        'margin': pick.get('margin'),
        'reliable': pick.get('reliable'),
    }
    if pick_debug['chosen']:
        # The chosen box must be the exact object in candidates (same values).
        chosen_box = pick_debug['chosen']['box']
        for c in pick_debug['candidates']:
            if c['box'] == chosen_box:
                c['chosen'] = True
                break
        else:
            pick_debug['candidates'].insert(0, {**pick_debug['chosen'], 'chosen': True})
    if ball_pts:
        ball_reached = bool(contact.get('reached'))
    else:
        ball_reached = None
    out = {
        'detector': kind,
        'framesChecked': len(sample_idx),
        'peopleSeen': max((len(b) for _, b in people), default=0),
        'batter': known['batter'],
        'batterPick': pick_debug,
        'batterConfidence': pick.get('confidence'),
        'batterUnreliable': unreliable,
        'contact': known['contact'],
        'ballReachedBatter': ball_reached,
        'missed': missed,
        'batterTrack': known['batterTrack'],
        'swingCentre': swing_centre,
        'swingT': centre_t,
        'hand': batting_hand(swing, batter, centre_t, camera_end) if batter else None,
        'swing': [{'t': p['t'], 'u': round(p['u'] * scale, 1), 'v': round(p['v'] * scale, 1), 'src': p['src'],
                   **({'hands': [round(p['hands'][0] * scale, 1), round(p['hands'][1] * scale, 1)]} if 'hands' in p else {}),
                   **({'reach': p['reach']} if p.get('reach') else {}),
                   **({'bat': p['bat'], 'joints': [j and [round(j[0] * scale), round(j[1] * scale)] for j in p['joints']]}
                      if p.get('joints') else {})}
                  for p in swing],
        'stills': {'box': sc(stills['box']), 'frames': [{**f, 't': round(f['t'], 4)} for f in stills['frames']]} if swing and stills else None,
    }
    return out

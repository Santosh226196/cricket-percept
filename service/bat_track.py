"""Follow the bat through the swing from bat boxes found frame by frame.

A box alone is not a bat: stumps and net cords look like one. Here a box must be
within a bat's reach of the hands, must not stand still for the whole swing, and
must join the others in a swing no faster than a bat can turn. At a measured
contact the bat runs from the hands about to the ball; where the bat itself is
seen in that frame, its own line is taken.

Nothing is guessed across a longer gap. The bat then points at the camera, or is
behind the batter, and a turn made up from the frames around it is wrong as often
as right: it once swung through the batter's body while the real bat was still
behind the shoulder.
"""
import math

import cv2
import numpy as np

PERSON_M = 1.7
MAX_TURN = 38.0             # rad/s; the fastest swings turn the bat about this quickly
BRIDGE_S = 0.052            # one or two frames missed between two sightings ...
BRIDGE_TURN = math.radians(40)          # ... that hardly differ: the bat is in between
MIN_SEEN = 4
MAX_ALONE = math.radians(60)
APART_S = 0.1               # a thing seen in one place at times this far apart ...
OFF_HANDS_M = 0.12          # ... and this far from the hands is a stump or a net cord, not a bat
LEGS = ((11, 13), (13, 15), (12, 14), (14, 16))     # COCO joint pairs


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    return w * h / max(1e-6, area(a) + area(b) - w * h)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _gap(b, hand):
    """Distance from the hands to a box, 0 when they are in it."""
    return math.hypot(max(b[0] - hand[0], 0, hand[0] - b[2]), max(b[1] - hand[1], 0, hand[1] - b[3]))


def _standing(times, hands, boxes, m):
    """Boxes of things that stay where they are while the hands do not: stumps, net cords, poles."""
    off = [(i, b) for i, bs in enumerate(boxes) for b in bs if hands[i] is not None and _gap(b, hands[i]) > OFF_HANDS_M * m]
    need = max(3, len(times) // 10)
    if not off:
        return []
    frame, box = np.array([i for i, _ in off]), np.array([b[:4] for _, b in off], float)
    at = np.array(times, float)[frame]
    size = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    starts = np.flatnonzero(np.r_[True, frame[1:] != frame[:-1]])          # the boxes of one frame count once
    out = []
    for n, (_, b) in enumerate(off):
        w = np.minimum(box[:, 2], b[2]) - np.maximum(box[:, 0], b[0])
        h = np.minimum(box[:, 3], b[3]) - np.maximum(box[:, 1], b[1])
        both = np.maximum(w, 0) * np.maximum(h, 0)
        same = (both > 0.5 * np.maximum(1e-6, size[n] + size - both)) & (np.abs(at - at[n]) >= APART_S)
        if np.logical_or.reduceat(same, starts).sum() >= need:
            out.append(b)
    return out


def _is_standing(b, standing, m):
    area = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    for o in standing:
        if _iou(b, o) > 0.5:
            return True
        # Part of a stump, the rest behind the batter's leg.
        w = min(b[2], o[2] + 0.04 * m) - max(b[0], o[0] - 0.04 * m)
        h = min(b[3], o[3] + 0.04 * m) - max(b[1], o[1] - 0.04 * m)
        if w > 0 and h > 0 and w * h > 0.85 * area and b[2] - b[0] < 0.3 * m:
            return True
    return False


def _on_leg(b, joints, m):
    """A weak box whose middle lies on a trouser leg."""
    if not joints or b[4] >= 0.35:
        return False
    x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    for p, q in LEGS:
        if not joints[p] or not joints[q]:
            continue
        (ax, ay), (bx, by) = joints[p][:2], joints[q][:2]
        dx, dy = bx - ax, by - ay
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / max(1e-6, dx * dx + dy * dy)))
        if math.hypot(x - ax - t * dx, y - ay - t * dy) < 0.13 * m:
            return True
    return False


METRE_PX = 80               # size the pictures are compared at


def shrink(picture, metre, want=METRE_PX):
    """(small copy, its scale) of a close-up in which a metre is `metre` pixels, now at most `want`."""
    k = min(1.0, want / max(1.0, metre))
    return (cv2.resize(picture, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else picture.copy()), k


class Moving:
    """Which parts of the close-ups differ from what is usually there.

    A bat being swung covers the background only for a moment; stumps, nets and a
    waiting keeper are the background. shots: (small picture, x, y, scale), a point p
    of the working frame being at (p - (x, y)) * scale. With a moving camera
    everything differs, and then nothing is turned down.
    """

    def __init__(self, shots):
        self.shots, self.masks = shots, []
        if len(shots) >= 12 and len({s[0].shape for s in shots}) == 1:
            pics = np.stack([cv2.GaussianBlur(s[0], (3, 3), 0) for s in shots])
            usual = np.median(pics[::max(1, len(pics) // 30)], axis=0)
            self.masks = [np.abs(p.astype(np.float32) - usual).max(axis=2) > 24 for p in pics]

    def share(self, i, hands, angle, start, end, aside=0.0):
        """Part of a line from the hands, between two distances, that moved; None when not known."""
        if not self.masks or end <= start:
            return None
        _, x, y, k = self.shots[i]
        d = np.linspace(start, end, max(4, int((end - start) * k)))
        u = ((hands[0] - x + np.cos(angle) * d - np.sin(angle) * aside) * k).round().astype(int)
        v = ((hands[1] - y + np.sin(angle) * d + np.cos(angle) * aside) * k).round().astype(int)
        mask = self.masks[i]
        ok = (u >= 0) & (v >= 0) & (u < mask.shape[1]) & (v < mask.shape[0])
        return float(mask[v[ok], u[ok]].mean()) if ok.sum() >= 4 else None


def _is_ball(b, at, m):
    """A small box round the ball: blurred off the bat, it looks like a short stick."""
    return bool(at) and max(b[2] - b[0], b[3] - b[1]) < 0.45 * m and math.hypot((b[0] + b[2]) / 2 - at[0], (b[1] + b[3]) / 2 - at[1]) < 0.15 * m


def _on_the_bat(moving, i, hands, angle, b, m):
    """(angle, nothing there): the direction within the box where most of the line moved."""
    best = None
    far = max(math.hypot(x - hands[0], y - hands[1]) for x in (b[0], b[2]) for y in (b[1], b[3]))
    for off in (0, -5, 5, -10, 10, -15, 15, -20, 20):
        a = angle + math.radians(off)
        end = reach(hands, a, b)
        if not end or end < 0.15 * m or (off and end < 0.75 * far):        # out through the side of the box: an arm, not the bat
            continue
        start = max(0.08 * m, _gap(b, hands))
        got = [moving.share(i, hands, a, start, end, w * m) for w in (-0.03, 0.0, 0.03)]
        if None in got:
            return angle, False
        # Longer is better too: the bat reaches the far corner of its box.
        score = sum(got) / 3 + 0.25 * end / m - 0.004 * abs(off)
        if best is None or score > best[0]:
            best = (score, a, sum(got) / 3)
    return (angle, False) if best is None else (best[1], best[2] < 0.6 - 0.8 * min(0.5, b[4]))       # a dark bat on a dark hedge hardly differs: then the box itself must be sure


def follow_bat(times, hands, boxes, tall_px, contact=None, joints=None, ball=None, moving=None):
    """[(angle, how, reach)] per frame, or None for frames where the bat was not seen.

    times: seconds; hands: (u, v) per frame or None; boxes: per frame a list of
    [x1, y1, x2, y2, score]; tall_px: the batter's height; contact: (t, u, v) of
    a measured hit; joints: per frame the 17 body points, if known;
    ball: (u, v) of the ball per frame, if known; moving: Moving of the same frames. angle is in the image (0 right, +90 degrees down); how is
    'seen', 'contact' or 'between'; reach is how far from the hands the bat is seen
    to end, in pixels, or None. Returns [] when the bat was not followed.
    """
    n = len(times)
    if n < 4 or not tall_px:
        return []
    m = tall_px / PERSON_M
    standing = _standing(times, hands, boxes, m)

    nodes = []                                                  # (frame, angle, weight, how, reach)
    hit = None
    if contact is not None:
        hit = min(range(n), key=lambda i: abs(times[i] - contact[0]))
        if hands[hit] is None or abs(times[hit] - contact[0]) > 0.03:
            hit = None
        elif math.hypot(contact[1] - hands[hit][0], contact[2] - hands[hit][1]) < 0.12 * m:
            hit = None                                          # off the gloves: no direction in it
    for i in range(n):
        if hands[i] is None:
            continue
        hu, hv = hands[i]
        toward = math.atan2(contact[2] - hv, contact[1] - hu) if i == hit else None
        far_end = None
        for b in boxes[i]:
            du, dv = (b[0] + b[2]) / 2 - hu, (b[1] + b[3]) / 2 - hv
            away = [math.hypot(x - hu, y - hv) for x in (b[0], b[2]) for y in (b[1], b[3])]
            if not 0.12 * m <= math.hypot(du, dv) <= 0.9 * m or max(away) > 1.25 * m or _is_standing(b, standing, m) or _is_ball(b, ball[i] if ball else None, m) or _on_leg(b, joints[i] if joints else None, m):
                continue
            angle = math.atan2(dv, du)
            end = reach(hands[i], angle, b)
            if i == hit:
                # The ball can meet the bat's edge, so where the bat itself is seen its own line counts.
                if abs(_wrap(angle - toward)) < 0.35 and end and (far_end is None or b[4] > far_end[0]):
                    traced, still = _on_the_bat(moving, i, hands[i], angle, b, m) if moving else (angle, True)
                    known = not still and abs(_wrap(traced - toward)) < 0.35
                    far_end = (b[4], (reach(hands[i], traced, b) or end) if known else end, traced if known else toward)
                continue
            # A bat runs from corner to corner of its box, with the hands at one of them. A box with
            # the hands well inside holds a head or a shoulder too, and its middle is not on the bat.
            if moving and end:
                angle, still = _on_the_bat(moving, i, hands[i], angle, b, m)
                if still:
                    continue
                end = reach(hands[i], angle, b) or end
            loose = min(away) / max(1e-6, math.hypot(b[2] - b[0], b[3] - b[1])) if _gap(b, hands[i]) == 0 else 0.0
            nodes.append((i, angle, 0.25 + float(b[4]) - 0.6 * loose, 'seen', end))
        if i == hit:
            nodes.append((i, far_end[2] if far_end else toward, 3.0, 'contact', far_end[1] if far_end else None))
    if sum(1 for q in nodes if q[3] == 'seen') < MIN_SEEN:
        return []

    # The best chain of sightings a real swing could make.
    best = [q[2] for q in nodes]
    prev = [None] * len(nodes)
    for j, q in enumerate(nodes):
        for i in range(j):
            p = nodes[i]
            dt = times[q[0]] - times[p[0]]
            if dt <= 0:
                continue
            turn = abs(_wrap(q[1] - p[1]))
            if turn > MAX_TURN * dt + 0.25:
                continue
            total = best[i] + q[2] - 0.12 * turn
            if total > best[j]:
                best[j], prev[j] = total, i
    j = int(np.argmax(best))
    chain = []
    while j is not None:
        chain.append(nodes[j])
        j = prev[j]
    chain.reverse()
    if sum(1 for q in chain if q[3] == 'seen') < MIN_SEEN:
        return []
    # One box on its own, with nothing like it just before or after, is as likely a trouser leg.
    alike = lambda p, q: abs(times[p[0]] - times[q[0]]) <= 0.055 and abs(_wrap(p[1] - q[1])) <= MAX_ALONE  # noqa: E731
    chain = [q for q in chain if q[3] == 'contact' or any(p is not q and alike(p, q) for p in chain)]
    out = [None] * n
    for i, a, _w, how, end in chain:
        out[i] = (a, how, end)
    for p, q in zip(chain, chain[1:]):
        gap, d = times[q[0]] - times[p[0]], _wrap(q[1] - p[1])
        if gap > BRIDGE_S or abs(d) > BRIDGE_TURN:
            continue
        for i in range(p[0] + 1, q[0]):
            k = (times[i] - times[p[0]]) / gap
            out[i] = (p[1] + d * k, 'between', p[4] + (q[4] - p[4]) * k if p[4] and q[4] else None)
    return out


def reach(hands, angle, b):
    """How far from the hands a line in this direction leaves the box, in pixels, or None when it misses it.
    A bat pointing at the camera looks short, so this is where its end is seen."""
    lo, hi = 0.0, math.inf
    for p, d, a, z in ((hands[0], math.cos(angle), b[0], b[2]), (hands[1], math.sin(angle), b[1], b[3])):
        if abs(d) < 1e-6:
            if not a <= p <= z:
                return None
            continue
        near, far = sorted(((a - p) / d, (z - p) / d))
        lo, hi = max(lo, near), min(hi, far)
    return hi if lo < hi < math.inf else None

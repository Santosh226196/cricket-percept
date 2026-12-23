"""Follow the bat through the swing from bat boxes found frame by frame.

A box alone is not a bat: stumps and net cords look like one. Here a box must be
within a bat's reach of the hands, must not stand still for the whole swing, and
must join the others in a swing no faster than a bat can turn. At a measured
contact the bat is known without any box: it runs from the hands to the ball.
"""
import math

import numpy as np

PERSON_M = 1.7
MAX_TURN = 38.0             # rad/s; the fastest swings turn the bat about this quickly
BRIDGE_S = 0.35             # a gap this short between two sightings is a bat hidden or blurred
MIN_SEEN = 4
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


def _between(a, b):
    """Signed turn from a to b. A wide swing goes through the bottom (+90 degrees), as bats do."""
    d = _wrap(b - a)
    if abs(d) < math.radians(120):
        return d
    other = d - math.copysign(2 * math.pi, d)
    low = lambda turn: abs(_wrap(a + turn / 2 - math.pi / 2))  # noqa: E731
    return d if low(d) <= low(other) else other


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


def follow_bat(times, hands, boxes, tall_px, contact=None, joints=None):
    """[(angle, how)] per frame, or None for frames where the bat is unknown.

    times: seconds; hands: (u, v) per frame or None; boxes: per frame a list of
    [x1, y1, x2, y2, score]; tall_px: the batter's height; contact: (t, u, v) of
    a measured hit; joints: per frame the 17 body points, if known. angle is in the image (0 right, +90 degrees down); how is
    'seen', 'contact' or 'between'. Returns [] when the bat was not followed.
    """
    n = len(times)
    if n < 4 or not tall_px:
        return []
    m = tall_px / PERSON_M
    third = max(1, n // 3)
    early = [b for bs in boxes[:third] for b in bs]
    late = [b for bs in boxes[-third:] for b in bs]
    still = lambda b: any(_iou(b, o) > 0.6 for o in early) and any(_iou(b, o) > 0.6 for o in late)  # noqa: E731

    nodes = []                                                  # (frame, angle, weight, how)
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
        if i == hit:
            nodes.append((i, math.atan2(contact[2] - hv, contact[1] - hu), 3.0, 'contact'))
            continue
        for b in boxes[i]:
            du, dv = (b[0] + b[2]) / 2 - hu, (b[1] + b[3]) / 2 - hv
            far = max(math.hypot(x - hu, y - hv) for x in (b[0], b[2]) for y in (b[1], b[3]))
            if not 0.12 * m <= math.hypot(du, dv) <= 0.9 * m or far > 1.25 * m or still(b) or _on_leg(b, joints[i] if joints else None, m):
                continue
            nodes.append((i, math.atan2(dv, du), 0.25 + float(b[4]), 'seen'))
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
    out = [None] * n
    for i, a, _w, how in chain:
        out[i] = (a, how)
    for p, q in zip(chain, chain[1:]):
        gap = times[q[0]] - times[p[0]]
        if gap > BRIDGE_S:
            continue
        d = _between(p[1], q[1])
        for i in range(p[0] + 1, q[0]):
            out[i] = (p[1] + d * (times[i] - times[p[0]]) / gap, 'between')
    return out

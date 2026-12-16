"""Batter first: find the shot where it must start — at the bat.

The general tracker looks at the whole picture shrunk to 640 px wide. A ball
filmed from behind the bowler is ~10 px there at full size, ~3 px shrunk, and
gets lost among caps, skin and kit. This pass works the other way round:

  1. look for the ball at FULL resolution, by its colour (deep red leather or
     fluorescent tennis ball) and only where it moved;
  2. find the DELIVERY: a track that runs in and stops (it reached the batter);
     where it stops is the batter, when it stops is (about) the hit;
  3. find the SHOT: a fast track that starts just after that, near that point,
     and moves away from it (the ball coming off the bat);
  4. the contact is where the two meet.

A shot that does not start at the batter is never accepted, so a speck on a
fielder's shirt cannot become a "cover drive". White balls have no colour to
use and are left to the general tracker.
"""
import math

import cv2
import numpy as np

from track import build_tracks

MAX_WIDTH = 1920          # 4K is shrunk to this; 1080p and below are used as is
MAX_SECONDS = 20.0
# Image speeds at 1920 px wide, per second (so any frame rate works). A delivery
# from behind either end crosses a few hundred pixels in half a second; a hit
# ball is faster still. A ball held by the bowler, a cap, a walking fielder
# move far slower.
# Measured on real club footage: a delivery ~1100 px/s over ~20% of the
# picture, a pull ~6700 px/s over ~40%. Specks on kit, logos seen while the
# camera pans and the ball swinging in the bowler's hand stay well under.
DELIVERY_PX_S = 800.0
SHOT_PX_S = 2500.0
MIN_SPAN = 0.15           # of the picture width, for the delivery and for the shot
MIN_DELIVERY_PTS = 6      # a delivery seen properly, not a flicker
MIN_SHOT_PTS = 3          # two points are any two specks in a line
MAX_BLOBS = 40
SHOT_SPEEDUP = 1.5        # off the bat the ball moves faster in the picture than it came in
MIN_TURN_DEG = 35.0       # ...and in a new direction (a leave just carries on to the keeper)            # more ball-coloured movers than this: the colour is useless here

# OpenCV HSV (H 0-180). Strict on purpose: a red leather ball is a deep,
# saturated crimson (S ~150-250); skin, caps and kit are much paler.
KINDS = {
    'red': {'hue': ((0, 6), (170, 180)), 's': 160, 'v': 80},
    # Fluorescent: far brighter and more saturated than sunlit grass, which
    # shares the hue. Still, a pass that drowns in blobs is given up (below).
    'tennis': {'hue': ((26, 42),), 's': 150, 'v': 200},
    # Green ball: grass hue, so only a strongly saturated, bright green that
    # moved counts; a pass that drowns in blobs is given up as for tennis.
    'green': {'hue': ((50, 85),), 's': 150, 'v': 110},
}


FULL_BUDGET = 1.5e9       # bytes of frames this pass may hold (4K 60 fps for 20 s would be ~24 GB)


def read_full(path, max_width=MAX_WIDTH, max_seconds=MAX_SECONDS, window=None, budget=FULL_BUDGET):
    """Frames at up to 1080p (short side), from `window` = (t0, t1) seconds
    when given. A long clip keeps every 2nd, 3rd... frame to stay in `budget`."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    if not (5 <= fps <= 1000):
        fps = 30.0
    w0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0
    h0 = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    t0, t1 = (max(0.0, window[0]), window[1]) if window else (0.0, max_seconds)
    t1 = min(t1, max_seconds, count / fps if count else max_seconds)
    k0 = int(t0 * fps)
    if k0 > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, k0)
    # Short side at most 1080 (portrait 4K -> 1080 x 1920), width at most max_width.
    s = min(1.0, max_width / w0 if w0 else 1.0, 1080.0 / min(w0, h0) if w0 and h0 else 1.0)
    per = max(1.0, w0 * h0 * s * s * 3)
    n = max(1, int((t1 - t0) * fps) + 1)
    stride = max(1, -(-int(n * per) // int(budget)))
    frames, times, k, src = [], [], 0, None
    while (k0 + k) / fps <= t1:
        if k % stride:
            if not cap.grab():
                break
            k += 1
            continue
        ok, f = cap.read()
        if not ok:
            break
        if src is None:
            src = f.shape[1]          # decoded width: the phone's rotation already applied
        if s < 1.0:
            # Exact size from the frame itself (the reported size ignores rotation).
            ss = min(max_width / f.shape[1], 1080.0 / min(f.shape[:2]), 1.0)
            f = cv2.resize(f, (int(round(f.shape[1] * ss)), int(round(f.shape[0] * ss))), interpolation=cv2.INTER_AREA)
        frames.append(f)
        times.append((k0 + k) / fps)
        k += 1
    cap.release()
    if len(frames) < 5:
        return None
    return {'frames': frames, 'times': times, 'fps': fps / stride, 'srcWidth': src}


def colour_blobs(prev_g, cur, cur_g, next_g, kind):
    """Ball-coloured, ball-shaped blobs that moved since the frames either side."""
    spec = KINDS[kind]
    h, w = cur.shape[:2]
    hsv = cv2.cvtColor(cur, cv2.COLOR_BGR2HSV)
    hue = np.zeros((h, w), bool)
    for lo, hi in spec['hue']:
        hue |= (hsv[..., 0] >= lo) & (hsv[..., 0] <= hi)
    m = (hue & (hsv[..., 1] >= spec['s']) & (hsv[..., 2] >= spec['v'])).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    ii = cv2.integral(m)                 # colour pixel counts in any box, for the isolation test
    k = (w / 1920.0) ** 2
    a_min, a_max = max(5, 8 * k), 1200 * k
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = [int(v) for v in st[i]]
        if not (a_min <= area <= a_max):
            continue
        if max(bw, bh) / max(1, min(bw, bh)) > 4 or area / float(bw * bh) < 0.35:
            continue                     # not round enough (an arm, a stripe, a logo)
        # A ball is an isolated dot: a piece of a shirt, a cap or a logo has
        # more of the same colour right around it.
        r = max(bw, bh)
        x0, y0, x1, y1 = max(0, x - r), max(0, y - r), min(w, x + bw + r), min(h, y + bh + r)
        ring = int(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]) - area
        ring_px = (x1 - x0) * (y1 - y0) - bw * bh
        if ring_px > 0 and ring / ring_px > 0.08:
            continue
        sl = (slice(y, y + bh), slice(x, x + bw))
        c = cur_g[sl].astype(np.int16)
        moved = min(np.abs(c - prev_g[sl]).mean(), np.abs(c - next_g[sl]).mean())
        if moved < 12:
            continue                     # a cap or a sign: the right colour, but still
        out.append({'u': float(cen[i][0]), 'v': float(cen[i][1]), 'd': float(min(bw, bh)), 'area': area})
    return out


def _speed(tr):
    steps = [math.hypot(b['u'] - a['u'], b['v'] - a['v']) / max(1, b['i'] - a['i']) for a, b in zip(tr, tr[1:])]
    return float(np.median(steps)) if steps else 0.0


def _smooth(tr, w):
    """A ball moves smoothly: a quadratic fits its pixel path to a few pixels."""
    if len(tr) < 4:
        return True
    ts = np.array([p['i'] for p in tr], float)
    rms = 0.0
    for key in ('u', 'v'):
        vals = np.array([p[key] for p in tr])
        rms += float(np.mean((vals - np.polyval(np.polyfit(ts, vals, 2), ts)) ** 2))
    return math.sqrt(rms) <= max(4.0, 0.006 * w, 0.25 * _speed(tr))


def _straight(tr):
    net = math.hypot(tr[-1]['u'] - tr[0]['u'], tr[-1]['v'] - tr[0]['v'])
    path = sum(math.hypot(b['u'] - a['u'], b['v'] - a['v']) for a, b in zip(tr, tr[1:]))
    return path > 0 and net / path >= 0.7


def _span(tr):
    us, vs = [p['u'] for p in tr], [p['v'] for p in tr]
    return math.hypot(max(us) - min(us), max(vs) - min(vs))


def _bounce(tr):
    """The pitch bounce: the lowest point in the picture, with the ball seen
    coming down to it and going up from it (two points either side)."""
    k = max(range(len(tr)), key=lambda i: tr[i]['v'])
    return 2 <= k <= len(tr) - 3


def _end_velocity(tr, n=3):
    a, b = tr[-min(n, len(tr))], tr[-1]
    di = max(1, b['i'] - a['i'])
    return (b['u'] - a['u']) / di, (b['v'] - a['v']) / di


def deliveries(tracks, w, fps):
    """Tracks that look like the ball travelling to the batter: a bounce splits
    one delivery into two tracks, so a track that picks up right where another
    ended (within 2 frames, within its own reach) is joined to it."""
    min_speed = DELIVERY_PX_S * w / 1920 / fps
    good = [t for t in tracks if len(t) >= 3 and _speed(t) >= min_speed and _straight(t) and _smooth(t, w)]
    good.sort(key=lambda t: t[0]['i'])
    out = []
    for t in good:
        joined = False
        for d in out:
            a, b = d[-1], t[0]
            gap = b['i'] - a['i']
            reach = max(_speed(d), _speed(t)) * (gap + 1) * 1.5
            if 0 < gap <= 2 and math.hypot(b['u'] - a['u'], b['v'] - a['v']) <= reach:
                d.extend(t)
                joined = True
                break
        if not joined:
            out.append(list(t))
    return [d for d in out if len(d) >= MIN_DELIVERY_PTS and _bounce(d) and _span(d) >= MIN_SPAN * w]


def shot_after(delivery, tracks, fps, w):
    """The fast track that leaves the end of the delivery: the ball off the bat."""
    end = delivery[-1]
    evx, evy = _end_velocity(delivery)
    end_speed = math.hypot(evx, evy)
    best = None
    for t in tracks:
        if t is delivery or t[0]['i'] <= end['i'] or (t[0]['i'] - end['i']) / fps > 0.35:
            continue
        if len(t) < MIN_SHOT_PTS or not _smooth(t, w) or _span(t) < MIN_SPAN * w:
            continue
        sp = _speed(t)
        if sp < max(SHOT_PX_S * w / 1920 / fps, SHOT_SPEEDUP * end_speed):
            continue                     # a hit ball is fast; slow movers are kit
        gap = t[0]['i'] - end['i']
        d0 = math.hypot(t[0]['u'] - end['u'], t[0]['v'] - end['v'])
        reach = sp * (gap + 1) * 1.5 + 0.03 * w
        if d0 > reach:
            continue                     # did not start at the bat
        # Moving away from the bat, not past it or back toward it.
        vx, vy = t[-1]['u'] - t[0]['u'], t[-1]['v'] - t[0]['v']
        ox, oy = t[0]['u'] - end['u'], t[0]['v'] - end['v']
        if d0 > 0.02 * w and vx * ox + vy * oy <= 0:
            continue
        nv = math.hypot(vx, vy)
        if end_speed > 1e-6 and nv > 1e-6:
            cos = max(-1.0, min(1.0, (vx * evx + vy * evy) / (nv * end_speed)))
            if math.degrees(math.acos(cos)) < MIN_TURN_DEG:
                continue                 # same line as the delivery: not off the bat
        score = len(t) * (1 - 0.5 * d0 / reach)
        if best is None or score > best[0]:
            best = (score, t)
    return best[1] if best else None


def _contact(delivery, shot):
    """Where and when the delivery (carried forward) meets the shot (carried back)."""
    a1, a2 = delivery[-2], delivery[-1]
    b1, b2 = shot[0], shot[1] if len(shot) > 1 else shot[0]
    da = max(1, a2['i'] - a1['i'])
    db = max(1, b2['i'] - b1['i'])
    va = ((a2['u'] - a1['u']) / da, (a2['v'] - a1['v']) / da)
    vb = ((b2['u'] - b1['u']) / db, (b2['v'] - b1['v']) / db)
    best = None
    steps = max(1, (b1['i'] - a2['i']) * 4)
    for k in range(steps + 1):
        i = a2['i'] + (b1['i'] - a2['i']) * k / steps
        pa = (a2['u'] + va[0] * (i - a2['i']), a2['v'] + va[1] * (i - a2['i']))
        pb = (b1['u'] + vb[0] * (i - b1['i']), b1['v'] + vb[1] * (i - b1['i']))
        d = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
        if best is None or d < best[0]:
            best = (d, i, ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2))
    return best[1], best[2]


def find_shot(path, kinds=('red', 'tennis', 'green'), window=None):
    """Delivery + shot from the batter outward, or None.

    Returns points in the clip's own pixels: {'points', 'contact', 'colour',
    'deliveryN', 'shotN'}; `points` is the delivery then the shot.
    """
    clip = read_full(path, window=window)
    if clip is None:
        return None
    frames, times, fps = clip['frames'], clip['times'], clip['fps']
    w = frames[0].shape[1]
    scale = (clip.get('srcWidth') or w) / float(w)
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    found = None
    h = frames[0].shape[0]
    for kind in kinds:
        cands = [[]]
        for i in range(1, len(frames) - 1):
            c = colour_blobs(grays[i - 1], frames[i], grays[i], grays[i + 1], kind)
            cands.append(c if len(c) <= MAX_BLOBS else [])
            if i >= 20 and sum(len(x) for x in cands[-20:]) > 20 * MAX_BLOBS * 0.5:
                cands = None                 # this colour is everywhere (grass, kit): give up on it
                break
        if cands is None:
            continue
        cands.append([])
        if sum(len(c) for c in cands) < 6:
            continue
        tracks = build_tracks(cands, times, w, max_gap=3, min_points=2, single_gap=2)
        for full in sorted(deliveries(tracks, w, fps), key=len, reverse=True):
            # At the bat the ball is near gloves, pads and the bat: a stray
            # blob can stick to the end of the delivery. Try without it.
            d = s = None
            for cut in (0, 1, 2):
                d = full[:len(full) - cut]
                if len(d) < MIN_DELIVERY_PTS or not _bounce(d):
                    break
                s = shot_after(d, tracks, fps, w)
                if s is not None:
                    break
            if s is None:
                continue
            ci, (cu, cv) = _contact(d, s)
            if not (0 <= cu < w and 0 <= cv < h):
                continue                     # the two lines meet off the picture: not one ball
            if found is None or len(d) + 2 * len(s) > found['score']:
                found = {'score': len(d) + 2 * len(s), 'delivery': d, 'shot': s, 'kind': kind,
                         'contact': {'t': round(times[0] + ci / fps, 4), 'u': cu, 'v': cv}}
        if found:
            break
    if found is None:
        return None
    pts = [{'t': round(p['t'], 4), 'u': round(p['u'] * scale, 1), 'v': round(p['v'] * scale, 1),
            'd': round(p['d'] * scale, 1)} for p in found['delivery'] + found['shot']]
    c = found['contact']
    return {
        'points': pts,
        'contact': {'t': c['t'], 'u': round(c['u'] * scale, 1), 'v': round(c['v'] * scale, 1)},
        'colour': found['kind'],
        'deliveryN': len(found['delivery']),
        'shotN': len(found['shot']),
    }

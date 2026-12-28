"""Follow a yellow-green or red ball through a clip by colour and movement.

The working frames are 640 px wide. In a 4K phone clip that leaves a ball at the
batter's end 2-3 px across, so the ball model and the 640 px colour pass both
lost it there. The colour itself survives: phone video stores colour at half
resolution, so the same search on 1080 px frames sees the ball in nearly every
frame, from the hand to the bat and off it.

Three steps, none of which invents a position:
  1. ColourSeeker   ball-coloured blobs that moved, frame by frame,
  2. ball_paths     link blobs, then join the pieces of one ball's path that a
                    bounce, the bat or a hidden frame split,
  3. path_events    read bounces and bat contact from the path.

A yellow-green ball is looked for first, then a red or pink one, then a white
one. White has no colour of its own: it is found by what turned whiter for a
moment, and linked by how a bowled ball flies (white_ball.py).
"""
import math

import cv2
import numpy as np

from track import build_tracks

SEEK_LONG_SIDE = 1920        # chroma resolution of a 4K 4:2:0 clip
WHITE_LONG_SIDE = 1280       # brightness is stored at full resolution: this is enough for it
BALL_M = 0.067               # tennis ball diameter
CAMERA_M = 1.5               # phone height, hand-held or on a tripod
# Red sits at both ends of the hue circle. Skin and sand share its hue but are far
# paler, hence the higher saturation.
COLOURS = {
    'yellow': [((24, 70, 70), (52, 255, 255))],
    'red': [((0, 125, 55), (7, 255, 255)), ((165, 95, 55), (180, 255, 255))],
}
GAP = 3                      # compare with the frames this many steps away
DENSE = 0.03                 # share of the picture in the ball's colour
MIN_PATH_POINTS = 12
MIN_PATH_S = 0.2
# White, as shares of the whitest things in the picture: how much whiter than the
# same place just before and after, how white at least; and how much colour it may have.
WHITER, WHITE, TINT = 0.17, 0.45, 0.45


def seek_side(colour):
    return WHITE_LONG_SIDE if colour == 'white' else SEEK_LONG_SIDE


def _least_most(frame):
    b, g, r = cv2.split(frame)
    return cv2.min(cv2.min(b, g), r), cv2.max(cv2.max(b, g), r)


class ColourSeeker:
    """Feed frames in order; blobs for a frame are ready GAP frames later."""

    def __init__(self, scale, colour='yellow', rough=False):
        """rough: specks keep the size of their patch; enough to tell when a ball was bowled."""
        self.rough = rough
        self.scale = scale   # working px per frame px
        self.colour = colour
        self.ranges = COLOURS.get(colour)
        self.buf, self.n, self.out = {}, 0, []

    def add(self, frame):
        self.buf[self.n] = (frame, _least_most(frame) if self.colour == 'white' else cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
        self.n += 1
        if self.n > GAP:
            self._find(self.n - 1 - GAP)
        self.buf.pop(self.n - 2 - 2 * GAP, None)

    def finish(self):
        for k in range(len(self.out), self.n):
            self._find(k)
        self.buf.clear()
        return self.out

    def _find_white(self, k):
        """What is whiter here than in the same place both just before and just after."""
        frame, (least, most) = self.buf[k]
        level = max(90.0, float(np.percentile(least[::8, ::8], 99.5)))
        rise = None
        for side in (-1, 1):
            # One frame away the ball has often left the spot already; three away the bat may have come to it.
            near = [self.buf[k + side * g][1][0] for g in (1, GAP) if k + side * g in self.buf]
            if not near:
                continue
            more = cv2.subtract(least, near[0])
            for other in near[1:]:
                more = cv2.max(more, cv2.subtract(least, other))
            rise = more if rise is None else cv2.min(rise, more)
        blobs = []
        if rise is not None:
            seen = cv2.threshold(rise, WHITER * level, 255, cv2.THRESH_BINARY)[1]
            seen &= cv2.threshold(least, WHITE * level, 255, cv2.THRESH_BINARY)[1]
            seen &= cv2.compare(cv2.subtract(most, least), cv2.convertScaleAbs(most, alpha=TINT), cv2.CMP_LT)
            n, _, st, cen = cv2.connectedComponentsWithStats(seen, connectivity=8)
            for i in np.argsort(-st[1:, 4], kind='stable')[:200] + 1:
                if st[i][4] < 5:
                    break
                b = st[i][4] >= 0.4 * st[i][2] * st[i][3] and self._blob(frame, seen, st[i], cen[i])
                if b:
                    blobs.append(b)
        self.out.append(blobs)

    def _find(self, k):
        if self.colour == 'white':
            return self._find_white(k)
        frame, hsv = self.buf[k]
        colour = cv2.inRange(hsv, *self.ranges[0])
        for r in self.ranges[1:]:
            colour |= cv2.inRange(hsv, *r)
        # Only ball-coloured pixels can count, so only they are compared.
        near = [self.buf[j][0] for j in (k - GAP, k + GAP) if j in self.buf]
        compared, moved = bool(near), np.zeros_like(colour)
        many = compared and cv2.countNonZero(colour) > DENSE * colour.size
        at = () if many else np.flatnonzero(colour)
        if many:
            # Grass or a wall of the ball's colour: whole pictures are compared
            # quicker than millions of picked pixels. Same rule, same result.
            moved = colour.copy()
            for other in near:
                b, g, r = cv2.split(cv2.absdiff(frame, other))
                moved &= cv2.threshold(cv2.max(cv2.max(b, g), r), 18, 255, cv2.THRESH_BINARY)[1]
        elif compared and len(at):
            now = frame.reshape(-1, 3)[at].astype(np.int16)
            keep = np.ones(len(at), bool)
            for other in near:
                keep &= np.abs(now - other.reshape(-1, 3)[at]).max(axis=1) > 18
            moved.reshape(-1)[at[keep]] = 255
        blobs = []
        if compared and moved.any():
            n, _, st, cen = cv2.connectedComponentsWithStats(moved, connectivity=8)
            for i in range(1, min(n, 200)):
                b = self._blob(frame, colour, st[i], cen[i])
                if b:
                    blobs.append(b)
        self.out.append(blobs)

    def _blob(self, frame, colour, st, cen):
        x, y, w, h, area = [int(v) for v in st]
        if area < 5 or area > 6000 or max(w, h) > 4 * min(w, h):
            return None
        u, v = float(cen[0]), float(cen[1])
        # A slow or receding ball overlaps itself between frames, and only its
        # rim "moved". Take the whole coloured disc around the seed instead,
        # unless it runs into something else of the same colour.
        pad = max(6, max(w, h))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        crop = colour[y0:y + h + pad, x0:x + w + pad]
        n, lab, cst, ccen = cv2.connectedComponentsWithStats(crop, connectivity=8)
        ids = np.unique(lab[y - y0:y - y0 + h, x - x0:x - x0 + w])
        ids = [i for i in ids if i > 0]
        if ids:
            i = max(ids, key=lambda q: cst[q][4])
            cx, cy, cw, ch, ca = [int(q) for q in cst[i]]
            touches = cx == 0 or cy == 0 or cx + cw >= crop.shape[1] or cy + ch >= crop.shape[0]
            if not touches and ca <= 4 * area and max(cw, ch) <= 2.5 * min(cw, ch):
                u, v, w, h, area = float(ccen[i][0]) + x0, float(ccen[i][1]) + y0, cw, ch, ca
        # Motion blur stretches one side only: the ball is as wide as the short
        # side, never wider than a disc of this area.
        d = min(math.sqrt(4 * area / math.pi), float(min(w, h)))
        d = not (self.rough and d * self.scale < 4) and _soft_width(frame, colour, u, v, d) or d
        s = self.scale
        return {'u': u * s, 'v': v * s, 'd': max(1.0, d * s), 'area': area * s * s, 'source': 'colour'}


def _soft_width(frame, colour, u, v, d):
    """Ball width from its soft edge, in frame pixels; None when unclear.

    The colour mask stops where the edge starts to blend into the background,
    which takes 1-2 px off a ball only 6-8 px wide and made it look metres
    further away. Here every pixel counts by how far it is from background to
    ball colour, and the narrow axis of that patch gives the width.
    """
    r = int(math.ceil(d * 1.1 + 4))
    x0, y0 = int(round(u)) - r, int(round(v)) - r
    if x0 < 0 or y0 < 0 or x0 + 2 * r + 1 > frame.shape[1] or y0 + 2 * r + 1 > frame.shape[0]:
        return None
    patch = frame[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1].astype(np.float32)
    mask = colour[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1] > 0
    yy, xx = np.mgrid[0:2 * r + 1, 0:2 * r + 1].astype(np.float32)
    far = np.hypot(xx - (u - x0), yy - (v - y0))
    core, ring = mask & (far <= 0.35 * d + 0.5), (far > 0.8 * d + 2) & ~mask
    if core.sum() < 3 or ring.sum() < 12:
        return None
    ball, back = np.median(patch[core], axis=0), np.median(patch[ring], axis=0)
    axis = ball - back
    size = float((axis * axis).sum())
    if size < 40 ** 2:
        return None                                # too little contrast to weigh
    alpha = np.clip(((patch - back) * axis).sum(axis=2) / size, 0, 1)
    solid = np.where((alpha < 0.3) | (far > 0.8 * d + 2), 0, alpha)
    total = float(solid.sum())
    if total < 4:
        return None
    mx, my = float((solid * xx).sum()) / total, float((solid * yy).sum()) / total
    cxx = float((solid * (xx - mx) ** 2).sum()) / total
    cyy = float((solid * (yy - my) ** 2).sum()) / total
    cxy = float((solid * (xx - mx) * (yy - my)).sum()) / total
    # Blur stretches the ball along its travel. Cut straight across that streak
    # and walk out from the middle to where the ball is half gone: leaves or
    # cloth of a similar colour beyond the edge are never reached.
    along = 0.5 * math.atan2(2 * cxy, cxx - cyy)
    ax, ay = math.cos(along), math.sin(along)
    steps = np.arange(0, 0.9 * d + 3, 0.25, dtype=np.float32)
    widths = []
    for off in np.linspace(-0.2, 0.2, 5) * d:
        ox, oy, reach = u - x0 + ax * off, v - y0 + ay * off, 0.0
        for side in (1, -1):
            line = cv2.remap(alpha.astype(np.float32), (ox - side * ay * steps).astype(np.float32)[None],
                             (oy + side * ax * steps).astype(np.float32)[None],
                             cv2.INTER_LINEAR)[0]
            out = np.nonzero(line < 0.5)[0]
            if line[0] < 0.5 or not len(out):
                break
            k = int(out[0])
            reach += float(steps[k - 1] + 0.25 * (line[k - 1] - 0.5) / max(1e-6, line[k - 1] - line[k]))
        else:
            widths.append(reach)
    if len(widths) < 3:
        return None
    width = float(np.median(widths))
    return width if 0.6 * d <= width <= 1.7 * d + 1 else None


def _speed(pts):
    dt = pts[-1]['t'] - pts[0]['t']
    if dt <= 0:
        return 0.0, 0.0
    return (pts[-1]['u'] - pts[0]['u']) / dt, (pts[-1]['v'] - pts[0]['v']) / dt


def _size(pts):
    ds = sorted([p['d'] for p in pts])             # a few numbers: far quicker than numpy
    n = len(ds)
    return float(ds[n // 2] if n % 2 else (ds[n // 2 - 1] + ds[n // 2]) / 2)


def _join_cost(a, b, w):
    """How badly piece b continues piece a, or None when it cannot."""
    gap = b[0]['t'] - a[-1]['t']
    if not 0 < gap <= 0.25:
        return None
    ratio = _size(b[:5]) / max(1e-6, _size(a[-5:]))
    if not 0.45 <= ratio <= 2.2:
        return None
    # Between the pieces the ball flew on as in a, turned once (bounce or bat),
    # then flew as in b. Try every moment for the turn.
    (ua, va), (ub, vb) = _speed(a[-5:]), _speed(b[:5])
    u, v = a[-1]['u'] + ub * gap - b[0]['u'], a[-1]['v'] + vb * gap - b[0]['v']
    du, dv = (ua - ub) * gap / 6, (va - vb) * gap / 6
    miss = min([math.hypot(u + du * n, v + dv * n) for n in range(7)])
    if miss > 0.012 * w + 0.35 * max(math.hypot(ua, va), math.hypot(ub, vb)) * gap:
        return None
    return miss + 100.0 * gap


def _trim_overlap(a, b, w):
    """Both pieces run at once: one of them followed something else for a while.
    Find the hand-over that joins them best; returns (cost, joined path)."""
    if not (a[0]['t'] < b[0]['t'] <= a[-1]['t'] < b[-1]['t']) or a[-1]['t'] - b[0]['t'] > 0.4:
        return None
    best = None
    for p in a:
        if p['t'] < b[0]['t'] - 0.1 or p['t'] >= b[-1]['t']:
            continue
        head, tail = [q for q in a if q['t'] <= p['t']], [q for q in b if q['t'] > p['t']]
        if len(head) < 4 or len(tail) < 4:
            continue
        cost = _join_cost(head, tail, w)
        if cost is not None and (best is None or cost < best[0]):
            best = (cost, head + tail)
    return best


def ball_paths(frames, times, w):
    """Ball paths, best first; each a list of {t, i, u, v, d, ...}."""
    pieces = build_tracks(frames, times, w, max_gap=6, min_points=4)
    pieces = [p for p in pieces if math.hypot(p[-1]['u'] - p[0]['u'], p[-1]['v'] - p[0]['v']) > 0.012 * w]
    pieces.sort(key=lambda p: p[0]['t'])
    used, paths = set(), []
    # Grow from the longest piece outwards, so noise cannot claim it first.
    for s in sorted(range(len(pieces)), key=lambda k: -len(pieces[k]) * _size(pieces[k])):
        if s in used:
            continue
        used.add(s)
        path = list(pieces[s])
        while True:
            best = None
            for k, q in enumerate(pieces):
                if k in used:
                    continue
                for a, b in ((path, q), (q, path)):
                    cost = _join_cost(a, b, w)
                    joined = (cost, a + b) if cost is not None else _trim_overlap(a, b, w)
                    if joined and (best is None or joined[0] < best[0]):
                        best = (joined[0], k, joined[1])
            if best is None:
                break
            used.add(best[1])
            path = best[2]
        paths.append(path)
    good = [p for p in paths if _is_ball(p, w)]
    good.sort(key=lambda p: -_path_score(p, w))
    return good


def _extent(p):
    us, vs = [q['u'] for q in p], [q['v'] for q in p]
    return math.hypot(max(us) - min(us), max(vs) - min(vs))


def _is_ball(p, w):
    span = p[-1]['t'] - p[0]['t']
    if len(p) < MIN_PATH_POINTS or span < MIN_PATH_S or _extent(p) < 0.10 * w:
        return False
    if len(p) / (p[-1]['i'] - p[0]['i'] + 1) < 0.55:
        return False
    # A ball flies smoothly between kinks; cloth and skin flecks hop about.
    steps = [(b['u'] - a['u'], b['v'] - a['v']) for a, b in zip(p, p[1:])]
    jerk = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(steps, steps[1:])]
    pace = np.median([math.hypot(*s) for s in steps])
    return float(np.median(jerk)) <= max(1.0, 0.45 * pace)


def _path_score(p, w):
    return len(p) * min(1.0, _extent(p) / (0.4 * w)) * min(1.0, _size(p) / (0.006 * w))


def _slopes(ts, xs):
    t = ts - ts.mean()
    return float((t * (xs - xs.mean())).sum() / max(1e-9, (t * t).sum()))


def _kinks(path, half=0.1, min_dv=1.5):
    """Sudden changes of velocity, in m/s at the ball's own scale."""
    ts = np.array([p['t'] for p in path])
    u, v = np.array([p['u'] for p in path]), np.array([p['v'] for p in path])
    ld = np.log(np.array([max(0.5, p['d']) for p in path]))
    found = []
    for k in range(3, len(path) - 3):
        a = np.nonzero((ts >= ts[k] - half) & (np.arange(len(ts)) <= k))[0]
        b = np.nonzero((ts <= ts[k] + half) & (np.arange(len(ts)) >= k))[0]
        if len(a) < 4 or len(b) < 4:
            continue
        m = BALL_M / math.exp(float(np.median(ld[max(0, k - 4):k + 5])))
        before = (_slopes(ts[a], u[a]) * m, _slopes(ts[a], v[a]) * m)
        after = (_slopes(ts[b], u[b]) * m, _slopes(ts[b], v[b]) * m)
        dv = math.hypot(after[0] - before[0], after[1] - before[1])
        if dv >= min_dv:
            found.append({'k': k, 't': float(ts[k]), 'dv': dv, 'before': before, 'after': after,
                          'd': math.exp(float(np.median(ld[max(0, k - 4):k + 5])))})
    out = []
    for c in sorted(found, key=lambda c: -c['dv']):
        if all(abs(c['t'] - o['t']) > 0.09 for o in out):
            out.append(c)
    return sorted(out, key=lambda c: c['t'])


def path_events(path):
    """[{t, u, v, d, kind: 'bounce'|'hit'|'kink', ...}] in time order.

    Read from the ball's motion only: its size is the noisiest measurement here.
    The pitch turns a falling ball upwards and leaves its sideways speed alone.
    Only the bat pushes it sideways, lifts a ball that is already rising, or
    knocks it down.
    """
    events = []
    for c in _kinks(path):
        (u0, v0), (u1, v1) = c['before'], c['after']
        side, rise = u1 - u0, v0 - v1          # image v points down: rise > 0 turned upwards
        if v0 > 0.5 and rise > 2.0 and abs(side) < 0.45 * rise:
            kind = 'bounce'
        elif abs(side) >= 1.2 or rise >= 2.5 or rise <= -4.0:
            kind = 'hit'
        else:
            kind = 'kink'
        p = path[c['k']]
        events.append({'t': round(c['t'], 4), 'u': p['u'], 'v': p['v'], 'd': round(c['d'], 2), 'kind': kind,
                       'dv': round(c['dv'], 1), 'side': round(side, 1), 'rise': round(rise, 1)})
    return events


def _drop_size_collapse(path, start_t):
    """Cut the path where the 'ball' suddenly becomes less than half its size:
    from there on it followed something else."""
    for k in range(8, len(path) - 2):
        if path[k]['t'] <= start_t:
            continue
        if _size(path[k:k + 5]) < 0.45 * _size(path[k - 8:k]):
            return path[:k]
    return path


def _goes_away(path, e, events=()):
    """The ball does not come nearer just after e (an arm swing does). A bat
    that meets it right after it pitched may send it back: look only up to then."""
    hit = next((h['t'] - 0.03 for h in events if h['kind'] == 'hit' and e['t'] + 0.05 < h['t'] <= e['t'] + 0.2), e['t'] + 0.2)
    # Twice the size within 0.2 s is no ball off the pitch or the bat, however hard
    # hit: it is the bowler's hand, half hidden at the bottom of the arm swing.
    soon = [p for p in path if e['t'] < p['t'] <= e['t'] + 0.2]
    if any(_size(soon[i:i + 5]) > 2.2 * e['d'] for i in range(len(soon) - 4)):
        return False
    after = [p for p in path if e['t'] < p['t'] <= hit]
    return len(after) < 4 or max(_size(after[:4]), _size(after[-4:])) <= 1.3 * e['d']


def _height_above(e, bounce):
    """Height (m) of the ball at e above the ground the bounce showed.

    The camera looks down the pitch, so a ball of width d on the ground sits
    CAMERA_M / BALL_M * d below the horizon; the bounce fixes the horizon.
    """
    k = CAMERA_M / BALL_M
    ground = bounce['v'] - k * bounce['d'] + k * e['d']
    return (ground - e['v']) * BALL_M / max(1e-6, e['d'])


def _meeting_point(path, lo, hi, after):
    """(t, u, v) where the ball met the bat, between frames, for lo <= t <= hi.

    One smooth curve with a single change of velocity is fitted to the picture
    path (and to the ball growing again); the time that leaves least error wins.
    Points up to `after` belong to the bounce and are left out.
    """
    pts = [p for p in path if max(after, lo - 0.1) < p['t'] <= hi + 0.1]
    if len(pts) < 8:
        return None
    t0 = pts[0]['t']
    ts = np.array([p['t'] - t0 for p in pts])
    rows = [(np.array([p['u'] for p in pts]), 0.6), (np.array([p['v'] for p in pts]), 0.6),
            (np.array([1.0 / p['d'] for p in pts]), 0.12 * float(np.median([1.0 / p['d'] for p in pts])))]
    best = None
    for k in np.arange(max(lo, pts[1]['t'] + 0.004), min(hi, pts[-3]['t']) + 1e-6, 1 / 240.0):
        a = np.stack([np.ones_like(ts), ts, ts ** 2, np.maximum(0.0, ts - (k - t0))], axis=1)
        err, at = 0.0, []
        for y, sd in rows:
            c, *_ = np.linalg.lstsq(a, y, rcond=None)
            err += float(np.minimum(9.0, ((a @ c - y) / sd) ** 2).sum())
            x = k - t0
            at.append(float(c[0] + c[1] * x + c[2] * x * x))
        if best is None or err < best[0]:
            best = (err, float(k), at[0], at[1])
    return best and best[1:]


def _hit_back(path, bounce):
    """Bat contact with no visible kink: after the bounce the ball grows again.

    A ball met just after it pitched can leave along almost the same line in the
    picture. Only a bat sends it back towards a camera behind the bowler.
    """
    pts = [p for p in path if 0 < p['t'] - bounce['t'] <= 0.9]
    if len(pts) < 14:
        return None
    sizes = [_size(pts[max(0, i - 2):i + 3]) for i in range(len(pts))]
    k = int(np.argmin(sizes[:max(1, len(sizes) - 6)]))
    if _size(pts[-5:]) < 1.4 * max(sizes[k], 0.8 * bounce['d']) or sizes[-1] < sizes[len(sizes) // 2]:
        return None
    # A rising ball slows down; the hit is where it suddenly speeds up instead.
    end = min(pts[k]['t'] + 0.15, bounce['t'] + 0.35)
    best = None
    for q in np.arange(bounce['t'] + 0.045, end, 1 / 240.0):
        near = [p for p in pts if abs(p['t'] - q) <= 0.1]
        ts = np.array([p['t'] - q for p in near])
        if (ts < 0).sum() < 3 or (ts > 0).sum() < 4:
            continue
        a = np.stack([np.ones_like(ts), ts, ts ** 2, np.maximum(0.0, ts)], axis=1)
        cu, *_ = np.linalg.lstsq(a, np.array([p['u'] for p in near]), rcond=None)
        cv_, *_ = np.linalg.lstsq(a, np.array([p['v'] for p in near]), rcond=None)
        if best is None or -cv_[3] > best[0]:
            best = (-cv_[3], float(q), float(cu[0]), float(cv_[0]))
    return best and best[1:]


def bowled_until(path, w, falls=True):
    """When a ball that flew the length of the pitch was last seen, or None.

    For a ball lost at the bounce or in front of the batter: no event tells it,
    but nothing else drops down the picture for half a second while its size
    shrinks steadily to under half.
    It says that a ball was bowled here, not what happened to it.
    falls=False: for a full toss, which may rise first and gets there sooner; then
    only the steady shrinking counts.
    """
    turns = [e['t'] for e in path_events(path) if e['kind'] == 'hit' and e['d'] > 0.012 * w]
    run = [p for p in path if p['t'] >= (turns[-1] if turns else path[0]['t'])]
    if falls:
        run = run[:1 + max(range(len(run)), key=lambda i: run[i]['v'])]          # to where it was lowest
    if len(run) < (25 if falls else 18) or run[-1]['t'] - run[0]['t'] < (0.5 if falls else 0.35):
        return None
    first, last = _size(run[:5]), _size(run[-5:])
    if last > 0.45 * first or last > 0.011 * w or falls and run[-1]['v'] - run[0]['v'] < 0.1 * w:
        return None
    t, size = np.array([p['t'] for p in run]), np.array([p['d'] for p in run])
    size = np.array([np.median(size[max(0, i - 2):i + 3]) for i in range(len(size))])
    # Order, not values: a ball 2-4 px wide is measured to a pixel at best.
    smaller = np.corrcoef(np.arange(len(t)), np.argsort(np.argsort(-size, kind='stable')))[0, 1]
    if smaller < 0.93 or falls and np.corrcoef(t, [p['v'] for p in run])[0, 1] < 0.93:
        return None
    return run[-1]['t']


def read_delivery(path, w):
    """One delivery out of a ball path filmed from behind the bowler.

    Returns {'pts', 'bounceT', 'contact', 'landT'}; anything not seen is None.
    Bat contact is the first hit after the bounce, with the ball small (at the
    far end) and no nearer than when it bounced. The arm swing before release
    has a large, near ball and fails that test.
    """
    events = path_events(path)
    far = [e for e in events if e['d'] <= 0.028 * w]
    contact = None
    bounce = next((e for e in far if e['kind'] == 'bounce' and _goes_away(path, e, events)), None)
    if bounce:
        while True:
            turn = next((e for e in events if e['t'] > bounce['t'] and e['kind'] != 'kink'), None)
            if not turn or turn['kind'] != 'bounce':
                break
            # A dipping ball lifted by the bat also turns upwards, but in the air.
            if _height_above(turn, bounce) > 0.3:
                turn['kind'] = 'hit'
                break
            # A far sharper turn right after, still on the ground: that one is
            # the bounce, and the first was a wobble in the path.
            if turn['t'] - bounce['t'] > 0.2 or turn['dv'] < 2 * bounce['dv'] or turn not in far:
                break
            bounce = turn
        contact = next((e for e in far if e['kind'] == 'hit' and 0 < e['t'] - bounce['t'] <= 0.9
                        and e['d'] <= 1.6 * bounce['d']), None)
        # A wobble in the path just before the bat is not the hit: the bat turns the ball far harder.
        if contact and contact['dv'] < 3.5:
            harder = next((e for e in far if e['kind'] == 'hit' and 0 < e['t'] - contact['t'] <= 0.15
                           and e['dv'] >= 3 * contact['dv'] and e['d'] <= 1.6 * bounce['d']), None)
            contact = harder or contact
    # Full toss: hit before any bounce, after a long flight that shrank to under half.
    for e in far:
        before = [p for p in path if p['t'] < e['t']]
        if e['kind'] == 'hit' and (not bounce or e['t'] < bounce['t']) and len(before) >= 15 \
                and before[-1]['t'] - before[0]['t'] >= 0.3 and e['dv'] >= 4 \
                and _size(before[-5:]) < 0.5 * _size(before[:5]):
            contact, bounce = e, None
            break
    if contact is not None:
        near = _meeting_point(path, contact['t'] - 0.07, contact['t'] + 0.03, bounce['t'] if bounce else path[0]['t'])
        if near:
            contact = {**contact, 't': round(near[0], 4), 'u': near[1], 'v': near[2]}
    elif bounce is not None:
        near = _hit_back(path, bounce)
        if near:
            contact = {'t': round(near[0], 4), 'u': near[1], 'v': near[2], 'd': bounce['d'], 'kind': 'hit'}
    limit = (bounce or contact or {}).get('t')
    release = path[0]['t']
    if limit is not None:
        # Release is the last sharp turn before the ball comes down the pitch.
        turns = [e['t'] for e in events if e['kind'] != 'kink' and e['dv'] >= 4 and e['t'] < limit - 0.1]
        release = turns[-1] if turns else release
    pts = [p for p in path if p['t'] >= release]
    land = None
    if contact is not None:
        pts = _drop_size_collapse(pts, contact['t'])
        land = next((b['t'] for b in events if b['kind'] == 'bounce' and b['t'] > contact['t'] + 0.05
                     and b['t'] <= pts[-1]['t']), None)
    return {'pts': pts, 'bounceT': bounce and bounce['t'], 'contact': contact, 'landT': land}

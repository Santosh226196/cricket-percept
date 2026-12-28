"""Adaptive crease detection.

A crease is looked for where the wicket says it must be, never as "any white line":

1. the still background of the clip (moving people averaged out);
2. the stumps at each end, whose size is fixed by the Laws, give the distance to
   each wicket and, with the lens, how the camera stands;
3. that places every crease in the picture. A white line is searched for only in
   a narrow band there.

Every crease carries a status:
  detected       most of the painted line was seen
  reconstructed  part of the line was seen and extended along its own direction
  estimated      no line seen: placed from the stumps, the pitch geometry and the camera
  unavailable    not enough to place it
"""
import math

import cv2
import numpy as np

from turbo import crew_map, pmap

STUMP_H = 0.711          # Law 8: 28 in
WICKET_W = 0.2286        # 9 in over the three stumps
STUMP_D = 0.0365         # 3.5-3.8 cm
SPACING = (WICKET_W - STUMP_D) / 2
CREASE_FRONT = 1.22      # popping crease, 4 ft in front of the centre of the stumps
CREASE_HALF = 1.83       # marked at least 6 ft either side of middle
RETURN_HALF = 1.32       # return creases: also the ends of the bowling crease
CAMERA_H = 1.6           # held at chest or eye height when nothing measures it
PERSON_H = 1.6           # a batter in stance


def _ranked(pictures, i):
    """The i-th and (i+1)-th smallest value at every pixel, i from 0.

    np.partition works pixel by pixel; comparing whole pictures gives the same
    values many times sooner for the few dozen frames there are here.
    """
    q, n = list(pictures), len(pictures)
    if i + 1 >= n:
        i = n - 2
    if n - i <= i + 2:                                   # fewer steps from the top
        for p in range(n - 1, i - 1, -1):
            for j in range(p):
                q[j], q[p] = cv2.min(q[j], q[p]), cv2.max(q[j], q[p])
    else:
        for p in range(i + 2):
            for j in range(p + 1, n):
                q[p], q[j] = cv2.min(q[p], q[j]), cv2.max(q[p], q[j])
    return q[i], q[i + 1]


def _percentile(pictures, share):
    """np.percentile(pictures, 100 * share, axis=0) of float pictures."""
    if len(pictures) == 1:
        return pictures[0]
    at = share * (len(pictures) - 1)
    i = min(int(at), len(pictures) - 2)
    a, b = _ranked(pictures, i)
    return a + (b - a) * np.float32(at - i)


def _median(pictures):
    """np.median(pictures, axis=0).astype(np.uint8) of 8-bit pictures."""
    n = len(pictures)
    a, b = _ranked(pictures, (n - 1) // 2)
    return a if n % 2 else (a >> 1) + (b >> 1) + (a & b & 1)


def background(frames):
    """Per-pixel median of a few frames: people who move disappear, the ground stays."""
    if not frames:
        return None
    if len(frames) < 3:
        return frames[0]
    return np.vstack(pmap(lambda y: _median([f[y:y + 64] for f in frames]), range(0, frames[0].shape[0], 64)))


def _ridge(lab, w):
    """How much each pixel column stands out from both of its sides, `w` px wide.

    Wood on a hedge, white on grass, a dark stump on a pale wall: any colour
    counts as long as both sides differ from it in the same direction.
    """
    k = max(1, int(round(w)))
    mean = cv2.blur(lab, (k, 1), borderType=cv2.BORDER_REPLICATE)
    gap = int(round(1.35 * k)) + 1
    n, edge = lab.shape[1], gap + k
    out = np.zeros(lab.shape[:2], np.float32)
    if n <= 2 * edge:
        return out
    here = mean[:, edge:n - edge]
    a, b = cv2.subtract(here, mean[:, k:n - edge - gap]), cv2.subtract(here, mean[:, edge + gap:n - k])
    # The smaller of the two steps where both go the same way, else nothing.
    up, down = cv2.max(cv2.min(a, b), 0), cv2.min(cv2.max(a, b), 0)
    same = cv2.add(up, down)
    x, y, z = cv2.split(cv2.multiply(same, same))
    out[:, edge:n - edge] = np.minimum(np.sqrt(x + y + z), 40.0)
    return out


def _extent(column, top, foot):
    """Rows a bar really covers, grown or cut from the searched top and foot."""
    n = len(column)
    a, b = max(0, int(round(top))), min(n, int(round(foot)))
    if b - a < 8:
        return None
    level = 0.45 * float(np.median(column[a:b]))
    if level < 2.5:
        return None
    on = np.convolve(column, np.ones(5) / 5, mode='same') >= level
    mid = (a + b) // 2
    if not on[mid]:
        near = [k for k in range(a, b) if on[k]]
        if not near:
            return None
        mid = min(near, key=lambda k: abs(k - mid))
    hole = max(3, (b - a) // 14)
    up, gap = mid, 0
    for k in range(mid, -1, -1):
        gap = 0 if on[k] else gap + 1
        if on[k]:
            up = k
        elif gap > hole:
            break
    down, gap = mid, 0
    for k in range(mid, n):
        gap = 0 if on[k] else gap + 1
        if on[k]:
            down = k
        elif gap > hole:
            break
    return up, down + 1


def _centre(shade, x, bar):
    """Middle of the bar near x: where the colour differs from the gap on each side."""
    w = len(shade)
    pick = lambda q: shade[int(np.clip(round(q), 0, w - 1))]  # noqa: E731
    gap = 0.5 * (pick(x - 1.3 * bar) + pick(x + 1.3 * bar))
    lift = pick(x) - gap
    size = float((lift ** 2).sum())
    if size < 16:
        return None
    a, b = max(0, int(round(x - bar))), min(w, int(round(x + bar)) + 1)
    part = np.clip((shade[a:b] - gap) @ lift / size - 0.15, 0, 1)
    return float((part * np.arange(a, b)).sum() / part.sum()) if part.sum() > 0 else None


def _one_wood(labs, xs, strong, bar, top, tall):
    """True when the bars could be stumps of one wicket: same colour, and all clearly set off from what is beside them.

    Each bar is looked at in the third of the frames where it stands out most. Real
    stumps differed by 9 to 73 on net clips (73 half hidden), trousers beside a gap or a dark shoe by 120 to 157.
    """
    a, b = int(top + 0.25 * tall), int(min(labs[0].shape[0], top + tall))
    if b - a < 3:
        return True
    rows = [q[a:b] for q in labs]
    ridges, shades, clear = [_ridge(q, bar) for q in rows], [], []
    for x in [int(x) for x, ok in zip(xs, strong) if ok]:
        # The search steps by whole pixels: move onto the middle of the bar itself.
        near = range(max(0, x - bar // 2 - 1), min(rows[0].shape[1], x + bar // 2 + 2))
        stands = [max(float(r[:, c].mean()) for r in ridges) for c in near]
        top_cols = [c for c, v in zip(near, stands) if v >= 0.95 * max(stands)]
        x = min(top_cols, key=lambda c: abs(c - (top_cols[0] + top_cols[-1]) / 2))
        order = np.argsort([-float(r[:, x].mean()) for r in ridges])[:max(1, (len(rows) + 2) // 3)]
        shades.append(np.median([np.median(rows[i][:, x], axis=0) for i in order], axis=0))
        clear.append(float(np.mean([ridges[i][:, x].mean() for i in order])))
    spread = max(float(np.linalg.norm(p - q)) for p in shades for q in shades)
    # Two bars are weak evidence: one stump and the edge of a trouser leg pass for a pair.
    return spread <= 85 if len(shades) == 3 else spread <= 28 and min(clear) >= 0.75 * max(clear)


def _wicket_match(images, region, heights, need, cropped, showing, skip, done):
    """The best match, skipping those starting near a place in `skip`. A place instead of a wicket: that match had the wrong shape or was not one wood.
    done: what was worked out per frame, for the next search in the same frames and region."""
    frames = images if isinstance(images, (list, tuple)) else [images]
    if not frames or not len(heights):
        return None
    H, W = frames[0].shape[:2]
    x0, y0 = max(0, int(region[0])), max(0, int(region[1]))
    x1, y1 = min(W, int(region[2])), min(H, int(region[3]))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    # About 120 px of stump is plenty; larger only costs time. Smaller ones (1080p
    # video) are enlarged: their stumps stand 8-10 px apart, and in whole-pixel
    # steps that alone put the wicket a tenth nearer or further than it is.
    k = min(2.0, 120.0 / float(np.median(heights)))
    if 0.9 <= k <= 1.1:
        k = 1.0

    def lab(f):
        c = f[y0:y1, x0:x1]
        if k != 1.0:
            c = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        return cv2.cvtColor(c, cv2.COLOR_BGR2LAB).astype(np.float32)

    def once(key, work):
        if key not in done:
            done[key] = work()
        return done[key]
    ids = [id(f) for f in frames]                        # the caller holds the frames: an id stays theirs
    labs = pmap(lambda f: once((id(f), 'lab'), lambda: lab(f)), frames)
    h, w = labs[0].shape[:2]
    best = None

    def stands_out(key):
        each = pmap(lambda q: once((q[0], 'ridge', key), lambda: _ridge(q[1], key)), list(zip(ids, labs)))
        r = np.vstack(pmap(lambda a: _percentile([e[a:a + 64] for e in each], 0.65), range(0, h, 64)))
        return (r, np.vstack([np.zeros((1, w), np.float32), np.cumsum(r, axis=0)]),
                np.vstack([np.zeros((1, w), np.float32), np.cumsum((r >= 4.0).astype(np.float32), axis=0)]))
    for tall in [float(q) * k for q in heights]:
        bar, step = tall * STUMP_D / STUMP_H, tall * SPACING / STUMP_H
        if bar < 1.5 or 2 * step + 4 * bar >= w:
            continue
        key = max(1, int(round(bar)))
        r, c, on = once((tuple(ids), key), lambda key=key: stands_out(key))
        seen = int(round(tall * (showing if cropped else 1.0)))
        pad = max(2, int(round(tall * 0.12)))
        tops = np.arange(pad, h - seen + 1, max(1, int(tall / 60)))
        if seen >= h - 4 or not len(tops):
            continue
        feet = tops + seen
        inside = (c[feet] - c[tops]) / seen                                  # (rows, x)
        cover = (on[feet] - on[tops]) / seen
        above = (c[tops] - c[tops - pad]) / pad
        low = np.minimum(h, feet + pad)
        below = (c[low] - c[feet]) / np.maximum(1, low - feet)[:, None]
        # A stump is one unbroken bar that ends where a stump ends.
        bars = (inside - (above if cropped else np.maximum(above, below))) * np.clip((cover - 0.45) / 0.35, 0, 1)
        s = int(round(step))
        left, mid, right = bars[:, :w - 2 * s], bars[:, s:w - s], bars[:, 2 * s:]
        weak, strong = np.minimum(left, mid), np.maximum(left, mid)
        least = np.minimum(weak, right)
        score = np.maximum(strong, right) * 0.4 + np.maximum(weak, np.minimum(strong, right)) * 0.4 + np.maximum(least, 0) * 0.2 if need == 2 else least
        for x in skip:
            m = int((x - x0) * k)
            score[:, max(0, m - s // 2):max(0, m + s // 2 + 1)] = -1.0
        a, b = np.unravel_index(int(np.argmax(score)), score.shape)
        val = float(score[a, b])
        if best is None or val > best['score']:
            best = {'score': val, 'tall': tall, 'step': float(s), 'top': float(tops[a]), 'x': [b, b + s, b + 2 * s], 'key': key,
                    'bars': [float(left[a, b]), float(mid[a, b]), float(right[a, b])]}
    if best is None:
        return None
    strong = [v >= max(5.0, 0.4 * max(best['bars'])) for v in best['bars']]
    if sum(strong) < need or best['score'] < 6.0:
        return None
    r = done[(tuple(ids), best['key'])][0]
    tall, foot = best['tall'], best['top'] + best['tall']
    ends = [_extent(r[:, x], best['top'], min(h, foot)) for x, ok in zip(best['x'], strong) if ok]
    ends = [e for e in ends if e]
    place = float(best['x'][0]) / k + x0           # not a wicket after all: look elsewhere
    if len(ends) < need:
        return place
    # Something in front cuts a bar short, never longer: the furthest ends are the real ones.
    tol = 0.12 * tall
    top = float(min([e[0] for e in ends if e[0] >= best['top'] - tol], default=best['top']))
    if cropped:
        measured = tall
    else:
        # The stumps are the same height and stand level: two bars that end apart are something else.
        if len(ends) == 2 and (max(e[0] for e in ends) - min(e[0] for e in ends) > 0.3 * tall or max(e[1] for e in ends) - min(e[1] for e in ends) > 0.3 * tall):
            return place
        foot = float(max([e[1] for e in ends if e[1] <= foot + tol], default=foot))
        measured = foot - top
        if not 0.78 < measured / tall < 1.28:
            return place
    # Bars can be trouser legs, a shoe, a fence: a wicket is one wood, looked at where each stump shows best.
    if not _one_wood(labs, best['x'], strong, best['key'], top, tall * (showing if cropped else 0.6)):
        return place
    # The gap between the outer stumps, to a fraction of a pixel.
    a, b = int(top), int(min(h, top + (showing if cropped else 0.9) * tall))
    shades = [q[a:b].mean(axis=0) for q in labs]
    at, bar = [], tall * STUMP_D / STUMP_H
    for x in best['x']:
        for _ in range(4):
            spots = [_centre(p, x, bar) for p in shades]
            spots = [q for q in spots if q is not None]
            if not spots:
                break
            x = float(np.median(spots))
        at.append(x)
    if all(strong) and abs((at[1] - at[0]) - (at[2] - at[1])) < 0.2 * (at[2] - at[0]):
        tall = float(np.clip((at[2] - at[0]) / 2 * STUMP_H / SPACING, 0.82 * tall, 1.18 * tall))
        best['x'] = at
    size = tall if cropped else (0.65 * tall + 0.35 * measured) if all(strong) else 0.5 * (tall + measured)
    if not 0.97 * min(heights) * k <= size <= 1.03 * max(heights) * k:
        return place
    seen_n = int(sum(strong))
    # Top and foot are good to a pixel or two each: a lot on a stump only 65 px tall.
    return {'top': top / k + y0, 'foot': (top + size if cropped else foot) / k + y0, 'tall': size / k,
            'x': [(float(x) + 0.5) / k - 0.5 + x0 for x in best['x']], 'cut': bool(cropped), 'step': tall * SPACING / STUMP_H / k, 'strong': strong, 'seen': seen_n,
            'bars': best['bars'], 'error': round(max(0.02, 2.5 * k / size, 0.5 * abs(measured - tall) / tall), 3),
            'confidence': round(min(0.97, 0.3 + 0.15 * seen_n + min(0.22, best['score'] / 90)), 2)}


# ---------------------------------------------------------------- the camera


def find_wicket(images, region, heights, need=2, cropped=False, showing=0.45, done=None):
    """Three evenly spaced upright bars with the proportions of a wicket.

    images: one picture, or frames of a still camera. A stump the batter hides in
    some frames counts by the frames that show it.
    region: (x0, y0, x1, y1) to search. heights: candidate stump heights in px.
    cropped: the feet of the stumps may lie below the picture (near wicket).
    showing: with `cropped`, the share of a stump that is in the picture at least.
    Returns the wicket in image pixels, or None. One hidden stump is allowed when
    need=2: its place follows from the other two.
    done: a dict shared by searches with the same region and heights.
    """
    skip, done = [], {} if done is None else done
    for _ in range(4):
        # A second choice has to show all three stumps.
        got = _wicket_match(images, region, heights, 3 if skip else need, cropped, showing, skip, done)
        if not isinstance(got, float):
            return got
        skip.append(got)
    return None


def agreed_wicket(frames, region, heights):
    """The far wicket that separate sets of frames agree on.

    Trouser legs pass for stumps in one set of frames but move in the next; the
    stumps stay. Two sets must find the same wicket, or all frames together
    with all three stumps clear and no set that found a different place.
    """
    if len(frames) < 9:
        return find_wicket(frames, region, heights)
    same = lambda p, q: (abs(p['x'][1] - q['x'][1]) < 0.35 * p['step'] and abs(p['tall'] / q['tall'] - 1) < 0.1  # noqa: E731
                         and abs(p['top'] - q['top']) < 0.1 * p['tall'])   # not the foot: a shoe in front stretches it
    n, votes, best, done = len(frames), [], [], {}
    # Before the swing the batter often leaves all three stumps free: early, middle and late are asked too.
    for sets in ([frames[k::3] for k in range(3)], [frames[k * n // 3:(k + 1) * n // 3] for k in range(3)]):
        votes += [v for v in (find_wicket(q, region, heights, done=done) for q in sets) if v]
        groups = [[q for q in votes if same(p, q)] for p in votes]
        best = max(groups, key=lambda g: (max(q['seen'] for q in g), len(g), sum(q['seen'] for q in g)), default=[])
        if len(best) >= 2 and max(q['seen'] for q in best) == 3:
            break
    # Two stumps alone do not tell which of the three is hidden: somewhere all of them have to show.
    if len(best) < 2 or max(q['seen'] for q in best) < 3:
        whole = find_wicket(frames, region, heights, done=done)
        if not whole or whole['seen'] < 3:
            return None
        backed = [v for v in votes if v['seen'] == 3 and same(whole, v)]
        return max(backed, key=lambda q: q['confidence']) if backed else None if votes else whole
    best = [q for q in best if q['seen'] == 3]
    mid = lambda key: float(np.median([q[key] for q in best]))  # noqa: E731
    clear = max(best, key=lambda q: (q['seen'], q['confidence']))
    return {**clear, 'top': mid('top'), 'foot': mid('foot'), 'tall': mid('tall'), 'step': mid('step'),
            'x': [float(np.median([q['x'][i] for q in best])) for i in range(3)]}


def _row(cam, dist, y=0.0):
    """Picture row of a point `dist` metres in front of the camera, `y` above the ground."""
    return cam['cy'] + cam['f'] * math.tan(math.atan2(cam['height'] - y, dist) - cam['tilt'])


def _depth(cam, dist, y=0.0):
    """Distance along the lens axis: what turns metres across into pixels."""
    a = math.atan2(cam['height'] - y, dist) - cam['tilt']
    return math.hypot(dist, cam['height'] - y) * math.cos(a)


def ground_distance(cam, v, y=0.0):
    """How far away a point `y` above the ground seen in row v is; None at the horizon."""
    a = math.atan2(v - cam['cy'], cam['f']) + cam['tilt']
    d = (cam['height'] - y) / math.tan(a) if a > 1e-3 else None
    return d if d and 0.3 < d < 200 else None


def solve_camera(f, width, height, far=None, near=None):
    """How the camera stands, from the wickets it sees.

    The size of a wicket gives its distance; where its feet (or its top) sit in
    the picture ties camera height and tilt together. Two wickets fix both; with
    one, a hand-held height is assumed and only the tilt is solved.
    """
    if not (f and f > 100) or not (far or near):
        return None
    cam = {'f': float(f), 'cx': width / 2.0, 'cy': height / 2.0}
    px = max(2.0, 0.0012 * height)
    p = np.array([CAMERA_H, 0.0, f * STUMP_H / far['tall'] if far else 15.0, f * STUMP_H / near['tall'] if near else 2.0])

    def rest(q):
        c = {**cam, 'height': q[0], 'tilt': q[1]}
        out = [(q[0] - CAMERA_H) / 0.3, q[1] / 0.6]
        if far:
            foot, top = _row(c, q[2]), _row(c, q[2], STUMP_H)
            out += [(foot - far['foot']) / px, (foot - top - far['tall']) / (max(0.02, far['error']) * far['tall'])]
        else:
            out.append((q[2] - 15.0) / 10)
        if near:
            top = _row(c, q[3], STUMP_H)
            gap = f * 2 * SPACING / _depth(c, q[3], STUMP_H)
            out += [(top - near['top']) / px, (gap / (2 * near['step']) - 1) / 0.02]
        else:
            out.append((q[3] - 2.0) / 10)
        return np.array(out)

    for _ in range(25):
        r = rest(p)
        jac = np.empty((len(r), 4))
        for i, h in enumerate((1e-4, 1e-5, 1e-3, 1e-3)):
            q = p.copy()
            q[i] += h
            jac[:, i] = (rest(q) - r) / h
        try:
            step = np.linalg.solve(jac.T @ jac + 1e-9 * np.eye(4), jac.T @ r)
        except np.linalg.LinAlgError:
            return None
        p = p - np.clip(step, [-0.3, -0.1, -3, -1], [0.3, 0.1, 3, 1])
        p[2], p[3] = max(1.0, p[2]), max(0.4, p[3])
        if np.abs(step).max() < 1e-5:
            break
    r = rest(p)
    miss = float(np.sqrt(np.mean(r[2:] ** 2)))
    if miss > 4 or not 0.2 < p[0] < 12:
        return None
    sd = np.sqrt(np.diag(np.linalg.pinv(jac.T @ jac)))
    cam.update(height=float(p[0]), tilt=float(p[1]), far=float(p[2]) if far else None, near=float(p[3]) if near else None,
               heightSd=float(sd[0]), farSd=float(sd[2]) if far else None, nearSd=float(sd[3]) if near else None, miss=miss,
               slant=0.0, across=0.0)
    # Where the middle stumps stand across the picture: the line of the pitch.
    side = lambda w, d: (w['x'][1] - cam['cx']) * _depth(cam, d, STUMP_H / 2) / f  # noqa: E731
    if far:
        cam['across'] = side(far, cam['far'])
        # The camera stands behind the other wicket: the pitch runs from it to these stumps.
        cam['slant'] = cam['across'] / cam['far']
    if near:
        x = side(near, cam['near'])
        if far:
            cam['slant'] = (cam['across'] - x) / max(1.0, cam['far'] - cam['near'])
        else:
            cam['across'] = x
    cam['anchor'] = cam['far'] if far else cam['near']
    return cam


def to_pixel(cam, dist, x, y=0.0):
    """Picture position of a point: `dist` from the camera, `x` right of the middle stump."""
    across = cam['across'] + cam['slant'] * (dist - cam['anchor']) + x
    return cam['cx'] + cam['f'] * across / _depth(cam, dist, y), _row(cam, dist, y)


# ---------------------------------------------------------------- the line

def search_line(image, offset, cam, dist, half, reach=0.45):
    """A painted line across the pitch near `dist`, looked for in a top-down view.

    Only the strip of ground where the crease must be is examined, `reach` metres
    either way. Paint is lighter than the ground on both sides of it, 5 cm wide
    and runs square across the pitch; a seam is darker, or runs down it.
    Returns {coverage, run, dist, turn, contrast} or None.
    """
    h, w = image.shape[:2]
    per_m = abs(_row(cam, dist - 0.1) - _row(cam, dist + 0.1)) / 0.2          # rows per metre of ground
    if per_m * 0.05 < 0.5:
        return {'coverage': 0.0, 'run': 0.0, 'dist': None, 'turn': 0.0, 'contrast': 0.0, 'tooSmall': True}
    cell = max(0.01, 0.5 / per_m)
    ds = np.arange(dist - reach - 0.12, dist + reach + 0.12, cell)
    ds = ds[ds > 0.5]
    xs = np.linspace(-half, half, 161)
    mu, mv = np.empty((len(ds), len(xs)), np.float32), np.empty((len(ds), len(xs)), np.float32)
    for i, d in enumerate(ds):
        u0, v = to_pixel(cam, d, 0.0)
        mu[i] = u0 - offset[0] + xs * cam['f'] / _depth(cam, d)
        mv[i] = v - offset[1]
    seen = (mu >= 1) & (mu < w - 2) & (mv >= 1) & (mv < h - 2)
    if seen.mean() < 0.25:
        return None
    top = cv2.remap(image, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lab = cv2.cvtColor(top, cv2.COLOR_BGR2LAB).astype(np.float32)
    light = cv2.GaussianBlur(lab[..., 0], (5, 1), 0)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    k = max(1, int(round(0.05 / cell)))
    line = cv2.blur(light, (1, k))
    gap = k + max(1, int(round(0.03 / cell)))
    up, down = np.roll(line, gap, axis=0), np.roll(line, -gap, axis=0)
    rise = line - np.maximum(up, down)
    rise[:gap + k] = 0
    rise[-(gap + k):] = 0
    rise[~seen] = 0
    grey = cv2.blur(chroma, (3, k)) < 34                                     # white, not a yellow leaf or a red shoe
    noise = float(np.median(np.abs(rise[seen]))) if seen.any() else 0.0
    paint = (rise > max(9.0, 4.0 * noise)) & grey
    wide = max(1, int(round(0.015 / cell)))
    near = cv2.dilate(paint.astype(np.uint8), np.ones((2 * wide + 1, 1), np.uint8)) > 0
    best = None
    cols = np.arange(len(xs))
    for turn in np.linspace(-0.09, 0.09, 13):                                  # up to 5 degrees off square
        shift = turn * xs / cell
        for i in np.where((ds >= dist - reach) & (ds <= dist + reach))[0]:
            rows = np.round(i + shift).astype(int)
            ok = (rows >= 0) & (rows < len(ds))
            if ok.sum() < 20:
                continue
            valid = seen[rows[ok], cols[ok]]
            hit = near[rows[ok], cols[ok]] & valid
            score = hit.sum()
            if best is None or score > best[0]:
                best = (score, i, turn, hit, valid, rows[ok], cols[ok])
    if best is None:
        return None
    _, i, turn, hit, valid, rows, c = best
    coverage = float(hit.sum()) / max(1, int(valid.sum()))
    run = most = 0
    for q in hit:
        run = run + 1 if q else 0
        most = max(most, run)
    return {'coverage': coverage, 'run': most * (xs[1] - xs[0]), 'dist': float(ds[i]), 'turn': float(turn),
            'contrast': float(np.median(rise[rows[hit], c[hit]])) if hit.any() else 0.0}


def _span(cam, dist, half, turn=0.0):
    return [[round(q, 1) for q in to_pixel(cam, dist + turn * x, x)] for x in (-half, half)]


def place_crease(cam, wicket_dist, sign, image, offset, wicket, end, assumed_lens=False):
    """The popping crease at one end, with how it was found.

    sign: which way "in front of the stumps" is from the camera (+1 further away).
    wicket: the stumps seen at this end, or None when placed from the batter.
    """
    dist = wicket_dist + sign * CREASE_FRONT
    out = {'end': end, 'status': 'unavailable', 'confidence': 0.0, 'distM': None, 'line': None, 'coverage': 0.0, 'evidence': []}
    if dist < 0.6:
        return out
    found = back = None
    if image is not None:
        found = search_line(image, offset, cam, dist, CREASE_HALF)
        back = search_line(image, offset, cam, wicket_dist, RETURN_HALF, reach=0.25)
    # At least half a metre in one piece: a shoe or a pad strap is shorter.
    seen = lambda q: bool(q and q.get('dist') and q['coverage'] >= 0.25 and q['run'] >= 0.5)  # noqa: E731
    ev = out['evidence']
    if wicket:
        ev.append(f"{wicket['seen']} of 3 stumps seen, {wicket_dist:.1f} m from the camera")
    else:
        ev.append('stumps hidden: placed from the batter\'s height')
    if seen(back):
        ev.append(f"bowling crease line seen over {back['coverage'] * 100:.0f} %")
    if seen(found):
        whole = found['coverage'] >= 0.6
        out['status'] = 'detected' if whole else 'reconstructed'
        out['confidence'] = round(min(0.97, (0.8 if whole else 0.6) + 0.15 * found['coverage'] + (0.05 if seen(back) else 0)), 2)
        out['coverage'] = round(found['coverage'], 2)
        out['distM'] = round(found['dist'], 2)
        out['line'] = _span(cam, found['dist'], CREASE_HALF, found['turn'])
        ev.append(f"painted line seen over {found['coverage'] * 100:.0f} % of its length"
                  + ('' if whole else '; the rest extended along it'))
        return out
    base = (0.4 + 0.35 * wicket['confidence']) if wicket else 0.32
    if seen(back):
        dist = back['dist'] + sign * CREASE_FRONT
        base += 0.1
    if assumed_lens:
        base -= 0.08
    out.update(status='estimated', confidence=round(min(0.85, base), 2), distM=round(dist, 2), line=_span(cam, dist, CREASE_HALF))
    small = found and found.get('tooSmall')
    ev.append('a painted line this far away would be under a pixel tall' if small else 'no painted line where the crease must be')
    ev.append('placed 1.22 m in front of the stumps (Law 7)')
    return out


# ---------------------------------------------------------------- stumps broken

def stumps_disturbed(frames, wicket, at, people=()):
    """Did a stump that stood before `at` go missing or lean after it?

    frames: [(t, picture)] of the wicket; wicket in the same pixels. people:
    {t: boxes}. A stump with a person in front says nothing. Returns
    {'status': 'broken'|'standing'|'hidden', ...}.
    """
    if not wicket or not frames:
        return {'status': 'hidden', 'stumps': 0}
    boxes = dict(people)
    bar = max(2.0, wicket['tall'] * STUMP_D / STUMP_H)
    a, b = int(wicket['top'] + 0.12 * wicket['tall']), int(wicket['foot'] - 0.2 * wicket['tall'])
    before, after = [], []
    for t, im in frames:
        if at - 0.02 < t < at + 0.12:
            continue
        lab = cv2.cvtColor(im[max(0, a):b], cv2.COLOR_BGR2LAB).astype(np.float32)
        if lab.shape[0] < 8:
            continue
        m = max(0, int(round(bar * 0.25)))
        look = lambda x: lab[:, max(0, int(round(x)) - m):int(round(x)) + m + 1].mean(axis=1)  # noqa: E731
        # Each stump against the gap on both sides of it, row by row.
        row = [look(x) - 0.5 * (look(x - 1.3 * bar) + look(x + 1.3 * bar)) for x in wicket['x']]
        for box in boxes.get(t, []):
            for i, x in enumerate(wicket['x']):
                if box[0] - 2 * bar < x < box[2] + 2 * bar and box[3] > a and box[1] < b:
                    row[i] = None
        (before if t < at else after).append(row)
    if len(before) < 2 or len(after) < 2:
        return {'status': 'hidden', 'stumps': 0}
    was, now, shown = np.full(3, np.nan), np.full(3, np.nan), np.zeros(3, int)
    for i in range(3):
        b4, af = [r[i] for r in before if r[i] is not None], [r[i] for r in after if r[i] is not None]
        if len(b4) < 2 or len(af) < 2:
            continue
        like = np.median(b4, axis=0)                                         # how the stump stood out, per row
        size = np.linalg.norm(like, axis=1)
        rows = size >= 5
        was[i], shown[i] = float(rows.mean()), len(af)
        if rows.sum() >= 5:
            share = (np.median(af, axis=0) * like).sum(axis=1)[rows] / (size[rows] ** 2)
            now[i] = float((share >= 0.4).mean())
    usable = [i for i in range(3) if np.isfinite(was[i]) and was[i] >= 0.6 and np.isfinite(now[i]) and shown[i] >= 2]
    if not usable:
        return {'status': 'hidden', 'stumps': 0}
    gone = [i for i in usable if now[i] <= 0.3]
    return {'status': 'broken' if gone else 'standing', 'stumps': len(usable), 'down': gone,
            'before': [None if not np.isfinite(q) else round(float(q), 2) for q in was],
            'after': [None if not np.isfinite(q) else round(float(q), 2) for q in now]}


# ---------------------------------------------------------------- front foot

ANKLE_H = 0.09           # ankle joint above the ground
HEEL_BACK = 0.05         # back of the heel behind the ankle


def front_foot(feet, cam, crease_dist, release_t):
    """No-ball check at the bowler's crease (Law 21.5): some part of the front
    foot must land behind the popping crease. The heel is that part.

    feet: [(t, [(u, v, conf), (u, v, conf)])], the bowler's ankles, camera behind him.
    Returns {'status': 'legal'|'over'|'close'|'unavailable', 'marginM': + behind}.
    """
    none = {'status': 'unavailable', 'marginM': None}
    if not cam or not crease_dist or release_t is None:
        return none
    rows = []
    for t, ankles in feet:
        if not release_t - 0.25 <= t <= release_t + 0.12:
            continue
        ds = [ground_distance(cam, a[1], ANKLE_H) for a in ankles if a and a[2] >= 0.5]
        ds = [d for d in ds if d]
        if len(ds) == 2:
            rows.append((t, max(ds)))                                        # further from the camera = in front
    # Planted: the same place in at least three looks.
    best = None
    for t, d in rows:
        same = [q for _, q in rows if abs(q - d) <= 0.12]
        if len(same) >= 3 and (best is None or len(same) > len(best)):
            best = same
    if not best:
        return none
    heel = float(np.median(best)) - HEEL_BACK
    margin = crease_dist - heel
    unsure = 0.12 + 0.03 * heel
    status = 'close' if abs(margin) <= unsure else 'legal' if margin > 0 else 'over'
    if margin < -1.2 or margin > 2.5:
        return none                                                          # a fielder or a walk-through, not a delivery stride
    return {'status': status, 'marginM': round(margin, 2), 'unsureM': round(unsure, 2), 'looks': len(best)}


# ---------------------------------------------------------------- everything together

def read_creases(far_frames, far_offset, near_frames, near_offset, near_k, size, focal, batter=None,
                 camera_end='bowler', assumed_lens=False):
    """Wickets, camera and both popping creases.

    far_frames: source-size cut-outs of the far wicket, near_frames: the lower
    part of the picture at `near_k` of source size. batter: box in source pixels.
    Works for a camera behind either set of stumps.
    """
    W, H = size
    fo, no = far_offset, near_offset
    shift = lambda w, o, k=1.0: w and {**w, 'x': [x / k + o[0] for x in w['x']], 'top': w['top'] / k + o[1],  # noqa: E731
                                       'foot': w['foot'] / k + o[1], 'tall': w['tall'] / k, 'step': w['step'] / k}
    far = near = None
    if far_frames and batter is not None and camera_end != 'batter':
        b = [batter[0] - fo[0], batter[1] - fo[1], batter[2] - fo[0], batter[3] - fo[1]]
        tall, cx = b[3] - b[1], (b[0] + b[2]) / 2
        far = shift(agreed_wicket(far_frames, (cx - 1.1 * tall, b[3] - 0.8 * tall, cx + 1.1 * tall, b[3] + 0.15 * tall),
                                np.arange(0.78, 1.16, 0.03) * tall * STUMP_H / PERSON_H), fo)
    elif far_frames:
        h, w = far_frames[0].shape[:2]
        far = shift(find_wicket(far_frames, (0, 0, w, h), np.geomspace(0.025, 0.11, 16) * H, need=3), fo)
    if near_frames:
        h, w = near_frames[0].shape[:2]
        talls = np.array([focal * STUMP_H / d for d in np.geomspace(1.3, 9.0, 34)]) * near_k
        talls = talls[(talls > 40) & (talls < 1.8 * h)]
        if far:
            talls = talls[talls > 1.5 * far['tall'] * near_k]
        near = shift(_best_near(near_frames, talls, w, h), no, near_k)
    cam = solve_camera(focal, W, H, far, near)
    reach = far and focal * STUMP_H / far['tall']
    if not reach and batter is not None and camera_end != 'batter':
        reach = focal * PERSON_H / (batter[3] - batter[1])

    def wrong(near, cam):
        # Trouser folds can pass for stumps, but not at a size and place that fit the camera.
        return (cam is None or cam['miss'] > 1.5 or cam['height'] < 0.8 or (cam['height'] > 2.5 and (near['cut'] or not far))
                or min(near['bars']) < near.get('faint', 8) or (reach and cam['near'] > 0.55 * reach))

    if near_frames and (not near or wrong(near, cam)):
        near = shift(_near_tops(near_frames, talls, w, h), no, near_k)
        cam = solve_camera(focal, W, H, far, near)
        if near and wrong(near, cam):
            near, cam = None, solve_camera(focal, W, H, far, None)
    source = 'both wickets' if far and near else 'far wicket' if far else 'near wicket' if near else None
    if cam and not far and batter is not None and camera_end != 'batter':
        cam['far'] = None
    placed_by_batter = False
    if batter is not None and camera_end != 'batter' and not far:
        # Stumps hidden behind the batter: his height stands in for theirs. A metre in front of them.
        tall = batter[3] - batter[1]
        dist = focal * PERSON_H / tall
        fake = {'tall': tall * STUMP_H / PERSON_H, 'foot': batter[3], 'top': batter[3] - tall * STUMP_H / PERSON_H,
                'x': [(batter[0] + batter[2]) / 2] * 3, 'step': 1, 'error': 0.1, 'confidence': 0.3, 'seen': 0}
        c2 = solve_camera(focal, W, H, fake, near)
        if c2:
            cam, placed_by_batter = c2, True
            cam['far'] = dist + 1.0
            source = (source + ' and the batter') if source else 'batter'
    striker_far = camera_end != 'batter'
    names = ('striker', 'bowler') if striker_far else ('bowler', 'striker')
    blank = lambda e: {'end': e, 'status': 'unavailable', 'confidence': 0.0, 'distM': None, 'line': None, 'coverage': 0.0,  # noqa: E731
                       'evidence': ['neither the stumps nor the batter could be placed']}
    out = {names[0]: blank(names[0]), names[1]: blank(names[1]), 'camera': None, 'wickets': {names[0]: None, names[1]: None}}
    if cam is None:
        return out, None
    if cam.get('far'):
        still = background(far_frames) if far_frames else None
        out[names[0]] = place_crease(cam, cam['far'], -1, still, fo, far, names[0], assumed_lens)
    if cam.get('near'):
        still = background(near_frames) if near_frames else None
        if still is not None and near_k != 1.0:
            still = cv2.resize(still, None, fx=1 / near_k, fy=1 / near_k, interpolation=cv2.INTER_LINEAR)
        out[names[1]] = place_crease(cam, cam['near'], +1, still, no, near, names[1], assumed_lens)
    tidy = lambda w: w and {'x': [round(x, 1) for x in w['x']], 'top': round(w['top'], 1), 'foot': round(w['foot'], 1),  # noqa: E731
                            'seen': w['seen'], 'confidence': w['confidence']}
    out['wickets'] = {names[0]: tidy(far), names[1]: tidy(near)}
    r = lambda q, n=2: None if q is None else round(q, n)  # noqa: E731
    out['camera'] = {'f': r(cam['f'], 1), 'height': r(cam['height']), 'tiltDeg': r(math.degrees(cam['tilt'])), 'heightSd': r(cam['heightSd']),
                     'farM': r(cam.get('far')), 'nearM': r(cam.get('near')), 'farSdM': r(cam.get('farSd')),
                     'pitchM': r(cam['far'] - cam['near']) if cam.get('far') and cam.get('near') and far else None,
                     'across': r(cam['across'], 3), 'slant': r(cam['slant'], 4), 'source': source,
                     'byBatter': placed_by_batter, 'lensAssumed': bool(assumed_lens)}
    return out, cam


def _best_near(frames, talls, w, h):
    """The near wicket, whole or running off the bottom of the picture."""
    if not len(talls):
        return None
    small = [t for t in talls if t < 0.8 * h]
    whole = find_wicket(frames, (0, 0, w, h), small, need=3) if small else None
    cut = find_wicket(frames, (0, 0.2 * h, w, h), talls, need=3, cropped=True)
    if cut and cut['foot'] < h * 0.97:
        cut = None                                                           # it ends inside the picture: not cut off
    return max([q for q in (whole, cut) if q], key=lambda q: sum(q['bars']), default=None)


def _near_tops(frames, talls, w, h):
    """The near wicket when only the tops of its stumps show, in the last strip of the picture."""
    strip, tall = 0.25 * h, [t for t in talls if t > 0.25 * h / 0.45]
    cut = find_wicket(frames, (0, h - strip, w, h), tall, need=3, cropped=True, showing=0.28) if tall else None
    # Worn wood on grass stands out little; all three alike, one wood and in the right place make up for it.
    return {**cut, 'faint': 6} if cut and min(cut['bars']) >= 0.6 * max(cut['bars']) else None


def analyse_creases(hires, *args, **kw):
    """plan_creases(), read and finished in one go. hires: clip.HiResFrames."""
    plan = plan_creases(*args, **kw)
    if plan is None:
        return None
    wanted, cut, finish = plan
    return finish(hires._read(wanted, cut, size=(hires.src_w, hires.src_h)))


def plan_creases(times, size, players, focal, camera_end='bowler', assumed_lens=False, moving=False,
                 release_t=None, pass_t=None, pose=None):
    """The whole reading for one analysed clip: (frame numbers, cut, finish), so the
    frames can come from a pass over the video that somebody else needs anyway.
    finish({number: cut(frame)}) is the answer.

    pass_t: when the ball met the bat or went by.
    pose: function(picture) -> [[(u, v, conf) x 17]] or None.
    """
    n, (W, H) = len(times), size
    if n < 2:
        return None
    batter = players.get('batter') if isinstance(players, dict) and not players.get('batterUnreliable') else None
    at = lambda t: int(np.argmin([abs(q - t) for q in times]))  # noqa: E731
    mid = at(pass_t) if pass_t is not None else n // 2
    still, close = sorted(set(np.linspace(0, n - 1, 9).astype(int))), []
    if moving:
        fps = (n - 1) / max(1e-6, times[-1] - times[0])
        close = sorted({int(np.clip(mid + d * fps * 0.03, 0, n - 1)) for d in range(-4, 5)})
    event = set()
    if pass_t is not None:
        for d in (-0.4, -0.3, -0.2, -0.1, 0.18, 0.28, 0.4, 0.55, 0.7, 0.85):
            if times[0] <= pass_t + d <= times[-1]:
                event.add(at(pass_t + d))
    foot = set()
    if release_t is not None and pose is not None and camera_end != 'batter':
        foot = {i for i, t in enumerate(times) if release_t - 0.25 <= t <= release_t + 0.12}
        foot = set(sorted(foot)[::max(1, len(foot) // 10)])
    if batter is not None and camera_end != 'batter':
        tall, cx = batter[3] - batter[1], (batter[0] + batter[2]) / 2
        box = (cx - 1.7 * tall, batter[3] - 0.95 * tall, cx + 1.7 * tall, batter[3] + 0.5 * tall)
    else:
        box = (0.2 * W, 0.2 * H, 0.8 * W, 0.75 * H)
    x0, y0, x1, y1 = int(max(0, box[0])), int(max(0, box[1])), int(min(W, box[2])), int(min(H, box[3]))
    y2 = int(0.55 * H)
    k = min(1.0, 1100.0 / W)
    cut = lambda im: (im[y0:y1, x0:x1].copy(), cv2.resize(im[y2:], None, fx=k, fy=k, interpolation=cv2.INTER_AREA))  # noqa: E731

    def finish(pics):
        return _creases_from(pics, times, (W, H), players, focal, camera_end, assumed_lens, moving, release_t, pass_t, pose,
                             (x0, y0, y2, k), batter, (still, close, event, foot))
    return sorted(set(still) | set(close) | event | foot), cut, finish


def _creases_from(pics, times, size, players, focal, camera_end, assumed_lens, moving, release_t, pass_t, pose, place, batter, groups):
    (W, H), (x0, y0, y2, k), (still, close, event, foot) = size, place, groups
    end = 'striker' if camera_end != 'batter' else 'bowler'
    out = cam = None
    # A camera that drifts blurs frames taken far apart: then try neighbouring ones too.
    for group in [g for g in (still, close) if g]:
        calm = [pics[i] for i in group if i in pics]
        if not calm:
            continue
        # A still camera: every frame there is shows the same stumps, some past the batter's legs.
        far = [p[0] for _, p in sorted(pics.items())] if group is still and not moving else [p[0] for p in calm]
        got = read_creases(far, (x0, y0), [p[1] for p in calm], (0, y2), k, (W, H), focal, batter,
                           camera_end, assumed_lens)
        if out is None or got[0][end]['confidence'] > out[end]['confidence'] + 0.05:
            out, cam = got
    if out is None:
        return None
    # Stumps broken: only at the striker's end, only with the stumps measured.
    out['stumps'] = {'status': 'hidden', 'stumps': 0}
    w = out['wickets'].get('striker')
    if w and pass_t is not None and camera_end != 'batter' and not moving:
        local = {'x': [x - x0 for x in w['x']], 'top': w['top'] - y0, 'foot': w['foot'] - y0, 'tall': w['foot'] - w['top']}
        track = players.get('batterTrack') or []
        people = {}
        for i in event:
            if track:
                b = min(track, key=lambda q: abs(q['t'] - times[i]))['box']
                people[times[i]] = [(b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0)]
        out['stumps'] = stumps_disturbed([(times[i], pics[i][0]) for i in sorted(event) if i in pics], local, pass_t, people)
    out['size'] = [int(W), int(H)]
    out['frontFoot'] = {'status': 'unavailable', 'marginM': None}
    if foot and cam and cam.get('near') and out['bowler'].get('distM'):
        feet, seen = [], [i for i in sorted(foot) if i in pics]
        for i, people_seen in zip(seen, crew_map(lambda i: pose(pics[i][1]), seen)):
            best = None
            for joints in people_seen or []:
                a = [(joints[j][0] / k, joints[j][1] / k + y2, joints[j][2]) for j in (15, 16)]
                low = max(a[0][1], a[1][1])
                if best is None or low > best[0]:                             # the nearest person is the bowler
                    best = (low, a)
            if best:
                feet.append((times[i], best[1]))
        out['frontFoot'] = front_foot(feet, cam, out['bowler']['distM'], release_t)
    return out

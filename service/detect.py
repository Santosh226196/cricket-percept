"""Ball detection: 3-frame differencing -> small blobs. No ML model, no API."""
import numpy as np
import cv2


def candidates(prev, cur, nxt, thr=10):
    c = cur.astype(np.int16)
    # Primary: 3-frame differencing (more robust against noise)
    m = ((np.abs(c - prev.astype(np.int16)) > thr) & (np.abs(c - nxt.astype(np.int16)) > thr)).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(m, connectivity=4)
    h, w = cur.shape
    max_area = max(40, w * h * 0.0012)
    out = []
    for i in range(1, n):
        bw, bh, area = int(st[i][2]), int(st[i][3]), int(st[i][4])
        if area < 3 or area > max_area:
            continue
        aspect = max(bw, bh) / max(1, min(bw, bh))
        fill = area / float(bw * bh)
        if aspect > 5 or fill < 0.25:      # people and edges are large or elongated
            continue
        out.append({'u': float(cen[i][0]), 'v': float(cen[i][1]),
                    # short side of the box: motion blur only stretches the long side
                    'area': area, 'd': float(min(np.sqrt(4 * area / np.pi), min(bw, bh)))})
    # Fallback: 2-frame differencing with stricter area/aspect checks when
    # 3-frame finds nothing, so balls just starting to move are not missed.
    if not out:
        m2 = (np.abs(c - prev.astype(np.int16)) > thr).astype(np.uint8)
        n2, _, st2, cen2 = cv2.connectedComponentsWithStats(m2, connectivity=4)
        for i in range(1, n2):
            bw, bh, area = int(st2[i][2]), int(st2[i][3]), int(st2[i][4])
            if area < 3 or area > max_area:
                continue
            aspect = max(bw, bh) / max(1, min(bw, bh))
            fill = area / float(bw * bh)
            # Allow higher aspect for 2-frame (motion-blurred balls),
            # but still reject person-sized blobs (area > 5% of frame).
            if aspect > 20 or area > w * h * 0.005:
                continue
            out.append({'u': float(cen2[i][0]), 'v': float(cen2[i][1]),
                        'area': area, 'd': float(min(np.sqrt(4 * area / np.pi), min(bw, bh)))})
    return out


# Ball colours, OpenCV HSV (H 0-180). Tennis balls (street cricket, nets) are
# fluorescent yellow-green; leather balls are red. A white ball has no colour
# to use, so it is left to the motion detector.
BALL_COLOURS = {
    'tennis': ((24, 50), 45, 110),
    'red': ((0, 8), 110, 70),
    # Synthetic / practice balls. Green is opt-in only (BALL_COLOURS env):
    # on a grass outfield every wind-blown blade would qualify.
    'yellow': ((18, 32), 90, 120),
    'green': ((50, 80), 80, 80),
    'pink': ((150, 171), 70, 110),
}
DEFAULT_KINDS = ('tennis', 'red', 'yellow')


def colour_kinds():
    """Colours to look for: BALL_COLOURS=red,pink (env) or the defaults.
    Unknown names are ignored instead of crashing the colour pass."""
    import os
    raw = os.getenv('BALL_COLOURS', '').strip()
    if not raw:
        return DEFAULT_KINDS
    kinds = tuple(k for k in (s.strip().lower() for s in raw.split(',')) if k in BALL_COLOURS)
    return kinds or DEFAULT_KINDS


def colour_candidates(prev, cur_bgr, cur, nxt, thr=10, kinds=None):
    """Ball-coloured pixels that also moved (3-frame difference). Leaves, signs
    and kit share the colour but stand still; gravel and leaves flicker but have
    the wrong colour. Motion streaks are allowed: a hit ball blurs."""
    kinds = colour_kinds() if kinds is None else tuple(k for k in kinds if k in BALL_COLOURS)
    hsv = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2HSV)
    c = cur.astype(np.int16)
    moved = (np.abs(c - prev.astype(np.int16)) > thr) & (np.abs(c - nxt.astype(np.int16)) > thr)
    h, w = cur.shape
    max_area = max(60, w * h * 0.004)
    out = []
    for kind in kinds:
        (h0, h1), smin, vmin = BALL_COLOURS[kind]
        hue = (hsv[..., 0] >= h0) & (hsv[..., 0] <= h1)
        if kind == 'red':
            hue |= hsv[..., 0] >= 172
        m = (hue & (hsv[..., 1] >= smin) & (hsv[..., 2] >= vmin) & moved).astype(np.uint8)
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
        n, _, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            bw, bh, area = int(st[i][2]), int(st[i][3]), int(st[i][4])
            if area < 6 or area > max_area:
                continue
            if max(bw, bh) / max(1, min(bw, bh)) > 7:
                continue
            out.append({'u': float(cen[i][0]), 'v': float(cen[i][1]), 'area': area, 'colour': kind,
                        'd': float(max(2.0, min(bw, bh) - 2))})   # dilation added ~2 px
    return out

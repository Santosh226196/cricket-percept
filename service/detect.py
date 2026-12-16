"""Ball detection: 3-frame differencing -> small blobs. No ML model, no API."""
import numpy as np
import cv2


def candidates(prev, cur, nxt, thr=22):
    c = cur.astype(np.int16)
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
    return out


# Ball colours, OpenCV HSV (H 0-180). Tennis balls (street cricket, nets) are
# fluorescent yellow-green; leather balls are red. A white ball has no colour
# to use, so it is left to the motion detector.
BALL_COLOURS = {
    'tennis': ((24, 50), 45, 110),
    'red': ((0, 8), 110, 70),
    # Green balls (rubber / plastic / green tennis): the same hue as grass, so
    # only strongly coloured pixels that also MOVED count; still grass never does.
    'green': ((50, 85), 100, 80),
}


def _colour_diff(a, b):
    """Largest per-channel change: a yellow ball over a beige pitch barely
    changes brightness, but its blue channel changes a lot."""
    d = cv2.absdiff(a, b)
    if d.ndim < 3:
        return d
    c0, c1, c2 = cv2.split(d)
    return cv2.max(cv2.max(c0, c1), c2)   # ~10x faster than numpy .max(axis=2)


def colour_candidates(prev, cur_bgr, cur, nxt, thr=18, kinds=('tennis', 'red', 'green'), prev_bgr=None, nxt_bgr=None):
    """Ball-coloured pixels that also moved (3-frame difference). Leaves, signs
    and kit share the colour but stand still; gravel and leaves flicker but have
    the wrong colour. Motion streaks are allowed: a hit ball blurs.
    With the colour frames before and after, motion is read per colour channel,
    so a small ball with the same brightness as the pitch is still seen."""
    hsv = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2HSV)
    if prev_bgr is not None and nxt_bgr is not None:
        moved = (_colour_diff(cur_bgr, prev_bgr) > thr) & (_colour_diff(cur_bgr, nxt_bgr) > thr)
    else:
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

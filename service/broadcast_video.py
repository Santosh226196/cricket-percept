"""Broadcast and edited footage: camera cuts, a moving camera, and the wicket.

The ball maths assumes one fixed camera filming one delivery. TV clips and
social-media edits break that: they cut between cameras, zoom and pan with the
bowler, and mix in replays, interviews and graphics. This module finds those
cases so the engine can say so instead of reporting numbers that look exact.

  scene_cuts      hard cuts between shots (colour histogram jump)
  camera_motion   how much the camera zoomed and panned (feature tracking)
  pitch_view      is this a view down the pitch? (beige strip on green grass)
  detect_wicket   LED stumps / zing bails lighting up at the batter's end

A wicket is only reported from a pitch view, at the batter's stumps, when lit
pixels appear where there were none and stay lit. It is always marked for the
operator to confirm; wooden stumps (no lights) are not detected.
"""
import math

import cv2
import numpy as np

CUT_DIST = 0.35          # Bhattacharyya distance between consecutive frames
MOVING_ZOOM = 0.10       # >10 % zoom change during the delivery
MOVING_PAN = 0.25        # camera panned by >25 % of the frame width


def _hist(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def scene_cuts(colors):
    """Indices of frames that start a new shot (never 0)."""
    cuts, prev = [], None
    for i, f in enumerate(colors):
        h = _hist(f)
        if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_BHATTACHARYYA) > CUT_DIST:
            cuts.append(i)
        prev = h
    return cuts


def scenes(n, cuts, times):
    """[{i0, i1, start, end}] with i1 exclusive. Flash frames (<3 frames) are merged."""
    edges = [0] + [c for c in cuts if 0 < c < n] + [n]
    out = []
    for a, b in zip(edges, edges[1:]):
        if out and b - a < 3:
            out[-1]['i1'] = b
            continue
        out.append({'i0': a, 'i1': b})
    for s in out:
        s['start'] = round(float(times[s['i0']]), 3)
        s['end'] = round(float(times[s['i1'] - 1]), 3)
    return out


def _affine(a, b):
    pts = cv2.goodFeaturesToTrack(a, 300, 0.01, 8)
    if pts is None or len(pts) < 20:
        return None
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None)
    ok = st.ravel() == 1
    if ok.sum() < 15:
        return None
    m, _ = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=2)
    return m


def camera_motion(grays, i0, i1):
    """Total zoom and pan of the camera between frames i0..i1-1.

    Returns {zoomPct, panPct, measured, moving}. A still phone on a tripod gives
    ~0; a TV camera following the bowler gives tens of percent."""
    # estimateAffinePartial2D(RANSAC) is randomised; seed it so the same clip
    # always reports the same zoom/pan (and never flips the "moving" check).
    cv2.setRNGSeed(0)
    i0, i1 = max(0, i0), min(len(grays), i1)
    w = grays[0].shape[1]
    log_zoom, measured, steps = 0.0, 0, 0
    max_zoom = max_pan = 0.0
    px = py = 0.0
    for i in range(i0 + 1, i1):
        steps += 1
        m = _affine(grays[i - 1], grays[i])
        if m is None:
            continue
        measured += 1
        z = math.hypot(m[0, 0], m[1, 0])
        if z > 0:
            log_zoom += math.log(z)
            max_zoom = max(max_zoom, abs(log_zoom))
        # Net drift, not path length: hand shake goes back and forth, a TV
        # camera following the bowler keeps going one way.
        px += m[0, 2]
        py += m[1, 2]
        max_pan = max(max_pan, math.hypot(px, py) / w)
    zoom_pct = (math.exp(max_zoom) - 1) * 100
    out = {'zoomPct': round(zoom_pct, 1), 'panPct': round(max_pan * 100, 1),
           'measured': round(measured / steps, 2) if steps else 0.0}
    out['moving'] = bool(measured >= max(3, steps * 0.5) and (max_zoom > math.log(1 + MOVING_ZOOM) or max_pan > MOVING_PAN))
    return out


def pitch_view(hsv):
    """The pitch strip in a view down the pitch, or None.

    The strip is the largest beige region, narrower at the far end, with green
    grass on both sides of it. Wooden planks, skin and sand fail the grass test."""
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    beige = ((hh >= 8) & (hh <= 32) & (ss >= 25) & (ss <= 140) & (vv >= 120)).astype(np.uint8)
    beige = cv2.morphologyEx(beige, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    beige = cv2.morphologyEx(beige, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(beige, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, 4]))
    H, W = beige.shape
    x, y, bw, bh, area = [int(v) for v in st[k]]
    if area < 0.01 * H * W or bh < 40:
        return None
    comp = lab == k
    ys = np.where(comp.any(1))[0]
    pad = max(2, int(0.03 * (ys[-1] - ys[0])))
    top, bot = int(ys[0] + pad), int(ys[-1] - pad)
    if bot <= top:
        return None
    tx = np.where(comp[top])[0]
    bx = np.where(comp[bot])[0]
    if len(tx) < 2 or len(bx) < 2:
        return None
    tw, bwid = int(tx[-1] - tx[0]), int(bx[-1] - bx[0])
    if tw < 20 or tw >= bwid * 0.95:
        return None                         # not a strip seen from one end
    # Grass: green, or yellow-green and far more saturated than the pitch
    # (broadcast colour grading often warms the outfield).
    green = (((hh >= 35) & (hh <= 90) & (ss >= 50)) | ((hh >= 26) & (hh < 35) & (ss >= 145))) & (vv >= 50)
    if green.mean() < 0.2:
        return None
    # Grass along both edges of the strip (sampled rows; players may cover some).
    hits = total = 0
    for r in np.linspace(top, bot, 12).astype(int):
        xs = np.where(comp[r])[0]
        if len(xs) < 2:
            continue
        for a, b in ((xs[0] - 30, xs[0] - 6), (xs[-1] + 6, xs[-1] + 30)):
            a, b = max(0, a), min(W, b)
            if b - a < 6:
                continue
            total += 1
            hits += green[r, a:b].mean() > 0.5
    if total < 8 or hits / total < 0.6:
        return None
    return {'top': top, 'bot': bot, 'topWidth': tw, 'botWidth': bwid,
            'topCentre': float(tx[0] + tx[-1]) / 2.0}


def _lit(hsv):
    """LED stumps and zing bails: saturated red/orange/yellow, very bright."""
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (((hh <= 30) | (hh >= 170)) & (ss > 150) & (vv > 200)).astype(np.uint8)


def stumps_box(view):
    """Where the batter's stumps are: the middle of the far end of the strip."""
    w = view['topWidth']
    return (int(view['topCentre'] - 0.35 * w), int(view['top'] - 0.6 * w),
            int(view['topCentre'] + 0.35 * w), int(view['top'] + 0.05 * w))


def detect_wicket(colors, times, cut_list=()):
    """First moment the batter's stumps light up, or None.

    Counts lit pixels in the stumps box of every pitch-view frame. A wicket is
    a jump well above the last third of a second at that spot that stays lit in
    at least two of the next three frames. The baseline restarts at every cut."""
    n = len(colors)
    cut_set = set(cut_list)
    lit = [None] * n
    boxes = [None] * n
    for i, f in enumerate(colors):
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        view = pitch_view(hsv)
        if view is None:
            continue
        x0, y0, x1, y1 = stumps_box(view)
        H, W = hsv.shape[:2]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        lit[i] = int(_lit(hsv[y0:y1, x0:x1]).sum())
        boxes[i] = (x0, y0, x1, y1)
    start = 0
    for i in range(n):
        if i in cut_set:
            start = i
        v = lit[i]
        if v is None:
            continue
        prev = [x for x in lit[max(start, i - 10):i] if x is not None]
        if len(prev) < 5:
            continue
        base = float(np.median(prev))
        thr = max(20.0, 3 * base + 10)
        nxt = [x for j, x in enumerate(lit[i + 1:i + 4], start=i + 1) if x is not None and j not in cut_set]
        if v >= thr and sum(1 for x in nxt if x >= 0.6 * thr) >= 2:
            x0, y0, x1, y1 = boxes[i]
            strength = min(1.0, v / (thr * 2))
            return {'kind': 'bowled', 'cue': 'stumps lit', 't': round(float(times[i]), 3), 'frame': i,
                    'box': [x0, y0, x1, y1], 'litPx': v, 'baselinePx': round(base, 1),
                    'confidence': round(0.5 + 0.4 * strength, 2)}
    return None

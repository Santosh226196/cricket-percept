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

from turbo import pmap

CUT_DIST = 0.35          # Bhattacharyya distance between consecutive frames
MOVING_ZOOM = 0.10       # >10 % zoom change during the delivery
MOVING_PAN = 0.25        # camera panned by >25 % of the frame width


def _hist(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def _norm_gray(frame):
    """Brightness-invariant structural representation for cut detection."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (160, 90), interpolation=cv2.INTER_AREA)
    # Local contrast normalization makes exposure flicker/global brightness changes less dominant.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g = clahe.apply(g)
    return g


def _structural_change(a, b):
    """Return (mean_abs_diff, changed_fraction, edge_diff_fraction, ncc).

    All metrics are on normalized grayscale/edges so global exposure flicker is suppressed.
    A real camera cut changes structure across most of the frame.
    """
    if a is None or b is None or a.shape != b.shape:
        return 1.0, 1.0, 1.0, -1.0
    af = a.astype(np.float32)
    bf = b.astype(np.float32)
    # normalize mean/std to reduce residual brightness/gain shifts
    af = (af - af.mean()) / (af.std() + 1e-6)
    bf = (bf - bf.mean()) / (bf.std() + 1e-6)
    diff = np.abs(af - bf)
    mean_diff = float(diff.mean())
    changed_frac = float((diff > 0.75).mean())  # most-of-frame structural change
    # edge structure comparison
    ea = cv2.Canny(a, 40, 120)
    eb = cv2.Canny(b, 40, 120)
    edge_diff = float((ea != eb).mean())
    # normalized cross-correlation: real cut -> near 0/negative; exposure flicker keeps structure -> positive.
    ncc = float((af * bf).mean())
    return mean_diff, changed_frac, edge_diff, ncc


def scene_cuts(colors):
    """Indices of frames that start a new shot (never 0).

    Brightness-invariant: uses normalized grayscale + edge structure and requires
    structural change across most of the frame, so auto-exposure flicker does not
    look like an edited cut.
    """
    cuts, prev = [], None
    prev_g = None
    changes = []
    for i, (h, g) in enumerate(pmap(lambda f: (_hist(f), _norm_gray(f)), colors)):
        if prev is not None:
            hist_dist = cv2.compareHist(prev, h, cv2.HISTCMP_BHATTACHARYYA)
            mean_diff, changed_frac, edge_diff, ncc = _structural_change(prev_g, g)
            # Real cut: large histogram change AND structural change over most of frame.
            # Exposure flicker can move histograms/edges locally but keeps global structure (high NCC).
            # Calibrated: real hard cut (Gill->SubJuniors concat, ~2s join) gives
            # hist~0.71 mean~0.79 changed~0.43 edge~0.36 ncc~0.46.
            # Teams exposure/zoom jumps in same continuous shot can be hist~0.81 mean~0.64 changed~0.34 edge~0.19 ncc~0.62,
            # so require stronger structural replacement (edge/mean/changed) and lower NCC.
            structural = hist_dist > 0.55 and mean_diff > 0.72 and edge_diff > 0.25 and changed_frac > 0.35 and ncc < 0.60
            # Cut to (or from) a flat graphic / colour card: nothing in common
            # in colour or structure, but too few edges for the edge test.
            # Exposure flicker never moves the hue histogram this far.
            card = hist_dist > 0.85 and ncc < 0.30 and mean_diff > 0.70
            if structural or card:
                cuts.append(i)
            changes.append((i, mean_diff, changed_frac, edge_diff, ncc))
        prev = h
        prev_g = g
    # Two takes of the same place have the same colours, so the histogram says
    # nothing: the whole picture jumps once, between frames that hardly change.
    # A pan or a shaking camera changes the frames around it as well.
    for n, (i, mean_diff, changed_frac, edge_diff, ncc) in enumerate(changes):
        beside = [c[1] for c in changes[max(0, n - 3):n] + changes[n + 1:n + 4]]
        if i not in cuts and len(beside) >= 3 and mean_diff > 0.65 and changed_frac > 0.33 and edge_diff > 0.25 \
                and ncc < 0.60 and mean_diff > 2.5 * max(beside):
            cuts.append(i)
    return sorted(cuts)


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


def _norm_motion(frame):
    # Exposure-invariant frame for motion estimation (keeps resolution).
    if frame is None:
        return None
    g = frame
    if len(g.shape) == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g = clahe.apply(g)
    g = g.astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-6)
    g = np.clip((g * 32.0) + 127.0, 0, 255).astype(np.uint8)
    return g


def _phase_shift(a, b):
    # Fallback translation estimate (pixels) on normalized frames.
    try:
        aa = a.astype(np.float32)
        bb = b.astype(np.float32)
        (dx, dy), _resp = cv2.phaseCorrelate(aa, bb)
        return float(dx), float(dy)
    except Exception:
        return 0.0, 0.0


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


def _steps(grays, i0, i1, block=48):
    """(picture, movement since the one before) for each frame, a block at a time
    so a long clip does not hold every normalised picture in memory."""
    last = None
    for a in range(i0, i1, block):
        norms = pmap(_norm_motion, grays[a:min(i1, a + block)])
        before = [last] + norms[:-1]
        yield from zip(norms, pmap(lambda p: None if p[0] is None else _affine(*p), list(zip(before, norms))))
        last = norms[-1]


def camera_motion(grays, i0, i1):
    """Total zoom and pan of the camera between frames i0..i1-1.

    Exposure-invariant: uses CLAHE+mean/std normalized frames and phase-correlation
    fallback for translation. Impossible values are treated as measurement failure.
    """
    cv2.setRNGSeed(0)
    i0, i1 = max(0, i0), min(len(grays), i1)
    if i1 - i0 < 2:
        return {'zoomPct': 0.0, 'panPct': 0.0, 'measured': 0.0, 'moving': False, 'ok': False, 'reason': 'too few frames'}
    h, w = grays[0].shape[:2]
    log_zoom, measured, steps = 0.0, 0, 0
    max_zoom = max_pan = 0.0
    px = py = 0.0
    last_norm = None
    unreliable = 0
    for cur, m in _steps(grays, i0, i1):
        if last_norm is None:
            last_norm = cur
            continue
        steps += 1
        if m is None:
            dx, dy = _phase_shift(last_norm, cur)
            if abs(dx) > w or abs(dy) > h:
                unreliable += 1
                last_norm = cur
                continue
            measured += 1
            px += dx
            py += dy
            max_pan = max(max_pan, math.hypot(px, py) / max(w, 1))
            last_norm = cur
            continue
        measured += 1
        z = math.hypot(m[0, 0], m[1, 0])
        if (not math.isfinite(z)) or z <= 0.2 or z >= 5.0 or abs(m[0, 2]) > w * 2 or abs(m[1, 2]) > h * 2:
            unreliable += 1
            last_norm = cur
            continue
        log_zoom += math.log(z)
        max_zoom = max(max_zoom, abs(log_zoom))
        px += m[0, 2]
        py += m[1, 2]
        max_pan = max(max_pan, math.hypot(px, py) / max(w, 1))
        last_norm = cur
    zoom_pct = (math.exp(max_zoom) - 1) * 100
    pan_pct = max_pan * 100
    out = {
        'zoomPct': round(zoom_pct, 1) if math.isfinite(zoom_pct) else None,
        'panPct': round(pan_pct, 1) if math.isfinite(pan_pct) else None,
        'measured': round(measured / steps, 2) if steps else 0.0,
        'unreliable': unreliable,
    }
    # Impossible values = measurement failed, never "camera moving".
    if (not math.isfinite(zoom_pct)) or (not math.isfinite(pan_pct)) or zoom_pct > 100 or pan_pct > 100:
        out['moving'] = False
        out['ok'] = False
        out['reason'] = 'camera-motion measurement failed (exposure/flicker or unstable affine estimate)'
        return out
    enough = measured >= max(3, steps * 0.5)
    out['moving'] = bool(enough and (max_zoom > math.log(1 + MOVING_ZOOM) or max_pan > MOVING_PAN))
    out['ok'] = True
    out['reason'] = None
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

    def look(f):
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        view = pitch_view(hsv)
        if view is None:
            return None
        x0, y0, x1, y1 = stumps_box(view)
        H, W = hsv.shape[:2]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 6 or y1 - y0 < 6:
            return None
        return int(_lit(hsv[y0:y1, x0:x1]).sum()), (x0, y0, x1, y1)

    for i, seen in enumerate(pmap(look, colors)):
        if seen:
            lit[i], boxes[i] = seen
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

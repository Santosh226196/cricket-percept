"""Link blobs into tracks and pick the most ball-like one (port of autoDetect.js)."""
import math
import numpy as np
from detect import candidates


def build_tracks(frames, times, w, max_gap=3, min_points=5):
    max_step = w * 0.22
    tracks = []
    for i, cands in enumerate(frames):
        pairs = []
        for ti, tr in enumerate(tracks):
            last = tr[-1]
            gap = i - last['i']
            if gap > max_gap:
                continue
            px, py, gate = last['u'], last['v'], max_step * gap
            if len(tr) > 1:
                prev = tr[-2]
                k = gap / (last['i'] - prev['i'])
                px = last['u'] + (last['u'] - prev['u']) * k
                py = last['v'] + (last['v'] - prev['v']) * k
                speed = math.hypot(last['u'] - prev['u'], last['v'] - prev['v']) / (last['i'] - prev['i'])
                gate = max(8, 0.45 * speed * gap + 6)
            for ci, c in enumerate(cands):
                d = math.hypot(c['u'] - px, c['v'] - py)
                if d <= gate:
                    pairs.append((d, ti, ci))
        pairs.sort()
        used_t, used_c = set(), set()
        for _, ti, ci in pairs:
            if ti in used_t or ci in used_c:
                continue
            used_t.add(ti); used_c.add(ci)
            tracks[ti].append({**cands[ci], 'i': i, 't': times[i]})
        for ci, c in enumerate(cands):
            if ci not in used_c:
                tracks.append([{**c, 'i': i, 't': times[i]}])
    return [t for t in tracks if len(t) >= min_points]


def pick_ball_track(tracks, w):
    best = None
    for p in tracks:
        first, last = p[0], p[-1]
        net = math.hypot(last['u'] - first['u'], last['v'] - first['v'])
        path = sum(math.hypot(p[k]['u'] - p[k - 1]['u'], p[k]['v'] - p[k - 1]['v']) for k in range(1, len(p)))
        if net < w * 0.12 or path == 0 or net / path < 0.8:
            continue
        ts = np.array([q['t'] - first['t'] for q in p])
        res = 0.0
        for key in ('u', 'v'):
            vals = np.array([q[key] for q in p])
            fit = np.polyval(np.polyfit(ts, vals, 2), ts)
            res += float(np.mean((vals - fit) ** 2))
        rms = math.sqrt(res)
        coverage = len(p) / (last['i'] - first['i'] + 1)
        score = (len(p) * net / w) * coverage / (1 + rms)
        if best is None or score > best['score']:
            best = {'pts': p, 'score': score, 'rms': rms, 'coverage': coverage}
    return best


def analyze(grays, times, w, colors=None, detector=None):
    """grays: list of 2-D uint8 arrays, times: seconds. Returns best track dict or None.

    ``colors`` + ``detector`` enable the optional local YOLO path. If the model
    cannot produce a stable track we fall back to motion instead of losing the ball.
    """
    if detector is not None and getattr(detector, 'available', False) and colors:
        model_frames = [detector.detect(c) for c in colors]
        best = pick_ball_track(build_tracks(model_frames, times, w, min_points=3), w)
        if best:
            best['detector'] = detector.kind
            return best
    cands = [[]]
    for i in range(1, len(grays) - 1):
        cands.append(candidates(grays[i - 1], grays[i], grays[i + 1]))
    cands.append([])
    best = pick_ball_track(build_tracks(cands, times, w), w)
    if best:
        best['detector'] = 'motion'
    return best

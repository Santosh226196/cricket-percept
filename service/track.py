"""Link blobs into tracks and pick the most ball-like one (port of autoDetect.js)."""
import math
import numpy as np
from detect import candidates


def build_tracks(frames, times, w, max_gap=5, min_points=3, single_gap=None):
    """single_gap: a lone point links only to a blob at most this many frames
    later (None = max_gap). A stale lone blob otherwise steals the first point
    of a fast shot and bends its prediction."""
    max_step = w * 0.28
    tracks = []      # still open: last point within max_gap frames
    done = []        # closed: can never be extended again
    born = {}        # creation order, so the output order is unchanged
    for i, cands in enumerate(frames):
        # Close stale tracks once, instead of re-checking every track ever made
        # (a panning TV camera makes thousands of blobs: that was quadratic).
        keep = []
        for tr in tracks:
            (keep if i - tr[-1]['i'] <= max_gap else done).append(tr)
        tracks = keep
        pairs = []
        for ti, tr in enumerate(tracks):
            last = tr[-1]
            gap = i - last['i']
            px, py, gate = last['u'], last['v'], max_step * gap
            if len(tr) == 1 and single_gap is not None and gap > single_gap:
                continue
            if len(tr) > 1:
                prev = tr[-2]
                k = gap / max(1, (last['i'] - prev['i']))
                px = last['u'] + (last['u'] - prev['u']) * k
                py = last['v'] + (last['v'] - prev['v']) * k
                speed = math.hypot(last['u'] - prev['u'], last['v'] - prev['v']) / max(1, (last['i'] - prev['i']))
                gate = max(10, 0.65 * speed * gap + 10)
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
                tr = [{**c, 'i': i, 't': times[i]}]
                born[id(tr)] = len(born)
                tracks.append(tr)
    return [t for t in sorted(done + tracks, key=lambda t: born[id(t)]) if len(t) >= min_points]


def pick_ball_track(tracks, w):
    best = None
    for p in tracks:
        first, last = p[0], p[-1]
        net = math.hypot(last['u'] - first['u'], last['v'] - first['v'])
        path = sum(math.hypot(p[k]['u'] - p[k - 1]['u'], p[k]['v'] - p[k - 1]['v']) for k in range(1, len(p)))
        # A blob track must cross the frame (12% of its width, mostly one
        # way). A track the ball MODEL confirmed in most frames may move far
        # less: filmed from behind the stumps a delivery runs along the line
        # of sight and only shrinks (IMG_3235: 48 px sideways, while the
        # moving shadow of the bowler won). Its up-then-down (dip to the
        # bounce) is allowed too.
        model = sum(1 for q in p if q.get('source') == 'yolo') / len(p)
        confs = [float(q.get('conf', 0) or 0) for q in p if q.get('source') == 'yolo']
        confirmed = len(p) >= 6 and model >= 0.7 and confs and float(np.mean(confs)) >= 0.4
        min_net, min_ratio = (0.04, 0.3) if confirmed else (0.12, 0.8)
        if net < w * min_net or path == 0 or net / path < min_ratio:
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

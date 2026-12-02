"""Live-tablet metrics: pace and a 2-D shot/run estimate. No cloud, no keys.

Pace is projected from the tracked segment to a full frame crossing instead of
assuming every short clip contains the entire 20.12 m pitch (that read tiny
slices of flight as 300+ km/h). PACE_MODE=full restores the old assumption.
"""
import math
import os

PITCH_M = float(os.getenv('PITCH_M', '20.12'))
FRAME_W = float(os.getenv('FRAME_W', '360'))
FRAME_H = float(os.getenv('FRAME_H', '640'))
BALL_D = 0.0713


def _sorted(track):
    return sorted(track.get('pts') or [], key=lambda p: p.get('t', 0))


def _linfit(ts, vs):
    n = len(ts)
    if n < 2:
        return None
    mt, mv = sum(ts) / n, sum(vs) / n
    den = sum((t - mt) ** 2 for t in ts)
    if den <= 0:
        return None
    b = sum((t - mt) * (v - mv) for t, v in zip(ts, vs)) / den
    return {'a': mv - b * mt, 'b': b}


def pace(track, pitch_m=PITCH_M, width=None, height=None, mode=None):
    """Return pace km/h plus the method used, or None for an unusable track."""
    pts = _sorted(track)
    if len(pts) < 2:
        return None
    dt = pts[-1]['t'] - pts[0]['t']
    if dt <= 0:
        return None
    w = width or FRAME_W
    h = height or FRAME_H
    mode = mode or os.getenv('PACE_MODE', 'frame')

    du = pts[-1].get('u', 0) - pts[0].get('u', 0)
    dv = pts[-1].get('v', 0) - pts[0].get('v', 0)
    if abs(dv) >= abs(du):
        slope, extent, axis = dv / dt, h, 'vertical'
    else:
        slope, extent, axis = du / dt, w, 'horizontal'

    if mode == 'full' or abs(slope) < 5:
        full_dt = dt
        method = 'full-pitch'
    else:
        full_dt = extent / abs(slope)          # time to cross the whole frame
        method = 'frame-projected'
    if full_dt <= 0:
        return None
    kmh = pitch_m / full_dt * 3.6
    coverage = float(track.get('coverage', 0) or 0)
    trusted = 30 <= kmh <= 190 and len(pts) >= 8 and coverage >= 0.6
    return {'kmh': round(kmh, 1), 'dt': round(dt, 3), 'full_dt': round(full_dt, 3),
            'points': len(pts), 'coverage': round(coverage, 2),
            'method': f'{method}-{axis}', 'trusted': bool(trusted)}


def shot_from_track(track, width=None, height=None, pace_kmh=None):
    """Heuristic 2-D bat-contact/run estimate for the live tablet.

    A bounce is the lowest point in the image (max v); bat contact is where the
    ball starts rising again. Reach and rise after contact decide the run value.
    Full physics classification happens in the browser video tool; this is an
    honest, labelled live estimate — not a fake fixed '1 run'.
    """
    pts = _sorted(track)
    if len(pts) < 8:
        return None
    w, h = width or FRAME_W, height or FRAME_H
    vs = [p.get('v', 0) for p in pts]
    bounce = max(range(len(pts)), key=lambda i: vs[i])
    contact = None
    for i in range(bounce + 1, len(pts) - 2):
        if vs[i + 2] < vs[i] - 6:
            contact = i
            break
    if contact is None:
        return {'runs': 0, 'label': 'DOT BALL', 'direction': 'no bat contact',
                'elevation': 'no lift', 'confidence': .6, 'method': '2d-heuristic'}

    post = pts[contact:]
    du = abs(post[-1].get('u', 0) - post[0].get('u', 0)) / w
    dv = abs(post[-1].get('v', 0) - post[0].get('v', 0)) / h
    reach = max(du, dv)
    rise = (max(p.get('v', 0) for p in post) - min(p.get('v', 0) for p in post)) / h
    if reach >= .8 and rise >= .22:
        runs, label = 6, 'SIX'
    elif reach >= .8:
        runs, label = 4, 'FOUR'
    elif reach >= .42 or (reach >= .30 and (pace_kmh or 0) >= 120):
        runs, label = 2, 'TWO RUNS'
    elif reach >= .14:
        runs, label = 1, 'ONE RUN'
    else:
        runs, label = 0, 'DOT BALL'
    side = 'off' if post[-1].get('u', 0) >= post[0].get('u', 0) else 'leg'
    elevation = 'high' if rise >= .3 else 'flat' if rise < .1 else 'medium'
    return {'runs': runs, 'label': label, 'direction': f'{side} side',
            'elevation': f'{elevation} bounce', 'reach': round(reach, 2),
            'confidence': round(min(.95, .45 + reach * .5), 2), 'method': '2d-heuristic'}

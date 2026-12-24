"""Follow a white ball from the hand to the bat and off it.

A white ball has no colour of its own: lines, pads, gloves, stumps and the bat
are as white as it is. Two things set it apart. It is whiter than what was in
the same place just before and just after (ball_colour.ColourSeeker, 'white'),
and it flies: bowled away from a camera behind the bowler it falls down the
picture while it shrinks evenly, which nothing else in a net does.

The way in is looked for on its own, because it is the only part that can be
told from everything else that is white and moves. What follows is then read as
the straight pieces that start where the piece before ended: one off the pitch,
one off the bat. Bounce and contact are where two pieces meet. Every point is a
blob that was seen; a piece that was not seen is left out, not drawn.
"""
import math

import numpy as np

NEAR = 0.008            # of the picture width: a ball still close to the camera
REACH = 0.14            # s without the ball after which it is lost
SHRINK = 1.4            # it is bowled away from the camera: this much smaller at the end of its way in
MIN_IN = 6              # points of a way in
FAR = 0.0045            # of the picture width: smaller than this it cannot be told from noise
FALL = 0.07             # of the picture width it drops on its way in


def _near(blobs, u, v, d, tol):
    best = None
    for b in blobs:
        miss = math.hypot(b['u'] - u, b['v'] - v)
        # A ball a few pixels wide is measured to a pixel or two at best.
        if miss <= tol and (0.55 <= b['d'] / d <= 1.6 or abs(b['d'] - d) <= 2.5 and 0.45 <= b['d'] / d <= 2.0):
            cost = miss + 6 * abs(math.log(b['d'] / d))
            if best is None or cost < best[0]:
                best = (cost, b)
    return best and best[1]


def _steady(a, b, c):
    """Three points of one flight: it neither stops nor bolts from one frame to the next."""
    (i, p), (j, q), (k, r) = a, b, c
    before, after = [math.hypot(y['u'] - x['u'], y['v'] - x['v']) / n for x, y, n in ((p, q, j - i), (q, r, k - j))]
    return 0.85 * before - 1.5 <= after <= 1.25 * before + 1.5


def _grow(frames, path, step, skip=2, steady=False):
    """Carry a path on, frame by frame, where its speed and its change of speed point.
    At most `skip` frames in a row may miss it."""
    while True:
        (i, a), (j, b), (k, c) = path[-1], path[-2], path[-3]
        f1, f2 = abs(i - j), abs(j - k)
        vu, vv = (a['u'] - b['u']) / f1, (a['v'] - b['v']) / f1
        au = (vu - (b['u'] - c['u']) / f2) / ((f1 + f2) / 2)
        av = (vv - (b['v'] - c['v']) / f2) / ((f1 + f2) / 2)
        found = None
        for g in range(1, skip + 2):
            n = i + step * g
            if not 0 <= n < len(frames):
                break
            tol = 1.5 + 0.3 * math.hypot(vu, vv) * g
            for q in (0.8, 0.0):
                found = _near(frames[n], a['u'] + vu * g + q * au * g * g, a['v'] + vv * g + q * av * g * g, a['d'], tol)
                if found and steady and not _steady(path[-2], path[-1], (n, found)):
                    found = None
                if found:
                    break
            if found:
                path.append((n, found))
                break
        if not found:
            break
    return path


def _way_in(p, w):
    """How surely this path is a ball bowled away from the camera, or None."""
    if len(p) < MIN_IN:
        return None
    t, u, v, d = [np.array([q[k] for q in p], float) for k in ('t', 'u', 'v', 'd')]
    if len(p) / (p[-1]['i'] - p[0]['i'] + 1) < 0.6 or not 0.12 <= t[-1] - t[0] <= 1.3:
        return None
    if v[-1] - v.min() < FALL * w or v[-1] < v.max() - 0.02 * w:
        return None
    if np.median(d[:3]) < SHRINK * np.median(d[-3:]) or np.median(d[-3:]) < FAR * w:
        return None
    # At an even speed 1/size grows in a straight line.
    if np.corrcoef(t, 1 / d)[0, 1] < 0.85:
        return None
    x = t - t.mean()
    miss = max(float(np.sqrt(np.mean((np.polyval(np.polyfit(x, y, 3 if len(p) >= 8 else 2), x) - y) ** 2))) for y in (u, v))
    if miss > 0.006 * w:
        return None
    return len(p) * min(1.0, math.hypot(u[-1] - u[0], v[-1] - v[0]) / (0.3 * w)) * float(np.median(d[:3]) / np.median(d[-3:])) / (1 + miss)


def _ways_in(frames, times, w):
    """[(score, path)] of every ball seen coming down the pitch, best first."""
    out, used = [], set()
    for i in range(len(frames) - 2):
        for p in frames[i]:
            if p['d'] < NEAR * w:
                continue
            for q in frames[i + 1]:
                far = math.hypot(q['u'] - p['u'], q['v'] - p['v'])
                if not 0.4 * p['d'] <= far <= 0.14 * w or not 0.65 <= q['d'] / p['d'] <= 1.3 or (id(p), id(q)) in used:
                    continue
                r = _near(frames[i + 2], 2 * q['u'] - p['u'], 2 * q['v'] - p['v'], q['d'], 1.5 + 0.3 * far)
                if not r:
                    continue
                ahead = _grow(frames, [(i, p), (i + 1, q), (i + 2, r)], 1)
                path = _grow(frames, ahead[:3][::-1], -1)[::-1] + ahead[3:]
                used.update((id(a[1]), id(b[1])) for a, b in zip(path, path[1:]))
                pts = [{**b, 'i': n, 't': times[n]} for n, b in path]
                best = None
                # It may have started on the bowler's hand or run on into something white: take the stretch that flies.
                for a in range(0, max(1, len(pts) - MIN_IN + 1)):
                    for b in range(len(pts), max(a + MIN_IN, len(pts) - 6) - 1, -1):
                        s = _way_in(pts[a:b], w)
                        if s is not None and (best is None or s > best[0]):
                            best = (s, pts[a:b])
                if best:
                    out.append(best)
    out.sort(key=lambda x: -x[0])
    keep = []
    for s, p in out:
        if all(p[0]['t'] > o[-1]['t'] + 0.3 or p[-1]['t'] < o[0]['t'] - 0.3 for _, o in keep):
            keep.append((s, p))
    return keep


def _line(p):
    """(t0, u, v, speed u, speed v) through these points."""
    t = np.array([q['t'] for q in p])
    t0 = float(t.mean())
    fu, fv = [np.polyfit(t - t0, [q[k] for q in p], 1) for k in ('u', 'v')]
    return t0, float(fu[1]), float(fv[1]), float(fu[0]), float(fv[0])


def _at(line, t):
    t0, u, v, su, sv = line
    return u + su * (t - t0), v + sv * (t - t0)


def _meet(a, b, lo, hi):
    """(distance apart, t) where two pieces come closest between lo and hi."""
    ts = np.linspace(lo, hi, 25)
    gaps = [math.hypot(_at(a, t)[0] - _at(b, t)[0], _at(a, t)[1] - _at(b, t)[1]) for t in ts]
    k = int(np.argmin(gaps))
    return gaps[k], float(ts[k])


def _next_piece(frames, times, before, w, frame_s, allowed, least=3, steady=False):
    """The piece that starts where `before` ended, after one sharp turn.

    allowed(speed before, speed after) says which turns count. Returns
    (points, meeting time, line of its start) or None. At least `least` blobs
    must lie on it, and it has to meet the piece before. steady: nothing slows
    it down, as nothing slows a ball just hit (off the pitch it does slow down).
    """
    last = before[-1]
    line = _line(before[-3:])
    size = float(np.median([q['d'] for q in before[-4:]]))
    e, best = last['i'], None
    like = lambda b: 0.55 <= b['d'] / size <= 1.6 or abs(b['d'] - size) <= 2.0  # noqa: E731
    for i in range(e + 1, min(len(frames), e + 1 + max(2, int(round(REACH / frame_s))))):
        for p in filter(like, frames[i]):
            for j in (i + 1, i + 2):
                if j >= len(frames):
                    break
                dt = times[j] - times[i]
                for q in filter(like, frames[j]):
                    s = ((q['u'] - p['u']) / dt, (q['v'] - p['v']) / dt)
                    if math.hypot(*s) * frame_s < 0.35 * size or not allowed(line[3:], s):
                        continue
                    pair = [{**p, 'i': i, 't': times[i]}, {**q, 'i': j, 't': times[j]}]
                    first = _line(pair)
                    gap, t = _meet(line, first, last['t'], times[i])
                    if gap > 0.014 * w:
                        continue
                    path = [(i, p), (j, q)]
                    pace = math.hypot(*s) * frame_s
                    for g in (1, 2):
                        r = _near(frames[j + g], *_at(first, times[j + g]), q['d'], 2 + 0.25 * pace * g) if j + g < len(frames) else None
                        if r and not (steady and not _steady(*path, (j + g, r))):
                            path = _grow(frames, path + [(j + g, r)], 1, skip=1, steady=steady)
                            break
                    if steady:
                        # Off the bat it is soon hidden by the bowler: specks that happen to lie on its line are not it.
                        gone = next((n for n, (_, b) in enumerate(path) if b['d'] < 0.6 * size), len(path))
                        path = path[:gone]
                    if len(path) < least or len(path) < 3 and (j > i + 1 or i > e + 2):
                        continue                      # two points only count right where the ball should be
                    score = min(len(path), 5) - 0.25 * gap - (i - e - 1) - (j - i - 1) \
                        - 2.0 * (abs(math.log(p['d'] / size)) + abs(math.log(q['d'] / size)))
                    if best is None or score > best[0]:
                        best = (score, [{**b, 'i': n, 't': times[n]} for n, b in path], t, first)
    return best and best[1:]


def white_reads(frames, times, w):
    """Deliveries with a white ball: ball_colour.read_delivery's answer for each, best first."""
    if len(frames) < MIN_IN + 2:
        return []
    frame_s = float(np.median(np.diff(times)))
    reads = []
    for _, way in _ways_in(frames, times, w):
        pts, bounce, contact = list(way), None, None

        # Off the pitch: the fall is turned upwards, the sideways run stays.
        def off_pitch(a, b):
            return a[1] > 0 and -1.6 * a[1] <= b[1] <= 0.25 * a[1] and abs(b[0] - a[0]) <= 0.5 * math.hypot(*a) + 0.05 * w

        def off_bat(a, b):
            pace = math.hypot(*a)
            turn = math.hypot(b[0] - a[0], b[1] - a[1])
            return turn >= max(0.9 * pace, 0.25 * w) and math.hypot(*b) <= 8 * pace + w

        up = _next_piece(frames, times, way, w, frame_s, off_pitch)
        if up:
            piece, t, line = up
            u, v = _at(line, t)
            bounce = {'t': round(t, 4), 'u': u, 'v': v, 'd': way[-1]['d']}
            pts += piece
        hit = _next_piece(frames, times, pts, w, frame_s, off_bat, least=2, steady=True)
        if hit:
            piece, t, line = hit
            u, v = _at(line, t)
            contact = {'t': round(t, 4), 'u': u, 'v': v, 'd': pts[-1]['d'], 'kind': 'hit'}
            pts += piece
        reads.append({'pts': pts, 'bounceT': bounce and bounce['t'], 'contact': contact, 'landT': None,
                      'inUntil': way[-1]['t']})
    return reads

"""Analyse an uploaded clip frame by frame and return the ball's pixel track.

The browser samples frames while the video plays, so fast deliveries can lose
frames on slower phones. Here every decoded frame is used, and a YOLO ball model
(BALL_MODEL) replaces motion blobs when one is configured. The output is the
same pixel track the browser builds ({t, u, v, d} in the clip's own pixels), so
the web app runs the identical maths on it and nothing is duplicated.
"""
import math

import cv2
import numpy as np

from broadcast_video import camera_motion, detect_wicket, scene_cuts, scenes as split_scenes
from detect import candidates, colour_candidates, _colour_diff
from players import analyse_players
from batfirst import find_shot
from track import build_tracks, pick_ball_track

MAX_SECONDS = 20.0
# A real ball gives a handful of motion blobs per frame. Hundreds mean the whole
# picture is moving (TV camera zoom/pan): blobs there are noise, not a ball.
MAX_CANDIDATES = 150
WORK_WIDTH = 640
# Landscape clips get more width so a far-away ball (a few pixels at the far
# stumps) is not averaged away: same short side as a portrait clip at 640 wide.
LANDSCAPE_WIDTH = 960
# At most this many frames are kept: a long 60 fps phone clip (20 s = 1,200
# frames of 640 x 1138 colour) needs ~3.5 GB and gets the engine killed. Longer
# clips keep every 2nd (3rd, ...) frame instead.
MAX_FRAMES = 600


def clip_length(path):
    """(fps, seconds) from the file header, without decoding; (0, 0) if unknown."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return 0.0, 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return (fps, n / fps) if 5 <= fps <= 1000 and n > 0 else (0.0, 0.0)


def read_clip(path, width=WORK_WIDTH, max_seconds=MAX_SECONDS, start=0.0, stride=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    fps_assumed = not (5 <= fps <= 1000)
    if fps_assumed:
        fps = 30.0
    grays, colors, times = [], [], []
    src_w = src_h = None
    i = 0
    truncated = False
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
        i = int(start * fps)
    total = min(count, int(max_seconds * fps) + 1) - i if count > 0 else 0
    if stride is None:
        stride = max(1, -(-total // MAX_FRAMES)) if total > 0 else 1
    k = -1
    while True:
        k += 1
        if k % stride:
            if not cap.grab():      # skipped frame: decoded, never converted
                break
            i += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        if src_w is None:
            src_h, src_w = frame.shape[:2]
            if width == WORK_WIDTH and src_w > src_h:
                width = min(src_w, LANDSCAPE_WIDTH)
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        t = ms / 1000.0 if ms and ms > 0 else i / fps
        if t > max_seconds:
            truncated = True
            break
        scale = width / float(src_w)
        small = cv2.resize(frame, (width, max(1, int(round(src_h * scale)))), interpolation=cv2.INTER_AREA)
        colors.append(small)
        grays.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        times.append(t)
        i += 1
    cap.release()
    if not grays:
        return None
    # Some containers report no timestamps: rebuild them from the frame rate.
    times_rebuilt = len(set(times)) < len(times) * 0.9 or any(b < a for a, b in zip(times, times[1:]))
    if times_rebuilt:
        times = [start + k * stride / fps for k in range(len(grays))]
        fps_kept = fps / stride
    else:
        fps_kept = fps / stride
    return {'grays': grays, 'colors': colors, 'times': times, 'fps': fps_kept, 'stride': stride,
            'fpsAssumed': fps_assumed, 'timesRebuilt': times_rebuilt, 'truncated': truncated,
            'width': src_w, 'height': src_h, 'scale': src_w / float(width)}


def _score(track, w):
    best = pick_ball_track([track], w)
    if not best:
        return None
    # Points the ball model confirmed are worth more than blobs: a run of
    # model-backed points is the ball, a run of colour flecks may be kit or shoes.
    seen = sum(1 for p in track if p.get('source') == 'yolo') / len(track)
    return best['score'] * (1 + 2 * seen)


def ranked_tracks(frames, times, w, min_points=5, limit=6):
    return [t for _, t, _ in scored_tracks(frames, times, w, min_points=min_points, limit=limit)]


def scored_tracks(frames, times, w, min_points=5, limit=6, segs=None, single_gap=None):
    """[(score, track, scene index)], best first. A track never crosses a camera cut."""
    segs = segs or [{'i0': 0, 'i1': len(frames)}]
    scored = []
    for k, sg in enumerate(segs):
        if sg['i1'] - sg['i0'] < 5:
            continue
        for t in build_tracks(frames[sg['i0']:sg['i1']], times[sg['i0']:sg['i1']], w, min_points=min_points,
                              single_gap=single_gap):
            sc = _score(t, w)
            if sc is not None:
                scored.append((sc, t, k))
    scored.sort(key=lambda x: -x[0])
    return scored[:limit]


def suppress_flicker(frames, w, h, cell=8, frac=0.12, min_hits=4):
    """Drop blobs at spots that keep firing all clip long (leaves in the wind,
    shimmering gravel, a flag). A ball passes any spot once or twice; noise
    returns in frame after frame. A still phone outdoors can give thousands of
    such blobs per frame, which used to bury the ball."""
    n = len(frames)
    if n < 10:
        return frames
    gw, gh = w // cell + 1, h // cell + 1
    hits = np.zeros((gh, gw), np.int32)
    for c in frames:
        seen = set()
        for b in c:
            seen.add((min(gh - 1, int(b['v'] // cell)), min(gw - 1, int(b['u'] // cell))))
        for y, x in seen:
            hits[y, x] += 1
    noisy = hits > max(min_hits, frac * n)
    if not noisy.any():
        return frames
    noisy = cv2.dilate(noisy.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return [[b for b in c if not noisy[min(gh - 1, int(b['v'] // cell)), min(gw - 1, int(b['u'] // cell))]]
            for c in frames]


def assist_window(tracks, times, h, before=1.3, after=0.25, limit=3):
    """Frames and image rows worth giving to the ball model: around the best
    colour/motion tracks, reaching back far enough to cover the delivery that
    came before a shot. The model costs ~0.2-0.7 s a frame, so not every frame."""
    if not tracks:
        return set(), (0, h)
    idx, vs = set(), []
    for tr in tracks[:limit]:
        t0, t1 = tr[0]['t'] - before, tr[-1]['t'] + after
        idx.update(i for i, t in enumerate(times) if t0 <= t <= t1)
        vs += [p['v'] for p in tr]
    pad = h * 0.3
    return idx, (int(max(0, min(vs) - pad)), int(min(h, max(vs) + pad)))


def model_frames(colors, assist, w, idx=None, rows=None):
    """Ball boxes from the assist model (working pixels), on the frames in `idx`
    and the image rows in `rows` (y0, y1); [] elsewhere. A box wider than 6% of
    the frame is a head or a shoe, not a ball."""
    out = []
    for i, c in enumerate(colors):
        if idx is not None and i not in idx:
            out.append([])
            continue
        y0, y1 = rows or (0, c.shape[0])
        found = assist.detect(c[y0:y1])
        out.append([{**m, 'v': m['v'] + y0} for m in found if m['d'] <= w * 0.06])
    return out


def merge_model(cands, model):
    """Model boxes first; a blob on the same ball is dropped, because the box
    gives a steadier position and size than a motion or colour blob."""
    if not model:
        return cands
    out = [dict(m) for m in model]
    for c in cands:
        if all(math.hypot(c['u'] - m['u'], c['v'] - m['v']) > max(6.0, m['d'] * 0.75) for m in model):
            out.append(c)
    return out


def steady_sizes(track):
    """Blob sizes jump frame to frame (2-10 px for one ball); model boxes do
    not. With three or more model points on a track, every other point takes its
    size from the model points around it in time (depth comes from this size)."""
    ms = [(p['t'], p['d']) for p in track if p.get('source') == 'yolo']
    if len(ms) < 3:
        return track
    ts, ds = np.array([m[0] for m in ms]), np.array([m[1] for m in ms])
    return [p if p.get('source') == 'yolo' else {**p, 'd': float(np.interp(p['t'], ts, ds))} for p in track]


def _gated_blob(colors, i, pred, radius, thr):
    """The moving blob nearest the predicted ball position in frame i, searched
    only inside a small window, so a very faint threshold stays safe."""
    h, w = colors[i].shape[:2]
    x0, x1 = int(max(0, pred[0] - radius)), int(min(w, pred[0] + radius + 1))
    y0, y1 = int(max(0, pred[1] - radius)), int(min(h, pred[1] + radius + 1))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    a, b, c = (colors[k][y0:y1, x0:x1] for k in (i - 1, i, i + 1))
    moved = ((_colour_diff(b, a) > thr) & (_colour_diff(b, c) > thr)).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(moved, connectivity=8)
    best = None
    for k in range(1, n):
        bw, bh, area = int(st[k][2]), int(st[k][3]), int(st[k][4])
        if area < 2 or area > 120 or max(bw, bh) > 4 * max(1, min(bw, bh)) + 4:
            continue
        u, v = x0 + float(cen[k][0]), y0 + float(cen[k][1])
        d = math.hypot(u - pred[0], v - pred[1])
        if d <= radius and (best is None or d < best[0]):
            best = (d, u, v, float(max(2.0, min(bw, bh))))
    return best


def extend_track(track, clip, times, thr=9, max_frames=45, max_miss=3):
    """Follow the ball past where the detectors lost it: predict the next
    position from the last steps and look only there, with a faint motion
    threshold. A ball the same colour as the pitch (a worn tennis ball over
    dust) is found this way, where a whole-frame search drowns in noise."""
    colors = clip['colors']
    n = len(colors)
    if len(track) < 4 or n < 5:
        return track, 0
    idx = [_frame_at(times, p['t']) for p in track]
    pts = {i: p for i, p in zip(idx, track)}
    added = 0
    for step in (1, -1):
        chain = sorted(pts) if step == 1 else sorted(pts, reverse=True)
        a, b = pts[chain[-2]], pts[chain[-1]]
        gap = max(1, abs(chain[-1] - chain[-2]))
        vu, vv = (b['u'] - a['u']) / gap, (b['v'] - a['v']) / gap
        i, last, miss, k = chain[-1], b, 0, 0
        while miss < max_miss and k < max_frames:
            i += step
            k += 1
            if i < 1 or i >= n - 1:
                break
            j = miss + 1
            pred = (last['u'] + vu * j, last['v'] + vv * j)
            radius = 6 + 0.8 * math.hypot(vu, vv) * j
            hit = _gated_blob(colors, i, pred, radius, thr)
            # A falling ball may have bounced: it then rises at a similar speed.
            # The bounce wins whenever it explains a blob at least as well.
            bounced = False
            if vv * step > 0.5:
                bpred = (last['u'] + vu * j, last['v'] - 0.85 * vv * j)
                bhit = _gated_blob(colors, i, bpred, radius, thr)
                if bhit is not None and (hit is None or bhit[0] <= hit[0]):
                    hit, bounced = bhit, True
            if hit is None:
                miss += 1
                continue
            _, u, v, d = hit
            if bounced:
                vv = -0.85 * vv
            nvu, nvv = (u - last['u']) / j, (v - last['v']) / j
            # Smooth the speed so one noisy blob does not steer the search.
            vu, vv = 0.5 * vu + 0.5 * nvu, 0.5 * vv + 0.5 * nvv
            last = {'t': float(times[i]), 'u': u, 'v': v, 'd': d, 'source': 'gated'}
            pts[i] = last
            miss = 0
            added += 1
    return [pts[i] for i in sorted(pts)], added


def _window_blobs(colors, i, centre, half, thr):
    """All small moving blobs in a square window (faint threshold)."""
    h, w = colors[i].shape[:2]
    x0, x1 = int(max(0, centre[0] - half)), int(min(w, centre[0] + half))
    y0, y1 = int(max(0, centre[1] - half)), int(min(h, centre[1] + half))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return []
    a, b, c = (colors[k][y0:y1, x0:x1] for k in (i - 1, i, i + 1))
    moved = ((_colour_diff(b, a) > thr) & (_colour_diff(b, c) > thr)).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(moved, connectivity=8)
    out = []
    for k in range(1, n):
        bw, bh, area = int(st[k][2]), int(st[k][3]), int(st[k][4])
        if 2 <= area <= 120 and max(bw, bh) <= 4 * max(1, min(bw, bh)) + 4:
            out.append({'u': x0 + float(cen[k][0]), 'v': y0 + float(cen[k][1]), 'area': area,
                        'd': float(max(2.0, min(bw, bh)))})
    return out


def shot_after(track, clip, times, thr=12, window_s=0.6):
    """The ball leaving the bat: after the followed delivery ends (at the bat),
    look in a window that grows from the contact point for a new run of ball
    positions that starts there. Returns the points to append, or []."""
    colors, n = clip['colors'], len(clip['colors'])
    last = track[-1]
    ic = _frame_at(times, last['t'])
    fps = (len(times) - 1) / max(1e-6, times[-1] - times[0])
    i_end = min(n - 1, ic + int(window_s * fps))
    if i_end - ic < 5:
        return []
    frames = [[] for _ in range(n)]
    for i in range(ic + 1, i_end):
        half = 30 + 14 * (i - ic)
        frames[i] = _window_blobs(colors, i, (last['u'], last['v']), min(half, 320), thr)
    w = colors[0].shape[1]
    best = None
    for t in build_tracks(frames, times, w, min_points=5, single_gap=1):
        k0 = _frame_at(times, t[0]['t'])
        # It must start at the bat: close to the contact point, soon after it.
        reach = 18 + 16 * max(1, k0 - ic)
        if k0 - ic > 6 or math.hypot(t[0]['u'] - last['u'], t[0]['v'] - last['v']) > reach:
            continue
        # And fly: overall it moves away from the contact point.
        if math.hypot(t[-1]['u'] - last['u'], t[-1]['v'] - last['v']) < 40:
            continue
        if best is None or len(t) > len(best):
            best = t
    return [{**p, 'source': 'shot-search'} for p in best] if best else []


def _frame_at(times, t):
    return min(range(len(times)), key=lambda i: abs(times[i] - t))


def _to_points(track, scale):
    return [{'t': round(float(p['t']), 4), 'u': float(p['u']) * scale, 'v': float(p['v']) * scale,
             'd': max(2.0, float(p['d']) * scale)} for p in track]


def _blob_pass(clip, grays, times, w, segs, assisted=None, cthr=18, mthr=22, both=False):
    """Colour blobs first (tennis or red ball), else motion blobs; with
    `assisted`, the ball model's boxes join the blobs of each frame.
    Returns (scored tracks, detector label, swamped frame count)."""
    mix = (lambda k, c: merge_model(c, assisted[k])) if assisted else (lambda k, c: c)  # noqa: E731
    h = grays[0].shape[0]
    try:
        # A coloured ball is found by colour AND motion: far fewer false blobs
        # than motion alone. Used when it gives a track.
        ccands = [[]] + [colour_candidates(grays[i - 1], clip['colors'][i], grays[i], grays[i + 1],
                                          prev_bgr=clip['colors'][i - 1], nxt_bgr=clip['colors'][i + 1], thr=cthr)
                         for i in range(1, len(grays) - 1)] + [[]]
        ccands = suppress_flicker(ccands, w, h)
        ccands = [mix(k, c if len(c) <= MAX_CANDIDATES else []) for k, c in enumerate(ccands)]
        scored = scored_tracks(ccands, times, w, min_points=4, segs=segs, single_gap=1)
    except Exception:  # noqa: BLE001 - fall back to motion blobs
        scored = []
    if scored and not both:
        return scored, 'colour+model' if assisted else 'colour', 0
    colour_scored = scored
    cands = [[]] + [candidates(grays[i - 1], grays[i], grays[i + 1], thr=mthr) for i in range(1, len(grays) - 1)] + [[]]
    cands = suppress_flicker(cands, w, h)
    swamped = sum(1 for c in cands if len(c) > MAX_CANDIDATES)
    cands = [mix(k, c if len(c) <= MAX_CANDIDATES else []) for k, c in enumerate(cands)]
    motion_scored = scored_tracks(cands, times, w, segs=segs)
    if both and _best_len(colour_scored) >= _best_len(motion_scored):
        return colour_scored, 'colour+model' if assisted else 'colour', 0
    return motion_scored, 'motion+model' if assisted else 'motion', swamped


def video_quality(clip):
    """Rough picture quality: sensor/compression noise (typical frame-to-frame
    change of still pixels), brightness and sharpness, from a few frames."""
    g = clip['grays']
    idx = list(range(1, len(g), max(1, len(g) // 12)))[:12]
    noise = float(np.median([np.median(cv2.absdiff(g[i], g[i - 1])) for i in idx])) if idx else 0.0
    light = float(np.mean([g[i].mean() for i in idx or [0]]))
    sharp = float(np.median([cv2.Laplacian(g[i], cv2.CV_64F).var() for i in idx or [0]]))
    small = min(clip['width'] or 0, clip['height'] or 0) < 360
    # Sharpness is reported only: a flat, clean scene (grass, sky) reads as "blurred".
    poor = noise >= 2.5 or light < 70 or small
    return {'noise': round(noise, 2), 'light': round(light, 1), 'sharpness': round(sharp, 1), 'small': small, 'poor': poor}


def enhanced_clip(clip, q):
    """A cleaned-up copy for a second look at a poor video: grain smoothed and
    dark footage lifted with a brightness curve (no local contrast, which would
    blow the grain up into thousands of false ball spots)."""
    dark = q['light'] < 90
    k = 5 if (q['noise'] >= 5 or dark) else 3
    lut = None
    if dark:
        # Gain then gamma: the mean goes to ~120 and shadows open up most.
        gain = min(4.0, 120.0 / max(1.0, q['light']))
        x = np.arange(256, dtype=np.float32) / 255.0
        lut = np.clip(255.0 * np.power(np.clip(x * gain, 0, 1), 0.8), 0, 255).astype(np.uint8)
    colors, grays = [], []
    for c in clip['colors']:
        c = cv2.GaussianBlur(c, (k, k), 0)
        if lut is not None:
            c = cv2.LUT(c, lut)
        colors.append(c)
        grays.append(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY))
    return {**clip, 'colors': colors, 'grays': grays}


def _best_len(scored):
    return max((len(t) for _, t, _ in scored), default=0)


PIECE_S = 5.0    # a long clip is read in pieces this long, each at the full frame rate (as one trimmed ball)


def _has_bounce(track, side=4):
    """The ball falls in the picture to a lowest point, then rises again."""
    vs = [p['v'] for p in track]
    if len(vs) < 2 * side + 1:
        return False
    j = max(range(len(vs)), key=lambda k: vs[k])
    return side <= j <= len(vs) - side - 1 and vs[j] - vs[j - side] > 3 and vs[j] - vs[j + side] > 3


def _piece_score(r):
    """How much a piece's answer looks like a ball that was bowled: a track
    that falls to a bounce and rises again, and the bat-first pass finding it."""
    if not r.get('ok'):
        return -1
    tracks = [r.get('points') or []] + list(r.get('alternatives') or [])
    best = max(len(t) + 150 * _has_bounce(t) for t in tracks)
    return best + 200 * bool(r.get('batFirst'))


def analyse_clip(path, detector=None, assist=None, piece=None):
    # A long high-frame-rate clip does not fit in memory at once, and keeping
    # only every 2nd frame loses a faint ball. Read it in 10 s pieces at the
    # full frame rate instead and keep the piece with the best ball.
    if piece is None:
        fps, dur = clip_length(path)
        dur = min(dur, MAX_SECONDS)
        if fps and dur * fps > MAX_FRAMES:
            best, results = None, []
            s0 = 0.0
            while s0 < dur - 1.0:
                s1 = min(dur, s0 + PIECE_S)
                r = analyse_clip(path, detector, assist, piece=(s0, s1))
                results.append(r)
                if best is None or _piece_score(r) > _piece_score(best):
                    best = r
                s0 = s1 - 1.0 if s1 < dur else dur   # 1 s overlap: a ball across the cut is not lost
            if best and best.get('ok'):
                # Track length alone cannot tell a delivery from a player walking,
                # so every piece's tracks go back as alternatives: the app's
                # checks (stumps calibration: bounce on the pitch, release at the
                # bowler) pick the delivery among them.
                extra = []
                for r in results:
                    if r is best or not r.get('ok'):
                        continue
                    extra += [t for t in [r.get('points')] + list(r.get('alternatives') or []) if t and len(t) >= 6]
                extra.sort(key=len, reverse=True)
                best['alternatives'] = list(best.get('alternatives') or []) + extra[:12]
                best.setdefault('warnings', []).append({
                    'id': 'server-long-clip', 'level': 'info', 'label': 'Long clip read in pieces',
                    'detail': f'{dur:.0f} s at {fps:.0f} fps: read in {PIECE_S:.0f} s pieces at the full frame rate; '
                              'the piece with the clearest delivery is shown. Trim to one ball for the fastest result.'})
            return best or {'ok': False, 'reason': 'Could not read this video on the server.'}
    # RANSAC in camera_motion draws random samples. Seed it so the same clip
    # gives the same camera-motion reading on every run.
    cv2.setRNGSeed(0)
    clip = read_clip(path, start=piece[0], max_seconds=piece[1], stride=1) if piece else read_clip(path)
    if clip and piece:
        clip['truncated'] = False    # a piece ends by design; the whole clip is covered
    if clip is None:
        return {'ok': False, 'reason': 'Could not read this video on the server.'}
    grays, times, w = clip['grays'], clip['times'], clip['grays'][0].shape[1]
    if len(grays) < 5:
        return {'ok': False, 'reason': 'Clip is too short.'}
    # Edited and TV clips: split at camera cuts so a track never jumps between
    # shots, and look for the stumps lighting up (bowled).
    cuts = scene_cuts(clip['colors'])
    segs = split_scenes(len(grays), cuts, times)
    try:
        wicket = detect_wicket(clip['colors'], times, cuts)
    except Exception:  # noqa: BLE001 - an event detector must never lose the ball
        wicket = None
    scored, used, model_fallback, swamped = [], 'motion', None, 0
    if detector is not None and getattr(detector, 'available', False):
        try:
            custom_frames = [detector.detect(c) for c in clip['colors']]
            scored = scored_tracks(custom_frames, times, w, min_points=3, segs=segs)
        except Exception as exc:  # noqa: BLE001 - fall back, but say so
            scored, model_fallback = [], f'ball model failed: {exc}'
        if scored:
            used = getattr(detector, 'kind', 'yolo')
        elif model_fallback is None:
            model_fallback = 'ball model found no ball track; motion detection was used'
    custom = bool(scored)
    assisted = None
    for attempt in (0, 1):
        if custom:
            break
        if attempt == 1:
            # Second pass: the ball model looks where the first pass found ball
            # movement, and its boxes join the blobs. Skipped without the model.
            if assist is None or not getattr(assist, 'available', False):
                break
            try:
                idx, rows = assist_window([t for _, t, _ in scored], times, grays[0].shape[0])
                if not idx:
                    idx, rows = set(range(len(grays))), None
                assisted = model_frames(clip['colors'], assist, w, idx, rows)
            except Exception:  # noqa: BLE001 - the assist model is extra
                break
            if not any(assisted):
                assisted = None
                break
            first = (scored, used, swamped)
            scored, used, swamped = [], 'motion', 0
        scored, used, swamped = _blob_pass(clip, grays, times, w, segs, assisted)
        if attempt == 1 and not scored:
            scored, used, swamped = first
    # Poor video (grainy, dark, blurred, tiny), or only a scrap of ball found:
    # look again at a cleaned-up copy with
    # thresholds set from the measured noise. Kept only if it follows more.
    quality = video_quality(clip)
    rescued = False
    if not custom and (quality['poor'] or _best_len(scored) < 8):
        try:
            better = enhanced_clip(clip, quality)
            # Thresholds from the noise left in the cleaned copy.
            thr = float(min(40, max(12, 10 + 3 * video_quality(better)['noise'])))
            r_scored, r_used, r_swamped = _blob_pass(better, better['grays'], times, w, segs, assisted,
                                                     cthr=max(12, thr - 4), mthr=thr, both=True)
            # Keep the second look only when it clearly follows more of the ball.
            if _best_len(r_scored) >= max(_best_len(scored) + 3, 1.2 * _best_len(scored)):
                scored, used, swamped, rescued = r_scored, f'{r_used}+enhanced', r_swamped, True
        except Exception:  # noqa: BLE001 - the extra look must never lose the ball
            pass
    s = clip['scale']
    if wicket:
        wicket = {**wicket, 'box': [round(v * s, 1) for v in wicket['box']]}
        # The delivery is the one that hit the stumps: prefer tracks from that shot.
        wk = next((k for k, sg in enumerate(segs) if sg['i0'] <= wicket['frame'] < sg['i1']), None)
        scored.sort(key=lambda x: (x[2] != wk, -x[0]))
    tracks = [steady_sizes(t) for _, t, _ in scored]
    # Follow the main ball track on, past where the detectors lost it.
    if tracks and not custom:
        try:
            # Follow the top few: in a long clip the delivery is often not the
            # longest raw track (a player walking makes a longer one).
            for k in range(min(4, len(tracks))):
                tracks[k], gated = extend_track(tracks[k], clip, times)
                if gated:
                    tracks[k] = tracks[k] + shot_after(tracks[k], clip, times)
            # A followed track that falls to a bounce and rises is a delivery:
            # it goes first when the main track has no bounce.
            if not _has_bounce(tracks[0]):
                bounced = [k for k in range(1, min(4, len(tracks))) if _has_bounce(tracks[k])]
                if bounced:
                    k = max(bounced, key=lambda j: len(tracks[j]))
                    tracks.insert(0, tracks.pop(k))
        except Exception:  # noqa: BLE001 - an extension must never lose the ball
            gated = 0
    scene = segs[scored[0][2]] if scored else (segs[wk] if wicket and wk is not None else segs[0])
    # Did the camera zoom or pan while the ball was in the air?
    if tracks:
        a = _frame_at(times, tracks[0][0]['t'] - 0.3)
        b = _frame_at(times, max(tracks[0][-1]['t'], wicket['t'] if wicket else 0) + 0.3) + 1
        a, b = max(a, scene['i0']), min(b, scene['i1'])
    else:
        a, b = scene['i0'], scene['i1']
    try:
        motion = camera_motion(grays, a, b)
    except Exception:  # noqa: BLE001
        motion = None
    events = {
        'scenes': [{'start': sg['start'], 'end': sg['end']} for sg in segs],
        'scene': {'start': scene['start'], 'end': scene['end']},
        'cameraMotion': motion,
        'wicket': wicket,
    }
    warnings = _warnings(clip, model_fallback) + _scene_warnings(segs, scene, motion)
    if quality['poor']:
        why = ', '.join(x for x, on in (('grainy', quality['noise'] >= 2.5), ('dark', quality['light'] < 70),
                                        ('low resolution', quality['small'])) if on)
        warnings.append({'id': 'server-low-quality', 'level': 'warn', 'label': f'Low-quality video ({why})',
                         'detail': ('The ball was found on a cleaned-up copy of the video; ' if rescued else '')
                                   + 'measurements are less precise. Brighter light, a steadier phone and a '
                                     'higher resolution give better tracking.'})
    if swamped > len(grays) * 0.2:
        warnings.append({'id': 'server-swamped', 'level': 'warn', 'label': 'Ball not traceable in moving shots',
                         'detail': f'{swamped} of {len(grays)} frames moved as a whole (camera zoom/pan), '
                                   'so no ball could be separated from the background there.'})
    # Batter first: a full-resolution colour pass that accepts only a delivery
    # that reaches the batter followed by a shot leaving the bat (batfirst.py).
    # When it finds one it is the ball, ahead of anything the general pass picked.
    bat_first = None
    if not custom:
        try:
            # Only around the ball the main pass found (a long clip at full
            # resolution does not fit in memory); the whole clip if it found none.
            win = (tracks[0][0]['t'] - 1.5, tracks[0][-1]['t'] + 1.5) if tracks else piece
            bat_first = find_shot(path, window=win)
        except Exception:  # noqa: BLE001 - an extra pass must never lose the ball
            bat_first = None
    if bat_first:
        span = max(1e-6, times[-1] - times[0])
        work = [{**p, 'u': p['u'] / s, 'v': p['v'] / s, 'd': p['d'] / s} for p in bat_first['points']]
        try:
            players = analyse_players(clip['colors'], times, work, scale=s)
        except Exception as exc:  # noqa: BLE001
            players = {'error': str(exc)}
        if isinstance(players, dict) and 'error' not in players:
            # The contact is where the delivery meets the shot: measured, not guessed.
            players = {**players, 'contact': {**bat_first['contact'], 'source': 'bat-first'},
                       'swingT': bat_first['contact']['t'], 'swingCentre': 'contact'}
        return {
            'ok': True,
            'detector': f"bat-first-{bat_first['colour']}",
            'fps': round(clip['fps'], 2),
            'sampleFps': round((len(grays) - 1) / span, 2),
            'frames': len(grays),
            'width': clip['width'], 'height': clip['height'],
            'points': bat_first['points'],
            'alternatives': [],
            'batFirst': {'contact': bat_first['contact'], 'deliveryN': bat_first['deliveryN'], 'shotN': bat_first['shotN']},
            'players': players,
            **events,
            'warnings': warnings + _player_warnings(players),
        }
    if not tracks:
        if wicket:
            # No ball flight, but the stumps were seen being hit: still a result.
            return {'ok': True, 'detector': used, 'fps': round(clip['fps'], 2), 'frames': len(grays),
                    'width': clip['width'], 'height': clip['height'], 'points': [], 'alternatives': [],
                    'players': None, **events, 'warnings': warnings}
        return {'ok': False, 'reason': 'No ball track found in the clip.', 'detector': used,
                'fps': clip['fps'], 'frames': len(grays), **events, 'warnings': warnings}
    span = max(1e-6, times[-1] - times[0])
    # Who is in the frame: find the batter, then confirm bat contact near them.
    try:
        players = analyse_players(clip['colors'], times, tracks[0], scale=s)
    except Exception as exc:  # noqa: BLE001 - player detection must never lose the ball
        players = {'error': str(exc)}
    return {
        'ok': True,
        'detector': used,
        'fps': round(clip['fps'], 2),
        'sampleFps': round((len(grays) - 1) / span, 2),
        'frames': len(grays),
        'width': clip['width'], 'height': clip['height'],
        'points': _to_points(tracks[0], s),
        'alternatives': [_to_points(t, s) for t in tracks[1:]],
        'players': players,
        **events,
        'warnings': warnings + _player_warnings(players),
    }


def _scene_warnings(segs, scene, motion):
    out = []
    if len(segs) > 1:
        out.append({'id': 'server-cuts', 'level': 'warn', 'label': f'Edited clip: {len(segs)} camera shots',
                    'detail': f"Ball tracked only within the shot {scene['start']:.1f}–{scene['end']:.1f} s; "
                              'replays, close-ups and other shots were ignored.'})
    if motion and motion.get('moving'):
        out.append({'id': 'server-camera-moving', 'level': 'error', 'label': 'TV camera zoomed or panned',
                    'detail': f"The camera moved during the delivery (zoom {motion['zoomPct']:.0f}%, pan "
                              f"{motion['panPct']:.0f}% of the frame). Speed, length, line and direction need a "
                              'fixed camera, so they are held.'})
    return out


def _player_warnings(players):
    if isinstance(players, dict) and players.get('error'):
        return [{'id': 'server-players', 'level': 'warn', 'label': 'Player detection failed',
                 'detail': f"Bat contact not cross-checked ({players['error']})."}]
    return []


def _warnings(clip, model_fallback):
    """Every assumption the engine made, so the app can show it instead of hiding it."""
    out = []
    if clip.get('fpsAssumed'):
        out.append({'id': 'server-fps', 'level': 'warn', 'label': 'Video frame rate unreadable',
                    'detail': '30 fps was assumed: pace may be wrong.'})
    if clip.get('timesRebuilt'):
        out.append({'id': 'server-times', 'level': 'warn', 'label': 'Video has no usable timestamps',
                    'detail': 'Times were rebuilt from the frame rate.'})
    if clip.get('truncated'):
        out.append({'id': 'server-truncated', 'level': 'warn', 'label': f'Only the first {int(MAX_SECONDS)} s analysed',
                    'detail': 'Trim the clip to one delivery.'})
    if (clip.get('width') or 0) < 320:
        out.append({'id': 'server-res', 'level': 'warn', 'label': f"Low resolution video ({clip.get('width')} px wide)",
                    'detail': 'The ball is only a few pixels: size-based depth is unreliable.'})
    if model_fallback:
        out.append({'id': 'server-model', 'level': 'warn', 'label': 'Ball model not used', 'detail': model_fallback})
    return out

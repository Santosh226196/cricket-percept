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
from detect import candidates, colour_candidates
from players import analyse_players
from batfirst import find_shot
from track import build_tracks, pick_ball_track

MAX_SECONDS = 20.0
# A real ball gives a handful of motion blobs per frame. Hundreds mean the whole
# picture is moving (TV camera zoom/pan): blobs there are noise, not a ball.
MAX_CANDIDATES = 150
WORK_WIDTH = 640


def read_clip(path, width=WORK_WIDTH, max_seconds=MAX_SECONDS):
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
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if src_w is None:
            src_h, src_w = frame.shape[:2]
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
        times = [k / fps for k in range(len(grays))]
    return {'grays': grays, 'colors': colors, 'times': times, 'fps': fps,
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


def _frame_at(times, t):
    return min(range(len(times)), key=lambda i: abs(times[i] - t))


def _to_points(track, scale):
    return [{'t': round(float(p['t']), 4), 'u': float(p['u']) * scale, 'v': float(p['v']) * scale,
             'd': max(2.0, float(p['d']) * scale)} for p in track]


def _blob_pass(clip, grays, times, w, segs, assisted=None):
    """Colour blobs first (tennis or red ball), else motion blobs; with
    `assisted`, the ball model's boxes join the blobs of each frame.
    Returns (scored tracks, detector label, swamped frame count)."""
    mix = (lambda k, c: merge_model(c, assisted[k])) if assisted else (lambda k, c: c)  # noqa: E731
    h = grays[0].shape[0]
    try:
        # A coloured ball is found by colour AND motion: far fewer false blobs
        # than motion alone. Used when it gives a track.
        ccands = [[]] + [colour_candidates(grays[i - 1], clip['colors'][i], grays[i], grays[i + 1])
                         for i in range(1, len(grays) - 1)] + [[]]
        ccands = suppress_flicker(ccands, w, h)
        ccands = [mix(k, c if len(c) <= MAX_CANDIDATES else []) for k, c in enumerate(ccands)]
        scored = scored_tracks(ccands, times, w, min_points=4, segs=segs, single_gap=1)
    except Exception:  # noqa: BLE001 - fall back to motion blobs
        scored = []
    if scored:
        return scored, 'colour+model' if assisted else 'colour', 0
    cands = [[]] + [candidates(grays[i - 1], grays[i], grays[i + 1]) for i in range(1, len(grays) - 1)] + [[]]
    cands = suppress_flicker(cands, w, h)
    swamped = sum(1 for c in cands if len(c) > MAX_CANDIDATES)
    cands = [mix(k, c if len(c) <= MAX_CANDIDATES else []) for k, c in enumerate(cands)]
    return scored_tracks(cands, times, w, segs=segs), 'motion+model' if assisted else 'motion', swamped


def analyse_clip(path, detector=None, assist=None):
    # RANSAC in camera_motion draws random samples. Seed it so the same clip
    # gives the same camera-motion reading on every run.
    cv2.setRNGSeed(0)
    clip = read_clip(path)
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
    s = clip['scale']
    if wicket:
        wicket = {**wicket, 'box': [round(v * s, 1) for v in wicket['box']]}
        # The delivery is the one that hit the stumps: prefer tracks from that shot.
        wk = next((k for k, sg in enumerate(segs) if sg['i0'] <= wicket['frame'] < sg['i1']), None)
        scored.sort(key=lambda x: (x[2] != wk, -x[0]))
    tracks = [steady_sizes(t) for _, t, _ in scored]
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
            bat_first = find_shot(path)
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

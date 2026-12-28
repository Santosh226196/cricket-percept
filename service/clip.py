"""Analyse an uploaded clip frame by frame and return the ball's pixel track.

The browser samples frames while the video plays, so fast deliveries can lose
frames on slower phones. Here every decoded frame is used, and a YOLO ball model
(BALL_MODEL) replaces motion blobs when one is configured. The output is the
same pixel track the browser builds ({t, u, v, d} in the clip's own pixels), so
the web app runs the identical maths on it and nothing is duplicated.
"""
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from ball_colour import SEEK_LONG_SIDE, ColourSeeker, ball_paths, bowled_until, read_delivery, seek_side
from broadcast_video import camera_motion, detect_wicket, scene_cuts, scenes as split_scenes
from config import vision_config
from crease import plan_creases
from detect import candidates, colour_candidates
from features.batter_detection import analyse_players, detect_people
from players import PeopleReader, _pose_model, pitched_behind
from lens import read_lens
from quality import attach as attach_quality
from track import build_tracks, pick_ball_track
from turbo import First, InOrder, crew, hand, open_video, pmap, still_wanted, use_cores
from white_ball import white_reads

_CFG = vision_config()
MAX_SECONDS = 20.0  # legacy default; explicit end_seconds/windows must not be capped
# A real ball gives a handful of motion blobs per frame. Hundreds mean the whole
# picture is moving (TV camera zoom/pan): blobs there are noise, not a ball.
MAX_CANDIDATES = 200
WORK_WIDTH = _CFG.work_width
# The ball model costs ~50-300 ms a frame on a laptop CPU. It runs at this rate
# over the whole window, then on every frame around the flight it found, so a
# 60 fps clip is not 60 inferences a second of footage.
BALL_SAMPLE_FPS = float(os.getenv('BALL_SAMPLE_FPS', '15'))

log = logging.getLogger('cricket.clip')


def _work_frame(frame, width=WORK_WIDTH):
    h, w = frame.shape[:2]
    size = (width, max(1, int(round(h * (width / float(w))))))
    if w >= 2 * width and w % 2 == 0 and h % 2 == 0:
        frame = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)   # exact 2x2 averages: 3x faster in all
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def read_clip(path, width=WORK_WIDTH, max_seconds=MAX_SECONDS, start_seconds=0.0, end_seconds=None, tap=None):
    """Working-size frames of the window. tap: called with every kept frame at
    its full size, in order, so another reader needs no second decode."""
    cap = open_video(path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    fps_assumed = not (5 <= fps <= 1000)
    if fps_assumed:
        fps = 30.0
    start_seconds = max(0.0, float(start_seconds or 0.0))
    if end_seconds is None:
        end_seconds = start_seconds + max_seconds
    end_seconds = max(start_seconds + 0.1, float(end_seconds))
    got = {'grays': [], 'colors': [], 'times': [], 'truncated': False, 'size': None, 'read': False}

    def shrink(frame):
        small = _work_frame(frame, width)
        got['colors'].append(small)
        got['grays'].append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))

    def decode(cap, base):
        i = 0
        with InOrder() as small, InOrder() as tapped:
            while True:
                still_wanted()
                ok, frame = cap.read()
                if not ok:
                    break
                got['read'] = True
                if got['size'] is None:
                    got['size'] = frame.shape[1], frame.shape[0]
                ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                t = ms / 1000.0 if ms and ms > 0 else (base + i / fps)
                i += 1
                # Some containers don't seek precisely; skip frames before requested start.
                if t < start_seconds - 0.05:
                    continue
                if t > end_seconds:
                    # reached user-selected end; not clip exhaustion
                    got['truncated'] = not (start_seconds > 0.01 or end_seconds < (start_seconds + max_seconds - 0.1))
                    break
                small.add(shrink, frame)
                if tap is not None:
                    tapped.add(tap, frame)
                got['times'].append(t)
                if (t - start_seconds) >= max_seconds:
                    got['truncated'] = True
                    break
        cap.release()

    # Seek close to requested start for long clips.
    if start_seconds > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_seconds * 1000.0)
    decode(cap, start_seconds)
    # If seeking failed to produce frames (some codecs), fall back to sequential read and filter.
    if not got['grays'] and start_seconds > 0 and got['read']:
        cap = open_video(path)
        if not cap.isOpened():
            return None
        decode(cap, 0.0)
    grays, colors, times, truncated = got['grays'], got['colors'], got['times'], got['truncated']
    src_w, src_h = got['size'] or (None, None)
    if not grays:
        return None
    # Some containers report no timestamps: rebuild them from the frame rate.
    times_rebuilt = len(set(times)) < len(times) * 0.9 or any(b < a for a, b in zip(times, times[1:]))
    if times_rebuilt:
        base = start_seconds if start_seconds > 0 else 0.0
        times = [base + k / fps for k in range(len(grays))]
    requested = end_seconds is not None
    # Any explicit end means the caller chose the window; stopping there is not
    # a truncation. Only the legacy "no end given" path is capped at MAX_SECONDS.
    windowed = bool(requested or start_seconds > 0.01)
    if windowed:
        truncated = False
    return {'grays': grays, 'colors': colors, 'times': times, 'fps': fps,
            'fpsAssumed': fps_assumed, 'timesRebuilt': times_rebuilt, 'truncated': truncated,
            'windowed': windowed,
            'width': src_w, 'height': src_h, 'scale': src_w / float(width),
            'requestedStart': start_seconds, 'requestedEnd': end_seconds}


def _track_corridor_ok(track, frame_w, frame_h, camera_end=None, batter_box=None):
    if not track:
        return False, 'empty'
    p0 = track[0]
    p1 = track[-1]
    u0, v0 = float(p0.get('u', 0)), float(p0.get('v', 0))
    u1, v1 = float(p1.get('u', 0)), float(p1.get('v', 0))
    t0 = float(p0.get('t', 0)); t1 = float(p1.get('t', t0))
    dur = max(1e-6, t1 - t0)
    # Ceiling/net region: very high in frame and not near batter box. Only for
    # front-on views, where a real delivery is released from the bowler's hand
    # lower in the frame; a synthetic/aboarded track may legitimately start high.
    ceiling_y = frame_h * 0.33
    if camera_end == 'bowler' and v0 < ceiling_y:
        near_batter_start = False
        if batter_box and len(batter_box) >= 4:
            bx1,by1,bx2,by2 = [float(v) for v in batter_box[:4]]
            near_batter_start = (bx1-140 <= u0 <= bx2+140 and by1-140 <= v0 <= by2+220)
        if not near_batter_start:
            return False, f'starts in ceiling/net region (y={v0:.0f} < {ceiling_y:.0f})'
    # Also reject tracks that mostly live above pitch/ground area for front-on
    # views (ceiling/net), but never a ball struck up into the sky.
    ys = [float(p.get('v', 0)) for p in track]
    if camera_end == 'bowler' and sum(1 for y in ys if y < frame_h * 0.28) >= max(2, int(len(ys) * 0.6)):
        return False, 'mostly above pitch/ground area'
    # Cross >50% frame width in <0.3s = impossible/noise.
    width_span = abs(u1-u0)
    if width_span > frame_w * 0.50 and dur < 0.30:
        return False, f'crosses {width_span/max(frame_w,1)*100:.0f}% frame width in {dur:.2f}s'
    # Wild horizontal jumps between consecutive points.
    for a,bp in zip(track, track[1:]):
        du = abs(float(bp.get('u',0))-float(a.get('u',0)))
        dt = max(1e-3, float(bp.get('t',0))-float(a.get('t',0)))
        if du > frame_w * 0.45 and dt < 0.12:
            return False, 'impossible horizontal jump'
    return True, None


def _score(track, w):
    best = pick_ball_track([track], w)
    if not best:
        return None
    # Points the ball model confirmed are worth more than blobs: a run of
    # model-backed points is the ball, a run of colour flecks may be kit or shoes.
    seen = sum(1 for p in track if p.get('source') == 'yolo') / len(track)
    return best['score'] * (1 + 2 * seen)


def _candidate_windows(points, alternatives, start, end, limit=6, max_window=1.6):
    """Group ball-track times into candidate delivery windows inside the range.

    A long selected range must never be reduced to one delivery, but the app
    still needs reviewable windows. Each window comes from real track points
    (never invented), is at most ~1.6 s long and stays inside the selection.
    """
    raw = []
    for track in [points] + list(alternatives or []):
        ts = sorted({round(float(p['t']), 3) for p in (track or [])
                     if isinstance(p, dict) and isinstance(p.get('t'), (int, float))})
        ts = [t for t in ts if start - 0.05 <= t <= end + 0.05]
        if len(ts) < 2:
            continue
        # A track already shorter than one delivery is one candidate, even when
        # it was sampled sparsely (two points 0.6 s apart are still one flight).
        if ts[-1] - ts[0] <= max_window:
            if ts[-1] - ts[0] >= 0.05:
                raw.append([ts[0], ts[-1]])
            continue
        cur = [ts[0]]
        for t in ts[1:]:
            if t - cur[-1] > 0.45 or t - cur[0] > max_window:
                if cur[-1] - cur[0] >= 0.05:
                    raw.append([cur[0], cur[-1]])
                cur = [t]
            else:
                cur.append(t)
        if cur[-1] - cur[0] >= 0.05:
            raw.append([cur[0], cur[-1]])
    raw.sort()
    merged = []
    for s, e in raw:
        if merged and s <= merged[-1][1] + 0.85 and max(merged[-1][1], e) - merged[-1][0] <= max_window:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [{'start': round(max(start, s), 2), 'end': round(min(end, e), 2),
             't': round((s + e) / 2, 2), 'source': 'ball-track',
             'label': 'Candidate delivery window'}
            for s, e in merged[:limit] if e > s + 0.02]


def ranked_tracks(frames, times, w, min_points=5, limit=6):
    return [t for _, t, _ in scored_tracks(frames, times, w, min_points=min_points, limit=limit)]


def _range_decision(window_dur, points, alternatives, start, end, long_range_s, min_points):
    """Decide whether a selected range is genuinely ambiguous.

    A long range with exactly one coherent tracked delivery is *not* ambiguous:
    the tracker has already isolated the delivery from the rest of the clip.
    Return (effective_long, candidate_windows, isolated_delivery).
    """
    long_range = window_dur > long_range_s
    windows = _candidate_windows(points, alternatives, start, end) if long_range else []
    isolated = long_range and len(windows) == 1 and len(points) >= min_points
    return long_range and not isolated, windows, isolated


def scored_tracks(frames, times, w, min_points=5, limit=6, segs=None, single_gap=None, frame_h=None, camera_end=None, batter_box=None, max_gap=5):
    """[(score, track, scene index)], best first. A track never crosses a camera cut."""
    segs = segs or [{'i0': 0, 'i1': len(frames)}]
    scored = []
    for k, sg in enumerate(segs):
        if sg['i1'] - sg['i0'] < 5:
            continue
        for t in build_tracks(frames[sg['i0']:sg['i1']], times[sg['i0']:sg['i1']], w, min_points=min_points,
                              single_gap=single_gap, max_gap=max_gap):
            # build_tracks counts frames from the scene start; keep clip indices.
            if sg['i0']:
                t = [{**p, 'i': p['i'] + sg['i0']} for p in t]
            if frame_h is not None:
                ok_corr, _corr_reason = _track_corridor_ok(t, w, frame_h, camera_end=camera_end, batter_box=batter_box)
                if not ok_corr:
                    continue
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


HIRES_LONG_SIDE = _CFG.ball_hires_side
# The far batter is far smaller than the ball: at 1600 px he is found in 1 of 54
# frames, at 2400 px in 23 of 54 (IMG_3353). Person detection gets its own pass.
PERSON_LONG_SIDE = _CFG.person_hires_side


class SeekTap:
    """ColourSeeker fed by read_clip, so the ball search needs no decode of its own."""

    def __init__(self):
        self.seeker, self.size, self.n = None, None, 0

    def __call__(self, frame):
        h, w = frame.shape[:2]
        if self.seeker is None:
            k = min(1.0, SEEK_LONG_SIDE / max(w, h))
            self.size = (int(round(w * k)), int(round(h * k)))
            work_long = float(max(WORK_WIDTH, max(1, int(round(h * (WORK_WIDTH / float(w)))))))
            self.seeker = ColourSeeker(work_long / max(self.size))
        self.seeker.add(cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA) if w != self.size[0] else frame)
        self.n += 1

    def colour(self, colour):
        return self.seeker.finish() if colour == 'yellow' and self.seeker else None


class Seen:
    """What the quick pass over a whole video read: the analysis of the delivery it
    finds takes its frames from here instead of reading the video again."""

    LIMIT = 300                       # frames kept, about 0.6 GB; a longer selection is read again

    def __init__(self):
        self.small, self.times, self.found, self.size, self.fps, self.whole = [], [], {}, None, 0, True

    def add(self, frame):
        self.size = self.size or (frame.shape[1], frame.shape[0])
        if self.whole and len(self.small) < self.LIMIT:
            self.small.append(_work_frame(frame))
        else:
            self.whole = False
            self.small.clear()

    def window(self, path, start, end):
        """(clip, tap) as read_clip() and SeekTap give them for this part, or None."""
        small, self.small = self.small, []                   # needed once: do not hold the memory
        if not self.whole or not small or len(small) != len(self.times):
            return None
        first = self.times[0] if start <= 0 else _first_frame(path, start)
        if first is None:
            return None
        i0 = min(range(len(self.times)), key=lambda i: abs(self.times[i] - first))
        if abs(self.times[i0] - first) > 1e-4:
            if abs(first - start) > 1e-4 or start < self.times[0]:
                return None
            # Opened between two frames, the one on show there carries the time that was asked for.
            i0 = max(i for i, t in enumerate(self.times) if t <= start)
        i1 = max([i + 1 for i, t in enumerate(self.times) if t <= end], default=0)
        if i1 <= i0:
            return None
        times = [first] + self.times[i0 + 1:i1]
        colors, assumed = small[i0:i1], not (5 <= self.fps <= 1000)
        clip = {'grays': pmap(lambda c: cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), colors), 'colors': colors, 'times': times,
                'fps': 30.0 if assumed else self.fps, 'fpsAssumed': assumed, 'timesRebuilt': False, 'truncated': False, 'windowed': True,
                'width': self.size[0], 'height': self.size[1], 'scale': self.size[0] / float(WORK_WIDTH),
                'requestedStart': start, 'requestedEnd': end}
        return clip, SeenTap(self, i0, i1, max(colors[0].shape[:2]))


class SeenTap:
    """Ball-coloured blobs of the quick pass, in the place of SeekTap."""

    def __init__(self, seen, i0, i1, work_long):
        self.n, self.blobs = i1 - i0, {}
        for colour, (blobs, scale) in seen.found.items():
            k = work_long / max(int(round(v * min(1.0, seek_side(colour) / max(seen.size)))) for v in seen.size) / scale
            self.blobs[colour] = [[{**b, 'u': b['u'] * k, 'v': b['v'] * k, 'd': max(1.0, b['d'] * k), 'area': b['area'] * k * k} for b in f]
                                  for f in blobs[i0:i1]]

    def colour(self, colour):
        return self.blobs.get(colour)


def _first_frame(path, start):
    """Time of the first frame read_clip() keeps when it starts here."""
    cap = open_video(path)
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
        while cap.grab():
            t = (cap.get(cv2.CAP_PROP_POS_MSEC) or 0) / 1000.0
            if t >= start - 0.05:
                return t
        return None
    finally:
        cap.release()


class HiResFrames:
    """The ball model on frames re-read from the source at up to
    HIRES_LONG_SIDE px, with results in working (640 px) coordinates.

    The working frames are 640 px wide for speed and memory. On 4K phone video
    that shrinks a ball at the batter's end (~15 px) to 2-3 px: the model then
    missed it and motion locked onto a shadow (IMG_3235). Frames are decoded in
    one in-order pass per call and not kept, so memory stays as before.
    """

    def __init__(self, path, clip, detector, long_side=HIRES_LONG_SIDE, tap=None):
        self.path, self.detector, self.tap = path, detector, tap
        self.start = float(clip.get('requestedStart') or 0.0)
        self.n = len(clip['colors'])
        self.times = None if clip.get('timesRebuilt') else clip.get('times')
        self.src_w, self.src_h = int(clip['width']), int(clip['height'])
        src_long = max(self.src_w, self.src_h)
        self.long_side = min(src_long, long_side)
        work_h, work_w = clip['colors'][0].shape[:2]
        self.work_long = float(max(work_h, work_w))
        self.k = self.long_side / self.work_long                  # hi-res px per working px
        self.size = (int(round(self.src_w * self.long_side / src_long)),
                     int(round(self.src_h * self.long_side / src_long)))

    @staticmethod
    def worth_it(clip):
        if not clip or not clip.get('colors'):
            return False
        work_h, work_w = clip['colors'][0].shape[:2]
        # 4K portrait: working frames are 640x1138, the model sees 900x1600.
        return min(HIRES_LONG_SIDE, max(clip['width'], clip['height'])) >= 1.3 * max(work_h, work_w)

    def _read(self, indices, fn, size=None, each=None):
        """{index: fn(frame)}, the wanted frames decoded once, in order. With `each`,
        each(index, fn(frame)) is called instead of keeping the answer."""
        want = set(int(i) for i in indices if 0 <= i < self.n)
        out = {}
        if not want:
            return out
        size = size or self.size

        def one(j, frame):
            got = fn(cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if frame.shape[1] != size[0] else frame)
            if each is None:
                out[j] = got
            else:
                each(j, got)

        cap = open_video(self.path)
        if not cap.isOpened():
            return out
        work, last = InOrder(), max(want)
        try:
            j = self._jump(cap, min(want))
            if j is None:                              # read up to there instead
                cap.release()
                cap, j = open_video(self.path), 0
                if self.start > 0:
                    cap.set(cv2.CAP_PROP_POS_MSEC, self.start * 1000.0)
            # Same frame order as read_clip: frames before the start are skipped.
            while j <= last:
                still_wanted()
                if j not in want:
                    # still need the timestamp check, so grab+retrieve only when kept
                    if not cap.grab():
                        break
                    t = (cap.get(cv2.CAP_PROP_POS_MSEC) or 0) / 1000.0
                    if self.start > 0 and t < self.start - 0.05:
                        continue
                    j += 1
                    continue
                ok, frame = cap.read()
                if not ok:
                    break
                t = (cap.get(cv2.CAP_PROP_POS_MSEC) or 0) / 1000.0
                if self.start > 0 and t < self.start - 0.05:
                    continue
                work.add(one, j, frame)
                j += 1
            work.finish()
        finally:
            work.worker.shutdown(wait=True)
            cap.release()
        return out

    def _jump(self, cap, first):
        """Go to just before frame `first`. The number of the frame that is read next, or
        None when the video did not land on a frame of this clip."""
        k = first - 3                                  # the frame before it is read to see where we are
        if k < 12 or not self.times or len(self.times) != self.n:
            return None
        cap.set(cv2.CAP_PROP_POS_MSEC, self.times[k] * 1000.0)
        if not cap.grab():
            return None
        t = (cap.get(cv2.CAP_PROP_POS_MSEC) or 0) / 1000.0
        at = min(range(max(0, k - 2), first), key=lambda i: abs(self.times[i] - t))
        return at + 1 if abs(self.times[at] - t) < 1e-4 else None

    def seek_colour(self, colour='yellow'):
        """Ball-coloured moving blobs for every frame, in working pixels."""
        if self.tap is not None and self.tap.n == self.n and (ready := self.tap.colour(colour)) is not None:
            return ready                                          # seen while the clip was read
        k = min(1.0, seek_side(colour) / max(self.src_w, self.src_h))
        size = (int(round(self.src_w * k)), int(round(self.src_h * k)))
        seeker = ColourSeeker(self.work_long / max(size), colour)
        self._read(range(self.n), seeker.add, size=size)
        return seeker.finish()

    def detect(self, indices):
        """{index: candidates} for the given working-frame indices."""
        def ball_fn(big):
            cands = []
            for c in self.detector.detect(big) or []:
                cands.append({**c, 'u': c['u'] / self.k, 'v': c['v'] / self.k,
                              'd': max(1.0, c.get('d', 2.0) / self.k),
                              'area': c.get('area', 4.0) / (self.k * self.k), 'hires': True})
            return cands
        return self._read(indices, ball_fn)

    def closeups(self, indices, region, look, beside=None):
        """look(index, (picture, x, y, k)) for each: `region` (working pixels) at source
        size. A working point p is at (p - (x, y)) * k in the picture.
        beside: (indices, cut, done) - cut(frame) of these too, the shared ones from the same
        pass over the video; done({index: cut(frame)}) is called when they are read."""
        sk = max(self.src_w, self.src_h) / self.work_long
        x0, y0 = [max(0, int(v * sk)) for v in region[:2]]
        x1, y1 = [int(v * sk) for v in region[2:]]
        mine, (others, cut, done) = set(indices), beside or ((), None, None)
        others, pics = set(others), {}

        def take(j, big):
            if j in mine:
                look(j, (big[y0:y1, x0:x1].copy(), x0 / sk, y0 / sk, sk))
            if j in others:
                pics[j] = cut(big)
        # The close-ups first: reading them is the longest work, and starts with the first one.
        self._read(mine, lambda big: big, size=(self.src_w, self.src_h), each=take)
        self._read(others - mine, lambda big: big, size=(self.src_w, self.src_h), each=take)
        if done:
            done(pics)

    def people(self, indices, region=None):
        """{index: (person boxes, kind, bat boxes)} in working pixels.

        The far batter is a few hundred pixels tall in a 4K portrait clip but
        only ~100 at the 640 px working width: detecting him from the working
        frame misses him even if that frame is later upscaled. Decode source
        frames instead and map the boxes back with the same k used for the ball.
        """
        src_long = max(self.src_w, self.src_h)
        if region:
            # Only this part of the picture (working pixels), at source size.
            sk = src_long / self.work_long
            x0, y0, x1, y1 = [int(round(v * sk)) for v in region]

            return self._people(indices, lambda big: big[y0:y1, x0:x1].copy(), (self.src_w, self.src_h),
                                lambda b: [(b[0] + x0) / sk, (b[1] + y0) / sk, (b[2] + x0) / sk, (b[3] + y0) / sk, b[4]])
        person_long = min(src_long, max(self.long_side, PERSON_LONG_SIDE))
        size = (int(round(self.src_w * person_long / src_long)),
                int(round(self.src_h * person_long / src_long)))
        pk = person_long / self.work_long

        return self._people(indices, lambda big: big, size, lambda b: [b[0] / pk, b[1] / pk, b[2] / pk, b[3] / pk, b[4]])

    def _people(self, indices, cut, size, back):
        def one(picture):
            bats = []
            boxes, kind = detect_people(picture, bats)
            return boxes, kind, bats
        if PeopleReader.ready():
            reader = PeopleReader()
            self._read(indices, cut, size=size, each=reader.read)
            found = reader.finish()
        else:
            jobs = self._read(indices, lambda big: crew(one, cut(big)), size=size)
            found = {i: job.result() for i, job in jobs.items()}
        return {i: ([back(b) for b in boxes], kind, [back(b) for b in bats]) for i, (boxes, kind, bats) in found.items()}


def _sampled_model_frames(colors, times, detector, target_fps=None, hires=None):
    """Run the ball model on every k-th frame so it fires about `target_fps`
    times a second of footage. Returns (frames, max_gap): one candidate list per
    source frame (empty where the model did not run, so indices and timestamps
    stay the clip's own) and the frame gap a track must be allowed to bridge.
    With `hires` (HiResFrames) the model sees source-resolution frames."""
    n = len(colors)
    target_fps = BALL_SAMPLE_FPS if target_fps is None else float(target_fps)
    span = (times[-1] - times[0]) if n > 1 else 0.0
    src_fps = (n - 1) / span if span > 0 else 30.0
    step = 1 if target_fps <= 0 else max(1, int(round(src_fps / target_fps)))
    if hires is not None:
        got = hires.detect(range(0, n, step))
        frames = [got.get(i, []) for i in range(n)]
    else:
        frames = [detector.detect(c) if i % step == 0 else [] for i, c in enumerate(colors)]
    return frames, max(5, 2 * step)


def _densify_model_frames(frames, colors, times, detector, track, pad=0.12, hires=None):
    """Fill in the frames the sampled pass skipped, but only across the time the
    found track was in the air (plus `pad` s), where extra points matter."""
    if not track:
        return frames, 0
    t0, t1 = track[0]['t'] - pad, track[-1]['t'] + pad
    out, ran = list(frames), 0
    todo = [i for i, t in enumerate(times) if t0 <= t <= t1 and not out[i]]
    if hires is not None:
        got = hires.detect(todo)
        for i in todo:
            out[i] = got.get(i, [])
        return out, len(todo)
    for i in todo:
        out[i] = detector.detect(colors[i])
        ran += 1
    return out, ran


def live_ball_track(grays, times, w, colors=None, detector=None, assist=None):
    """Ball track for frames already in memory (the live camera), found the
    same way as an uploaded clip: sampled ball model densified over the flight,
    else colour+motion blobs with flicker suppression and camera-cut splits.
    Returns the track.analyze() shape ({pts, score, rms, coverage, detector})
    or None. Never invents points: every point is a detection."""
    if len(grays) < 5:
        return None
    h = grays[0].shape[0]
    try:
        cuts = scene_cuts(colors) if colors else []
    except Exception:  # noqa: BLE001 - a cut detector must not lose the ball
        log.exception('scene cuts failed on live frames')
        cuts = []
    segs = split_scenes(len(grays), cuts, times)
    model_track, model_kind = None, None
    if colors and detector is not None and getattr(detector, 'available', False):
        try:
            frames, gap = _sampled_model_frames(colors, times, detector)
            sc = scored_tracks(frames, times, w, min_points=3, segs=segs, frame_h=h, max_gap=gap)
            if sc:
                frames, _ = _densify_model_frames(frames, colors, times, detector, sc[0][1])
                sc = scored_tracks(frames, times, w, min_points=3, segs=segs, frame_h=h, max_gap=gap)
            if sc:
                model_track, model_kind = sc[0][1], getattr(detector, 'kind', 'yolo')
        except Exception:  # noqa: BLE001 - fall back to blobs
            log.exception('ball model failed on live frames')
    track, used = model_track, model_kind
    # A short model track (< 8 points) is kept only if blobs find nothing better.
    if track is None or len(track) < 8:
        try:
            if colors:
                blob, blob_used, _ = _blob_pass({'colors': colors}, grays, times, w, segs)
            else:
                cands = [[]] + [candidates(grays[i - 1], grays[i], grays[i + 1]) for i in range(1, len(grays) - 1)] + [[]]
                cands = suppress_flicker(cands, w, h)
                blob = scored_tracks([c if len(c) <= MAX_CANDIDATES else [] for c in cands], times, w, segs=segs, frame_h=h)
                blob_used = 'motion'
        except Exception:  # noqa: BLE001
            log.exception('blob pass failed on live frames')
            blob, blob_used = [], 'motion'
        if blob and (track is None or len(blob[0][1]) > len(track)):
            track, used = blob[0][1], blob_used
    if not track:
        return None
    best = pick_ball_track([steady_sizes(track)], w)
    if not best:
        return None
    best['detector'] = used
    return best


def _frame_at(times, t):
    return min(range(len(times)), key=lambda i: abs(times[i] - t))


def _to_points(track, scale):
    return [{'t': round(float(p['t']), 4), 'u': float(p['u']) * scale, 'v': float(p['v']) * scale,
             'd': max(2.0, float(p['d']) * scale), **({'src': p.get('source')} if p.get('source') else {})} for p in track]



def _corridor_yolo_frames(clip, detector, batter_box, camera_end, t_window=None):
    """Run ball detector on upscaled corridor crops (bowler release zone -> batter box).
    Returns (frames, label) where frames align to clip['grays'] indices [1..n-2] like other passes.
    """
    colors = clip.get('colors') or []
    grays = clip.get('grays') or []
    times = clip.get('times') or []
    if detector is None or len(colors) < 3:
        return None, 'none'
    h, w = colors[0].shape[:2]
    # corridor: lower-middle (bowler release/flight) to upper-middle (batter) for front camera
    if camera_end == 'bowler' and batter_box and len(batter_box) >= 4:
        bx1, by1, bx2, by2 = [float(v) / max(1.0, float(clip.get('scale') or 1.0)) for v in batter_box[:4]]
        x1 = int(max(0, min(bx1, w*0.15) - w*0.08))
        x2 = int(min(w, max(bx2, w*0.85) + w*0.08))
        y1 = int(max(0, min(by1, h*0.10) - h*0.05))
        y2 = int(min(h, h*0.98))
    else:
        x1, x2, y1, y2 = 0, w, 0, h
    if x2-x1 < 40 or y2-y1 < 40:
        return None, 'none'
    frames = []
    t0 = t1 = None
    if t_window and len(t_window) == 2:
        t0, t1 = float(t_window[0]), float(t_window[1])
    for k in range(1, len(grays)-1):
        cands = []
        t = times[k] if k < len(times) else None
        if t0 is not None and t is not None and not (t0 <= t <= t1):
            frames.append([])
            continue
        crop = colors[k][y1:y2, x1:x2]
        # upscale small crop for 8-12px ball
        up = 2 if max(crop.shape[:2]) < 900 else 1
        proc = cv2.resize(crop, (crop.shape[1]*up, crop.shape[0]*up), interpolation=cv2.INTER_CUBIC) if up > 1 else crop
        try:
            dets = detector.detect(proc) or []
        except Exception:
            dets = []
        for b in dets:
            u = float(b.get('u', 0)) / up + x1
            v = float(b.get('v', 0)) / up + y1
            d = float(b.get('d', b.get('w', 6.0))) / up
            # reject obvious giant/non-ball blobs
            if d <= 1.5 or d > max(40.0, w*0.08):
                continue
            cands.append({'u': u, 'v': v, 'd': max(2.0, d), 'conf': float(b.get('conf', 0.0) or 0.0), 'source': 'yolo'})
        frames.append(cands)
    # drop static detections (net/lights)
    if frames:
        grid = {}
        for cands in frames:
            for c in cands:
                key = (int(round(c['u']/14.0)), int(round(c['v']/14.0)))
                grid[key] = grid.get(key, 0) + 1
        limit = max(8, int(len(frames) * 0.45))
        frames = [[c for c in cands if grid.get((int(round(c['u']/14.0)), int(round(c['v']/14.0))),0) < limit] for cands in frames]
    if sum(len(f) for f in frames) < 3:
        return None, 'none'
    return frames, 'corridor-yolo'
def _working_box(box, scale):
    """Convert a source-pixel batter box from ``analyse_players`` to working px."""
    if not box or len(box) < 4:
        return None
    factor = max(1.0, float(scale or 1.0))
    return [float(value) / factor for value in box[:4]]


def _early_batter_hint(clip, times, camera_end):
    """Cheap batter hint before ball tracking, only with a real person model.

    Passing this to the blob/corridor passes keeps a bowler or fielder from
    anchoring the ball corridor. Motion-only boxes are deliberately rejected:
    on a moving camera they are not reliable enough to constrain the ball.
    """
    try:
        hint = analyse_players(
            clip['colors'], times, [], scale=clip['scale'],
            camera_end=camera_end, max_frames=12,
        )
    except Exception:  # noqa: BLE001 - the hint is optional
        return None
    if not isinstance(hint, dict) or hint.get('detector') == 'motion':
        return None
    if hint.get('batterUnreliable') or not hint.get('batter'):
        return None
    return hint


def _blob_pass(clip, grays, times, w, segs, assisted=None, camera_end=None, batter_box=None):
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
        scored = scored_tracks(ccands, times, w, min_points=4, segs=segs, single_gap=1, frame_h=h, camera_end=camera_end, batter_box=batter_box)
    except Exception:  # noqa: BLE001 - fall back to motion blobs
        log.exception('colour pass failed; using motion blobs')
        scored = []
    cands = [[]] + [candidates(grays[i - 1], grays[i], grays[i + 1]) for i in range(1, len(grays) - 1)] + [[]]
    cands = suppress_flicker(cands, w, h)
    swamped = sum(1 for c in cands if len(c) > MAX_CANDIDATES)
    cands = [mix(k, c if len(c) <= MAX_CANDIDATES else []) for k, c in enumerate(cands)]
    motion = scored_tracks(cands, times, w, segs=segs, frame_h=h, camera_end=camera_end, batter_box=batter_box)
    # Colour+motion blobs are cleaner, so they win a tie; but a short colour
    # fleck (kit, a shoe) must not hide a clearly better motion track.
    if scored and (not motion or scored[0][0] >= motion[0][0]):
        return scored, 'colour+model' if assisted else 'colour', 0
    return motion, 'motion+model' if assisted else 'motion', swamped


def _colour_delivery(hires, times, w, segs=None):
    """(read_delivery result, scored tracks) from the full-colour pass, or (None, []).
    Further ball paths follow as alternatives: a long selection may hold several.
    Each shot of an edited video is read on its own: no ball flies across a cut."""
    segs = segs or [{'i0': 0, 'i1': len(times)}]
    shots = [(k, sg['i0'], sg['i1']) for k, sg in enumerate(segs) if sg['i1'] - sg['i0'] >= 8]
    through = None
    for colour in ('yellow', 'red', 'white'):
        blobs, found = hires.seek_colour(colour), []
        for k, a, b in shots:
            if colour == 'white':
                reads = white_reads(blobs[a:b], times[a:b], w)
            else:
                paths = ball_paths(blobs[a:b], times[a:b], w)[:4]
                reads = [read_delivery(p, w) for p in paths]
                if through is None:
                    # A full toss that nobody touched: no event on the way, only the flight.
                    i = next((i for i, p in enumerate(paths) if bowled_until(p, w, falls=False) is not None), None)
                    if i is not None and reads[i]['bounceT'] is None and not reads[i]['contact']:
                        through = ({**reads[i], 'pts': [{**p, 'i': p['i'] + a} for p in reads[i]['pts']], 'colour': colour}, k)
            reads = [r for r in reads if r['bounceT'] is not None or r['contact']]
            if colour == 'red' or colour == 'yellow' and len(segs) > 1:
                # Red is also gloves, pads and shirts, and an edited video shows more
                # than balls being bowled: it has to fly like a delivery.
                reads = [r for r in reads if _is_delivery(r)]
            for r in reads:
                r['pts'], r['colour'] = [{**p, 'i': p['i'] + a} for p in r['pts']], colour
            found += [(r, k) for r in reads]
        if found:
            if len(shots) > 1:
                found.sort(key=lambda x: (x[0]['contact'] is None, -len(x[0]['pts'])))
            return found[0][0], [(100.0 - n, r['pts'], k) for n, (r, k) in enumerate(found)]
    return (through[0], [(100.0, through[0]['pts'], through[1])]) if through else (None, [])


def _is_delivery(read):
    """The ball ran away from a camera behind the bowler until it pitched or met
    the bat. A throw back to the bowler grows instead."""
    event = read['contact']['t'] if read['contact'] else read['bounceT']
    way_in = [p['d'] for p in read['pts'] if p['t'] <= event]
    if event is None or len(way_in) < 10:
        return False
    return float(np.median(way_in[:5])) >= 1.25 * float(np.median(way_in[-5:]))


def find_deliveries(path, start, end, seen=None):
    """Deliveries with a yellow-green ball, else with a red one, else with a white one."""
    return next((found for c in ('yellow', 'red', 'white') if (found := _find_deliveries(path, start, end, c, seen))), [])


def _find_deliveries(path, start, end, colour, seen=None):
    """Every delivery between start and end, from one quick colour pass.

    Returns [{'start', 'end', 'bounceT', 'contactT', 'points'}] in time order;
    points are in source pixels. Empty when the ball's colour is not covered.
    seen: a Seen that keeps what was read here.
    """
    cap = open_video(path)
    if not cap.isOpened():
        return []
    times, seeker, size, k = [], None, None, 1.0
    look = lambda f, size, seeker: seeker.add(cv2.resize(f, size, interpolation=cv2.INTER_AREA) if size[0] != f.shape[1] else f)  # noqa: E731
    work, keep = InOrder(), InOrder()
    keeping = seen is not None and not seen.times
    if keeping and (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) > Seen.LIMIT:
        keeping, seen.whole = False, False
    if keeping:
        seen.fps = cap.get(cv2.CAP_PROP_FPS) or 0
    try:
        if start > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = (cap.get(cv2.CAP_PROP_POS_MSEC) or 0) / 1000.0
            if t < start - 0.05:
                continue
            if t > end or (times and t <= times[-1]):
                if keeping and t <= end:
                    seen.whole = False
                break                              # past the end, or a file with no usable clock
            h, w = frame.shape[:2]
            if seeker is None:
                r = min(1.0, seek_side(colour) / max(w, h))
                size, k = (int(round(w * r)), int(round(h * r))), w / float(WORK_WIDTH)
                seeker = ColourSeeker(WORK_WIDTH / size[0], colour)
            work.add(look, frame, size, seeker)
            if keeping:
                keep.add(seen.add, frame)
            times.append(t)
        work.finish()
        keep.finish()
    finally:
        work.worker.shutdown(wait=True)
        keep.worker.shutdown(wait=True)
        cap.release()
    if seeker is None or len(times) < 12:
        return []
    blobs = seeker.finish()
    if seen is not None and (keeping or seen.times == times):
        seen.times, seen.found[colour] = times, (blobs, seeker.scale)
    return [{key: v for key, v in d.items() if key != 'at'} for d in deliveries_in(blobs, times, k, start, colour)]


def deliveries_in(blobs, times, k, start=0.0, colour='yellow'):
    """The deliveries among these frames' blobs, in time order; 'at' is bat contact, or when it was due."""
    found, reads = [], []
    if colour == 'white':
        reads = [(r, bool(r['bounceT'] is not None or r['contact']), r['inUntil']) for r in white_reads(blobs, times, WORK_WIDTH)]
    else:
        for path_pts in ball_paths(blobs, times, WORK_WIDTH)[:12]:
            read = read_delivery(path_pts, WORK_WIDTH)
            seen = bool(read['bounceT'] is not None or read['contact']) and _is_delivery(read)
            reads.append((read, seen, None if seen else bowled_until(path_pts, WORK_WIDTH)))
    for read, seen, lost in reads:
        if not seen and lost is None:
            continue
        if not seen:
            read = {**read, 'bounceT': None, 'contact': None}
        event = lost + 0.15 if not seen else read['contact']['t'] if read['contact'] else read['bounceT'] + 0.35
        found.append({'start': round(max(start, min(read['pts'][0]['t'] - 0.35, event - 0.8)), 2),
                      # A hit ball still in view is followed on: where it lands and runs is measured then, not worked out.
                      'end': round(min(times[-1], max(event + 1.3, min(read['pts'][-1]['t'] + 0.1, event + 3.0))), 2), 'at': event,
                      'bounceT': read['bounceT'], 'contactT': read['contact'] and round(read['contact']['t'], 4),
                      'points': _to_points(read['pts'], k)})
    out = []
    # Best path first: a second reading of the same ball is not another ball.
    for d in found:
        if all(abs(d['at'] - o['at']) > 1.2 for o in out):
            out.append(d)
    return sorted(out, key=lambda d: d['at'])


def _long_clip(path, detector, assist, start, end, camera_end):
    """A long selection: go straight to its one delivery, or list the several.
    None when no delivery was recognised, so the full search still runs."""
    seen = Seen()
    try:
        found = find_deliveries(path, start, end, seen)
    except Exception:  # noqa: BLE001 - the full search still runs
        log.exception('delivery finder failed')
        return None
    windows = [{'start': d['start'], 'end': d['end'], 'contactT': d['contactT'], 'source': 'delivery',
                'label': f'Delivery {i + 1}'} for i, d in enumerate(found)]
    if len(found) == 1:
        out = _analyse_clip(path, detector, assist, found[0]['start'], found[0]['end'], camera_end, seen)
        if not out.get('ok'):
            return None
        w = windows[0]
        out['delivery'] = w
        out['deliveries'] = windows
        out['analysisWindow'] = {'startSeconds': start, 'endSeconds': end}
        out['warnings'] = [{'id': 'long-clip-one-delivery', 'level': 'info', 'label': 'One delivery found in a long clip',
                            'detail': f'{w["start"]:.2f}-{w["end"]:.2f} s was analysed; no other delivery was seen in this selection.'}] + (out.get('warnings') or [])
        return out
    if len(found) < 2:
        return None
    return {'ok': False, 'held': True, 'partialSwingOnly': False, 'swingT': None, 'detector': 'colour-path',
            'reason': f'{len(found)} deliveries found in this selection. Choose one, or analyse them all.',
            'points': found[0]['points'], 'alternatives': [d['points'] for d in found[1:]], 'players': None,
            'tracksFound': len(found), 'candidates': windows, 'deliveries': windows,
            'analysisWindow': {'startSeconds': start, 'endSeconds': end},
            'warnings': [{'id': 'range-too-long', 'level': 'info', 'label': f'{len(found)} deliveries found',
                          'detail': 'Each one is analysed on its own.'}]}


_beside = ThreadPoolExecutor(max_workers=2, thread_name_prefix='beside')

PHONE_FOCAL = 0.78       # a phone's main camera, as a share of the long side in pixels


def _crease_plan(clip, times, players, lens, camera_end, ball_read, track, motion):
    """Creases, stumps and front foot: crease.plan_creases() for this clip, or None.
    Extra evidence: it must never lose a result."""
    if not isinstance(players, dict) or camera_end not in ('bowler', 'batter'):
        return None
    try:
        size = (int(clip['width']), int(clip['height']))
        focal, assumed = (lens or {}).get('focalPx'), False
        if not focal:
            focal, assumed = PHONE_FOCAL * max(size), True
        hit = (ball_read or {}).get('contact') or {}
        pass_t = hit.get('t') or (players.get('contact') or {}).get('t') or players.get('swingT')
        release = track[0]['t'] if ball_read and track else None
        moving = abs(float((motion or {}).get('panPct') or 0)) > 0.4
        return plan_creases(times, size, players, focal, camera_end, assumed, moving, release, pass_t, _ankles)
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).exception('crease reading failed')
        return None


def _crease_finish(finish, pics):
    try:
        return finish(pics)
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).exception('crease reading failed')
        return None


def _motion(grays, a, b):
    try:
        return camera_motion(grays, a, b)
    except Exception:  # noqa: BLE001
        return None


def _creases(frames, plan):
    """The planned reading with a pass over the video of its own."""
    if plan is None:
        return None
    wanted, cut, finish = plan
    try:
        pics = frames._read(wanted, cut, size=(frames.src_w, frames.src_h))
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).exception('crease reading failed')
        return None
    return _crease_finish(finish, pics)


def _ankles(picture):
    model = _pose_model()
    if model is None:
        return None
    res = model.predict(picture, imgsz=640, conf=0.3, verbose=False)
    k = res[0].keypoints if res else None
    return k.data.cpu().numpy().tolist() if k is not None and k.data is not None else None


def _analyse_clip(path, detector=None, assist=None, start_seconds=0.0, end_seconds=None, camera_end=None, seen=None):
    # RANSAC in camera_motion draws random samples. Seed it so the same clip
    # gives the same camera-motion reading on every run.
    cv2.setRNGSeed(0)
    _players_hint = None
    start_seconds = max(0.0, float(start_seconds or 0.0))
    if end_seconds is not None:
        end_seconds = max(start_seconds + 0.1, float(end_seconds))
        max_seconds = max(0.5, end_seconds - start_seconds)
    else:
        max_seconds = MAX_SECONDS
    if camera_end == 'bowler' and max_seconds > vision_config().long_range_s:
        quick = _long_clip(path, detector, assist, start_seconds, start_seconds + max_seconds, camera_end)
        if quick:
            return quick
    # The ball search reads the same frames as the working copy: one decode.
    clip, tap = (seen.window(path, start_seconds, end_seconds) if seen else None) or (None, None)
    if clip is None:
        tap = SeekTap() if camera_end == 'bowler' else None
        clip = read_clip(path, max_seconds=max_seconds, start_seconds=start_seconds, end_seconds=end_seconds, tap=tap)
    if clip is None:
        return {'ok': False, 'reason': 'Could not read this video on the server.'}
    grays, times, w = clip['grays'], clip['times'], clip['grays'][0].shape[1]
    if len(grays) < 5:
        return {'ok': False, 'reason': 'Clip is too short.'}
    # Edited and TV clips: split at camera cuts so a track never jumps between
    # shots, and look for the stumps lighting up (bowled).
    cuts = scene_cuts(clip['colors'])
    segs = split_scenes(len(grays), cuts, times)
    window_dur = max(0.0, float(times[-1] - times[0])) if times else 0.0
    # One threshold from config, not a literal repeated in every branch. A tuned
    # LONG_RANGE_S must change all of these decisions together.
    long_range_s = vision_config().long_range_s
    long_range = window_dur > long_range_s
    try:
        wicket = detect_wicket(clip['colors'], times, cuts)
    except Exception:  # noqa: BLE001 - an event detector must never lose the ball
        wicket = None
    # A batter hint before ball tracking stops the bowler/near-camera figure
    # from becoming the ball corridor anchor. Only do this when the camera end
    # is known: without it, position heuristics can pick a fielder instead.
    scored, used, model_fallback, swamped = [], 'motion', None, 0
    custom_frames = None
    hires = None
    ball_read = None
    if HiResFrames.worth_it(clip):
        hires = HiResFrames(path, clip, detector, tap=tap)
    if camera_end == 'bowler':
        # Also on a small video: the ball path is read from its own frames, whatever their size.
        try:
            ball_read, scored = _colour_delivery(hires or HiResFrames(path, clip, None, tap=tap), times, w, segs)
        except Exception:  # noqa: BLE001 - the older passes still run
            log.exception('colour path failed')
            ball_read, scored = None, []
        if ball_read:
            used = 'colour-path'
    if ball_read is None and camera_end in ('bowler', 'batter'):
        _players_hint = _early_batter_hint(clip, times, camera_end)
    if ball_read is None and detector is not None and getattr(detector, 'available', False):
        try:
            custom_frames, model_gap = _sampled_model_frames(clip['colors'], times, detector, hires=hires)
            scored = scored_tracks(custom_frames, times, w, min_points=3, segs=segs, frame_h=grays[0].shape[0], camera_end=camera_end, max_gap=model_gap)
            if scored:
                # Every frame across the flight the sparse pass found.
                custom_frames, _ = _densify_model_frames(custom_frames, clip['colors'], times, detector, scored[0][1], hires=hires)
                scored = scored_tracks(custom_frames, times, w, min_points=3, segs=segs, frame_h=grays[0].shape[0], camera_end=camera_end, max_gap=model_gap)
        except Exception as exc:  # noqa: BLE001 - fall back, but say so
            log.exception('ball model pass failed')
            scored, custom_frames, model_fallback = [], None, f'ball model failed: {exc}'
        if scored:
            used = getattr(detector, 'kind', 'yolo')
        elif model_fallback is None:
            model_fallback = 'ball model found no ball track; motion detection was used'
    # Keep weak YOLO result as fallback, but still try blob/assist passes when it is too short.
    weak_custom = bool(scored) and (len(scored[0][1]) < 8 or (scored[0][1][-1]['t'] - scored[0][1][0]['t']) < 0.25)
    custom = bool(scored) and (ball_read is not None or not weak_custom)
    assisted = None
    first = (scored, used, swamped)
    for attempt in (0, 1):
        if custom:
            break
        if attempt == 1:
            # Second pass: the ball model looks where the first pass found ball
            # movement, and its boxes join the blobs. Skipped without the model.
            if assist is None or not getattr(assist, 'available', False):
                break
            try:
                source_tracks = [t for _, t, _ in (scored or first[0])]
                idx, rows = assist_window(source_tracks, times, grays[0].shape[0])
                if not idx:
                    idx, rows = set(range(len(grays))), None
                assisted = model_frames(clip['colors'], assist, w, idx, rows)
            except Exception:  # noqa: BLE001 - the assist model is extra
                break
            if not any(assisted):
                assisted = None
                break
            first = (scored or first[0], used if scored else first[1], swamped)
            scored, used, swamped = [], 'motion', 0
        early_box = _working_box((_players_hint or {}).get('batter'), clip.get('scale'))
        blob_scored, blob_used, blob_swamped = _blob_pass(clip, grays, times, w, segs, assisted, camera_end=camera_end, batter_box=early_box)
        if blob_scored:
            scored, used, swamped = blob_scored, blob_used, blob_swamped
        if attempt == 1 and not scored:
            scored, used, swamped = first
    # Merge YOLO detections into the selected blob track when they agree in time/space.
    if ball_read is None and custom_frames is not None and scored:
        try:
            yolo_scored = scored_tracks(custom_frames, times, w, min_points=3, segs=segs, frame_h=grays[0].shape[0], camera_end=camera_end, max_gap=model_gap)
        except Exception:  # noqa: BLE001
            yolo_scored = []
        if yolo_scored:
            ytrack = yolo_scored[0][1]
            bscore, btrack, bscene = scored[0]
            merged = []
            yi = 0
            for p in btrack:
                while yi < len(ytrack) - 1 and abs(ytrack[yi + 1]['t'] - p['t']) <= abs(ytrack[yi]['t'] - p['t']):
                    yi += 1
                yp = ytrack[yi] if ytrack else None
                if yp is not None and abs(yp['t'] - p['t']) <= 0.08 and math.hypot(yp['u'] - p['u'], yp['v'] - p['v']) <= max(12.0, w * 0.03):
                    merged.append({**p, 'u': yp['u'], 'v': yp['v'], 'd': yp.get('d', p.get('d')), 'source': 'yolo'})
                else:
                    merged.append(p)
            # Also add YOLO points that fill gaps.
            for yp in ytrack:
                if all(abs(yp['t'] - p['t']) > 0.04 for p in merged):
                    merged.append(yp)
            merged.sort(key=lambda p: p['t'])
            if len(merged) >= len(btrack):
                scored[0] = (bscore + 0.1, merged, bscene)
                used = f'{used}+yolo'
    # Corridor YOLO pass (front camera small ball): run detector on upscaled crops and score.
    if detector is not None and getattr(detector, 'available', False):
        need_corridor = ball_read is None and ((not scored) or (len(scored[0][1]) < 8))
        if need_corridor:
            try:
                batter_hint = None
                swing_hint = None
                try:
                    _players_hint = analyse_players(clip['colors'], times, (scored[0][1] if scored else []), scale=clip['scale'], camera_end=camera_end, hires=hires)
                    batter_hint = (_players_hint or {}).get('batter')
                    swing_hint = (_players_hint or {}).get('swingT')
                except Exception:
                    batter_hint = None
                    swing_hint = None
                cframes, cused = _corridor_yolo_frames(clip, detector, batter_hint, camera_end, t_window=(float(swing_hint)-0.05, float(swing_hint)+0.6) if (swing_hint is not None and camera_end=='bowler') else None)
                if cframes:
                    corridor_box = _working_box(batter_hint, clip.get('scale'))
                    cscored = scored_tracks(cframes, times, w, min_points=5, segs=segs, frame_h=clip['grays'][0].shape[0], camera_end=camera_end, batter_box=corridor_box)
                    # Front-camera post-contact anchor: prefer tracks starting near batter box after swing.
                    if cscored and camera_end == 'bowler' and batter_hint and swing_hint is not None:
                        bx1,by1,bx2,by2 = [float(v)/max(1.0,float(clip.get('scale') or 1.0)) for v in batter_hint[:4]]
                        def _post_score(item):
                            _s, tr, _scene = item
                            if len(tr) < 5: return -999
                            p0 = tr[0]
                            # must start after swing-0.05 and near batter box (or just below it) and move down/toward camera
                            near_box = (bx1-60 <= p0['u'] <= bx2+120 and by1-80 <= p0['v'] <= by2+220)
                            after = p0['t'] >= float(swing_hint) - 0.05 and p0['t'] <= float(swing_hint) + 0.8
                            toward_cam = tr[-1]['v'] >= p0['v'] - 10
                            grows = tr[-1].get('d', p0.get('d', 0)) >= p0.get('d', 0) - 1
                            ok = near_box and after and toward_cam
                            return (1 if ok else 0, 1 if grows else 0, len(tr), _s)
                        cscored = sorted(cscored, key=_post_score, reverse=True)
                    if cscored and ((not scored) or len(cscored[0][1]) > len(scored[0][1]) or cscored[0][0] > scored[0][0]):
                        scored, used = cscored, cused
            except Exception:
                pass
    # Final fallback: if blob passes lost a weak YOLO track, keep it.
    if not scored and first[0]:
        scored, used, swamped = first
    s = clip['scale']
    if wicket:
        wicket = {**wicket, 'box': [round(v * s, 1) for v in wicket['box']]}
        # The delivery is the one that hit the stumps: prefer tracks from that shot.
        wk = next((k for k, sg in enumerate(segs) if sg['i0'] <= wicket['frame'] < sg['i1']), None)
        scored.sort(key=lambda x: (x[2] != wk, -x[0]))
    tracks = [t if ball_read else steady_sizes(t) for _, t, _ in scored]
    # Filter out candidates that mostly follow the bowler/near-camera foreground (front camera).
    if camera_end == 'bowler' and tracks and ball_read is None:
        try:
            from players import detect_people, _is_near_camera_bowler
            h0,w0 = clip['colors'][0].shape[:2]
            bowler_boxes = []
            for i in range(0, len(clip['colors']), max(1, len(clip['colors'])//12)):
                boxes, kind = detect_people(clip['colors'][i], None)
                for b in boxes or []:
                    if len(b) >= 4 and _is_near_camera_bowler([float(v) for v in b[:4]], h0, w0):
                        bowler_boxes.append([float(v) for v in b[:4]])
            def in_bowler(u,v):
                for b in bowler_boxes:
                    if u >= b[0]-10 and u <= b[2]+10 and v >= b[1]-10 and v <= b[3]+10:
                        return True
                return False
            kept=[]
            for tr in tracks:
                if not tr: continue
                inside = sum(1 for p in tr if in_bowler(p['u'], p['v']))
                far_end = sum(1 for p in tr if p['v'] < h0*0.55)
                if inside >= max(2, len(tr)*0.5):
                    continue
                if tr[0]['v'] > h0*0.65 and far_end == 0:
                    continue
                kept.append(tr)
            if kept:
                tracks = kept
        except Exception:
            pass
    scene = segs[scored[0][2]] if scored else (segs[wk] if wicket and wk is not None else segs[0])
    # Did the camera zoom or pan while the ball was in the air?
    if tracks:
        a = _frame_at(times, tracks[0][0]['t'] - 0.3)
        b = _frame_at(times, max(tracks[0][-1]['t'], wicket['t'] if wicket else 0) + 0.3) + 1
        a, b = max(a, scene['i0']), min(b, scene['i1'])
    else:
        a, b = scene['i0'], scene['i1']
    # With a ball it is worked out while the players are being looked for.
    motion_job = hand(_beside, _motion, grays, a, b) if tracks else None
    motion = None if motion_job else _motion(grays, a, b)
    aw_start = float(clip.get('requestedStart', start_seconds))
    aw_end = float(clip.get('requestedEnd', end_seconds if end_seconds is not None else (times[-1] if times else start_seconds)))
    scene_out = {'start': scene['start'], 'end': scene['end']}
    # For windowed analysis, make scene debug reflect the selected window.
    if clip.get('windowed'):
        scene_out = {'start': aw_start, 'end': aw_end}
    events = {
        'scenes': [{'start': sg['start'], 'end': sg['end']} for sg in segs],
        'scene': scene_out,
        'cameraMotion': motion,
        'wicket': wicket,
        'analysisWindow': {'startSeconds': aw_start, 'endSeconds': aw_end},
    }
    warnings = _warnings(clip, model_fallback)
    scene_at = len(warnings)
    if motion_job is None:
        warnings += _scene_warnings(segs, scene, motion)
    if swamped > len(grays) * 0.2:
        warnings.append({'id': 'server-swamped', 'level': 'warn', 'label': 'Ball not traceable in moving shots',
                         'detail': f'{swamped} of {len(grays)} frames moved as a whole (camera zoom/pan), '
                                   'so no ball could be separated from the background there.'})
    span = max(1e-6, (times[-1] - times[0]) if times else 0.0)
    base = {
        'detector': used,
        'fps': round(clip.get('fps', 0) or 0, 2),
        'sampleFps': round((len(grays) - 1) / span, 2) if len(grays) > 1 else 0,
        'frames': len(grays),
        'width': clip.get('width'),
        'height': clip.get('height'),
        'points': [],
        'alternatives': [],
        'players': None,
        'tracksFound': 0,
        **events,
        'warnings': warnings,
    }
    if not tracks:
        # Front/far-end fallback: upscale crop corridor (small ball) before giving up.
        try:
            h0,w0 = grays[0].shape[:2]
            # corridor where ball travels between bowler release and far-end batter
            x0,x1 = int(w0*0.15), int(w0*0.85)
            y0,y1 = int(h0*0.10), int(h0*0.78)
            crop_colors = [c[y0:y1, x0:x1] for c in clip['colors']]
            crop_grays = [g[y0:y1, x0:x1] for g in grays]
            up_colors = [cv2.resize(c,( (x1-x0)*2, (y1-y0)*2), interpolation=cv2.INTER_CUBIC) for c in crop_colors]
            up_grays = [cv2.resize(g,( (x1-x0)*2, (y1-y0)*2), interpolation=cv2.INTER_CUBIC) for g in crop_grays]
            up_w = up_grays[0].shape[1]
            cands_up = [ [] ]
            for i in range(1,len(up_grays)-1):
                cc = candidates(up_grays[i-1], up_grays[i], up_grays[i+1])
                cands_up.append(cc)
            cands_up.append([])
            hint_box = (_players_hint or {}).get('batter') if isinstance(_players_hint, dict) else None
            if hint_box and len(hint_box) >= 4:
                # Batter box is in source pixels; map it into the upscaled crop.
                hint_box = [(float(hint_box[0]) / s - x0) * 2, (float(hint_box[1]) / s - y0) * 2,
                            (float(hint_box[2]) / s - x0) * 2, (float(hint_box[3]) / s - y0) * 2]
            scored_up = scored_tracks(cands_up, times, up_w, min_points=4, segs=segs, frame_h=up_grays[0].shape[0], camera_end=camera_end, batter_box=hint_box)
            if scored_up:
                # map points back to original coordinates
                remapped=[]
                for sc,tr,si in scored_up:
                    tr2=[]
                    for p in tr:
                        pp=dict(p)
                        pp['u']=p['u']/2 + x0
                        pp['v']=p['v']/2 + y0
                        if 'd' in p: pp['d']=p['d']/2
                        tr2.append(pp)
                    remapped.append((sc,tr2,si))
                tracks = [t for _, t, _ in remapped]
                used = used + '+crop-upscaled'
        except Exception:  # noqa: BLE001 - last-chance pass, must not lose the result
            log.exception('upscaled corridor pass failed')
    if not tracks:
        players = None
        try:
            players = analyse_players(clip['colors'], times, [], scale=s, camera_end=camera_end, hires=hires)
        except Exception as exc:  # noqa: BLE001
            players = {'error': str(exc)}
        base['players'] = players
        if isinstance(players, dict):
            det = players.get('detector')
            if det == 'motion' or not players.get('batter'):
                base['batterUnreliable'] = True
            if isinstance(players, dict) and (players.get('contact') or {}).get('t') is None:
                base['contactConfirmed'] = False
        if wicket:
            # A wicket is an event, not a delivery. With no ball track there is
            # no pace, length, line or shot to measure, so it must never be
            # reported as a successful delivery. Keep the wicket as evidence.
            return {'ok': False, 'held': True,
                    'reason': 'No ball track could be measured; wicket detection alone is not a delivery.',
                    **base,
                    'warnings': warnings + (_player_warnings(players) if isinstance(players, dict) else [])}
        # Partial swing-only result: report swing/footwork evidence, but do not guess ball.
        swing_t = (players or {}).get('swingT') if isinstance(players, dict) else None
        if swing_t is not None:
            reason = f'Ball not tracked; possible batter movement near {swing_t:.2f}s (no ball speed/direction).'
        else:
            reason = 'No ball track found in the selected section.'
        if base.get('batterUnreliable'):
            reason = 'Batter detection unreliable; ' + reason
        return {'ok': False, 'reason': reason, **base, 'warnings': warnings + (_player_warnings(players) if isinstance(players, dict) else [])}

    # Reject absurdly long "flight" tracks; a cricket ball in flight is < ~1.5s.
    max_flight_s = 1.5
    filtered = []
    for tr in tracks:
        if len(tr) < 2:
            continue
        dur = tr[-1]['t'] - tr[0]['t']
        if ball_read or dur <= max_flight_s:   # release to the end of the shot
            filtered.append(tr)
            continue
        # keep the densest 1.5s window
        best = tr
        best_score = -1
        j = 0
        for i in range(len(tr)):
            while j < len(tr) and tr[j]['t'] - tr[i]['t'] <= max_flight_s:
                j += 1
            window = tr[i:j]
            if len(window) < 3:
                continue
            span = math.hypot(window[-1]['u']-window[0]['u'], window[-1]['v']-window[0]['v'])
            score = len(window) + span / max(1.0, w) * 10
            if score > best_score:
                best_score, best = score, window
        if len(best) >= 3:
            filtered.append(best)
    if filtered:
        tracks = filtered
    # Who is in the frame: find the batter, then confirm bat contact near them.
    lens = read_lens(path, clip['width'], clip['height'])
    crease_plan = lambda who: _crease_plan(clip, times, who, lens, camera_end, ball_read, tracks[0], motion_job.result() if motion_job else motion)  # noqa: E731
    early = {}

    def on_batter(known):
        plan = crease_plan(known)
        return plan and (*plan[:2], lambda pics: early.update(known=known, job=hand(_beside, _crease_finish, plan[2], pics)))
    try:
        players = analyse_players(clip['colors'], times, tracks[0], scale=s, camera_end=camera_end, hires=hires,
                                  ball_read=ball_read, on_batter=on_batter)
    except Exception as exc:  # noqa: BLE001 - player detection must never lose the ball
        players = {'error': str(exc)}
    if motion_job:
        base['cameraMotion'] = motion_job.result()
        warnings[scene_at:scene_at] = _scene_warnings(segs, scene, base['cameraMotion'])
    # Root-cause first when batter evidence is unreliable.
    if isinstance(players, dict):
        det = players.get('detector')
        has_batter = bool(players.get('batter'))
        contact = players.get('contact') or {}
        if det not in ('yolo','hog') or not has_batter:
            base['batterUnreliable'] = True
        if contact.get('t') is None:
            base['contactConfirmed'] = False
        else:
            base['contactConfirmed'] = True
        # If no real person model is available, do not continue with motion-based box/result.
        if det == 'motion':
            return {
                **base,
                'ok': False,
                'reason': 'Batter detection unreliable (person model unavailable; motion-only box rejected).',
                'tracksFound': len(tracks),
                'points': _to_points(tracks[0], s),
                'alternatives': [_to_points(t, s) for t in tracks[1:]],
                'players': players,
                'warnings': warnings + _player_warnings(players),
            }
        # A real person model ran but found nobody at the striker's end. With a
        # front-on camera the large figure near the lens is the bowler, not the
        # batter; naming him the striker is the reported false positive. Say so
        # explicitly instead of burying it in a generic "unreliable" reason.
        if not has_batter and camera_end in ('bowler', 'batter'):
            end = 'far (batter) end' if camera_end == 'bowler' else 'near (batter) end'
            reason = (f'Batter detection unreliable: camera is at the {camera_end} end, '
                      f'but no person was detected at the {end}. '
                      'The nearby person is the bowler/fielder, not the striker.')
            warning = {
                'id': 'batter-end', 'level': 'warn', 'label': 'No batter detected at the striker end',
                'detail': f'Camera is at the {camera_end} end; no person was found at the {end}.',
            }
            return {
                **base,
                'ok': False,
                'reason': reason,
                'tracksFound': len(tracks),
                'points': _to_points(tracks[0], s),
                'alternatives': [_to_points(t, s) for t in tracks[1:]],
                'players': players,
                'warnings': [warning] + warnings + _player_warnings(players),
            }

    # Read beside the swing from the same batter; only for another one are they read again.
    same = early and isinstance(players, dict) and all(players.get(k) == v for k, v in early['known'].items())
    base['crease'] = early['job'].result() if same else _creases(hires or HiResFrames(path, clip, None), crease_plan(players))
    if ball_read:
        if isinstance(players, dict) and pitched_behind(ball_read, tracks[0], players.get('batter'), s):
            # It came down only after it had gone past him: a full toss, missed.
            ball_read = {**ball_read, 'bounceT': None}
            players['missed'] = players['ballReachedBatter'] = True
        hit = ball_read['contact']
        base['lens'] = lens
        base['ballPath'] = {'colour': ball_read.get('colour'), 'bounceT': ball_read['bounceT'], 'contactT': hit and hit['t'],
                            'contactU': hit and round(hit['u'] * s, 1), 'contactV': hit and round(hit['v'] * s, 1), 'landT': ball_read['landT'],
                            'missed': bool(isinstance(players, dict) and players.get('missed'))}
    points = _to_points(tracks[0], s)
    alternatives = [_to_points(t, s) for t in tracks[1:]]
    # When the result comes from the ball model, ignore frames where the model
    # did not fire only when they are clearly inconsistent. Keep gap-filling
    # non-YOLO points near the YOLO trajectory (small-ball misses).
    if used.startswith('yolo'):
        m = [p for p in points if p.get('src') == 'yolo']
        if len(m) >= 3 and len(m) / max(1, len(points)) >= 0.3:
            mts = np.array([p['t'] for p in m], dtype=float)
            mus = np.array([p['u'] for p in m], dtype=float)
            mvs = np.array([p['v'] for p in m], dtype=float)
            kept = []
            for p in points:
                if p.get('src') == 'yolo':
                    kept.append(p); continue
                # keep only points inside YOLO time span (or tiny edge gap) and near trajectory
                if p['t'] < mts.min() - 0.08 or p['t'] > mts.max() + 0.08:
                    continue
                iu = float(np.interp(p['t'], mts, mus))
                iv = float(np.interp(p['t'], mts, mvs))
                if math.hypot(p['u'] - iu, p['v'] - iv) <= 35.0:
                    kept.append(p)
            if len(kept) >= len(m):
                points = kept
            alts2 = []
            for a in alternatives:
                am = [p for p in a if p.get('src') == 'yolo']
                if len(am) >= 3 and len(am) / max(1, len(a)) >= 0.3:
                    ats = np.array([p['t'] for p in am], dtype=float)
                    aus = np.array([p['u'] for p in am], dtype=float)
                    avs = np.array([p['v'] for p in am], dtype=float)
                    aa = []
                    for p in a:
                        if p.get('src') == 'yolo':
                            aa.append(p); continue
                        if p['t'] < ats.min() - 0.08 or p['t'] > ats.max() + 0.08:
                            continue
                        iu = float(np.interp(p['t'], ats, aus)); iv = float(np.interp(p['t'], ats, avs))
                        if math.hypot(p['u'] - iu, p['v'] - iv) <= 35.0:
                            aa.append(p)
                    a = aa
                if len(a) >= 3:
                    alts2.append(a)
            alternatives = alts2

    # Reject clearly unreliable ball tracks (prevents bowler-hand junk becoming a result).
    def _track_unreliable(pts):
        if len(pts) < 6:
            return 'Only {} ball positions tracked'.format(len(pts))
        dur = float(pts[-1]['t'] - pts[0]['t']) if len(pts) > 1 else 0.0
        if dur < 0.15:
            return 'Ball track too short'
        h0 = float(clip.get('height') or 0)
        if camera_end == 'bowler' and h0 > 0:
            near_batter = sum(1 for p in pts if p.get('v', 9999) < h0 * 0.62)
            # For front camera, a real delivery/contact should reach far-end batter zone.
            if near_batter == 0:
                return 'Ball track never reached batter zone'
            # Post-contact anchor: if swing is known, require track to start near batter box after swing.
            swing_t = (players or {}).get('swingT') if isinstance(players, dict) else None
            batter = (players or {}).get('batter') if isinstance(players, dict) else None
            if swing_t is not None and batter and len(batter) >= 4:
                p0 = pts[0]
                bx1,by1,bx2,by2 = [float(v) for v in batter[:4]]
                starts_after_swing = (p0.get('t', 0) >= float(swing_t) - 0.10)
                # Margins scale with the batter (the bat reaches about a body
                # width out); fixed pixels were ~3x too tight on 4K source.
                bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
                def _near(u, v):
                    return (bx1 - max(90, 0.75 * bw) <= u <= bx2 + max(140, 0.75 * bw) and
                            by1 - max(120, 0.3 * bh) <= v <= by2 + max(260, 0.4 * bh))
                near_box = _near(p0.get('u', 1e9), p0.get('v', 1e9))
                if not near_box and len(pts) >= 4:
                    # The first sighting comes some frames after the hit: trace
                    # the ball back along its first points to the swing (at
                    # most 0.2 s). IMG_3205: first seen 0.1 s off the bat,
                    # 27 px outside the margin, and the shot was refused.
                    q = pts[3]
                    dt = max(1e-3, q.get('t', 0) - p0.get('t', 0))
                    back = min(0.2, max(0.0, p0.get('t', 0) - float(swing_t)))
                    near_box = _near(p0['u'] - (q['u'] - p0['u']) / dt * back,
                                     p0['v'] - (q['v'] - p0['v']) / dt * back)
                if starts_after_swing and not near_box:
                    return 'Post-swing ball track does not start near batter box'
                if starts_after_swing and len(pts) < 8:
                    return 'Only {} ball positions tracked after swing'.format(len(pts))
                if starts_after_swing and (pts[-1].get('v', 0) < p0.get('v', 0) - 15):
                    return 'Post-swing track moves away from camera (unlikely for front-camera shot)'
        return None

    track_reason = _track_unreliable(points)
    if track_reason:
        swing_t = (players or {}).get('swingT') if isinstance(players, dict) else None
        # Even on an unreliable track, only say "no single delivery" when the
        # range really is ambiguous. One isolated flight must keep its own
        # specific reason instead of being hidden behind a long-range message.
        cand_windows, effective_long = [], False
        if long_range:
            effective_long, cand_windows, _ = _range_decision(
                window_dur, points, alternatives, aw_start, aw_end,
                long_range_s, vision_config().min_ball_points,
            )
        if effective_long:
            # Do not report a single swing time for a long multi-delivery range.
            reason = f'Range too long ({window_dur:.1f}s): select one delivery. Ball not tracked ({track_reason.lower()}).'
            reason += ' No single delivery selected.'
        elif swing_t is not None:
            reason = f'Ball not tracked ({track_reason.lower()}); possible batter movement near {swing_t:.2f}s (no ball speed/direction).'
        else:
            reason = f'Ball not tracked ({track_reason.lower()}).'
        if base.get('batterUnreliable'):
            reason = 'Batter detection unreliable; ' + reason
        warn2 = list(warnings)
        # Range too long: do not treat as one shot.
        if effective_long:
            warn2 = [{'id': 'range-too-long', 'level': 'warn', 'label': 'Range too long: select one delivery', 'detail': f'Selected range is {window_dur:.1f}s. Select a single delivery (about 2-4s) so ball selection is not ambiguous.'}] + warn2
        # Ball likely too small to detect (far-end tiny batter box).
        batter_box = (players or {}).get('batter') if isinstance(players, dict) else None
        if batter_box and len(batter_box) >= 4:
            bw = abs(float(batter_box[2]) - float(batter_box[0]))
            if bw < 40:
                warn2 = [{'id': 'ball-too-small', 'level': 'warn', 'label': 'Ball too small to track at this distance', 'detail': f'Batter box is only {bw:.0f}px wide in the analysed frame; the ball is likely too small to detect reliably.'}] + warn2
        return {
            **base,
            'ok': False,
            'held': True,
            'reason': reason,
            'partialSwingOnly': (swing_t is not None) and not effective_long,
            'swingT': None if effective_long else swing_t,
            'tracksFound': len(tracks),
            'points': points,
            'alternatives': alternatives,
            'players': players,
            'candidates': cand_windows,
            'warnings': warn2 + _player_warnings(players),
            'contactConfirmed': bool((players or {}).get('contact')) if isinstance(players, dict) else False,
        }

    # Expose a minimal no-fabrication debug trail for regression tests/callers.
    base['trackDebug'] = {
        'primaryPoints': len(points),
        'alternativeCount': len(alternatives),
        'primaryDurationS': round((points[-1]['t'] - points[0]['t']), 3) if len(points) > 1 else 0,
    }
    # A long range is ambiguous only when tracking actually found several
    # deliveries. One coherent ball flight is one delivery even when the clip is
    # a little longer than the usual 2-4 s: refusing with "No single delivery
    # selected" while returning a candidate window contradicted the evidence.
    cand_windows, isolated_delivery = [], False
    if long_range:
        effective_long, cand_windows, isolated_delivery = _range_decision(
            window_dur, points, alternatives, aw_start, aw_end,
            long_range_s, vision_config().min_ball_points,
        )
    else:
        effective_long = False
    if effective_long:
        warnings = [{'id': 'range-too-long', 'level': 'warn', 'label': 'Range too long: select one delivery', 'detail': f'Selected range is {window_dur:.1f}s. Select a single delivery (about 2-4s) so ball selection is not ambiguous.'}] + warnings
    elif isolated_delivery:
        win = cand_windows[0]
        warnings = [{'id': 'long-clip-one-delivery', 'level': 'info',
                     'label': 'One delivery isolated from a long clip',
                     'detail': f'The selected range is {window_dur:.1f}s; one ball flight was tracked '
                               f'from {win["start"]:.2f}s to {win["end"]:.2f}s and used as the delivery.'}] + warnings
    # Ball likely too small to detect (far-end tiny batter box).
    batter_box = (players or {}).get('batter') if isinstance(players, dict) else None
    if batter_box and len(batter_box) >= 4:
        bw = abs(float(batter_box[2]) - float(batter_box[0]))
        if bw < 40:
            warnings = [{'id': 'ball-too-small', 'level': 'warn', 'label': 'Ball too small to track at this distance', 'detail': f'Batter box is only {bw:.0f}px wide in the analysed frame; the ball is likely too small to detect reliably.'}] + warnings
    out = {
        **base,
        'ok': True,
        'tracksFound': len(tracks),
        'points': points,
        'alternatives': alternatives,
        'players': players,
        'warnings': warnings + _player_warnings(players),
    }
    try:
        from plausibility import evaluate as _eval_plaus
        pl = _eval_plaus(out, warnings=out.get('warnings') or [])
        out['plausibility'] = pl
        if pl.get('held'):
            out['ok'] = False
            out['reason'] = 'Held: ' + '; '.join(pl.get('reasons') or ['implausible result'])
            out['held'] = True
    except Exception:
        pass
    # A verified striker saying the ball never reached him is stronger than a
    # plausible-looking pixel path. That path is a bounce, a net or a fielder;
    # holding here prevents a caller from reading it as a delivery the batter
    # simply let go. The swing evidence is kept for the diagnosis panel.
    bat_field = out.get('players') if isinstance(out.get('players'), dict) else {}
    _bat_contact = bat_field.get('contact') if isinstance(bat_field.get('contact'), dict) else {}
    if (out.get('ok') and bat_field.get('batter') and bat_field.get('batterUnreliable') is not True
            and bat_field.get('ballReachedBatter') is False
            and _bat_contact.get('t') is None):
        out['ok'] = False
        out['held'] = True
        out['reason'] = 'Ball did not reach the batter. Record the ball from release through the shot.'
        out['partialSwingOnly'] = isinstance(bat_field.get('swingT'), (int, float)) and math.isfinite(bat_field['swingT'])
    # Genuinely ambiguous long ranges are held with their reviewable windows.
    if effective_long:
        held_reason = out.get('reason') if str(out.get('reason') or '').startswith('Held:') else None
        out['ok'] = False
        out['held'] = True
        out['partialSwingOnly'] = False
        out['swingT'] = None
        out['candidates'] = cand_windows
        out['reason'] = f'Range too long ({window_dur:.1f}s): select one delivery. No single delivery selected.'
        if held_reason:
            out['reason'] += ' ' + held_reason
    elif isolated_delivery and out.get('ok'):
        # Keep the measured window visible instead of silently discarding it.
        out['candidates'] = cand_windows
    return out


def analyse_clip(path, detector=None, assist=None, start_seconds=0.0, end_seconds=None, camera_end=None):
    """Public entry point: every result carries the same evidence contract.

    Keeping the wrapper outside the tracking logic means an early refusal (no
    batter, no delivery, engine failure) gets the same quality schema as a
    successful analysis. Callers can therefore branch on `quality.status`
    without special-casing each failure path.
    """
    use_cores()
    with First():
        return attach_quality(_analyse_clip(path, detector, assist, start_seconds, end_seconds, camera_end))


def _scene_warnings(segs, scene, motion):
    out = []
    if len(segs) > 1:
        out.append({'id': 'server-cuts', 'level': 'warn', 'label': f'Edited clip: {len(segs)} camera shots',
                    'detail': f"Ball tracked only within the shot {scene['start']:.1f}–{scene['end']:.1f} s; "
                              'replays, close-ups and other shots were ignored.'})
    if motion and motion.get('moving') and motion.get('ok', True):
        zoom = motion.get('zoomPct')
        pan = motion.get('panPct')
        detail = "The camera moved during the delivery"
        if isinstance(zoom, (int, float)) and isinstance(pan, (int, float)):
            detail += f" (zoom {zoom:.0f}%, pan {pan:.0f}% of the frame)."
        else:
            detail += "."
        detail += " Speed, length, line and direction need a fixed camera, so they are held."
        out.append({'id': 'server-camera-moving', 'level': 'error', 'label': 'TV camera zoomed or panned',
                    'detail': detail})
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
        rs = clip.get('requestedStart')
        re_ = clip.get('requestedEnd')
        if clip.get('windowed') and rs is not None and re_ is not None:
            out.append({'id': 'server-window', 'level': 'info',
                        'label': 'Selected section analysed',
                        'detail': f"Only the selected section {rs:.1f}–{re_:.1f} s was analysed."})
        else:
            out.append({'id': 'server-truncated', 'level': 'warn', 'label': f'Only the first {int(MAX_SECONDS)} s analysed',
                        'detail': 'Trim the clip to one delivery.'})
    if (clip.get('width') or 0) < 320:
        out.append({'id': 'server-res', 'level': 'warn', 'label': f"Low resolution video ({clip.get('width')} px wide)",
                    'detail': 'The ball is only a few pixels: size-based depth is unreliable.'})
    if model_fallback:
        out.append({'id': 'server-model', 'level': 'warn', 'label': 'Ball model not used', 'detail': model_fallback})
    return out

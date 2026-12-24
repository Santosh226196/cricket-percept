"""Many balls in one long video: find each one, cut it out, hand it on.

Works on a finished upload and on a live recording that is still arriving. The
video is read once, a few times faster than it plays; every few seconds the last
stretch is searched for a delivery (clip.deliveries_in: the ball must run away
from the camera, pitch or meet the bat). A ball found is copied into a short clip
of its own without re-compressing it, so its analysis sees the filmed pixels.
"""
import logging
import os
import secrets
import shutil
import subprocess
import threading
import time

import cv2

from ball_colour import ColourSeeker, seek_side
from clip import WORK_WIDTH, deliveries_in
from lens import lens_tags
from turbo import InOrder, open_video, use_cores

log = logging.getLogger(__name__)
FFMPEG = shutil.which('ffmpeg') or '/opt/homebrew/bin/ffmpeg'
FFPROBE = os.path.join(os.path.dirname(FFMPEG), 'ffprobe')

LOOK_EVERY = 2.0       # s of new video between searches
SETTLED = 1.6          # a delivery is taken once this much video after its bat contact has been read
BACK = 7.5             # s searched each time: a whole delivery always fits in one search
APART = 1.2            # two readings closer than this are the same ball
OTHER_AFTER = 30.0     # s without a yellow-green ball before red or white finds count
PRE, POST = 0.6, 0.4   # s kept around a ball's section in its clip


class Recording:
    """A live recording arriving in pieces, appended to one file."""

    def __init__(self, store, ctype='video/mp4', ext='.mp4'):
        self.store, self.ctype = store, ctype
        self.path = store.new_path(ext)
        open(self.path, 'wb').close()
        self.id = store.adopt(self.path, secrets.token_hex(32), ctype)
        self.use = store.use(self.id)
        self.use.__enter__()                         # never dropped while it is being filmed
        self.next, self.size, self.touched = 0, 0, time.monotonic()
        self.ended, self.news, self.lock = threading.Event(), threading.Condition(), threading.Lock()

    def add(self, n, data):
        """Append piece n. A piece sent twice is ignored; False when one is missing."""
        with self.lock:
            if self.ended.is_set() or n > self.next:
                return False
            if n == self.next:
                with open(self.path, 'ab') as fh:
                    fh.write(data)
                self.next += 1
                self.size += len(data)
                self.touched = time.monotonic()
        with self.news:
            self.news.notify_all()
        return True

    def end(self):
        with self.lock:
            if self.ended.is_set():
                return
            self.ended.set()
            self.store.resize(self.id)
            self.use.__exit__(None, None, None)
        with self.news:
            self.news.notify_all()

    def feed(self, pipe, stop):
        """Copy the file into the pipe as it grows; closing it tells the reader the video is over."""
        try:
            with open(self.path, 'rb') as src, open(pipe, 'wb', buffering=0) as dst:
                while not stop.is_set():
                    part = src.read(1 << 18)
                    if part:
                        while part:
                            part = part[dst.write(part):]
                    elif self.ended.is_set():
                        if not (part := src.read(1 << 18)):
                            return
                        dst.write(part)
                    else:
                        with self.news:
                            self.news.wait(0.5)
        except (BrokenPipeError, OSError):
            pass


def video_seconds(path):
    """Length of a video file, or None."""
    try:
        out = subprocess.run([FFPROBE, '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return float(out)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _keyframe_before(path, t):
    """Time of the last frame at or before t that a copy can start from."""
    out = subprocess.run([FFPROBE, '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts_time,flags', '-of', 'csv=p=0',
                          '-read_intervals', f'{max(0.0, t - 6):.3f}%{t + 0.01:.3f}', path], capture_output=True, text=True, timeout=30).stdout
    keys = [float(a[0]) for a in (line.split(',') for line in out.splitlines()) if len(a) > 1 and 'K' in a[1] and a[0] not in ('', 'N/A')]
    keys = [k for k in keys if k <= t + 1e-3]
    return max(keys) if keys else 0.0


def cut_clip(store, path, start, end, ctype='video/mp4'):
    """Copy start..end into its own clip, untouched. Returns (clip id, seconds cut off the front)."""
    webm = ctype == 'video/webm'
    k = _keyframe_before(path, max(0.0, start))
    out = store.new_path('.webm' if webm else '.mp4')
    tags = [x for key, v in lens_tags(path).items() for x in ('-metadata', f'{key}={v}')]
    try:
        done = subprocess.run([FFMPEG, '-v', 'error', '-y', '-ss', f'{k:.6f}', '-i', path, '-t', f'{end - k:.3f}', '-map', '0:v:0', '-c', 'copy',
                               *tags, *([] if webm else ['-movflags', '+faststart+use_metadata_tags']), out], capture_output=True, text=True, timeout=60)
        if done.returncode or not os.path.getsize(out):
            raise OSError((done.stderr or 'empty clip').strip()[-200:])
    except (OSError, subprocess.SubprocessError):
        if os.path.exists(out):
            os.unlink(out)
        raise
    return store.adopt(out, ctype='video/webm' if webm else 'video/mp4'), k


class BallFinder:
    """Reads one stored video (or live recording) in its own thread; see state()."""

    def __init__(self, store, cid, recording=None):
        self.store, self.cid, self.recording = store, cid, recording
        self.balls, self.scanned, self.duration = [], 0.0, None
        self.done, self.error = False, None
        self.stop, self.lock = threading.Event(), threading.Lock()
        self.thread = threading.Thread(target=self._run, name='balls', daemon=True)

    def begin(self):
        self.thread.start()
        return self

    def state(self):
        with self.lock:
            return {'ok': True, 'clip': self.cid, 'scanned': round(self.scanned, 2), 'duration': self.duration,
                    'live': bool(self.recording and not self.recording.ended.is_set()),
                    'done': self.done, 'error': self.error, 'balls': [dict(b) for b in self.balls]}

    # ------------------------------------------------------------ the search

    def _run(self):
        try:
            use_cores()
            with self.store.use(self.cid) as path:
                if self.recording:
                    read = self._live(path)
                    self.recording.ended.wait()
                    if not read and not self.stop.is_set():
                        self._scan(open_video(path), path)      # a recorder that writes its index last
                else:
                    self.duration = video_seconds(path)
                    self._scan(open_video(path), path)
        except Exception as exc:  # noqa: BLE001 - the app shows the reason
            log.exception('ball finder failed')
            self.error = f'The video could not be searched: {exc}'
        finally:
            self.done = True

    def _live(self, path):
        pipe = path + '.pipe'
        os.mkfifo(pipe)
        feeder = threading.Thread(target=self.recording.feed, args=(pipe, self.stop), daemon=True)
        feeder.start()
        try:
            cap = cv2.VideoCapture(pipe, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3_600_000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3_600_000])
            return self._scan(cap, path) > 12
        finally:
            os.unlink(pipe)

    def _scan(self, cap, path):
        """Read every frame once. Returns how many there were."""
        times, seekers, sizes, k, looked = [], {}, {}, 1.0, 0.0
        waiting = {'red': [], 'white': []}               # their finds, until it is clear there is no yellow ball

        def look_at(frame, colours):
            pics = {}
            for c in colours:
                s, small = seekers.get(c), sizes[c]
                if s is None:
                    continue
                if small not in pics:
                    pics[small] = cv2.resize(frame, small, interpolation=cv2.INTER_AREA) if small[0] != frame.shape[1] else frame
                s.add(pics[small])

        def search(last=False):
            now = times[-1]
            for colour in list(seekers):
                if colour not in seekers:
                    continue
                blobs = seekers[colour].finish() if last else seekers[colour].out
                n = min(len(blobs), len(times))
                a = next((i for i, t in enumerate(times[:n]) if t >= now - BACK), n)
                if n - a < 12:
                    continue
                for d in deliveries_in(blobs[a:n], times[a:n], k, times[a], colour):
                    if not last and d['at'] > now - SETTLED:
                        continue                          # its end is still to come
                    if any(abs(d['at'] - b['at']) <= APART for b in self.balls + waiting.get(colour, [])):
                        continue
                    if colour in waiting:
                        waiting[colour].append(d)
                    else:
                        # One ball is in play, and this is its colour.
                        for other in [c for c in seekers if c != colour]:
                            del seekers[other]
                        waiting.clear()
                        self._keep(path, d)
            if waiting and not self.balls and (last or now >= OTHER_AFTER) and any(waiting.values()):
                colour = max(waiting, key=lambda c: len(waiting[c]))
                for d in waiting[colour]:
                    self._keep(path, d)
                for other in [c for c in seekers if c != colour]:
                    del seekers[other]
                waiting.clear()

        work, beside = InOrder(), InOrder()              # white is looked for at the same time as the colours
        try:
            while cap.isOpened() and not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                t = (cap.get(cv2.CAP_PROP_POS_MSEC) or 0) / 1000.0
                if times and t <= times[-1]:
                    continue
                if not seekers:
                    h, w = frame.shape[:2]
                    k = w / float(WORK_WIDTH)
                    for c in ('yellow', 'red', 'white'):
                        r = min(1.0, seek_side(c) / max(w, h))
                        sizes[c] = (int(round(w * r)), int(round(h * r)))
                        seekers[c] = ColourSeeker(WORK_WIDTH / sizes[c][0], c, rough=c == 'white')
                work.add(look_at, frame, ('yellow', 'red'))
                if 'white' in seekers:
                    beside.add(look_at, frame, ('white',))
                times.append(t)
                self.scanned = t
                if t - looked >= LOOK_EVERY:
                    looked = t
                    for line in (work, beside):
                        while line.waiting:
                            line.waiting.popleft().result()
                    search()
            work.finish()
            beside.finish()
            if len(times) >= 12 and not self.stop.is_set():
                search(last=True)
        finally:
            work.worker.shutdown(wait=True)
            beside.worker.shutdown(wait=True)
            cap.release()
        return len(times)

    def _keep(self, path, d):
        """Cut the ball out and publish it."""
        start, end = d['start'], d['end']
        ball = {'at': round(d['at'], 3), 'videoStart': start, 'videoEnd': end, 'bounceT': d['bounceT'], 'contactT': d['contactT']}
        try:
            cid, off = cut_clip(self.store, path, start - PRE, end + POST, self.store.type(self.cid))
        except Exception as exc:  # noqa: BLE001 - analyse it inside the long video instead
            log.warning('ball not cut out: %s', exc)
            cid, off = self.cid, 0.0
        ball.update(clip=cid, offset=round(off, 4), start=round(start - off, 3), end=round(end - off, 3))
        with self.lock:
            self.balls.append(ball)
            self.balls.sort(key=lambda b: b['at'])

"""Use the whole machine for one analysis, without changing any answer.

Ultralytics sets OpenCV to a single thread when it is imported, which left the
4K picture resizing (the largest cost of a phone clip) on one core.
"""
import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2

CORES = max(1, min(6, (os.cpu_count() or 2) - 2))
_pool = ThreadPoolExecutor(max_workers=max(2, min(4, CORES)), thread_name_prefix='cv')


def use_cores():
    """Undo the single-thread setting. Safe to call at any time."""
    try:
        import ultralytics  # noqa: F401 - its import resets the thread count, so it comes first
    except Exception:  # noqa: BLE001 - optional backend
        pass
    cv2.setNumThreads(CORES)


def open_video(path):
    """VideoCapture on the Mac's own decoder when it can read the file (3-4x
    faster on 4K phone clips, same frames and times), else OpenCV's default."""
    if sys.platform == 'darwin' and os.getenv('VIDEO_BACKEND', '').lower() != 'ffmpeg':
        try:
            cap = cv2.VideoCapture(path, cv2.CAP_AVFOUNDATION)
            if cap.isOpened() and cap.grab():
                cap.release()                       # reopened: the probe consumed a frame
                return cv2.VideoCapture(path, cv2.CAP_AVFOUNDATION)
            cap.release()
        except cv2.error:
            pass
    return cv2.VideoCapture(path)


def pmap(fn, items):
    """[fn(x) for x in items] on several threads, in order. fn must stand alone."""
    return list(_pool.map(fn, items))


class InOrder:
    """Run fn(item) for each item on one worker, in order, a few items behind the
    caller: a frame is decoded while the one before it is still being read."""

    def __init__(self, ahead=3):
        self.ahead, self.waiting = ahead, deque()
        self.worker = ThreadPoolExecutor(max_workers=1)

    def add(self, fn, *args):
        while len(self.waiting) >= self.ahead:
            self.waiting.popleft().result()
        self.waiting.append(hand(self.worker, fn, *args))

    def finish(self):
        try:
            while self.waiting:
                self.waiting.popleft().result()
        finally:
            self.worker.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        if kind is None:
            self.finish()
        else:
            self.worker.shutdown(wait=True)


_busy, _busy_lock = 0, threading.Lock()


class First:
    """Held by the clip analysis. Drawing player marks waits while it runs: the
    result matters more than the marks, and both at once made both slow."""

    def __enter__(self):
        global _busy
        with _busy_lock:
            _busy += 1

    def __exit__(self, *_):
        global _busy
        with _busy_lock:
            _busy -= 1


def give_way(limit=60.0):
    """Wait (at most `limit` seconds) until no clip analysis is running."""
    until = time.monotonic() + limit
    while _busy and time.monotonic() < until:
        time.sleep(0.05)


class Stopped(BaseException):
    """The browser that asked has gone. Not an Exception: the many "carry on without
    this step" handlers of the analysis must not take it for a failed step."""


_job = threading.local()


def run_until(stop, work, *args):
    """work(*args), given up at the next still_wanted() once `stop` is set."""
    _job.stop = stop
    try:
        return work(*args)
    finally:
        _job.stop = None


def still_wanted():
    """Called once a frame by the slow loops. Does nothing outside run_until()."""
    stop = getattr(_job, 'stop', None)
    if stop is not None and stop.is_set():
        raise Stopped()


def hand(pool, fn, *args):
    """pool.submit(fn, *args) that still ends when the browser of this job has gone."""
    stop = getattr(_job, 'stop', None)

    def work():
        _job.stop = stop
        try:
            still_wanted()
            return fn(*args)
        finally:
            _job.stop = None
    return pool.submit(work)


# ---------------------------------------------------------------- several pictures at once
#
# One picture does not keep the processor busy: four at a time, each on one core with
# its own copy of the (6 MB) model, read a third more pictures a second. A copy per
# worker because a model keeps the settings of the call it is working on.

CREW = max(1, min(4, (os.cpu_count() or 2) // 2))
_mine = threading.local()
_crew = ThreadPoolExecutor(max_workers=CREW, thread_name_prefix='crew',
                           initializer=lambda: setattr(_mine, 'models', {}))
# The graphics chip takes one model at a time: two threads on it can end the process.
gpu = threading.RLock()


def crew(fn, *args):
    """A future of fn(*args) on one of the workers. fn must not wait for another crew job."""
    return hand(_crew, fn, *args)


def crew_map(fn, items):
    """[fn(x) for x in items] on the workers, in order."""
    return [job.result() for job in [crew(fn, x) for x in items]]


def own(model):
    """This worker's own copy of an Ultralytics model; the model itself anywhere else."""
    models, path = getattr(_mine, 'models', None), getattr(model, 'ckpt_path', None)
    if models is None or not isinstance(path, str) or not type(model).__module__.startswith('ultralytics'):
        return model
    # One per model, not per file: a model remembers the settings of its last call (which
    # classes to look for), and the hands, the people and the marks use the same file.
    if id(model) not in models:
        import numpy as np
        import torch
        copy = type(model)(path)
        copy.predict(np.zeros((64, 64, 3), np.uint8), imgsz=64, verbose=False)     # sets the thread count itself, so first
        every = torch.get_num_threads()
        torch.set_num_threads(1)
        # That is also the count later threads start with: put the old one back for them.
        back = threading.Thread(target=torch.set_num_threads, args=(every,))
        back.start()
        back.join()
        models[id(model)] = copy
    return models[id(model)]


def pick_on_processor(model):
    """Let the processor pick the boxes from the chip's raw answer. The same boxes, a
    sixth sooner: picking is many small steps, and the chip needs a round trip for each."""
    tool = getattr(model, 'predictor', None)
    if tool is None or 'postprocess' in vars(tool):              # not used yet, or done already
        return
    pick = tool.postprocess

    def move(x):
        return x.cpu() if hasattr(x, 'cpu') else type(x)(move(v) for v in x) if isinstance(x, (list, tuple)) else x
    # Only the first part of (boxes, training extras) is ever read.
    tool.postprocess = lambda raw, *args, **kw: pick((move(raw[0]),) if isinstance(raw, (list, tuple)) else move(raw), *args, **kw)


def fast_device():
    """'mps' on a Mac with a usable GPU, else None (the model's default)."""
    want = os.getenv('INFER_DEVICE', '').strip().lower()
    if want:
        return want
    try:
        import torch
        return 'mps' if torch.backends.mps.is_available() else None
    except Exception:  # noqa: BLE001
        return None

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
        self.waiting.append(self.worker.submit(fn, *args))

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

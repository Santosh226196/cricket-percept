"""Frame sources: a video file (demo / replay) or a live camera."""
import time
import cv2

WIDTH = 360


def _prep(frame):
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (WIDTH, int(h * WIDTH / w)))
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


class VideoFileSource:
    def __init__(self, path):
        self.path = path

    def grab(self):
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise RuntimeError('cannot open video: ' + self.path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        grays, times, k = [], [], 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            grays.append(_prep(f)); times.append(k / fps); k += 1
        cap.release()
        return grays, times


class CameraSource:
    """Records `seconds` of frames from a camera index when asked."""

    def __init__(self, index=0, seconds=4.0, fps=0, size=None):
        self.index, self.seconds = index, seconds
        self.cap = cv2.VideoCapture(index)
        if fps:
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        if size:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0]); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])

    def grab(self):
        grays, times, t0 = [], [], time.perf_counter()
        while time.perf_counter() - t0 < self.seconds:
            ok, f = self.cap.read()
            if not ok:
                break
            times.append(time.perf_counter() - t0); grays.append(_prep(f))   # real timestamps
        return grays, times


def make_source(spec):
    """SOURCE=sample.mp4  or  SOURCE=camera:0"""
    if spec.startswith('camera:'):
        return CameraSource(int(spec.split(':')[1]))
    return VideoFileSource(spec)

"""Frame sources: a video file (demo / replay) or a live camera."""
import os
import time
import cv2

# Same working width as uploaded clips (clip.WORK_WIDTH): at 360 px a cricket
# ball 20 m away is 1-2 px and neither the model nor the blob finder sees it.
WIDTH = int(os.getenv('LIVE_WIDTH', '640'))


def _fit(frame):
    h, w = frame.shape[:2]
    return cv2.resize(frame, (WIDTH, int(h * WIDTH / w)))


def _prep(frame):
    return cv2.cvtColor(_fit(frame), cv2.COLOR_BGR2GRAY)


class VideoFileSource:
    def __init__(self, path):
        self.path = path
        self.error = '' if os.path.exists(path) else f'video not found: {path}'

    def grab(self, color=False):
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise RuntimeError('cannot open video: ' + self.path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        grays, times, colors, k = [], [], [], 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            small = _fit(f)
            grays.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            if color:
                colors.append(small)
            times.append(k / fps); k += 1
        cap.release()
        return (grays, times, colors) if color else (grays, times)


class CameraSource:
    """Records `seconds` of frames from a camera index when asked."""

    def __init__(self, index=0, seconds=None, fps=None, size=None):
        self.index = index
        self.seconds = float(os.getenv('LIVE_SECONDS', '4')) if seconds is None else seconds
        fps = int(os.getenv('LIVE_FPS', '0')) if fps is None else fps
        self.cap = cv2.VideoCapture(index)
        self.error = '' if self.cap.isOpened() else f'camera {index} could not be opened (in use, missing or no permission)'
        if fps:
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        if size:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0]); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        # Keep the driver queue short so a recording starts at "now".
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _flush(self, limit=0.25):
        """Drop frames queued while the camera sat idle: they are from before
        BOWL NOW was pressed and would put a stale start on the track."""
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < limit:
            s = time.perf_counter()
            if not self.cap.grab():
                break
            if time.perf_counter() - s > 0.012:   # waited for a fresh frame: queue empty
                break

    def grab(self, color=False):
        if not self.cap.isOpened():
            self.cap.open(self.index)               # camera unplugged / busy earlier: retry
            self.error = '' if self.cap.isOpened() else f'camera {self.index} could not be opened'
            if not self.cap.isOpened():
                return ([], [], []) if color else ([], [])
        self._flush()
        grays, times, colors, t0 = [], [], [], time.perf_counter()
        while time.perf_counter() - t0 < self.seconds:
            ok, f = self.cap.read()
            if not ok:
                break
            small = _fit(f)
            times.append(time.perf_counter() - t0)
            grays.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))   # real timestamps
            if color:
                colors.append(small)
        return (grays, times, colors) if color else (grays, times)


def make_source(spec):
    """SOURCE=sample.mp4  or  SOURCE=camera:0"""
    if spec.startswith('camera:'):
        return CameraSource(int(spec.split(':')[1]))
    return VideoFileSource(spec)

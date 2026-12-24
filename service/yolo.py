"""Optional local YOLO ball detector.

No cloud, no API key. Point ``BALL_MODEL`` at custom cricket-ball weights:

    BALL_MODEL=/path/to/best.pt       # Ultralytics YOLO11 / YOLO26
    BALL_MODEL=/path/to/best.onnx     # exported YOLO11 / YOLO26
    BALL_IMGSZ=960                    # default; 1280 for more detail, 640 on slow CPUs
    BALL_DEVICE=mps                   # Apple-silicon GPU (opt-in); default is the CPU

A custom single-class ball model is strongly preferred. A generic COCO model
only knows "sports ball" and will miss a small, motion-blurred cricket ball.
When no weights are configured (or the runtime cannot load them) the service
quietly falls back to the existing motion detector.

License note: Ultralytics YOLO is AGPL-3.0 licensed. If you use, distribute,
or host this project with Ultralytics YOLO, you must comply with AGPL-3.0
obligations (including source-code availability requirements where applicable).
Third-party model/checkpoint licenses should be verified separately.
"""
import os

import cv2
import numpy as np

from turbo import fast_device, gpu, pick_on_processor, still_wanted


class YoloBallDetector:
    def __init__(self, path=None, conf=None, imgsz=None, classes=None):
        self.path = (path if path is not None else os.getenv('BALL_MODEL', '')).strip()
        self.conf = float(os.getenv('BALL_CONF', '0.20')) if conf is None else float(conf)
        self.imgsz = int(os.getenv('BALL_IMGSZ', '960')) if imgsz is None else int(imgsz)
        names = os.getenv('BALL_CLASSES', 'ball,sports ball')
        self.classes = {c.strip().lower() for c in names.split(',') if c.strip()} if classes is None else set(classes)
        # Ultralytics device: 'mps' on Apple silicon (same boxes as the CPU to
        # 0.1 px on the test clips, half the time), 'cuda:0' on NVIDIA, 'cpu'.
        self.device = os.getenv('BALL_DEVICE', '').strip() or fast_device() or ''
        self.model = None
        self.net = None
        self.kind = 'motion'
        self.error = ''
        if self.path:
            self._load()

    @property
    def available(self):
        return self.model is not None or self.net is not None

    def _load(self):
        if not os.path.exists(self.path):
            self.error = f'model not found: {self.path}'
            return
        try:
            if self.path.lower().endswith('.onnx'):
                self.net = cv2.dnn.readNetFromONNX(self.path)
                self.kind = 'yolo-onnx'
            else:
                from ultralytics import YOLO  # optional dependency
                self.model = YOLO(self.path)
                self.kind = 'yolo'
        except Exception as exc:                      # noqa: BLE001 - optional backend
            self.error = f'cannot load {self.path}: {exc}'
            self.model = self.net = None

    def detect(self, frame):
        """Return motion-detector-shaped candidates: {u, v, area, d, conf}."""
        still_wanted()
        if not self.available or frame is None:
            return []
        try:
            if self.net is not None:
                return self._detect_onnx(frame)
            return self._detect_ultralytics(frame)
        except Exception as exc:                      # noqa: BLE001 - never kill a delivery
            if self.device == 'mps':
                self.device = 'cpu'                   # the GPU refused: carry on without it
                return self.detect(frame)
            self.error = f'inference failed: {exc}'
            return []

    def _detect_ultralytics(self, frame):
        out = []
        if self.classes and not hasattr(self, '_ids'):
            names = getattr(self.model, 'names', {}) or {}
            self._ids = [k for k, v in names.items() if str(v).lower() in self.classes] or None
        h, w = frame.shape[:2]
        # Clip frames are scaled to 640 px wide before inference. For portrait
        # video that can be much taller; forcing it into a 640 square shrinks
        # the ball again. Keep the frame's detail and align both dimensions to
        # the model stride (32), while respecting larger configured sizes.
        long_side = max(self.imgsz, h, w)
        scale = long_side / max(h, w)
        inference_size = tuple(max(32, int(np.ceil(d * scale / 32)) * 32) for d in (h, w))
        extra = {'device': self.device} if self.device else {}
        with gpu:
            pick_on_processor(self.model)
            results = self.model.predict(frame, conf=self.conf, imgsz=inference_size, verbose=False,
                                         classes=getattr(self, '_ids', None), **extra)
        for res in results:
            names = getattr(res, 'names', {}) or {}
            boxes = getattr(res, 'boxes', None)
            if boxes is None:
                continue
            for box in boxes:
                cls = int(box.cls[0]) if box.cls is not None else 0
                name = str(names.get(cls, cls)).lower()
                if self.classes and name not in self.classes:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                out.append(_candidate(x1, y1, x2, y2, float(box.conf[0]) if box.conf is not None else self.conf))
        return out

    def _detect_onnx(self, frame):
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (self.imgsz, self.imgsz),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        pred = self.net.forward()
        pred = np.asarray(pred)
        if pred.ndim == 3:
            pred = pred[0]
        # YOLO11/YOLO26 export is (4 + classes, anchors) or (anchors, 4 + classes).
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
        boxes, scores = [], []
        sx, sy = w / self.imgsz, h / self.imgsz
        for row in pred:
            cls_scores = row[4:]
            cls = int(np.argmax(cls_scores))
            conf = float(cls_scores[cls])
            if conf < self.conf:
                continue
            cx, cy, bw, bh = [float(v) for v in row[:4]]
            boxes.append([int((cx - bw / 2) * sx), int((cy - bh / 2) * sy),
                          int(bw * sx), int(bh * sy)])
            scores.append(conf)
        if not boxes:
            return []
        keep = cv2.dnn.NMSBoxes(boxes, scores, self.conf, 0.45)
        out = []
        for i in np.array(keep).flatten():
            x, y, bw, bh = boxes[int(i)]
            out.append(_candidate(x, y, x + bw, y + bh, scores[int(i)]))
        return out


def _candidate(x1, y1, x2, y2, conf):
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    area = bw * bh
    return {
        'u': (x1 + x2) / 2, 'v': (y1 + y2) / 2,
        # The short side of the box is the ball diameter; blur only stretches the long side.
        'area': area, 'd': float(min(bw, bh)),
        'conf': float(conf), 'source': 'yolo',
    }


DEFAULT_BALL_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'cricket-ball-yolov8.pt')


def make_detector():
    path = os.getenv('BALL_MODEL', '').strip()
    if path.lower() == 'off':
        return YoloBallDetector(path='')
    if not path:
        path = DEFAULT_BALL_MODEL if os.path.exists(DEFAULT_BALL_MODEL) else ''
    det = YoloBallDetector(path=path)
    if not path:
        det.error = f'cricket ball model not found: {DEFAULT_BALL_MODEL}'
    return det


ASSIST_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'yolo11s.pt')


def make_assist():
    """General COCO model used beside colour and motion detection: its "sports
    ball" class finds a cricket ball when it is sharp enough, and its box gives a
    steadier size than a blob. Off with BALL_ASSIST=off; another weights file with
    BALL_ASSIST=/path.pt. Returns None when no weights or no ultralytics."""
    path = os.getenv('BALL_ASSIST', '').strip()
    if path.lower() == 'off':
        return None
    path = path or ASSIST_MODEL
    if not os.path.exists(path):
        return None
    det = YoloBallDetector(path=path, conf=float(os.getenv('BALL_ASSIST_CONF', '0.1')),
                           imgsz=int(os.getenv('BALL_ASSIST_IMGSZ', '1280')), classes={'sports ball'})
    if not det.available:
        return None
    det.kind = 'assist'
    return det

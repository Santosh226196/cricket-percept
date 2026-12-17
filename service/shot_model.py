"""Optional cricket batting-shot classifier.

Reference implementation adapted from the local `cricket-shot-classification`
project (EfficientNet-B0 + BiGRU + temporal attention, checkpoint `exp04_best`).

The model is loaded lazily. If torch/weights are unavailable, callers get a
structured unavailable response instead of an exception.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(os.getenv(
    "SHOT_MODEL",
    Path(__file__).resolve().parent / "models" / "shot-classifier-exp04-best.pth",
))
NUM_FRAMES = int(os.getenv("SHOT_MODEL_FRAMES", "40"))
IMAGE_SIZE = 224

CLASSES = [
    "cover", "defense", "flick", "hook", "late_cut",
    "lofted", "pull", "square_cut", "straight", "sweep",
]
DISPLAY = {
    "cover": "Cover drive",
    "defense": "Defensive shot",
    "flick": "Flick",
    "hook": "Hook",
    "late_cut": "Late cut",
    "lofted": "Lofted shot",
    "pull": "Pull shot",
    "square_cut": "Square cut",
    "straight": "Straight drive",
    "sweep": "Sweep",
}

_device = None
_model = None
_error = None


def available():
    return MODEL_PATH.exists()


def info():
    return {
        "available": available(),
        "loaded": _model is not None,
        "path": str(MODEL_PATH),
        "error": _error,
        "classes": [DISPLAY[c] for c in CLASSES],
    }


def _load():
    global _device, _model, _error
    if _model is not None or _error:
        return _model
    if not MODEL_PATH.exists():
        _error = f"shot model not found: {MODEL_PATH}"
        return None
    try:
        import torch
        import torch.nn as nn
        from torchvision.models import efficientnet_b0

        class BiGRUWithAttention(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(input_size=1280, hidden_size=256, num_layers=2,
                                  batch_first=True, bidirectional=True, dropout=0.4)
                self.attention = nn.Linear(512, 1)
                self.classifier = nn.Linear(512, 10)

            def forward(self, x):
                x, _ = self.gru(x)
                weights = torch.softmax(self.attention(x), dim=1)
                x = torch.sum(weights * x, dim=1)
                return self.classifier(x)

        class CricketModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = efficientnet_b0(weights=None)
                self.backbone.classifier = nn.Identity()
                self.bigru = BiGRUWithAttention()

            def forward(self, x):
                b, f, c, h, w = x.shape
                x = self.backbone(x.reshape(b * f, c, h, w))
                x = x.reshape(b, f, 1280)
                return self.bigru(x)

        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(MODEL_PATH, map_location=_device, weights_only=True)
        model = CricketModel().to(_device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        _model = model
        return _model
    except Exception as exc:  # noqa: BLE001 - optional runtime dependency
        _error = f"cannot load shot model: {exc}"
        return None


def _decode_frames(video_path, start_seconds=0.0, end_seconds=None, max_frames=240):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start = max(0.0, float(start_seconds or 0.0))
    end = float(end_seconds) if end_seconds is not None else None
    frames = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = (cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0) or (i / fps)
        i += 1
        if t < start - 0.05:
            continue
        if end is not None and t > end + 0.05:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE)))
        if len(frames) >= max_frames:
            # keep temporal spread by downsampling later; stop decoding runaway clips
            if end is not None:
                break
    cap.release()
    if not frames:
        raise ValueError("No frames decoded from selected video window.")
    return frames


def _preprocess(frames):
    if len(frames) == 0:
        raise ValueError("No frames to preprocess")
    idxs = np.linspace(0, len(frames) - 1, NUM_FRAMES).astype(int)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    out = []
    for idx in idxs:
        img = frames[int(idx)].astype(np.float32) / 255.0
        img = (img - mean) / std
        out.append(np.transpose(img, (2, 0, 1)))
    return np.stack(out).astype(np.float32)


def predict_video(video_path, start_seconds=0.0, end_seconds=None):
    model = _load()
    if model is None:
        return {"ok": False, "reason": _error or "shot model unavailable", **info()}
    try:
        import torch
        frames = _decode_frames(video_path, start_seconds=start_seconds, end_seconds=end_seconds)
        x = torch.from_numpy(_preprocess(frames)).float().to(_device)
        # batch features to limit memory
        feats = []
        with torch.inference_mode():
            for s in range(0, NUM_FRAMES, 8):
                feats.append(model.backbone(x[s:s + 8]))
            feats = torch.cat(feats, dim=0).unsqueeze(0)
            logits = model.bigru(feats)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_idx = int(np.argmax(probs))
        probs_map = {DISPLAY[CLASSES[i]]: round(float(probs[i]) * 100, 2) for i in range(len(CLASSES))}
        top = sorted(probs_map.items(), key=lambda kv: -kv[1])[:5]
        return {
            "ok": True,
            "prediction": DISPLAY[CLASSES[pred_idx]],
            "label": DISPLAY[CLASSES[pred_idx]],
            "class": CLASSES[pred_idx],
            "confidence": round(float(probs[pred_idx]) * 100, 2),
            "probabilities": probs_map,
            "top": [{"label": k, "confidence": v} for k, v in top],
            "framesUsed": len(frames),
            "window": {"startSeconds": float(start_seconds or 0.0), "endSeconds": None if end_seconds is None else float(end_seconds)},
            "model": {"name": "EfficientNet-B0 + BiGRU Attention", "path": str(MODEL_PATH)},
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"shot classification failed: {exc}", **info()}

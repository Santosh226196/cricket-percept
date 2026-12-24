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

from turbo import fast_device, gpu, open_video, use_cores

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
_backbone_device = None   # where the frame features are computed, once known
_base_head = None          # the shipped BiGRU head, kept so "base" can be restored

# A head fine-tuned on the user's own clips (see training.py). The shipped
# checkpoint is never overwritten; the custom head is a separate small file.
TRAINING_DIR = Path(os.getenv("TRAINING_DIR", Path(__file__).resolve().parent / "training_data"))
CUSTOM_PATH = Path(os.getenv("SHOT_MODEL_CUSTOM", Path(__file__).resolve().parent / "models" / "shot-classifier-custom.pth"))
ACTIVE_FILE = TRAINING_DIR / "active.json"


def available():
    return MODEL_PATH.exists()


def active_head():
    """'custom' when the user switched to their own trained head, else 'base'."""
    try:
        import json
        if CUSTOM_PATH.exists() and ACTIVE_FILE.exists():
            return "custom" if json.loads(ACTIVE_FILE.read_text()).get("head") == "custom" else "base"
    except Exception:  # noqa: BLE001
        pass
    return "base"


def info():
    return {
        "available": available(),
        "loaded": _model is not None,
        "path": str(MODEL_PATH),
        "error": _error,
        "classes": [DISPLAY[c] for c in CLASSES],
        "head": active_head(),
        "customAvailable": CUSTOM_PATH.exists(),
        # A shipped head has never been verified on the user's camera. A custom
        # head is only verified once the operator trains it on their own clips.
        "verifiedOnThisCamera": active_head() == "custom",
        "estimate": True,
    }


def _apply_head(model, head):
    """Load the base or the custom BiGRU head into a loaded model."""
    import torch
    if head == "custom" and CUSTOM_PATH.exists():
        ckpt = torch.load(CUSTOM_PATH, map_location=_device, weights_only=True)
        model.bigru.load_state_dict(ckpt["bigru_state_dict"], strict=True)
        return "custom"
    if _base_head is not None:
        model.bigru.load_state_dict(_base_head, strict=True)
    return "base"


def set_head(head):
    """Switch the live model between the shipped head and the user's own."""
    import json
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    ACTIVE_FILE.write_text(json.dumps({"head": "custom" if head == "custom" else "base"}))
    model = _load()
    if model is not None:
        _apply_head(model, active_head())
    return active_head()


def _load():
    global _device, _model, _error, _base_head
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
        _base_head = {k: v.detach().clone() for k, v in model.bigru.state_dict().items()}
        _apply_head(model, active_head())
        _model = model
        return _model
    except Exception as exc:  # noqa: BLE001 - optional runtime dependency
        _error = f"cannot load shot model: {exc}"
        return None


def _decode_frames(video_path, start_seconds=0.0, end_seconds=None, max_frames=240):
    use_cores()
    cap = open_video(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start = max(0.0, float(start_seconds or 0.0))
    end = float(end_seconds) if end_seconds is not None else None
    frames = []
    i = 0
    # Jump near the window instead of decoding every frame before it (long
    # 1080p clips took minutes). Land 1 s early: seeks snap to a keyframe.
    if start > 1.5 and cap.set(cv2.CAP_PROP_POS_MSEC, (start - 1.0) * 1000.0):
        i = int(round((start - 1.0) * fps))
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
        # Shrink first: the same pixels, without turning a whole 4K picture around.
        frames.append(cv2.cvtColor(cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE)), cv2.COLOR_BGR2RGB))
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


def _features(model, x):
    """Backbone features of the frames, on the graphics chip when there is one: 15 times
    faster on an M3, and the percentages agree with the processor's to 4 decimals."""
    global _backbone_device
    import torch
    with torch.inference_mode(), gpu:
        want = _backbone_device or (fast_device() if str(_device) == "cpu" else None) or str(_device)
        try:
            model.backbone.to(want)
            out = torch.cat([model.backbone(x[s:s + 8].to(want)) for s in range(0, NUM_FRAMES, 8)], dim=0).to(_device)
        except Exception:  # noqa: BLE001 - the chip refused: the processor does it
            if want == str(_device):
                raise
            want = str(_device)
            model.backbone.to(want)
            out = torch.cat([model.backbone(x[s:s + 8].to(want)) for s in range(0, NUM_FRAMES, 8)], dim=0)
        _backbone_device = want
    return out


def warm_up():
    """Load the model and run it once: the first use costs seconds."""
    model = _load()
    if model is not None:
        import torch
        _features(model, torch.zeros(NUM_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE))


def base_head_state():
    """A copy of the shipped head's weights (the start point for fine-tuning)."""
    _load()
    return None if _base_head is None else {k: v.clone() for k, v in _base_head.items()}


def extract_features(video_path, start_seconds=0.0, end_seconds=None):
    """Frozen EfficientNet-B0 features for a clip window: float16 (NUM_FRAMES, 1280).

    Training only touches the small BiGRU head, so a labelled clip is stored as
    these features (~100 KB) instead of video, and training runs in seconds on CPU.
    """
    model = _load()
    if model is None:
        raise RuntimeError(_error or "shot model unavailable")
    import torch
    frames = _decode_frames(video_path, start_seconds=start_seconds, end_seconds=end_seconds)
    x = torch.from_numpy(_preprocess(frames)).float().to(_device)
    return _features(model, x).cpu().numpy().astype(np.float16), len(frames)


def predict_video(video_path, start_seconds=0.0, end_seconds=None):
    model = _load()
    if model is None:
        return {"ok": False, "reason": _error or "shot model unavailable", **info()}
    try:
        import torch
        frames = _decode_frames(video_path, start_seconds=start_seconds, end_seconds=end_seconds)
        x = torch.from_numpy(_preprocess(frames)).float().to(_device)
        with torch.inference_mode():
            feats = _features(model, x).unsqueeze(0)
            logits = model.bigru(feats)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_idx = int(np.argmax(probs))
        probs_map = {DISPLAY[CLASSES[i]]: round(float(probs[i]) * 100, 2) for i in range(len(CLASSES))}
        top = sorted(probs_map.items(), key=lambda kv: -kv[1])[:5]
        trusted = active_head() == "custom"
        return {
            "ok": True,
            "verifiedOnThisCamera": trusted,
            "estimate": True,
            "prediction": DISPLAY[CLASSES[pred_idx]],
            "label": DISPLAY[CLASSES[pred_idx]],
            "class": CLASSES[pred_idx],
            "confidence": round(float(probs[pred_idx]) * 100, 2),
            "probabilities": probs_map,
            "top": [{"label": k, "confidence": v} for k, v in top],
            "framesUsed": len(frames),
            "window": {"startSeconds": float(start_seconds or 0.0), "endSeconds": None if end_seconds is None else float(end_seconds)},
            "model": {"name": "EfficientNet-B0 + BiGRU Attention", "path": str(MODEL_PATH),
                      "head": active_head()},
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"shot classification failed: {exc}", **info()}

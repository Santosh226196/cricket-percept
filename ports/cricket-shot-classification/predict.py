import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0

# Port note: this isolated copy does not duplicate the ~38 MB checkpoint.
# Use SHOT_CHECKPOINT or fall back to the shared copy used by the main app.
CHECKPOINT_PATH = Path(
    os.getenv(
        "SHOT_CHECKPOINT",
        Path(__file__).resolve().parent / "exp04_best.pth",
    )
)
if not CHECKPOINT_PATH.exists():
    CHECKPOINT_PATH = (
        Path(__file__).resolve().parents[2]
        / "service"
        / "models"
        / "shot-classifier-exp04-best.pth"
    )
NUM_FRAMES = 40
IMAGE_SIZE = 224

CLASSES = [
    "cover", "defense", "flick", "hook", "late_cut",
    "lofted", "pull", "square_cut", "straight", "sweep"
]

class BiGRUWithAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(
            input_size=1280,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.4
        )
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
        batch, frames, channels, height, width = x.shape
        x = x.reshape(batch * frames, channels, height, width)
        x = self.backbone(x)
        x = x.reshape(batch, frames, 1280)
        return self.bigru(x)


device = torch.device("cpu")


def load_model():
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    model = CricketModel().to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model


def preprocess_video(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    decoded_frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE))
        decoded_frames.append(rgb)

    cap.release()

    if not decoded_frames:
        raise ValueError("No frames decoded from the video.")

    indices = np.linspace(
        0, len(decoded_frames) - 1, NUM_FRAMES
    ).astype(int)

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    frames = []

    for idx in indices:
        img = decoded_frames[idx].astype(np.float32) / 255.0
        img = (img - mean) / std
        img = np.transpose(img, (2, 0, 1))
        frames.append(img)

    return torch.from_numpy(np.stack(frames)).float()


def predict_video(video_path, model=None):
    if model is None:
        model = load_model()

    frames = preprocess_video(video_path)

    # Extract EfficientNet features in small batches to reduce memory use.
    features = []

    with torch.inference_mode():
        for start in range(0, NUM_FRAMES, 8):
            batch = frames[start:start + 8].to(device)
            batch_features = model.backbone(batch)
            features.append(batch_features)

        features = torch.cat(features, dim=0).unsqueeze(0)
        logits = model.bigru(features)
        probabilities = torch.softmax(logits, dim=1)[0]

    predicted_index = int(torch.argmax(probabilities).item())

    return {
        "prediction": CLASSES[predicted_index],
        "confidence": float(probabilities[predicted_index].item() * 100),
        "probabilities": {
            CLASSES[i]: float(probabilities[i].item() * 100)
            for i in range(len(CLASSES))
        }
    }

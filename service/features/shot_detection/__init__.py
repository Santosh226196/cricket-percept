"""Shot classification and local model-training feature API."""

from .api import info, model, predict_video, training

__all__ = ["info", "model", "predict_video", "training"]
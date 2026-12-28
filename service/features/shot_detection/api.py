"""Shot classifier and user-training entry points."""

import shot_model as model
import training

info = model.info
predict_video = model.predict_video

__all__ = ["info", "model", "predict_video", "training"]
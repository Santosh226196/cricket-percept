"""Shot classification inference (spec section 30).

Classifies a window of video frames into one of the ten shot classes and
returns the full probability distribution, so the dashboard can show the
top-5 breakdown rather than a bare label.

Two things this handles that a naive `model(clip)` call does not:

* **Where to take the window.** A shot is an event in time; classifying a
  fixed stride of the whole video would classify mostly the gaps between
  deliveries. When event detection has found bat-contact frames, windows are
  centred on those; otherwise a fixed stride is used and the low-confidence
  windows are filtered out.
* **What to do without a trained checkpoint.** The classifier is the one stage
  with no pretrained fallback -- there is no off-the-shelf model that knows
  what a late cut is. Rather than emit fabricated labels, it reports
  ``available: False`` and the pipeline records that shot classification was
  skipped.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cricketvision.config import Config, load_config, resolve_path
from cricketvision.constants import SHOT_CLASSES, SHOT_DISPLAY_NAMES
from cricketvision.logging_utils import get_logger
from cricketvision.schema import ShotPrediction

log = get_logger(__name__)


@dataclass
class ShotWindow:
    """A candidate frame window to classify."""

    start_frame: int
    end_frame: int
    centre_frame: int
    track_id: int | None = None
    source: str = "stride"  # "events" | "stride"


class ShotClassifier:
    """Video shot classifier, loaded from a training checkpoint."""

    def __init__(
        self,
        weights: str | Path | None = None,
        *,
        cfg: Config | None = None,
        device: str | None = None,
    ):
        self.cfg = cfg or load_config("inference")
        section = self.cfg.section("shots")
        self.device_name = device or self.cfg.get("device", "cuda:0")
        self.conf = float(section.get("conf", 0.35))
        self.clip_len = int(section.get("clip_len", 16))
        self.frame_stride = int(section.get("frame_stride", 2))
        self.imgsz = int(section.get("imgsz", 224))

        self.weights_path = resolve_path(weights or section.get("weights"))
        self.available = self.weights_path is not None and self.weights_path.exists()
        if not self.available:
            log.warning(
                "Shot classifier weights not found at %s. Shot classification will "
                "be skipped — there is no pretrained model for cricket shots, and "
                "emitting guessed labels would be worse than emitting none. Train "
                "one with: python scripts/train_shots.py",
                self.weights_path,
            )

        self._model: Any = None
        self._device: Any = None
        self.classes: list[str] = list(SHOT_CLASSES)
        self.mean = [0.43216, 0.394666, 0.37645]
        self.std = [0.22803, 0.22145, 0.216989]

    # --- loading ------------------------------------------------------------
    def _load(self) -> None:
        import torch

        from cricketvision.shots.models import build_model

        checkpoint = torch.load(self.weights_path, map_location="cpu", weights_only=False)
        self.classes = checkpoint.get("classes", SHOT_CLASSES)
        arch = checkpoint.get("arch", "r2plus1d")
        # Clip geometry must match training exactly, so it is read from the
        # checkpoint rather than from the inference config.
        self.clip_len = int(checkpoint.get("clip_len", self.clip_len))
        self.frame_stride = int(checkpoint.get("frame_stride", self.frame_stride))
        self.imgsz = int(checkpoint.get("imgsz", self.imgsz))
        normalise = checkpoint.get("normalise") or {}
        self.mean = normalise.get("mean", self.mean)
        self.std = normalise.get("std", self.std)

        self._device = torch.device(
            self.device_name if torch.cuda.is_available() else "cpu"
        )
        model = build_model(arch, len(self.classes), pretrained=False)
        model.load_state_dict(checkpoint["model"])
        model.eval().to(self._device)
        self._model = model
        log.info(
            "Loaded shot classifier: %s (%s, %d classes, clip_len=%d)",
            self.weights_path.name, arch, len(self.classes), self.clip_len,
        )

    @property
    def model(self):
        if self._model is None:
            if not self.available:
                raise RuntimeError("Shot classifier weights are not available")
            self._load()
        return self._model

    # --- inference ----------------------------------------------------------
    def classify_clip(self, frames: list[np.ndarray]) -> dict[str, float]:
        """Classify a list of BGR frames, returning ``{class: probability}``."""
        import cv2
        import torch

        model = self.model
        if not frames:
            return {}

        indices = self._sample_indices(len(frames))
        clip = []
        for i in indices:
            frame = frames[min(i, len(frames) - 1)]
            resized = cv2.resize(frame, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
            clip.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))

        array = np.stack(clip).astype(np.float32) / 255.0
        array = (array - np.array(self.mean, dtype=np.float32)) / np.array(self.std, dtype=np.float32)
        tensor = torch.from_numpy(array).permute(3, 0, 1, 2).unsqueeze(0).to(self._device)

        with torch.no_grad():
            logits = model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()

        return {name: float(probabilities[i]) for i, name in enumerate(self.classes)}

    def _sample_indices(self, n_available: int) -> list[int]:
        span = self.clip_len * self.frame_stride
        if n_available < span:
            indices = list(range(0, n_available, max(1, self.frame_stride)))
            while len(indices) < self.clip_len:
                indices.append(max(0, n_available - 1))
            return indices[: self.clip_len]
        start = (n_available - span) // 2
        return [start + i * self.frame_stride for i in range(self.clip_len)]

    def classify_windows(
        self,
        frames_by_index: dict[int, np.ndarray],
        windows: list[ShotWindow],
        fps: float = 30.0,
    ) -> list[ShotPrediction]:
        """Classify each candidate window, keeping those above the threshold."""
        if not self.available:
            return []

        predictions: list[ShotPrediction] = []
        for shot_id, window in enumerate(windows):
            frames = [
                frames_by_index[i]
                for i in range(window.start_frame, window.end_frame + 1)
                if i in frames_by_index
            ]
            if len(frames) < 4:
                log.debug("Window %d-%d has only %d frames; skipping",
                          window.start_frame, window.end_frame, len(frames))
                continue

            probabilities = self.classify_clip(frames)
            if not probabilities:
                continue
            best_class = max(probabilities, key=probabilities.get)
            best_probability = probabilities[best_class]
            if best_probability < self.conf:
                log.debug(
                    "Window %d-%d best class %s at %.3f is below the %.2f threshold",
                    window.start_frame, window.end_frame, best_class,
                    best_probability, self.conf,
                )
                continue

            predictions.append(
                ShotPrediction(
                    shot_id=shot_id,
                    start_frame=window.start_frame,
                    end_frame=window.end_frame,
                    start_time=window.start_frame / fps,
                    end_time=window.end_frame / fps,
                    shot_type=best_class,
                    confidence=best_probability,
                    probabilities=probabilities,
                    track_id=window.track_id,
                )
            )

        log.info("Classified %d/%d window(s) above the confidence threshold",
                 len(predictions), len(windows))
        return predictions

    def info(self) -> dict[str, Any]:
        """Describe this classifier, including *why* it is unavailable.

        This block is recorded in the job's ``stages`` provenance, so a run
        that produced no shots should explain itself there rather than leaving
        a reader to infer it from an empty list.
        """
        return {
            "available": self.available,
            "weights": str(self.weights_path) if self.weights_path else None,
            "classes": self.classes,
            "clip_len": self.clip_len,
            "frame_stride": self.frame_stride,
            "conf": self.conf,
            "note": (
                "Trained cricket shot classifier."
                if self.available
                else (
                    f"No weights at {self.weights_path}. There is no pretrained model "
                    "for cricket shots, so this stage is skipped rather than emitting "
                    "guessed labels. Train one with scripts/train_shots.py."
                )
            ),
        }


def build_windows(
    n_frames: int,
    fps: float,
    *,
    contact_frames: list[int] | None = None,
    clip_len: int = 16,
    frame_stride: int = 2,
    stride_frames: int = 30,
    batsman_track_id: int | None = None,
    cut_frames: Iterable[int] | None = None,
) -> list[ShotWindow]:
    """Propose windows to classify.

    Event-driven where bat-contact frames are known, because that is where the
    shot actually is. The window is placed asymmetrically around contact --
    more frames before than after -- since the backlift and downswing carry
    most of the information that distinguishes a pull from a hook, while the
    follow-through is comparatively generic.

    **Per scene, not per video.** Contact detection needs a reconstructed ball
    trajectory that reaches the batsman, and on real footage it does not always
    get one: on the demo reel it finds nine of the twelve deliveries. Treating
    "any contact anywhere" as "every delivery is covered" silently drops the
    other three, so a scene with no contact of its own still gets swept. On the
    reel that is the difference between covering nine of the twelve shots and
    covering all twelve, and it costs three windows.

    Sweeping only where nothing was detected also removes the over-splitting
    that the sweep causes elsewhere: an event window sits on the shot once,
    while a stride of 30 frames puts two windows on most deliveries and makes
    the classifier answer twice for one shot.

    ``cut_frames`` are shot boundaries. A window must not cross one: the clip
    handed to the classifier would then jump mid-way to a different scene, and
    a video model asked to name the shot in it will return a confident label
    for footage that contains two.
    """
    span = clip_len * frame_stride
    windows: list[ShotWindow] = []
    bounds = _ShotBounds(cut_frames, n_frames)

    covered: set[tuple[int, int]] = set()
    if contact_frames:
        before = int(span * 0.65)
        after = span - before
        for frame in sorted(contact_frames):
            lo, hi = bounds.containing(frame)
            start = max(lo, frame - before)
            end = min(hi, frame + after)
            if end - start < span // 2:
                # Too little of the shot survives inside its own scene to be
                # worth classifying; a padded clip would be mostly padding.
                continue
            covered.add((lo, hi))
            windows.append(
                ShotWindow(start, end, frame, track_id=batsman_track_id, source="events")
            )

    for lo, hi in bounds.shots():
        if (lo, hi) in covered:
            continue
        for start in range(lo, max(lo + 1, hi - span + 1), max(1, stride_frames)):
            end = min(hi, start + span)
            if end - start < span // 2:
                continue
            windows.append(
                ShotWindow(
                    start, end, (start + end) // 2,
                    track_id=batsman_track_id, source="stride",
                )
            )
    windows.sort(key=lambda w: (w.start_frame, w.end_frame))
    return windows


class _ShotBounds:
    """Inclusive frame ranges of each shot in an edited video."""

    def __init__(self, cut_frames: Iterable[int] | None, n_frames: int):
        cuts = sorted({int(f) for f in (cut_frames or ()) if 0 < int(f) < n_frames})
        starts = [0, *cuts]
        ends = [c - 1 for c in cuts] + [max(0, n_frames - 1)]
        self._ranges = list(zip(starts, ends, strict=True))

    def shots(self) -> list[tuple[int, int]]:
        return list(self._ranges)

    def containing(self, frame: int) -> tuple[int, int]:
        for lo, hi in self._ranges:
            if lo <= frame <= hi:
                return lo, hi
        return self._ranges[-1]


def format_prediction(prediction: ShotPrediction, top_k: int = 5) -> dict[str, Any]:
    """Format one prediction the way the dashboard displays it."""
    ranked = prediction.top_k[:top_k]
    return {
        "shot": SHOT_DISPLAY_NAMES.get(prediction.shot_type, prediction.shot_type),
        "shot_key": prediction.shot_type,
        "confidence_pct": round(prediction.confidence * 100, 1),
        "start_time": round(prediction.start_time, 2),
        "end_time": round(prediction.end_time, 2),
        "top_predictions": [
            {
                "shot": SHOT_DISPLAY_NAMES.get(name, name),
                "probability_pct": round(probability * 100, 1),
            }
            for name, probability in ranked
        ],
    }

"""Cricket object detection inference (spec sections 17, 18).

``CricketDetector`` wraps an Ultralytics model and presents a single interface
to the rest of the pipeline, regardless of whether it is running:

* a **custom** detector trained on the merged cricket dataset, or
* a **pretrained COCO** model whose ``person`` / ``sports ball`` predictions
  are remapped into the cricket ontology.

The fallback is what makes the whole platform runnable before any training has
happened -- the tracker, ball trajectory, pose, analytics and dashboard all
work on day one, and swapping in trained weights later changes nothing above
this layer. When the fallback is active, ``detector.is_fallback`` is True and
the pipeline stamps that on its output so results are never mistaken for those
of a cricket-specific model.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from cricketvision.config import Config, load_config, resolve_path
from cricketvision.constants import CLASS_NAMES, CLASS_TO_ID
from cricketvision.data.ontology import Ontology, get_ontology
from cricketvision.logging_utils import get_logger
from cricketvision.schema import BBox, Detection
from cricketvision.ultralytics_compat import precision_kwargs

log = get_logger(__name__)


class CricketDetector:
    """Cricket object detector with automatic pretrained fallback."""

    def __init__(
        self,
        weights: str | Path | None = None,
        *,
        cfg: Config | None = None,
        device: str | None = None,
        ontology: Ontology | None = None,
        allow_fallback: bool = True,
    ):
        self.cfg = cfg or load_config("inference")
        self.ontology = ontology or get_ontology()
        self.device = device or self.cfg.get("device", "cuda:0")
        self.half = bool(self.cfg.get("half", True))
        # Resolved once. Passing the deprecated `half=` instead makes
        # Ultralytics re-resolve it on every call, at eight times the cost
        # of the inference itself — see `precision_kwargs`.
        self._precision = precision_kwargs(self.half)

        det = self.cfg.section("detection")
        self.imgsz = int(det.get("imgsz", 960))
        self.conf = float(det.get("conf", 0.25))
        self.iou = float(det.get("iou", 0.5))
        self.max_det = int(det.get("max_det", 60))
        self.class_conf: dict[str, float] = dict(det.section("class_conf").to_dict())

        requested = resolve_path(weights or det.get("weights"))
        self.is_fallback = False
        self.weights_path: Path | str

        if requested is not None and requested.exists():
            self.weights_path = requested
        elif allow_fallback and self.ontology.coco_fallback_enabled:
            fallback = det.get("fallback_weights", "yolo11m.pt")
            log.warning(
                "Trained detector not found at %s — falling back to pretrained "
                "COCO weights (%s). Detections will be remapped into the cricket "
                "ontology; train a custom detector for cricket-specific classes.",
                requested, fallback,
            )
            self.weights_path = fallback  # Ultralytics downloads by name
            self.is_fallback = True
        else:
            raise FileNotFoundError(
                f"Detector weights not found: {requested}. Train one with "
                f"`python scripts/train_detector.py`, or enable "
                f"`coco_fallback.enabled` in configs/detection.yaml."
            )

        self._model: Any | None = None
        self._ball_model: Any | None = None
        self._name_map: dict[int, int | None] = {}
        self._model_names: dict[int, str] = {}

    # --- model loading ------------------------------------------------------
    @property
    def model(self) -> Any:
        if self._model is None:
            self._load()
        return self._model

    @property
    def ball_model(self) -> Any:
        """A second model instance, for the ball pass alone.

        Not a micro-optimisation avoided — a correctness requirement. An
        Ultralytics model caches one predictor across calls, and ``track()``
        registers ByteTrack's callbacks on it. Calling ``predict()`` on the
        same instance between two tracked frames therefore runs inside the
        tracker's state: measured here, interleaving the ball pass on the
        shared instance changed what the *tracker* returned, from 25 ball
        boxes to 56, which is the tracker being driven by frames it was never
        meant to see. A separate instance costs a second copy of a 40 MB
        checkpoint and leaves player tracking bit-for-bit unchanged.
        """
        if self._ball_model is None:
            from ultralytics import YOLO

            log.info("Loading a second detector instance for the ball pass")
            self._ball_model = YOLO(str(self.weights_path))
        return self._ball_model

    def _load(self) -> None:
        from ultralytics import YOLO

        log.info("Loading detector: %s (device=%s)", self.weights_path, self.device)
        self._model = YOLO(str(self.weights_path))
        self._model_names = dict(getattr(self._model, "names", {}) or {})
        self._build_name_map()

    def _build_name_map(self) -> None:
        """Map the loaded model's class indices onto the unified ontology.

        For a custom detector this is the identity map (and we verify it, so a
        checkpoint trained against a different class order fails loudly rather
        than mislabelling everything). For COCO it goes through the fallback
        table in ``configs/detection.yaml``.
        """
        self._name_map = {}
        if not self._model_names:
            return

        if self.is_fallback:
            coco_map = self.ontology.coco_mapping()
            for idx, name in self._model_names.items():
                target = coco_map.get(name)
                self._name_map[idx] = CLASS_TO_ID.get(target) if target else None
            mapped = [self._model_names[i] for i, v in self._name_map.items() if v is not None]
            log.info("COCO fallback keeps %d class(es): %s", len(mapped), mapped)
            return

        mismatched = []
        for idx, name in self._model_names.items():
            unified = self.ontology.class_id(name)
            self._name_map[idx] = unified
            if unified is None:
                mismatched.append(name)
            elif idx < len(CLASS_NAMES) and unified != idx:
                mismatched.append(f"{name}@{idx}->{unified}")
        if mismatched:
            log.warning(
                "Detector class names do not match the ontology exactly (%s). "
                "Predictions are remapped by name, which is correct but slower "
                "to reason about — retrain against the generated cricket.yaml "
                "to keep the indices aligned.",
                mismatched,
            )

    # --- inference ----------------------------------------------------------
    def predict_frame(self, frame: np.ndarray, frame_index: int = 0) -> list[Detection]:
        """Detect objects in a single BGR frame."""
        return next(iter(self.predict_batch([frame], start_index=frame_index)))

    def predict_batch(
        self, frames: Iterable[np.ndarray], start_index: int = 0
    ) -> Iterator[list[Detection]]:
        """Detect on a batch of frames, yielding one detection list per frame."""
        frames = list(frames)
        if not frames:
            return iter(())

        results = self.model.predict(
            frames,
            imgsz=self.imgsz,
            conf=self._min_conf(),
            iou=self.iou,
            max_det=self.max_det,
            device=self.device,
            **self._precision,
            verbose=False,
        )
        return iter(
            [
                self._convert(result, start_index + offset)
                for offset, result in enumerate(results)
            ]
        )

    # --- the ball's own pass ------------------------------------------------
    def ball_model_classes(self) -> list[int]:
        """The loaded model's own indices for the ball class, if it has any."""
        ball = CLASS_TO_ID["ball"]
        return sorted(idx for idx, unified in self._name_map.items() if unified == ball)

    def detect_ball_frame(self, frame: np.ndarray, frame_index: int = 0) -> list[Detection]:
        """Detect the ball with an untracked pass, restricted to the ball class.

        This exists because ``track_frame`` cannot supply it. Ultralytics'
        ``track()`` returns only the boxes ByteTrack associated into a track,
        and association is by overlap between consecutive frames — which is
        exactly what a 6-pixel object crossing 100 px per frame never has.
        Measured on ``cover_0006``: the detector finds 78 ball boxes and 25
        survive the tracker, so the dedicated ball tracker downstream was
        being handed the leftovers of the association step it exists to
        replace.

        The cost is a second forward pass per frame, and a second copy of the
        weights. Both are worth it: the ball is the class every downstream
        stage depends on — trajectory, speed, bounce, delivery, and through
        deliveries the whole bowling summary — and the class with the least
        evidence to spare.
        """
        classes = self.ball_model_classes()
        if not classes:
            return []
        results = self.ball_model.predict(
            frame,
            imgsz=self.imgsz,
            conf=float(self.class_conf.get("ball", self.conf)),
            iou=self.iou,
            max_det=self.max_det,
            device=self.device,
            classes=classes,
            **self._precision,
            verbose=False,
        )
        if not results:
            return []
        return self._convert(results[0], frame_index)

    def _min_conf(self) -> float:
        """The lowest per-class threshold, so nothing is filtered before we can
        apply the class-specific thresholds ourselves."""
        if not self.class_conf:
            return self.conf
        return min([self.conf, *(float(v) for v in self.class_conf.values())])

    def _convert(self, result: Any, frame_index: int) -> list[Detection]:
        detections: list[Detection] = []
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if getattr(boxes, "id", None) is not None else None

        for i in range(len(classes)):
            unified = self._name_map.get(int(classes[i]), int(classes[i]))
            if unified is None:
                continue  # a COCO class we deliberately discard
            name = CLASS_NAMES[unified] if 0 <= unified < len(CLASS_NAMES) else str(unified)
            threshold = float(self.class_conf.get(name, self.conf))
            confidence = float(confs[i])
            if confidence < threshold:
                continue

            bbox = BBox(*(float(v) for v in xyxy[i]))
            if bbox.area < self.ontology.min_box_area(unified):
                continue

            detections.append(
                Detection(
                    frame=frame_index,
                    class_id=unified,
                    confidence=confidence,
                    bbox=bbox,
                    track_id=int(ids[i]) if ids is not None else None,
                )
            )
        return detections

    # --- tracking-enabled inference ----------------------------------------
    def track_frame(
        self, frame: np.ndarray, frame_index: int, tracker_yaml: str = "bytetrack.yaml", persist: bool = True
    ) -> list[Detection]:
        """Run detection *and* Ultralytics' built-in tracker in one call.

        Using the model's own ``track()`` keeps ByteTrack's Kalman state
        attached to the model between frames, which is what gives stable IDs.
        """
        results = self.model.track(
            frame,
            imgsz=self.imgsz,
            conf=self._min_conf(),
            iou=self.iou,
            max_det=self.max_det,
            device=self.device,
            **self._precision,
            persist=persist,
            tracker=tracker_yaml,
            verbose=False,
        )
        if not results:
            return []
        return self._convert(results[0], frame_index)

    def reset_tracker(self) -> None:
        """Drop tracker state between videos so IDs restart from 1."""
        predictor = getattr(self.model, "predictor", None)
        trackers = getattr(predictor, "trackers", None)
        if trackers:
            for tracker in trackers:
                if hasattr(tracker, "reset"):
                    tracker.reset()
        log.debug("Tracker state reset")

    # --- introspection ------------------------------------------------------
    def info(self) -> dict[str, Any]:
        return {
            "weights": str(self.weights_path),
            "is_fallback": self.is_fallback,
            "device": self.device,
            "imgsz": self.imgsz,
            "conf": self.conf,
            "class_conf": self.class_conf,
            "model_classes": self._model_names or None,
            "note": (
                "Pretrained COCO weights remapped into the cricket ontology; "
                "roles are assigned geometrically, not by the detector."
                if self.is_fallback
                else "Custom cricket detector."
            ),
        }

"""Human pose estimation (spec section 25).

Two backends behind one interface:

* **YOLO-Pose** — runs on the whole frame, handles multiple people, and shares
  the GPU pipeline with the detector. This is the default.
* **MediaPipe Pose** — single-person, but produces a denser 33-point skeleton
  and is more stable on a tight crop. Useful when analysing one batsman's
  technique closely.

Both are normalised to the same 17-point COCO keypoint naming, so
``biomechanics.py`` does not care which produced the data. MediaPipe's extra
points are mapped down rather than passed through, because a joint-angle
feature computed from a different skeleton is not comparable.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cricketvision.config import Config, load_config, resolve_path
from cricketvision.logging_utils import get_logger
from cricketvision.schema import BBox, Keypoint, PoseFrame
from cricketvision.ultralytics_compat import precision_kwargs

log = get_logger(__name__)

#: COCO-17 keypoint order, which is what YOLO-Pose emits.
COCO_KEYPOINTS: list[str] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

#: Skeleton edges for drawing, as index pairs into COCO_KEYPOINTS.
SKELETON: list[tuple[int, int]] = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6),
]

#: MediaPipe's 33-point model -> COCO-17, by landmark index.
_MEDIAPIPE_TO_COCO: dict[str, int] = {
    "nose": 0,
    "left_eye": 2,
    "right_eye": 5,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}


class PoseEstimator:
    """Pose estimation with a pluggable backend."""

    def __init__(
        self,
        cfg: Config | None = None,
        *,
        backend: str | None = None,
        weights: str | None = None,
        device: str | None = None,
    ):
        cfg = cfg or load_config("inference")
        section = cfg.section("pose")
        self.backend = (backend or section.get("backend", "yolo")).lower()
        self.conf = float(section.get("conf", 0.4))
        self.max_persons = int(section.get("max_persons", 3))
        self.device = device or cfg.get("device", "cuda:0")
        self.half = bool(cfg.get("half", True))
        self._precision = precision_kwargs(self.half)
        self.roles: set[str] = set(section.get("roles", ["batsman", "bowler"]) or [])

        weights_value = weights or section.get("weights", "yolo11n-pose.pt")
        resolved = resolve_path(weights_value)
        # A bare model name (yolo11n-pose.pt) is downloaded by Ultralytics; a
        # path is only used if it actually exists.
        self.weights = str(resolved) if resolved and resolved.exists() else str(weights_value)

        self._model: Any | None = None
        self._mediapipe: Any | None = None

    # --- backends -----------------------------------------------------------
    def _load_yolo(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            log.info("Loading pose model: %s", self.weights)
            self._model = YOLO(self.weights)
        return self._model

    def _load_mediapipe(self) -> Any:
        if self._mediapipe is None:
            import mediapipe as mp

            log.info("Loading MediaPipe Pose")
            self._mediapipe = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=self.conf,
                min_tracking_confidence=0.5,
            )
        return self._mediapipe

    # --- inference ----------------------------------------------------------
    def estimate_frame(
        self,
        frame: np.ndarray,
        frame_index: int,
        *,
        boxes: dict[int, BBox] | None = None,
    ) -> list[PoseFrame]:
        """Estimate poses in a frame.

        ``boxes`` maps track IDs to the boxes of the people we care about. When
        supplied, YOLO-Pose results are matched back to those tracks by IoU, so
        the pose stream is keyed by the same IDs as everything else in the
        pipeline; MediaPipe is instead run once per crop.
        """
        if self.backend == "mediapipe":
            return self._estimate_mediapipe(frame, frame_index, boxes)
        return self._estimate_yolo(frame, frame_index, boxes)

    def _estimate_yolo(
        self, frame: np.ndarray, frame_index: int, boxes: dict[int, BBox] | None
    ) -> list[PoseFrame]:
        model = self._load_yolo()
        results = model.predict(
            frame,
            conf=self.conf,
            device=self.device,
            **self._precision,
            max_det=max(self.max_persons, len(boxes or {})) or 5,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        keypoint_data = getattr(result, "keypoints", None)
        if keypoint_data is None or keypoint_data.data is None or len(keypoint_data.data) == 0:
            return []

        data = keypoint_data.data.cpu().numpy()  # (n_people, 17, 3)
        person_boxes = None
        if getattr(result, "boxes", None) is not None and len(result.boxes):
            person_boxes = result.boxes.xyxy.cpu().numpy()

        poses: list[PoseFrame] = []
        for i in range(data.shape[0]):
            track_id = None
            if boxes and person_boxes is not None and i < len(person_boxes):
                detected = BBox(*(float(v) for v in person_boxes[i]))
                best_iou, best_id = 0.3, None  # require a real overlap to claim an ID
                for tid, box in boxes.items():
                    iou = detected.iou(box)
                    if iou > best_iou:
                        best_iou, best_id = iou, tid
                track_id = best_id
                if track_id is None:
                    continue  # a person we are not tracking; skip

            keypoints = [
                Keypoint(
                    name=COCO_KEYPOINTS[j],
                    x=float(data[i, j, 0]),
                    y=float(data[i, j, 1]),
                    confidence=float(data[i, j, 2]) if data.shape[2] > 2 else 1.0,
                )
                for j in range(min(len(COCO_KEYPOINTS), data.shape[1]))
            ]
            poses.append(PoseFrame(frame=frame_index, track_id=track_id, keypoints=keypoints))

        return poses[: self.max_persons]

    def _estimate_mediapipe(
        self, frame: np.ndarray, frame_index: int, boxes: dict[int, BBox] | None
    ) -> list[PoseFrame]:
        import cv2

        pose_model = self._load_mediapipe()
        targets = boxes or {}
        if not targets:
            h, w = frame.shape[:2]
            targets = {0: BBox(0, 0, float(w), float(h))}

        poses: list[PoseFrame] = []
        for track_id, box in list(targets.items())[: self.max_persons]:
            h, w = frame.shape[:2]
            # MediaPipe is single-person and benefits from context around the
            # subject, so the crop is padded before inference.
            padded = box.expanded(0.15, w, h)
            x1, y1, x2, y2 = (int(v) for v in padded.as_xyxy())
            crop = frame[max(0, y1) : y2, max(0, x1) : x2]
            if crop.size == 0:
                continue

            result = pose_model.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            landmarks = getattr(result, "pose_landmarks", None)
            if landmarks is None:
                continue

            crop_h, crop_w = crop.shape[:2]
            keypoints: list[Keypoint] = []
            for name, index in _MEDIAPIPE_TO_COCO.items():
                landmark = landmarks.landmark[index]
                keypoints.append(
                    Keypoint(
                        name=name,
                        # Back into full-frame coordinates.
                        x=float(landmark.x * crop_w + x1),
                        y=float(landmark.y * crop_h + y1),
                        confidence=float(getattr(landmark, "visibility", 1.0)),
                    )
                )
            # Preserve COCO ordering so index-based consumers stay valid.
            keypoints.sort(key=lambda kp: COCO_KEYPOINTS.index(kp.name))
            poses.append(PoseFrame(frame=frame_index, track_id=track_id, keypoints=keypoints))
        return poses

    def close(self) -> None:
        if self._mediapipe is not None:
            self._mediapipe.close()
            self._mediapipe = None

    def info(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "weights": self.weights if self.backend == "yolo" else "mediapipe",
            "conf": self.conf,
            "roles": sorted(self.roles),
            "keypoints": COCO_KEYPOINTS,
        }

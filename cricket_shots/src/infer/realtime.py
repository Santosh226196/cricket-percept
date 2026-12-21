"""Optional realtime webcam inference with a sliding classification window."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from ..data.labels import LabelRegistry, load_default_labels
from ..features.keypoints import build_features
from ..models.rule_based import classify_features
from ..pose.base import PoseFrame
from ..pose.factory import create_pose_backend
from ..segment.shot import ShotWindow, detect_shots, slice_feature_clip
from ..utils import config_path
from .pipeline import load_yaml
from .visualizer import draw_label, draw_pose


def run_webcam(camera: int = 0, seconds: float = 20.0, backend: str = "auto") -> None:
    """Run a CPU-friendly webcam loop; prints shot decisions as they are found."""
    import cv2

    config = load_yaml(config_path("infer.yaml"))
    registry: LabelRegistry = load_default_labels()
    pose = create_pose_backend(backend, confidence=float(config.get("pose", {}).get("confidence", 0.5)))
    capture = cv2.VideoCapture(int(camera))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open webcam {camera}")

    fps = float(config.get("video", {}).get("target_fps", 30.0))
    window_frames = int(round(2.0 * fps))
    history: list[PoseFrame] = []
    started = time.time()
    last_decision = ""
    try:
        while time.time() - started < float(seconds):
            ok, frame = capture.read()
            if not ok:
                break
            inferred = pose.infer(frame)
            if inferred is not None:
                history.append(inferred)
                history = history[-window_frames:]
            if inferred is not None:
                draw_pose(frame, inferred)
            if len(history) >= int(0.5 * fps):
                clip = build_features(history, "right", "unknown", None, fps=fps)
                windows = detect_shots(clip.swing_energy, fps=fps, min_shot_s=0.25, threshold=0.05)
                if windows:
                    window = windows[-1]
                    result = classify_features(slice_feature_clip(clip, window), registry, reject_threshold=0.3)
                    decision = f"{result.label} ({result.confidence:.0%})"
                    if decision != last_decision:
                        last_decision = decision
                        print(f"[shot] {decision} family={result.family} t={window.start_s:.2f}s-{window.end_s:.2f}s")
                    draw_label(frame, result, window.start_s, window.end_s)
            cv2.imshow("cricket_shots realtime", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        pose.close()
        cv2.destroyAllWindows()

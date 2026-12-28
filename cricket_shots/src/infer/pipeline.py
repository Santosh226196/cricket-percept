"""End-to-end inference pipeline for videos and synthetic smoke tests."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data.labels import LabelRegistry, load_default_labels
from ..detect.person import (
    BatterResult,
    BatterSelector,
    Detection,
    PoseBatDetector,
    YoloPersonDetector,
)
from ..detect.track import create_tracker
from ..features.keypoints import build_features
from ..io.video import VideoReader, VideoWriter
from ..models.rule_based import ClassificationResult, ShotPrediction, classify_features
from ..pose.base import L_HIP, L_SHOULDER, L_WRIST, R_HIP, R_SHOULDER, R_WRIST, PoseFrame
from ..pose.factory import create_pose_backend
from ..segment.shot import ShotWindow, detect_shots, slice_feature_clip
from ..utils import config_path, write_jsonl
from .visualizer import draw_bat, draw_batter_box, draw_label, draw_pose


@dataclass
class ShotRecord:
    """One detected shot in the output log."""

    video: str
    shot_id: str
    start_s: float
    end_s: float
    family: str
    shot: str
    confidence: float
    handedness: str
    foot: str
    top3: List[dict] = field(default_factory=list)
    source: str = "rule_based"
    notes: str = ""

    def to_row(self) -> dict:
        """Return a flat row for JSONL/CSV output."""
        return asdict(self)


def load_yaml(path: str | Path) -> dict:
    """Load a YAML file."""
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def _load_learned_predictor(checkpoint: str, registry: LabelRegistry):
    """Load a trained checkpoint and return a callable predictor."""
    import torch

    from ..models.temporal import build_model, predict_top

    data = torch.load(checkpoint, map_location="cpu")
    model_config = data.get("model_config", {})
    cfg = type("Cfg", (), {
        "input_dim": int(model_config.get("input_dim", 126)),
        "hidden_dim": int(model_config.get("hidden_dim", 128)),
        "layers": int(model_config.get("layers", 2)),
        "dropout": float(model_config.get("dropout", 0.2)),
    })()
    model = build_model(cfg, registry)  # type: ignore[arg-type]
    model.load_state_dict(data["state_dict"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    def predict(matrix: np.ndarray, top_k: int) -> List[ShotPrediction]:
        return predict_top(model, matrix, registry, device=device, top_k=top_k)

    return predict


def _synthetic_poses(frames: int = 60, seed: int = 3) -> List[PoseFrame]:
    """Create synthetic poses with a single obvious swing for smoke tests."""
    rng = np.random.default_rng(seed)
    poses: List[PoseFrame] = []
    for index in range(frames):
        points = np.zeros((17, 3), dtype=np.float32)
        points[:, 2] = 1.0
        points[[L_SHOULDER, R_SHOULDER], :2] = [[320, 230], [400, 230]]
        points[[L_HIP, R_HIP], :2] = [[335, 350], [390, 350]]
        phase = np.sin(index / 7.0)
        points[[L_WRIST, R_WRIST], 0] = [300 + 60 * phase, 420 - 60 * phase]
        points[[L_WRIST, R_WRIST], 1] = [230 - 40 * phase, 240 + 40 * phase]
        points[0, :2] = [360, 160]
        points += rng.normal(0, 0.5, size=points.shape).astype(np.float32)
        poses.append(PoseFrame(points, bbox=(280, 140, 440, 400), source="synthetic", frame_index=index))
    return poses


def _pose_speed(poses: Sequence[Optional[PoseFrame]]) -> np.ndarray:
    """Per-frame wrist speed for activity scoring."""
    values: List[float] = []
    previous: Optional[np.ndarray] = None
    for pose in poses:
        current = pose.xy()[[L_WRIST, R_WRIST]].mean(axis=0) if pose is not None else None
        if current is None or previous is None:
            values.append(0.0)
        else:
            values.append(float(np.linalg.norm(current - previous)))
        previous = current
    arr = np.asarray(values, dtype=np.float32)
    return arr / max(1e-6, float(arr.max()))


def analyse_video(
    video_path: str | Path,
    out_dir: str | Path,
    config: Optional[dict] = None,
    handedness: str = "auto",
    pose_backend=None,
    person_detector=None,
    registry: Optional[LabelRegistry] = None,
) -> List[ShotRecord]:
    """Detect, segment and classify every batting shot in one video."""
    config = config or load_yaml(config_path("infer.yaml"))
    registry = registry or load_default_labels()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    reader = VideoReader(video_path, target_fps=float(config.get("video", {}).get("target_fps", 30)),
                         max_width=int(config.get("video", {}).get("max_width", 960)))
    pose = pose_backend or create_pose_backend(config.get("pose", {}).get("backend", "auto"))
    detector_cfg = config.get("detect", {})
    if person_detector is None:
        try:
            person_detector = YoloPersonDetector(confidence=float(detector_cfg.get("person_confidence", 0.35)))
        except ImportError:
            person_detector = None

    tracker = create_tracker(str(detector_cfg.get("tracker", "simple")))
    selector = BatterSelector(
        crease_band=detector_cfg.get("crease_band"),
        activity_weight=float(detector_cfg.get("activity_weight", 0.35)),
        bat_weight=float(detector_cfg.get("bat_weight", 0.40)),
        crease_weight=float(detector_cfg.get("crease_weight", 0.25)),
    )
    bat_detector = PoseBatDetector()

    observations: List[Tuple[np.ndarray, float, List[Detection], List[Optional[PoseFrame]], List[BatterResult]]] = []
    bat_by_key: Dict[str, List[Optional[PoseFrame]]] = {}
    frames_for_video: List[np.ndarray] = []
    for frame_index, timestamp, frame in reader:
        if person_detector is not None:
            detections = person_detector.infer(frame)
        else:
            detections = []
        poses: List[Optional[PoseFrame]] = []
        for detection in detections:
            poses.append(pose.infer(frame, detection.bbox))
        if not detections:
            inferred = pose.infer(frame)
            box = inferred.bbox if inferred and inferred.bbox else (0, 0, frame.shape[1], frame.shape[0])
            detections = [Detection(tuple(map(float, box)), 1.0)]
            poses = [inferred]

        tracked = tracker.update(detections)
        for detection in detections:
            matches = [track for track in tracked if track.id is not None]
            best = max(matches, key=lambda track: _iou(detection.bbox, track.bbox)) if matches else None
            detection.track_id = best.id if best else None

        keys = [f"track-{detection.track_id}" if detection.track_id is not None else f"frame-{frame_index}-{i}"
                for i, detection in enumerate(detections)]
        for key, inferred in zip(keys, poses):
            bat_by_key.setdefault(key, []).append(inferred)
        speeds = {key: _pose_speed(bat_by_key[key]) for key in set(keys)}
        activity = [float(speeds[key][min(frame_index, len(speeds[key]) - 1)]) for key in keys]
        selected = selector.select(detections, poses, frame.shape, activity)
        observations.append((frame.copy(), timestamp, detections, poses, [selected] if selected else []))
        if config.get("output", {}).get("save_video", True):
            frames_for_video.append(frame)

    reader.release()
    if not observations:
        return []

    dominant_key = "frame-0-0"
    counts: Counter[str] = Counter()
    for index, (_, _, detections, _, _) in enumerate(observations):
        for detection in detections:
            key = f"track-{detection.track_id}" if detection.track_id is not None else f"frame-{index}-0"
            counts[key] += 1
    if counts:
        dominant_key = counts.most_common(1)[0][0]

    batter_poses: List[Optional[PoseFrame]] = []
    batter_bats = []
    batter_detections: List[Optional[Detection]] = []
    selected_results: List[Optional[BatterResult]] = []
    last_pose: Optional[PoseFrame] = None
    for index, (frame, _, detections, poses, results) in enumerate(observations):
        chosen: Optional[Detection] = None
        chosen_pose: Optional[PoseFrame] = None
        chosen_result: Optional[BatterResult] = results[0] if results else None
        for detection, inferred in zip(detections, poses):
            key = f"track-{detection.track_id}" if detection.track_id is not None else f"frame-{index}-0"
            if key == dominant_key:
                chosen = detection
                chosen_pose = inferred
                break
        if chosen is None and results:
            chosen = results[0].detection
            chosen_pose = results[0].pose
        if chosen_pose is None:
            chosen_pose = last_pose
        if chosen_pose is not None:
            last_pose = chosen_pose
        batter_detections.append(chosen)
        batter_poses.append(chosen_pose)
        batter_bats.append(bat_detector.infer(frame, chosen_pose, chosen.bbox) if chosen else None)
        selected_results.append(chosen_result)

    usable_poses = [item for item in batter_poses if item is not None]
    if len(usable_poses) < 5:
        return []
    if handedness == "auto":
        handedness = next((item.handedness for item in selected_results if item and item.handedness != "unknown"), "right")
    foot_counts = Counter(item.foot for item in selected_results if item and item.foot not in ("unknown", "neutral"))
    foot = foot_counts.most_common(1)[0][0] if foot_counts else "unknown"
    fps = float(config.get("video", {}).get("target_fps", 30.0))
    usable_bats = [bat for pose, bat in zip(batter_poses, batter_bats) if pose is not None]
    features = build_features(usable_poses, handedness, foot, usable_bats, fps=fps)

    segment_cfg = config.get("segment", {})
    windows = detect_shots(
        features.swing_energy,
        fps=fps,
        min_shot_s=float(segment_cfg.get("min_shot_s", 0.35)),
        max_shot_s=float(segment_cfg.get("max_shot_s", 4.0)),
        gap_s=float(segment_cfg.get("gap_s", 0.8)),
        threshold=float(segment_cfg.get("energy_threshold", 0.18)),
    )
    if not windows and len(usable_poses) <= int(float(segment_cfg.get("max_shot_s", 4.0)) * fps):
        windows = [ShotWindow(0, len(usable_poses), 0.0, len(usable_poses) / fps,
                              int(np.argmax(features.swing_energy)) if features.swing_energy.size else 0,
                              float(np.max(features.swing_energy)) if features.swing_energy.size else 0.0)]

    classifier_cfg = config.get("classify", {})
    top_k = int(classifier_cfg.get("top_k", 3))
    reject = float(classifier_cfg.get("reject_threshold", 0.38))
    learned = None
    if str(classifier_cfg.get("mode", "rule_based")).lower() == "learned" and classifier_cfg.get("checkpoint"):
        learned = _load_learned_predictor(str(classifier_cfg["checkpoint"]), registry)

    records: List[ShotRecord] = []
    for window in windows:
        clip = slice_feature_clip(features, window, pad_frames=4)
        if learned is not None:
            predictions = learned(clip.to_matrix(), top_k)
            best = predictions[0] if predictions else ShotPrediction("unknown", "unknown", "UNKNOWN", 0.0)
            result = ClassificationResult(
                label_id=best.label_id, label=best.label, family=best.family,
                confidence=best.confidence, foot=foot, handedness=handedness,
                top=predictions, rejected=best.confidence < reject,
                family_fallback=bool(classifier_cfg.get("family_fallback", True) and best.confidence < reject),
                notes="learned temporal model",
            )
        else:
            result = classify_features(
                clip, registry, reject_threshold=reject, top_k=top_k,
                family_fallback=bool(classifier_cfg.get("family_fallback", True)),
            )
        records.append(ShotRecord(
            video=str(video_path), shot_id=result.label_id, start_s=round(window.start_s, 3),
            end_s=round(window.end_s, 3), family=result.family, shot=result.label,
            confidence=round(result.confidence, 4), handedness=handedness, foot=foot,
            top3=[asdict(item) for item in result.top],
            source="learned" if learned is not None else "rule_based", notes=result.notes,
        ))

    rows = [record.to_row() for record in records]
    output_cfg = config.get("output", {})
    write_jsonl(out / str(output_cfg.get("jsonl", "shots.jsonl")), rows)
    if output_cfg.get("save_csv", True):
        csv_path = out / "shots.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["video"])
            writer.writeheader()
            for row in rows:
                flat = dict(row)
                flat["top3"] = json.dumps(flat.get("top3", []))
                writer.writerow(flat)

    if output_cfg.get("save_video", True) and frames_for_video:
        writer = VideoWriter(out / "annotated.mp4", fps, frames_for_video[0].shape[1], frames_for_video[0].shape[0])
        for index, frame in enumerate(frames_for_video):
            seconds = index / fps
            active = next((record for record in records if record.start_s <= seconds <= record.end_s), None)
            pose = batter_poses[min(index, len(batter_poses) - 1)]
            detection = batter_detections[min(index, len(batter_detections) - 1)]
            bat = batter_bats[min(index, len(batter_bats) - 1)]
            draw_batter_box(frame, detection)
            draw_pose(frame, pose)
            draw_bat(frame, bat)
            if active is not None:
                label = ClassificationResult(
                    active.shot_id, active.shot, active.family, active.confidence,
                    active.foot, active.handedness,
                    [ShotPrediction(**item) for item in active.top3],
                    family_fallback=active.shot_id.startswith("family:"), notes=active.notes,
                )
                draw_label(frame, label, active.start_s, active.end_s)
            writer.write(frame)
        writer.release()

    if pose is not None:
        pose.close()
    if person_detector is not None and hasattr(person_detector, "close"):
        person_detector.close()
    return records


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    from ..utils import iou

    return iou(a, b)


def run_smoke() -> List[ShotRecord]:
    """Run classification on synthetic poses without a video file."""
    registry = load_default_labels()
    config = load_yaml(config_path("infer.yaml"))
    config["segment"]["energy_threshold"] = 0.02
    config["output"] = {"save_video": False, "save_csv": False, "jsonl": "smoke_shots.jsonl"}
    poses = _synthetic_poses()
    bats = [None] * len(poses)
    features = build_features(poses, "right", "front", bats, fps=30.0)
    windows = detect_shots(features.swing_energy, fps=30.0, threshold=0.02, min_shot_s=0.2)
    records: List[ShotRecord] = []
    for window in windows:
        clip = slice_feature_clip(features, window, pad_frames=2)
        result = classify_features(clip, registry, reject_threshold=0.25)
        records.append(ShotRecord(
            video="synthetic", shot_id=result.label_id, start_s=round(window.start_s, 3),
            end_s=round(window.end_s, 3), family=result.family, shot=result.label,
            confidence=round(result.confidence, 4), handedness="right", foot="front",
            top3=[asdict(item) for item in result.top], notes="synthetic smoke test",
        ))
    return records

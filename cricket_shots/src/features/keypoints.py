"""Keypoint normalisation, smoothing and cricket-specific feature engineering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..detect.person import BatObservation
from ..pose.base import (
    L_ANKLE,
    L_ELBOW,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_ANKLE,
    R_ELBOW,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
    R_WRIST,
    PoseFrame,
)
from ..utils import safe_div

SWAP_PAIRS = (
    (L_SHOULDER, R_SHOULDER),
    (L_ELBOW, R_ELBOW),
    (L_WRIST, R_WRIST),
    (L_HIP, R_HIP),
    (L_KNEE, R_KNEE),
    (L_ANKLE, R_ANKLE),
)


def angle(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """Return angle ``ABC`` in degrees, with ``b`` as the vertex."""
    ba = np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)
    bc = np.asarray(c, dtype=np.float32) - np.asarray(b, dtype=np.float32)
    denominator = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denominator < 1e-6:
        return 0.0
    cosine = float(np.clip(np.dot(ba, bc) / denominator, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _interpolate(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linearly interpolate invalid coordinate samples."""
    out = values.copy()
    if not valid.any():
        return out
    positions = np.arange(len(values))
    for column in range(values.shape[1]):
        ok = valid[:, column]
        if ok.sum() < 2:
            out[~ok, column] = values[ok].mean() if ok.any() else 0.0
            continue
        out[~ok, column] = np.interp(positions[~ok], positions[ok], values[ok, column])
    return out


def smooth_poses(poses: Sequence[PoseFrame], window: int = 5) -> List[PoseFrame]:
    """Smooth a pose sequence with Savitzky-Golay when SciPy is available."""
    if not poses:
        return []
    stack = np.stack([pose.keypoints for pose in poses])
    xy = stack[:, :, :2].copy()
    conf = stack[:, :, 2].copy()
    valid = conf > 0.05
    for coordinate in range(2):
        xy[:, :, coordinate] = _interpolate(xy[:, :, coordinate], valid)

    smoothed = xy
    if len(poses) >= 5 and window >= 5:
        try:
            from scipy.signal import savgol_filter  # type: ignore

            win = window if window % 2 == 1 else window + 1
            win = min(win, len(poses) if len(poses) % 2 == 1 else len(poses) - 1)
            if win >= 5:
                smoothed = savgol_filter(xy, win, 2, axis=0)
        except ImportError:
            kernel = np.ones(window, dtype=np.float32) / float(window)
            smoothed = np.stack([
                np.convolve(xy[:, index, coord], kernel, mode="same")
                for index in range(xy.shape[1])
                for coord in range(2)
            ], axis=1).reshape(xy.shape)

    result: List[PoseFrame] = []
    for index, pose in enumerate(poses):
        points = np.column_stack([smoothed[index], conf[index]])
        result.append(PoseFrame(points, bbox=pose.bbox, source=pose.source, frame_index=pose.frame_index))
    return result


def normalise_pose(pose: PoseFrame, handedness: str = "right", mirror: Optional[bool] = None) -> np.ndarray:
    """Hip-centre and scale-normalise a pose; mirror left-handers to right-hand frame."""
    points = pose.xy().astype(np.float32)
    hips = points[[L_HIP, R_HIP]].mean(axis=0)
    shoulders = points[[L_SHOULDER, R_SHOULDER]].mean(axis=0)
    scale = float(np.linalg.norm(points[L_SHOULDER] - points[R_SHOULDER]))
    if scale < 1e-3:
        scale = float(np.linalg.norm(shoulders - hips))
    if scale < 1e-3:
        scale = 1.0
    centred = (points - hips) / scale
    centred[:, 1] *= -1.0  # image y grows downward; features use y upward

    should_mirror = (handedness or "").lower().startswith("left") if mirror is None else mirror
    if should_mirror:
        centred[:, 0] *= -1.0
        for left, right in SWAP_PAIRS:
            centred[[left, right]] = centred[[right, left]]
    return centred


def normalise_xy(point: Sequence[float], pose: PoseFrame, handedness: str = "right") -> np.ndarray:
    """Normalise a single image-space point into the pose-normalised frame."""
    points = pose.xy().astype(np.float32)
    hips = points[[L_HIP, R_HIP]].mean(axis=0)
    scale = float(np.linalg.norm(points[L_SHOULDER] - points[R_SHOULDER]))
    if scale < 1e-3:
        scale = 1.0
    value = (np.asarray(point, dtype=np.float32) - hips) / scale
    value[1] *= -1.0
    if str(handedness).lower().startswith("left"):
        value[0] *= -1.0
    return value


def joint_angles(points: np.ndarray) -> Dict[str, float]:
    """Return the key arm/leg/trunk angles used by the heuristic classifier."""
    return {
        "left_elbow": angle(points[L_SHOULDER], points[L_ELBOW], points[L_WRIST]),
        "right_elbow": angle(points[R_SHOULDER], points[R_ELBOW], points[R_WRIST]),
        "left_knee": angle(points[L_HIP], points[L_KNEE], points[L_ANKLE]),
        "right_knee": angle(points[R_HIP], points[R_KNEE], points[R_ANKLE]),
        "left_shoulder": angle(points[L_ELBOW], points[L_SHOULDER], points[R_SHOULDER]),
        "right_shoulder": angle(points[R_ELBOW], points[R_SHOULDER], points[L_SHOULDER]),
        "hip_rotation": angle(points[L_KNEE], points[L_HIP], points[R_HIP]),
        "trunk_lean": angle(points[NOSE], points[[L_HIP, R_HIP]].mean(axis=0), points[L_KNEE]),
    }


@dataclass
class FeatureClip:
    """Temporal features for one candidate shot window."""

    poses: List[PoseFrame]
    handedness: str = "right"
    foot: str = "unknown"
    fps: float = 30.0
    keypoints: np.ndarray = field(default_factory=lambda: np.zeros((0, 17, 2), dtype=np.float32))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros((0, 17, 2), dtype=np.float32))
    acceleration: np.ndarray = field(default_factory=lambda: np.zeros((0, 17, 2), dtype=np.float32))
    angles: np.ndarray = field(default_factory=lambda: np.zeros((0, 8), dtype=np.float32))
    bat: np.ndarray = field(default_factory=lambda: np.zeros((0, 8), dtype=np.float32))
    scalars: np.ndarray = field(default_factory=lambda: np.zeros((0, 8), dtype=np.float32))

    @property
    def frames(self) -> int:
        """Number of frames in the clip."""
        return len(self.poses)

    @property
    def swing_energy(self) -> np.ndarray:
        """Per-frame swing energy, used for segmentation and heuristics."""
        if len(self.velocity) == 0:
            return np.zeros(self.frames, dtype=np.float32)
        wrist_speed = np.linalg.norm(self.velocity[:, [L_WRIST, R_WRIST]], axis=2).max(axis=1)
        shoulder_spin = self.angles[:, 5] if self.angles.shape[1] > 5 else np.zeros(self.frames)
        spin_delta = np.abs(np.diff(shoulder_spin, prepend=shoulder_spin[:1]))
        return np.asarray(0.7 * wrist_speed + 0.3 * spin_delta / 30.0, dtype=np.float32)

    def to_matrix(self, max_frames: int = 120) -> np.ndarray:
        """Return a padded fixed-length feature matrix for the learned model."""
        parts = [
            self.keypoints.reshape(self.frames, -1),
            self.velocity.reshape(self.frames, -1),
            self.acceleration.reshape(self.frames, -1),
            self.angles,
            self.bat,
            self.scalars,
        ]
        matrix = np.concatenate([part for part in parts if part.size], axis=1).astype(np.float32)
        matrix[~np.isfinite(matrix)] = 0.0
        if self.frames > max_frames:
            indices = np.linspace(0, self.frames - 1, max_frames).astype(int)
            matrix = matrix[indices]
        elif self.frames < max_frames:
            pad = np.zeros((max_frames - self.frames, matrix.shape[1]), dtype=np.float32)
            matrix = np.concatenate([matrix, pad], axis=0)
        return matrix


def build_features(
    poses: Sequence[PoseFrame],
    handedness: str = "right",
    foot: str = "unknown",
    bat_lines: Optional[Sequence[Optional[BatObservation]]] = None,
    fps: float = 30.0,
) -> FeatureClip:
    """Create normalised keypoint, velocity, angle and bat features."""
    poses_smooth = smooth_poses(list(poses))
    if not poses_smooth:
        return FeatureClip(handedness=handedness, foot=foot, fps=fps)

    normalised = np.stack([normalise_pose(pose, handedness) for pose in poses_smooth])
    velocity = np.diff(normalised, axis=0, prepend=normalised[:1]) * float(fps)
    acceleration = np.diff(velocity, axis=0, prepend=velocity[:1]) * float(fps)

    angle_rows: List[List[float]] = []
    scalar_rows: List[List[float]] = []
    bat_rows: List[List[float]] = []
    for index, pose in enumerate(poses_smooth):
        angles = joint_angles(normalised[index])
        angle_rows.append(list(angles.values()))

        left_ankle = normalised[index, L_ANKLE]
        right_ankle = normalised[index, R_ANKLE]
        hips = normalised[index, [L_HIP, R_HIP]].mean(axis=0)
        stride = float(np.linalg.norm(left_ankle - right_ankle))
        lead = left_ankle if left_ankle[1] > right_ankle[1] else right_ankle
        lean = safe_div(float(normalised[index, NOSE, 0] - hips[0]), 1.0)
        head_height = float(normalised[index, NOSE, 1])
        wrist_height = float(normalised[index, [L_WRIST, R_WRIST], 1].max())
        hip_rotation = float(angles["hip_rotation"])
        scalar_rows.append([
            stride,
            safe_div(lead[1] - hips[1], 1.0),
            lean,
            head_height,
            wrist_height,
            hip_rotation,
            1.0 if str(handedness).lower().startswith("left") else 0.0,
            1.0 if str(handedness).lower().startswith("right") else 0.0,
        ])

        if bat_lines and index < len(bat_lines) and bat_lines[index] is not None:
            observation = bat_lines[index]
            wrist = normalise_xy(observation.wrist, pose, handedness)
            tip = normalise_xy(observation.tip, pose, handedness)
            bat_rows.append([*wrist, *tip, observation.confidence,
                             1.0 if observation.hand == "left" else 0.0])
        else:
            bat_rows.append([0.0] * 8)

    bat_array = np.asarray(bat_rows, dtype=np.float32)
    if len(bat_array) > 1:
        bat_velocity = np.diff(bat_array[:, :4], axis=0, prepend=bat_array[:1, :4]) * float(fps)
        bat_array = np.concatenate([bat_array, bat_velocity], axis=1)
    else:
        bat_array = np.concatenate([bat_array, np.zeros_like(bat_array[:, :4])], axis=1)

    return FeatureClip(
        poses=list(poses_smooth),
        handedness=handedness,
        foot=foot,
        fps=fps,
        keypoints=normalised[:, :, :2].astype(np.float32),
        velocity=velocity.astype(np.float32),
        acceleration=acceleration.astype(np.float32),
        angles=np.asarray(angle_rows, dtype=np.float32),
        bat=bat_array.astype(np.float32),
        scalars=np.asarray(scalar_rows, dtype=np.float32),
    )


def feature_dim() -> int:
    """Return the raw feature-vector width (before temporal padding)."""
    return 17 * 2 * 3 + 8 + 12 + 8

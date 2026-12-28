"""Tests for keypoint feature engineering."""

from __future__ import annotations

import unittest

import numpy as np

from cricket_shots.src.features.keypoints import (
    angle,
    build_features,
    feature_dim,
    joint_angles,
    normalise_pose,
    smooth_poses,
)
from cricket_shots.src.pose.base import PoseFrame


def make_pose(shift: float = 0.0) -> PoseFrame:
    """Create a simple valid COCO-17 pose."""
    points = np.zeros((17, 3), dtype=np.float32)
    points[:, 2] = 1.0
    points[0, :2] = [360 + shift, 150]
    points[5, :2] = [330 + shift, 230]
    points[6, :2] = [390 + shift, 230]
    points[7, :2] = [300 + shift, 280]
    points[8, :2] = [420 + shift, 280]
    points[9, :2] = [280 + shift, 310]
    points[10, :2] = [440 + shift, 310]
    points[11, :2] = [340 + shift, 350]
    points[12, :2] = [380 + shift, 350]
    points[13, :2] = [330 + shift, 420]
    points[14, :2] = [390 + shift, 420]
    points[15, :2] = [325 + shift, 500]
    points[16, :2] = [395 + shift, 500]
    return PoseFrame(points)


class FeatureTests(unittest.TestCase):
    """Unit tests for geometry and feature shapes."""

    def test_angle_is_90_degrees(self) -> None:
        """A right angle should be measured as 90 degrees."""
        self.assertAlmostEqual(angle((1, 0), (0, 0), (0, 1)), 90.0, places=4)

    def test_normalise_and_mirror(self) -> None:
        """Mirroring a right-hand pose produces the left-hand canonical frame."""
        normal = normalise_pose(make_pose(), "right")
        mirrored = normalise_pose(make_pose(), "left")
        self.assertEqual(normal.shape, (17, 2))
        self.assertAlmostEqual(float(mirrored[9, 0]), float(-normal[10, 0]), places=5)
        self.assertAlmostEqual(float(mirrored[10, 0]), float(-normal[9, 0]), places=5)

    def test_smoothing_interpolates_missing_points(self) -> None:
        """Low-confidence keypoints are interpolated from neighbours."""
        poses = [make_pose(float(index)) for index in range(7)]
        poses[3].keypoints[9, 2] = 0.0
        smoothed = smooth_poses(poses, window=5)
        self.assertEqual(len(smoothed), 7)
        self.assertTrue(np.isfinite(smoothed[3].keypoints).all())

    def test_joint_angles_have_expected_keys(self) -> None:
        """The eight coaching-relevant angles are always present."""
        values = joint_angles(normalise_pose(make_pose()))
        self.assertEqual(len(values), 8)
        self.assertIn("hip_rotation", values)

    def test_feature_matrix_shape(self) -> None:
        """Feature clips produce a finite fixed-width matrix."""
        clip = build_features([make_pose(i * 0.5) for i in range(10)], "right", "front", None, 30.0)
        matrix = clip.to_matrix(12)
        self.assertEqual(matrix.shape, (12, feature_dim()))
        self.assertTrue(np.isfinite(matrix).all())


if __name__ == "__main__":
    unittest.main()

"""End-to-end smoke tests without external model downloads."""

from __future__ import annotations

import unittest

from cricket_shots.src.data.labels import load_default_labels
from cricket_shots.src.infer.pipeline import run_smoke
from cricket_shots.src.models.rule_based import classify_features
from cricket_shots.src.features.keypoints import build_features
from cricket_shots.src.pose.base import PoseFrame
from cricket_shots.src.train.trainer import run_smoke as train_smoke
import numpy as np


class SmokeTests(unittest.TestCase):
    """Verify that every stage runs on synthetic data."""

    def test_pose_to_rule_classifier(self) -> None:
        """Synthetic poses produce a ranked classification result."""
        registry = load_default_labels()
        points = np.zeros((17, 3), dtype=np.float32)
        points[:, 2] = 1.0
        points[5, :2], points[6, :2] = [330, 230], [390, 230]
        points[11, :2], points[12, :2] = [340, 350], [380, 350]
        poses = []
        for index in range(20):
            current = points.copy()
            phase = np.sin(index / 5.0)
            current[9, :2] = [290 + 70 * phase, 250]
            current[10, :2] = [430 - 70 * phase, 250]
            poses.append(PoseFrame(current))
        clip = build_features(poses, "right", "front", None, 30.0)
        result = classify_features(clip, registry, reject_threshold=0.0)
        self.assertTrue(result.top)
        self.assertIn(result.label_id, list(registry.ids) + [f"family:{f}" for f in registry.families])

    def test_infer_smoke(self) -> None:
        """Inference smoke mode returns at least one shot record."""
        rows = run_smoke()
        self.assertTrue(rows)
        self.assertTrue(all(row.video == "synthetic" for row in rows))

    def test_train_smoke(self) -> None:
        """Training smoke mode returns real metrics from synthetic data."""
        report = train_smoke()
        metrics = report.get("metrics") or {}
        self.assertIn("top1", metrics)
        self.assertIn("macro_f1", metrics)
        self.assertGreaterEqual(float(metrics["top1"]), 0.0)
        self.assertLessEqual(float(metrics["top1"]), 1.0)


if __name__ == "__main__":
    unittest.main()

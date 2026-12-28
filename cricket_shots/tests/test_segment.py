"""Tests for automatic shot boundary detection."""

from __future__ import annotations

import unittest

import numpy as np

from cricket_shots.src.segment.shot import detect_shots, normalise_energy
from cricket_shots.src.utils import temporal_iou


class SegmentTests(unittest.TestCase):
    """Segmentation behaviour."""

    def test_normalise_energy_handles_flat_signal(self) -> None:
        """A flat/zero signal never divides by zero."""
        self.assertTrue((normalise_energy(np.zeros(10)) == 0).all())
        self.assertAlmostEqual(float(normalise_energy(np.ones(10)).max()), 1.0)

    def test_detects_two_peaks(self) -> None:
        """Two separated swing-energy peaks give two windows."""
        energy = np.zeros(120, dtype=np.float32)
        energy[20:40] = np.linspace(0.1, 1.0, 20)
        energy[80:100] = np.linspace(0.1, 0.9, 20)
        windows = detect_shots(energy, fps=30, min_shot_s=0.2, max_shot_s=2.0, gap_s=0.4, threshold=0.15)
        self.assertEqual(len(windows), 2)
        self.assertLess(windows[0].end_s, windows[1].start_s)
        for window in windows:
            self.assertGreater(window.end_s - window.start_s, 0.0)

    def test_temporal_iou(self) -> None:
        """Temporal IoU is symmetric and bounded."""
        self.assertAlmostEqual(temporal_iou(1.0, 2.0, 1.0, 2.0), 1.0)
        self.assertAlmostEqual(temporal_iou(0.0, 1.0, 2.0, 3.0), 0.0)
        self.assertAlmostEqual(temporal_iou(0.0, 2.0, 1.0, 3.0), 1.0 / 3.0)


if __name__ == "__main__":
    unittest.main()

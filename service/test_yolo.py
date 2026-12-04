"""Local model plumbing tests: missing weights must never break a delivery."""
import unittest

import numpy as np

from track import analyze
from yolo import YoloBallDetector


class DetectorTest(unittest.TestCase):
    def test_missing_weights_falls_back_to_motion(self):
        det = YoloBallDetector(path='/tmp/does-not-exist-best.pt')
        self.assertFalse(det.available)
        self.assertEqual(det.kind, 'motion')
        self.assertIn('not found', det.error)
        self.assertEqual(det.detect(np.zeros((8, 8, 3), dtype=np.uint8)), [])

    def test_unavailable_detector_still_runs_motion_analyze(self):
        frames = [np.zeros((64, 64), dtype=np.uint8) for _ in range(8)]
        times = [i / 30 for i in range(8)]
        det = YoloBallDetector(path='/tmp/does-not-exist-best.onnx')
        # No motion, no model: a clean None, not an exception.
        self.assertIsNone(analyze(frames, times, 64, colors=None, detector=det))


if __name__ == '__main__':
    unittest.main()

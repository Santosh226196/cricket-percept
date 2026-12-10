"""Local model plumbing tests: missing weights must never break a delivery."""
import unittest
import os
from unittest.mock import patch

import numpy as np

from track import analyze
from yolo import DEFAULT_BALL_MODEL, YoloBallDetector, make_detector


class DetectorTest(unittest.TestCase):
    def test_ultralytics_preserves_resolution_for_portrait_frames(self):
        det = YoloBallDetector(path='')
        model = unittest.mock.Mock()
        model.names = {}
        model.predict.return_value = []
        det.model = model
        det.classes = set()

        det._detect_ultralytics(np.zeros((1138, 640, 3), dtype=np.uint8))

        self.assertEqual(model.predict.call_args.kwargs['imgsz'], (1152, 640))

    def test_default_inference_size_uses_more_detail_for_landscape_frames(self):
        with patch.dict(os.environ, {}, clear=True):
            det = YoloBallDetector(path='')
        model = unittest.mock.Mock()
        model.names = {}
        model.predict.return_value = []
        det.model = model
        det.classes = set()

        det._detect_ultralytics(np.zeros((360, 640, 3), dtype=np.uint8))

        self.assertEqual(model.predict.call_args.kwargs['imgsz'], (544, 960))

    def test_default_model_is_selected_when_installed(self):
        with patch.dict(os.environ, {'BALL_MODEL': ''}), \
             patch('yolo.os.path.exists', return_value=True), \
             patch('yolo.YoloBallDetector') as detector:
            make_detector()

        detector.assert_called_once_with(path=DEFAULT_BALL_MODEL)

    def test_ball_model_can_be_disabled(self):
        with patch.dict(os.environ, {'BALL_MODEL': 'off'}), \
             patch('yolo.YoloBallDetector') as detector:
            make_detector()

        detector.assert_called_once_with(path='')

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

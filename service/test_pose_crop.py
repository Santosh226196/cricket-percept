"""Focused pose-crop regressions that do not require the API test client."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import vision


class PoseCropRefinementTests(unittest.TestCase):
    def test_pose_crop_retries_a_weak_small_person(self):
        weak_points = np.zeros((1, 17, 3), dtype=np.float32)
        pose_result = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=np.array([[100.0, 100.0, 150.0, 200.0]]),
                                  conf=np.array([0.8])),
            keypoints=SimpleNamespace(data=weak_points),
        )
        model = SimpleNamespace(predict=lambda *args, **kwargs: [pose_result])
        refined = [[120.0, 110.0, 0.9] for _ in range(17)]
        crop_calls = []

        def pose_crop(_model, _frame, box, conf):
            crop_calls.append((box, conf))
            return refined

        objects = {
            "people": [{"box": [100, 100, 150, 200], "score": 0.8,
                        "keypoints": [], "source": "coco"}],
            "balls": [], "bats": [],
        }
        with patch.object(vision, "_load_pose", return_value=model), \
                patch.object(vision, "_detect_objects", return_value=objects), \
                patch.object(vision, "_pose_on_crop", side_effect=pose_crop):
            found = vision.detect_frame(np.zeros((360, 640, 3), dtype=np.uint8))

        self.assertEqual(len(crop_calls), 1)
        self.assertEqual(found["people"][0]["keypoints"], refined)
        self.assertEqual(found["people"][0]["source"], "pose-crop")

    def test_pose_crop_uses_effective_model_size_for_4k_people(self):
        keypoints = np.full((1, 17, 3), [80.0, 160.0, 0.9], dtype=np.float32)
        result = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=np.array([[40.0, 20.0, 180.0, 360.0]])),
            keypoints=SimpleNamespace(data=keypoints),
        )

        class Model:
            def __init__(self):
                self.input_shape = None

            def predict(self, image, **kwargs):
                self.input_shape = image.shape[:2]
                return [result]

        model = Model()
        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
        points = vision._pose_on_crop(model, frame, [1200, 500, 1300, 800])

        self.assertIsNotNone(points)
        self.assertEqual(len(points), 17)
        self.assertGreaterEqual(model.input_shape[0], vision.POSE_CROP_TARGET_H)


if __name__ == "__main__":
    unittest.main()
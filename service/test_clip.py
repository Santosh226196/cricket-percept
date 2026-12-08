import os
import unittest

from clip import analyse_clip, read_clip
from yolo import _candidate

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, 'sample.mp4')


class ClipEngineTest(unittest.TestCase):
    def test_reads_every_frame_with_times(self):
        clip = read_clip(SAMPLE)
        self.assertIsNotNone(clip)
        self.assertGreater(len(clip['grays']), 20)
        self.assertEqual(clip['grays'][0].shape[1], 640)
        self.assertTrue(all(b > a for a, b in zip(clip['times'], clip['times'][1:])))

    def test_returns_pixel_track_in_clip_pixels(self):
        res = analyse_clip(SAMPLE)
        self.assertTrue(res['ok'], res.get('reason'))
        self.assertGreaterEqual(len(res['points']), 5)
        p = res['points'][0]
        self.assertEqual(set(p), {'t', 'u', 'v', 'd'})
        self.assertTrue(0 <= p['u'] <= res['width'])
        self.assertIn(res['detector'], ('motion', 'yolo', 'yolo-onnx'))

    def test_bad_file_is_rejected_cleanly(self):
        res = analyse_clip(os.path.join(HERE, 'does-not-exist.mp4'))
        self.assertFalse(res['ok'])

    def test_yolo_box_diameter_ignores_motion_blur(self):
        streak = _candidate(0, 0, 40, 10, 0.9)       # blurred ball: long box
        self.assertEqual(streak['d'], 10.0)


if __name__ == '__main__':
    unittest.main()


class WarningTests(unittest.TestCase):
    def test_assumptions_are_reported(self):
        from clip import _warnings, _player_warnings
        clip = {'fpsAssumed': True, 'timesRebuilt': True, 'truncated': True, 'width': 200}
        ids = {w['id'] for w in _warnings(clip, 'ball model found no ball track')}
        self.assertEqual(ids, {'server-fps', 'server-times', 'server-truncated', 'server-res', 'server-model'})
        self.assertEqual(_warnings({'width': 1280}, None), [])
        self.assertEqual(_player_warnings({'error': 'boom'})[0]['id'], 'server-players')
        self.assertEqual(_player_warnings(None), [])

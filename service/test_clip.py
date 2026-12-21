import os
import unittest
from unittest.mock import patch

import numpy as np

from clip import _blob_pass, _range_decision, _sampled_model_frames, analyse_clip, read_clip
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

    def test_reads_only_the_requested_time_window(self):
        clip = read_clip(SAMPLE, start_seconds=0.25, max_seconds=0.5)
        self.assertIsNotNone(clip)
        self.assertGreaterEqual(clip['times'][0], 0.25)
        self.assertLessEqual(clip['times'][-1], 0.75)

    def test_ball_model_runs_at_a_bounded_rate_and_keeps_source_frame_indices(self):
        class Detector:
            def __init__(self):
                self.calls = 0

            def detect(self, frame):
                self.calls += 1
                return [{'u': float(frame[0, 0, 0]), 'v': 0.0, 'd': 2.0}]

        detector = Detector()
        colors = [np.full((2, 2, 3), i, dtype=np.uint8) for i in range(30)]
        times = [i / 30 for i in range(30)]
        frames, max_gap = _sampled_model_frames(colors, times, detector, target_fps=10)

        self.assertEqual(detector.calls, 10)
        self.assertEqual(len(frames), len(colors))
        self.assertTrue(all(frames[i] for i in range(0, 30, 3)))
        self.assertTrue(all(not frames[i] for i in range(30) if i % 3))
        self.assertEqual(max_gap, 6)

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


class RangeDecisionTests(unittest.TestCase):
    def test_one_track_in_a_slightly_long_clip_is_one_delivery(self):
        # 4.3 s clip, one short coherent flight, as seen on IMG_3395/3383.
        pts = [{'t': t / 60.0} for t in range(44)]
        effective_long, windows, isolated = _range_decision(4.3, pts, [], 0.0, 4.3, 4.2, 4)
        self.assertFalse(effective_long)
        self.assertTrue(isolated)
        self.assertEqual(len(windows), 1)

    def test_several_deliveries_in_a_long_clip_stay_ambiguous(self):
        pts = [{'t': 0.1 + i / 60.0} for i in range(30)]
        alts = [[{'t': 3.0 + i / 60.0} for i in range(30)]]
        effective_long, windows, isolated = _range_decision(12.0, pts, alts, 0.0, 12.0, 4.2, 4)
        self.assertTrue(effective_long)
        self.assertFalse(isolated)
        self.assertGreaterEqual(len(windows), 2)

    def test_short_range_never_produces_candidates(self):
        pts = [{'t': 0.01 * i} for i in range(30)]
        effective_long, windows, isolated = _range_decision(2.0, pts, [], 0.0, 2.0, 4.2, 4)
        self.assertFalse(effective_long)
        self.assertFalse(isolated)
        self.assertEqual(windows, [])


class WarningTests(unittest.TestCase):
    def test_assumptions_are_reported(self):
        from clip import _warnings, _player_warnings
        clip = {'fpsAssumed': True, 'timesRebuilt': True, 'truncated': True, 'width': 200}
        ids = {w['id'] for w in _warnings(clip, 'ball model found no ball track')}
        self.assertEqual(ids, {'server-fps', 'server-times', 'server-truncated', 'server-res', 'server-model'})
        self.assertEqual(_warnings({'width': 1280}, None), [])
        self.assertEqual(_player_warnings({'error': 'boom'})[0]['id'], 'server-players')
        self.assertEqual(_player_warnings(None), [])


class BlobPassTests(unittest.TestCase):
    def test_short_colour_track_does_not_hide_better_motion_track(self):
        frames = [np.zeros((32, 32), dtype=np.uint8) for _ in range(8)]
        colors = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in frames]
        times = [i / 30 for i in range(len(frames))]
        colour_track = [{'t': times[1], 'u': 5, 'v': 5, 'd': 2}]
        motion_track = [{'t': times[1], 'u': 8, 'v': 8, 'd': 4}]
        ranked = [[(1.0, colour_track, 0)], [(2.0, motion_track, 0)]]

        with patch('clip.colour_candidates', return_value=[]), \
             patch('clip.candidates', return_value=[]), \
             patch('clip.suppress_flicker', side_effect=lambda candidates, *args, **kwargs: candidates), \
             patch('clip.scored_tracks', side_effect=ranked):
            tracks, detector, _ = _blob_pass(
                {'colors': colors}, frames, times, 32, [{'i0': 0, 'i1': len(frames)}],
            )

        self.assertEqual(detector, 'motion')
        self.assertEqual(tracks[0][1], motion_track)


if __name__ == '__main__':
    unittest.main()

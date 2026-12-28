"""Pure metric tests: python3 -m unittest discover -s service -p 'test_*.py'"""
import unittest

from call import build_call
from metrics import SHOT_FAMILIES, pace, shot_from_track


def track(pts, coverage=0.9):
    return {'pts': pts, 'coverage': coverage}


class PaceTest(unittest.TestCase):
    def test_short_clip_does_not_become_300_kmh(self):
        pts = [{'u': 180, 'v': 90 + k * 21.1, 't': k / 30, 'd': 6} for k in range(25)]
        p = pace(track(pts), width=360, height=640)
        self.assertIsNotNone(p)
        self.assertIn('frame-projected', p['method'])
        self.assertGreater(p['kmh'], 30)
        self.assertLess(p['kmh'], 120)          # old code: 20.12 / 0.8 * 3.6 = 90 (lucky), short clips were far worse

    def test_tiny_slice_is_capped_by_projection(self):
        pts = [{'u': 180, 'v': 120 + k * 20, 't': k / 30, 'd': 6} for k in range(6)]  # 0.17 s
        p = pace(track(pts), width=360, height=640)
        self.assertLess(p['kmh'], 150)
        self.assertEqual(p['points'], 6)

    def test_full_mode_available(self):
        pts = [{'u': 180, 'v': 90 + k * 21.1, 't': k / 30, 'd': 6} for k in range(25)]
        p = pace(track(pts), mode='full')
        self.assertEqual(p['method'], 'full-pitch-vertical')


class ShotTest(unittest.TestCase):
    def test_no_bat_contact_is_a_dot(self):
        pts = [{'u': 100 + k * 4, 'v': 100 + k * 12, 't': k / 30, 'd': 6} for k in range(12)]
        s = shot_from_track(track(pts), width=360, height=640)
        self.assertEqual(s['runs'], 0)

    def test_post_contact_reach_produces_runs(self):
        pts = [{'u': 100 + k * 5, 'v': 100 + k * 12, 't': k / 30, 'd': 6} for k in range(10)]
        pts += [{'u': 150 + k * 22, 'v': 220 - k * 20, 't': (10 + k) / 30, 'd': 6} for k in range(10)]
        s = shot_from_track(track(pts), width=360, height=640, pace_kmh=130)
        self.assertIsNotNone(s)
        self.assertEqual(s['method'], '2d-heuristic')
        self.assertIn(s['runs'], (2, 4, 6))
        self.assertNotEqual(s['runs'], 1)
        self.assertIn(s['shotType'], SHOT_FAMILIES)
        self.assertEqual(s['shotTypeBasis'], '2d-track-heuristic')


class CallTest(unittest.TestCase):
    def test_zero_runs_is_announced_as_dot_ball(self):
        self.assertIn('Dot ball', build_call({'shot': {'runs': 0}, 'pace_kmh': 132}))

    def test_boundary_is_announced(self):
        self.assertIn('Six', build_call({'shot': {'runs': 6, 'direction': 'off side'}}))


if __name__ == '__main__':
    unittest.main()

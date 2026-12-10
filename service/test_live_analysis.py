"""Live analysis should expose the same useful evidence as clip analysis."""
import unittest
from unittest.mock import patch

import numpy as np

import live_analysis as live


class LiveAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.grays = [np.zeros((360, 640), dtype=np.uint8) for _ in range(12)]
        self.colors = [np.zeros((360, 640, 3), dtype=np.uint8) for _ in range(12)]
        self.times = [i / 30 for i in range(12)]
        self.track = {
            'pts': [{'t': t, 'u': 100 + i * 4, 'v': 80 + i * 8, 'd': 6}
                    for i, t in enumerate(self.times)],
            'coverage': 0.9,
            'detector': 'motion',
        }

    def test_returns_contact_bat_motion_shot_and_wicket_evidence(self):
        pace = {'kmh': 120.0, 'trusted': True}
        shot = {'runs': 4, 'direction': 'off side'}
        players = {
            'contact': {'t': 0.2, 'u': 120, 'v': 160},
            'ballReachedBatter': True,
            'swing': [{'t': 0.1}, {'t': 0.2}],
        }
        wicket = {'kind': 'bowled', 't': 0.3, 'confidence': 0.8}
        motion = {'moving': False}
        with patch.object(live, 'analyze', return_value=self.track), \
             patch.object(live, 'pace', return_value=pace) as measure_pace, \
             patch.object(live, 'shot_from_track', return_value=shot) as measure_shot, \
             patch.object(live, 'analyse_players', return_value=players), \
             patch.object(live, 'detect_wicket', return_value=wicket), \
             patch.object(live, 'camera_motion', return_value=motion):
            result = live.analyse_live_frames(self.grays, self.times, self.colors)

        self.assertIs(result['track'], self.track)
        self.assertIs(result['players'], players)
        self.assertIs(result['wicket'], wicket)
        self.assertIs(result['shot'], shot)
        self.assertIs(result['cameraMotion'], motion)
        measure_pace.assert_called_once_with(self.track, width=640, height=360)
        measure_shot.assert_called_once_with(self.track, width=640, height=360, pace_kmh=120.0)

    def test_wicket_is_preserved_when_ball_track_is_missing(self):
        wicket = {'kind': 'bowled', 't': 0.3, 'confidence': 0.8}
        with patch.object(live, 'analyze', return_value=None), \
             patch.object(live, 'detect_wicket', return_value=wicket):
            result = live.analyse_live_frames(self.grays, self.times, self.colors)

        self.assertIsNone(result['track'])
        self.assertIs(result['wicket'], wicket)
        self.assertIsNone(result['players'])

    def test_camera_motion_downgrades_pace_confidence(self):
        pace = {'kmh': 120.0, 'trusted': True}
        with patch.object(live, 'analyze', return_value=self.track), \
             patch.object(live, 'pace', return_value=pace), \
             patch.object(live, 'shot_from_track', return_value=None), \
             patch.object(live, 'analyse_players', return_value=None), \
             patch.object(live, 'detect_wicket', return_value=None), \
             patch.object(live, 'camera_motion', return_value={'moving': True}):
            result = live.analyse_live_frames(self.grays, self.times, self.colors)

        self.assertFalse(result['pace']['trusted'])
        self.assertTrue(pace['trusted'])                 # input remains unchanged

    def test_short_capture_without_a_track_or_wicket_is_empty(self):
        with patch.object(live, 'analyze', return_value=None), \
             patch.object(live, 'detect_wicket', return_value=None):
            result = live.analyse_live_frames(self.grays, self.times, self.colors)

        self.assertIsNone(result)


if __name__ == '__main__':
    unittest.main()
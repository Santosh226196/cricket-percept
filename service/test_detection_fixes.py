"""Regression tests for the detection fixes of 2026-12-15.

Each test exercises a path that was silently broken before:
- the colour+motion ball finder raised KeyError on every clip (undefined colours)
  and was swallowed, so only motion blobs were ever used;
- live camera frames used a separate, weaker tracker;
- live pace was presented as a measured km/h with no calibration.
"""
import os
import unittest

import cv2
import numpy as np

import detect
from clip import _blob_pass, live_ball_track
from metrics import pace

HERE = os.path.dirname(os.path.abspath(__file__))


def _ball_clip(colour_bgr, n=24, w=320, h=240):
    """A ball of the given colour crossing a textured, still background."""
    rng = np.random.default_rng(3)
    bg = np.clip(np.full((h, w, 3), (60, 120, 60), np.int16) + rng.integers(-12, 12, (h, w, 1)), 0, 255).astype(np.uint8)
    colors, grays, times = [], [], []
    for i in range(n):
        f = bg.copy()
        cv2.circle(f, (20 + i * 11, 40 + i * 6), 4, colour_bgr, -1)
        colors.append(f)
        grays.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        times.append(i / 30)
    return colors, grays, times


class ColourPassTests(unittest.TestCase):
    def test_every_default_colour_is_defined(self):
        for kind in detect.DEFAULT_KINDS:
            self.assertIn(kind, detect.BALL_COLOURS)

    def test_unknown_colour_names_do_not_crash(self):
        colors, grays, _ = _ball_clip((0, 0, 220))
        out = detect.colour_candidates(grays[0], colors[1], grays[1], grays[2], kinds=('red', 'nope'))
        self.assertIsInstance(out, list)

    def test_env_selects_colours(self):
        old = os.environ.get('BALL_COLOURS')
        try:
            os.environ['BALL_COLOURS'] = 'pink, red ,bogus'
            self.assertEqual(detect.colour_kinds(), ('pink', 'red'))
            os.environ['BALL_COLOURS'] = 'bogus'
            self.assertEqual(detect.colour_kinds(), detect.DEFAULT_KINDS)
        finally:
            if old is None:
                os.environ.pop('BALL_COLOURS', None)
            else:
                os.environ['BALL_COLOURS'] = old

    def test_red_ball_is_found_by_the_colour_pass(self):
        colors, grays, times = _ball_clip((20, 20, 210))   # BGR red
        scored, used, _ = _blob_pass({'colors': colors}, grays, times, 320,
                                     [{'i0': 0, 'i1': len(grays)}])
        self.assertTrue(scored, 'no track found')
        self.assertTrue(used.startswith('colour'), used)
        self.assertGreaterEqual(len(scored[0][1]), 15)


class LiveTrackTests(unittest.TestCase):
    def test_live_frames_use_the_clip_engine(self):
        colors, grays, times = _ball_clip((40, 230, 230))  # BGR yellow-ish tennis ball
        best = live_ball_track(grays, times, 320, colors=colors, detector=None)
        self.assertIsNotNone(best)
        self.assertGreaterEqual(len(best['pts']), 15)
        self.assertIn(best['detector'], ('colour', 'motion'))

    def test_live_sample_video_is_tracked(self):
        cap = cv2.VideoCapture(os.path.join(HERE, 'sample.mp4'))
        colors, grays, times, k = [], [], [], 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        while True:
            ok, f = cap.read()
            if not ok:
                break
            f = cv2.resize(f, (640, int(f.shape[0] * 640 / f.shape[1])))
            colors.append(f); grays.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)); times.append(k / fps); k += 1
        cap.release()
        best = live_ball_track(grays, times, 640, colors=colors, detector=None)
        self.assertIsNotNone(best)
        self.assertGreaterEqual(len(best['pts']), 5)

    def test_nothing_moving_gives_no_track(self):
        f = np.full((240, 320, 3), 90, np.uint8)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        self.assertIsNone(live_ball_track([g] * 12, [i / 30 for i in range(12)], 320, colors=[f] * 12))


class PaceLabelTests(unittest.TestCase):
    def test_uncalibrated_pace_is_marked_as_estimate(self):
        track = {'pts': [{'t': i / 60, 'u': 300, 'v': 100 + i * 20} for i in range(10)], 'coverage': 1.0}
        p = pace(track, width=640, height=360)
        self.assertEqual(p['status'], 'estimated')
        self.assertFalse(p['calibrated'])
        self.assertIn('20.12', p['assumption'])


if __name__ == '__main__':
    unittest.main()


class FlickerBatterTests(unittest.TestCase):
    def test_one_frame_person_is_not_the_batter(self):
        """IMG_3205: a bicycle seen as a 'person' in 1 of 47 frames, near where
        the hit ball left the frame, was chosen over the batter seen in all 47."""
        from players import _pick_batter
        batter = [1055, 1188, 1333, 1871, 0.83]
        flicker = [7, 1367, 165, 1683, 0.28]
        people = [(i / 60, [batter] + ([flicker] if i == 40 else [])) for i in range(47)]
        # the shot: from the bat to the left edge, ending at the flicker
        ball = [{'t': 1.0 + i / 60, 'u': 874 - 62 * i, 'v': 1470 - 1 * i} for i in range(15)]
        box, dbg = _pick_batter(people, ball, None, list(range(47)), 2160, 3840, camera_end='bowler')
        self.assertEqual([round(v) for v in box[:4]], batter[:4], dbg['chosen']['reason'])
        self.assertTrue(any('flicker' in c['reason'] for c in dbg['rejected']))

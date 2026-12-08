"""Camera cuts, moving camera and lit-stumps wicket on synthetic frames."""
import unittest

import cv2
import numpy as np

import broadcast_video as bv

GRASS = (40, 150, 70)      # BGR
PITCH = (150, 190, 215)
LIT = (0, 120, 255)


def pitch_frame(lit=False, w=320, h=480):
    f = np.full((h, w, 3), GRASS, np.uint8)
    # textured grass so feature tracking has something to hold on to
    rng = np.random.default_rng(1)
    f = np.clip(f.astype(int) + rng.integers(-25, 25, (h, w, 1)), 0, 255).astype(np.uint8)
    poly = np.array([[130, 150], [190, 150], [260, 470], [60, 470]], np.int32)   # narrow far end
    cv2.fillPoly(f, [poly], PITCH)
    if lit:
        cv2.rectangle(f, (155, 125), (165, 148), LIT, -1)                        # stumps light up
    return f


def planks_frame(lit=False):
    f = np.full((480, 320, 3), (60, 140, 190), np.uint8)                          # wood everywhere
    cv2.fillPoly(f, [np.array([[130, 150], [190, 150], [260, 470], [60, 470]], np.int32)], PITCH)
    if lit:
        cv2.circle(f, (160, 135), 8, LIT, -1)
    return f


class ScenesTests(unittest.TestCase):
    def test_cut_found_and_flash_frames_merged(self):
        a, b = pitch_frame(), np.full((480, 320, 3), (200, 40, 40), np.uint8)
        frames = [a] * 10 + [b] * 10
        cuts = bv.scene_cuts(frames)
        self.assertEqual(cuts, [10])
        sc = bv.scenes(len(frames), cuts, [i / 30 for i in range(len(frames))])
        self.assertEqual([(s['i0'], s['i1']) for s in sc], [(0, 10), (10, 20)])
        self.assertEqual(bv.scene_cuts([a] * 12), [])


class MotionTests(unittest.TestCase):
    def test_still_camera_is_not_moving(self):
        g = cv2.cvtColor(pitch_frame(), cv2.COLOR_BGR2GRAY)
        self.assertFalse(bv.camera_motion([g] * 15, 0, 15)['moving'])

    def test_zoom_is_moving(self):
        g = cv2.cvtColor(pitch_frame(), cv2.COLOR_BGR2GRAY)
        frames = []
        for k in range(15):
            m = cv2.getRotationMatrix2D((160, 240), 0, 1 + 0.02 * k)
            frames.append(cv2.warpAffine(g, m, (320, 480)))
        out = bv.camera_motion(frames, 0, 15)
        self.assertTrue(out['moving'])
        self.assertGreater(out['zoomPct'], 10)


class WicketTests(unittest.TestCase):
    def test_pitch_view_needs_grass(self):
        self.assertIsNotNone(bv.pitch_view(cv2.cvtColor(pitch_frame(), cv2.COLOR_BGR2HSV)))
        self.assertIsNone(bv.pitch_view(cv2.cvtColor(planks_frame(), cv2.COLOR_BGR2HSV)))

    def test_lit_stumps_is_bowled(self):
        frames = [pitch_frame()] * 12 + [pitch_frame(lit=True)] * 6
        w = bv.detect_wicket(frames, [i / 30 for i in range(len(frames))])
        self.assertIsNotNone(w)
        self.assertEqual(w['kind'], 'bowled')
        self.assertAlmostEqual(w['t'], 12 / 30, places=3)

    def test_no_wicket_without_lights_or_for_one_frame(self):
        t = [i / 30 for i in range(20)]
        self.assertIsNone(bv.detect_wicket([pitch_frame()] * 20, t))
        one = [pitch_frame()] * 12 + [pitch_frame(lit=True)] + [pitch_frame()] * 7
        self.assertIsNone(bv.detect_wicket(one, t))

    def test_no_wicket_off_the_pitch(self):
        frames = [planks_frame()] * 12 + [planks_frame(lit=True)] * 6
        self.assertIsNone(bv.detect_wicket(frames, [i / 30 for i in range(len(frames))]))

    def test_lit_already_before_cut_is_not_new(self):
        frames = [pitch_frame(lit=True)] * 18
        self.assertIsNone(bv.detect_wicket(frames, [i / 30 for i in range(18)]))


if __name__ == '__main__':
    unittest.main()

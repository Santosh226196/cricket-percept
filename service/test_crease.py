"""Adaptive crease detection on drawn scenes where the truth is known."""
import math
import unittest

import cv2
import numpy as np

import crease as C

W, H, F = 1080, 1920, 1500.0
CAM = {'f': F, 'cx': W / 2, 'cy': H / 2, 'height': 1.6, 'tilt': math.radians(-2.0), 'across': 0.0, 'slant': 0.0, 'anchor': 14.0}
FAR, NEAR = 14.0, 2.6


def scene(paint=1.0, stumps=(0, 1, 2), near=True, seam=False, down=(), seed=0):
    """A pitch seen from behind the bowler. paint: share of the far popping crease that is painted and visible."""
    rng = np.random.default_rng(seed)
    im = np.empty((H, W, 3), np.uint8)
    im[:] = (60, 110, 80)
    horizon = int(C._row(CAM, 60))
    im[:horizon] = (40, 60, 45)
    im = np.clip(im.astype(np.int16) + rng.normal(0, 4, im.shape), 0, 255).astype(np.uint8)

    def strip(dist, half, share, colour, thick=0.05):
        x1 = -half + 2 * half * share
        quad = [C.to_pixel(CAM, dist - thick / 2, -half), C.to_pixel(CAM, dist - thick / 2, x1),
                C.to_pixel(CAM, dist + thick / 2, x1), C.to_pixel(CAM, dist + thick / 2, -half)]
        cv2.fillConvexPoly(im, np.round(np.array(quad) * 16).astype(np.int32), colour, cv2.LINE_AA, 4)

    if paint:
        strip(FAR - 1.22, 1.83, paint, (235, 240, 240), 0.09)
        strip(NEAR + 1.22, 1.83, paint, (235, 240, 240))
    if seam:
        strip(FAR - 1.22, 3, 1.0, (35, 70, 50), 0.09)
        strip(NEAR + 1.3, 3, 1.0, (35, 70, 50))
    for dist, which in ((FAR, stumps), (NEAR, (0, 1, 2) if near else ())):
        for i in which:
            x = (i - 1) * C.SPACING
            u0, v0 = C.to_pixel(CAM, dist, x)
            u1, v1 = C.to_pixel(CAM, dist, x, C.STUMP_H)
            if dist == FAR and i in down:
                u1, v1 = u0 + 30, v0 - 6
            t = F * C.STUMP_D / dist
            n = np.array([v0 - v1, u1 - u0], float)
            n *= t / 2 / np.linalg.norm(n)
            quad = np.array([[u0 - n[0], v0 - n[1]], [u1 - n[0], v1 - n[1]], [u1 + n[0], v1 + n[1]], [u0 + n[0], v0 + n[1]]])
            cv2.fillConvexPoly(im, np.round(quad * 16).astype(np.int32), (90, 160, 215), cv2.LINE_AA, 4)
    return im


def read(im, batter=True):
    u, foot = C.to_pixel(CAM, FAR - 1, 0.45)
    tall = F * C.PERSON_H / (FAR - 1)
    box = [u - tall * 0.2, foot - tall, u + tall * 0.2, foot] if batter else None
    y = int(0.55 * H)
    return C.read_creases([im], (0, 0), [im[y:]], (0, y), 1.0, (W, H), F, box)[0]


class Creases(unittest.TestCase):
    def test_painted_line_is_detected_where_it_is(self):
        r = read(scene())
        for end, want in (('striker', FAR - 1.22), ('bowler', NEAR + 1.22)):
            self.assertEqual(r[end]['status'], 'detected', r[end])
            self.assertGreaterEqual(r[end]['confidence'], 0.85)
            self.assertAlmostEqual(r[end]['distM'], want, delta=0.03 * want + 0.05)

    def test_partly_hidden_line_is_reconstructed(self):
        r = read(scene(paint=0.4))
        self.assertEqual(r['bowler']['status'], 'reconstructed', r['bowler'])
        self.assertLess(r['bowler']['confidence'], read(scene())['bowler']['confidence'])
        (u0, _), (u1, _) = r['bowler']['line']
        self.assertGreater(u1 - u0, F * 3.5 / (NEAR + 1.4))                   # drawn over its whole length

    def test_no_line_is_estimated_from_the_stumps(self):
        r = read(scene(paint=0))
        for end, want in (('striker', FAR - 1.22), ('bowler', NEAR + 1.22)):
            self.assertEqual(r[end]['status'], 'estimated', r[end])
            self.assertLess(r[end]['confidence'], 0.86)
            self.assertAlmostEqual(r[end]['distM'], want, delta=0.05 * want + 0.05)

    def test_dark_seam_is_not_a_crease(self):
        r = read(scene(paint=0, seam=True))
        self.assertEqual((r['striker']['status'], r['bowler']['status']), ('estimated', 'estimated'))

    def test_nothing_to_go_by_is_unavailable(self):
        r = read(scene(paint=0, stumps=(), near=False), batter=False)
        self.assertEqual((r['striker']['status'], r['bowler']['status']), ('unavailable', 'unavailable'))
        self.assertIsNone(r['camera'])
        self.assertIsNone(r['striker']['line'])

    def test_hidden_stumps_fall_back_to_the_batter_with_low_confidence(self):
        r = read(scene(paint=0, stumps=(), near=False))
        self.assertEqual(r['striker']['status'], 'estimated')
        self.assertLessEqual(r['striker']['confidence'], 0.4)
        self.assertIsNone(r['wickets']['striker'])

    def test_small_stumps_say_they_are_rougher(self):
        """65 px stumps, as in 1080p phone video: a pixel or two at each end is already 4 %."""
        dist, off = 16.4, []
        for shift in (0.0, 0.25, 0.5, 0.75):
            im = np.full((300, 400, 3), (40, 60, 45), np.uint8)
            tall, foot = F * C.STUMP_H / dist, 220
            for i in (-1, 0, 1):
                x, half = 200 + shift + i * F * C.SPACING / dist, F * C.STUMP_D / dist / 2
                quad = np.array([[x - half, foot - tall], [x + half, foot - tall], [x + half, foot], [x - half, foot]])
                cv2.fillConvexPoly(im, np.round(quad * 16).astype(np.int32), (90, 160, 215), cv2.LINE_AA, 4)
            im = cv2.GaussianBlur(im, (3, 3), 0)
            got = C.find_wicket([im], (0, 0, 400, 300), np.geomspace(0.8, 1.25, 7) * tall)
            self.assertIsNotNone(got)
            off.append(abs(got['tall'] / tall - 1))
            self.assertGreaterEqual(got['error'], 0.035)
        self.assertLess(max(off), 0.05, off)

    def test_two_wickets_fix_the_camera(self):
        cam = read(scene(paint=0))['camera']
        self.assertAlmostEqual(cam['height'], 1.6, delta=0.12)
        self.assertAlmostEqual(cam['tiltDeg'], -2.0, delta=0.6)
        self.assertAlmostEqual(cam['pitchM'], FAR - NEAR, delta=0.6)


class Stumps(unittest.TestCase):
    def check(self, down, people=None):
        w = read(scene(paint=0))['wickets']['striker']
        w = {**w, 'tall': w['foot'] - w['top']}
        frames = [(0.1 * i, scene(paint=0, seed=i, down=down if i > 5 else ())) for i in range(10)]
        return C.stumps_disturbed(frames, w, 0.45, people or {})

    def test_knocked_over_stump_is_seen(self):
        r = self.check((1,))
        self.assertEqual((r['status'], r['down']), ('broken', [1]))

    def test_standing_stumps_stay_standing(self):
        self.assertEqual(self.check(())['status'], 'standing')

    def test_a_person_in_front_proves_nothing(self):
        u, v = C.to_pixel(CAM, FAR, 0)
        body = {0.1 * i: [(u - 80, v - 200, u + 80, v + 10)] for i in range(10)}
        self.assertEqual(self.check((1,), body)['status'], 'hidden')


class WhichWicket(unittest.TestCase):
    """Trousers, a shoe and a net pole also make upright bars."""

    def crops(self, n, legs=None, wicket=True):
        out = []
        for k in range(n):
            im = scene(seed=k, stumps=(0, 1, 2) if wicket else ())
            if legs:
                x = legs(k)
                cv2.rectangle(im, (x, 1095), (x + 6, 1185), (235, 235, 235), -1)
                cv2.rectangle(im, (x + 14, 1095), (x + 20, 1185), (40, 35, 35), -1)
            out.append(im)
        tall = float(C._row(CAM, FAR) - C._row(CAM, FAR, C.STUMP_H))
        return out, (300, 1040, 800, 1230), np.linspace(0.8, 1.25, 10) * tall

    def test_the_wicket_stays_the_trousers_move(self):
        found = C.agreed_wicket(*self.crops(9, legs=lambda k: 640 + 9 * k))
        self.assertIsNotNone(found)
        self.assertAlmostEqual(found['x'][1], C.to_pixel(CAM, FAR, 0)[0], delta=4)

    def test_two_stumps_do_not_tell_which_one_is_hidden(self):
        pair = [scene(seed=k, stumps=(0, 1)) for k in range(9)]
        self.assertIsNone(C.agreed_wicket(pair, *self.crops(1)[1:]))

    def test_no_wicket_in_the_picture_gives_none(self):
        self.assertIsNone(C.agreed_wicket(*self.crops(9, wicket=False)))

    def test_moving_legs_alone_are_no_wicket(self):
        self.assertIsNone(C.agreed_wicket(*self.crops(9, legs=lambda k: 500 + 17 * k, wicket=False)))

    def test_bars_of_different_colours_are_not_one_wicket(self):
        lab = np.full((60, 80, 3), 120.0, np.float32)
        lab[:, 20:25] = (220, 128, 128)
        lab[:, 50:55] = (40, 128, 128)
        xs, strong = [22, 37, 52], [True, False, True]
        self.assertFalse(C._one_wood([lab], xs, strong, 5, 0, 60))
        lab[:, 50:55] = (215, 128, 128)
        self.assertTrue(C._one_wood([lab], xs, strong, 5, 0, 60))


class FrontFoot(unittest.TestCase):
    def feet(self, dist):
        def ankle(d, x):
            u, v = C.to_pixel(CAM, d, x, C.ANKLE_H)
            return (u, v, 0.9)
        return [(1.0 + 0.02 * i, [ankle(dist, 0.3), ankle(dist - 1.3, 0.2)]) for i in range(-4, 4)]

    def test_heel_behind_over_and_too_close(self):
        line = NEAR + 1.22
        self.assertEqual(C.front_foot(self.feet(line - 0.5), CAM, line, 1.0)['status'], 'legal')
        self.assertEqual(C.front_foot(self.feet(line + 0.6), CAM, line, 1.0)['status'], 'over')
        self.assertEqual(C.front_foot(self.feet(line + 0.06), CAM, line, 1.0)['status'], 'close')

    def test_no_feet_no_verdict(self):
        self.assertEqual(C.front_foot([], CAM, 3.8, 1.0)['status'], 'unavailable')


if __name__ == '__main__':
    unittest.main()

"""Ball path by colour, bounce / bat / miss reading, and batter vs wicketkeeper.

Synthetic flights use a simple camera behind the bowler; the numbers follow what
real front-camera clips show (ball 12-15 px wide at the batter in 4K).
"""
import os
import tempfile
import unittest

import cv2
import numpy as np

import ball_colour
import clip
from ball_colour import BALL_M, ColourSeeker, _soft_width, ball_paths, bowled_until, read_delivery
from players import _cluster_people, _passed_batter, _pick_batter, pitched_behind

W, H, F = 640, 1138, 1000.0       # working frame and focal length in its pixels
CAM_H, CAM_Z = 1.5, 24.0          # camera height, distance to the stumps


def pixel(x, y, z, t, i):
    zc = CAM_Z - z
    return {'t': t, 'i': i, 'u': W / 2 + F * x / zc, 'v': 560 + F * (CAM_H - y) / zc, 'd': F * BALL_M / zc}


def flight(shot=None, fps=60, after=0.4, noise=0.0, seed=1):
    """Release at 18 m, bounce at 5 m, reach the bat at 1 m. shot=(vx, vy, vz) or None for a miss."""
    rng = np.random.default_rng(seed)
    pts, i, vz = [], 0, 20.0
    tb, tc = 13 / vz, 17 / vz
    vy0 = (0 - 2.1 + 4.9 * tb * tb) / tb
    t = 0.0
    while t <= tc + after:
        if t < tb:
            p = (0.0, 2.1 + vy0 * t - 4.9 * t * t, 18 - vz * t)
        elif t < tc or shot is None:
            s = t - tb
            p = (0.0, max(0.03, 4.2 * s - 4.9 * s * s), 5 - vz * s)
        else:
            s, s0 = t - tc, tc - tb
            y0 = 4.2 * s0 - 4.9 * s0 * s0
            p = (shot[0] * s, y0 + shot[1] * s - 4.9 * s * s, 1 + shot[2] * s)
        q = pixel(*p, t, i)
        q['d'] *= 1 + noise * rng.standard_normal()
        q['u'] += 0.1 * rng.standard_normal()
        q['v'] += 0.1 * rng.standard_normal()
        pts.append(q)
        i += 1
        t = i / fps
    return pts, tb, tc


def full_toss(shot=None, fps=60, lands=-6.0, after=0.3):
    """No bounce before the batter (box 1 m in front of the stumps). A miss comes down at z = lands."""
    pts, i, vz, t = [], 0, 20.0, 0.0
    tc, tb = 17 / vz, (18 - lands) / vz
    vy0 = (0 - 2.1 + 4.9 * tb * tb) / tb
    hit = lambda s: 2.1 + vy0 * s - 4.9 * s * s  # noqa: E731
    while t <= (tc + after if shot else tb + 0.15):
        if shot and t > tc:
            s = t - tc
            p = (shot[0] * s, hit(tc) + shot[1] * s - 4.9 * s * s, 1 + shot[2] * s)
        elif t <= tb:
            p = (0.0, hit(t), 18 - vz * t)
        else:
            s = t - tb
            p = (0.0, max(0.03, 3.5 * s - 4.9 * s * s), lands - vz * 0.8 * s)
        pts.append(pixel(*p, t, i))
        i += 1
        t = i / fps
    feet, head = pixel(0.4, 0, 1, 0, 0), pixel(0.4, 1.6, 1, 0, 0)
    return pts, tb, tc, [feet['u'] - 14, head['v'], feet['u'] + 14, feet['v']]


class FullToss(unittest.TestCase):
    def test_hit_on_the_full(self):
        pts, _, tc, _ = full_toss((-15, 3, 10))
        r = read_delivery(pts, W)
        self.assertIsNone(r['bounceT'])
        self.assertAlmostEqual(r['contact']['t'], tc, delta=0.035)

    def test_missed_and_down_behind_the_stumps(self):
        pts, tb, _, batter = full_toss()
        r = read_delivery(pts, W)
        self.assertIsNone(r['contact'])
        self.assertAlmostEqual(r['bounceT'], tb, delta=0.035)
        self.assertTrue(pitched_behind(r, r['pts'], batter))

    def test_missed_and_gone_before_it_came_down(self):
        pts, tb, _, batter = full_toss(lands=-11.0)
        way = [p for p in pts if p['t'] < tb - 0.1]
        r = read_delivery(way, W)
        self.assertIsNone(r['bounceT'])
        self.assertIsNotNone(bowled_until(way, W, falls=False))
        self.assertTrue(_passed_batter(r['pts'], batter))

    def test_a_ball_that_pitched_in_front_did_pitch(self):
        batter = full_toss()[3]
        pts, _, _ = flight(None, after=0.1)
        self.assertFalse(pitched_behind(read_delivery(pts, W), pts, batter))
        # A yorker at his feet is not a full toss either.
        pts, _, _, _ = full_toss(lands=1.0)
        self.assertFalse(pitched_behind(read_delivery(pts, W), pts, batter))


class DeliveryReading(unittest.TestCase):
    def check_hit(self, shot):
        pts, tb, tc = flight(shot, noise=0.06)
        r = read_delivery(pts, W)
        self.assertAlmostEqual(r['bounceT'], tb, delta=0.035)
        self.assertIsNotNone(r['contact'])
        self.assertAlmostEqual(r['contact']['t'], tc, delta=0.035)

    def test_square_shot(self):
        self.check_hit((-18, 2, 2))

    def test_straight_lofted_shot(self):
        self.check_hit((0.5, 9, 20))

    def test_shot_hit_into_the_ground(self):
        self.check_hit((6, -6, 6))

    def test_miss_is_not_a_hit(self):
        for seed in range(6):
            pts, tb, _ = flight(None, after=0.1, noise=0.08, seed=seed)
            r = read_delivery(pts, W)
            self.assertIsNone(r['contact'])
            self.assertAlmostEqual(r['bounceT'], tb, delta=0.035)

    def test_half_volley_hit_back_along_its_own_line(self):
        """No visible kink: only the ball growing again shows it was hit."""
        pts, tb, _ = flight(None, after=0.0)
        hit = tb + 0.08
        out = [p for p in pts if p['t'] <= hit]
        z0, y0 = 5 - 20 * (hit - tb), 0.33
        for k in range(1, 30):
            s = k / 60
            q = pixel(0.3 * s, y0 + 6 * s - 4.9 * s * s, z0 + 16 * s, out[-1]['t'] + 1 / 60, out[-1]['i'] + 1)
            out.append(q)
        r = read_delivery(out, W)
        self.assertIsNotNone(r['contact'])
        self.assertAlmostEqual(r['contact']['t'], hit, delta=0.05)

    def test_contact_is_placed_between_frames(self):
        pts, _, tc = flight((-18, 2, 2), fps=59.3)
        self.assertAlmostEqual(read_delivery(pts, W)['contact']['t'], tc, delta=0.009)

    def test_arm_swing_before_release_is_cut(self):
        pts, tb, tc = flight((-18, 2, 2))
        lead = 18
        swing = []
        for k in range(lead):                      # large ball in a hand swinging down and up
            a = np.pi * k / lead
            swing.append({'t': k / 60, 'i': k, 'u': 90 - 60 * np.sin(a) + 230 * k / lead,
                          'v': 520 + 520 * np.sin(a), 'd': 26.0})
        moved = [{**p, 't': p['t'] + lead / 60, 'i': p['i'] + lead} for p in pts]
        r = read_delivery(swing + moved, W)
        self.assertAlmostEqual(r['contact']['t'], tc + lead / 60, delta=0.035)
        self.assertGreater(r['pts'][0]['t'], 0.15)


    def test_half_hidden_ball_in_the_arm_swing_is_not_the_bounce(self):
        """A real path (frame, u, v, width): the hand hides part of the ball at its lowest point."""
        path = [{'t': i / 60, 'i': i, 'u': u, 'v': v, 'd': d} for i, u, v, d in [
            (0, 94, 666, 26.0), (1, 94, 701, 24.2), (2, 93, 739, 20.8), (3, 93, 781, 20.1), (4, 94, 827, 23.6),
            (5, 94, 876, 14.9), (6, 91, 927, 12.4), (7, 87, 978, 11.0), (8, 80, 1025, 10.3),
            (9, 74, 1066, 11.6), (10, 67, 1100, 12.5), (11, 59, 1120, 19.6), (12, 50, 1124, 23.1),
            (13, 39, 1119, 34.5), (15, 42, 1037, 39.9), (16, 52, 974, 29.2), (17, 68, 903, 37.9),
            (18, 89, 827, 34.2), (19, 115, 750, 30.4), (20, 146, 677, 31.1), (21, 177, 615, 26.0),
            (22, 204, 571, 21.2), (23, 227, 549, 17.6), (24, 239, 546, 19.7), (25, 244, 552, 18.6),
            (26, 250, 557, 16.7), (27, 256, 562, 15.4), (28, 260, 566, 13.7), (29, 264, 570, 13.5),
            (30, 267, 575, 12.2), (31, 270, 579, 12.2), (32, 272, 583, 11.3), (33, 274, 587, 9.8),
            (34, 276, 591, 10.3), (35, 277, 596, 9.6), (36, 279, 601, 9.9), (37, 280, 605, 9.3),
            (38, 281, 609, 8.2), (39, 282, 613, 8.6), (40, 283, 618, 8.2), (41, 284, 622, 7.6),
            (42, 285, 626, 7.7), (43, 285, 631, 7.8), (44, 286, 635, 8.4), (45, 286, 640, 7.9),
            (46, 287, 644, 7.5), (47, 287, 649, 7.0), (48, 288, 653, 7.3), (49, 288, 658, 7.4),
            (50, 288, 662, 7.1), (51, 288, 667, 6.8), (52, 289, 671, 6.8), (53, 289, 676, 6.2),
            (54, 289, 680, 6.3), (55, 290, 685, 5.8), (56, 290, 690, 5.7), (57, 290, 694, 5.6),
            (58, 290, 698, 5.2), (59, 290, 703, 5.4), (60, 290, 708, 5.1), (61, 289, 713, 4.9),
            (62, 289, 717, 4.5), (63, 289, 722, 4.0), (64, 289, 726, 4.0), (65, 289, 731, 3.7),
            (66, 289, 736, 3.7), (67, 289, 738, 3.7), (68, 289, 732, 3.6), (69, 289, 727, 3.6),
            (70, 290, 721, 3.7), (71, 290, 716, 3.6), (72, 290, 711, 4.2), (73, 290, 705, 4.5),
            (74, 287, 702, 4.1), (76, 273, 687, 4.6), (77, 265, 680, 4.5), (78, 257, 673, 4.8),
            (79, 249, 666, 4.9), (80, 240, 658, 5.0)
        ]]
        r = read_delivery(path, W)
        self.assertAlmostEqual(r['bounceT'], 1.117, delta=0.035)
        self.assertAlmostEqual(r['contact']['t'], 1.234, delta=0.035)

    def test_a_wobble_before_the_bat_is_not_the_contact(self):
        pts, tb, tc = flight((-14, 3, 4))
        for p in pts:                                   # the tracked spot slides 5 px across, then the bat hits
            if tb + 0.04 < p['t'] < tc + 1e-6:
                p['u'] += 60 * max(0.0, p['t'] - (tc - 0.1))
            elif p['t'] >= tc:
                p['u'] += 6
        r = read_delivery(pts, W)
        self.assertAlmostEqual(r['contact']['t'], tc, delta=0.035)


class PathBuilding(unittest.TestCase):
    def test_pieces_join_and_noise_is_left_out(self):
        pts, _, tc = flight((-14, 3, 4))
        n = len(pts)
        frames = [[] for _ in range(n)]
        for p in pts:
            if abs(p['t'] - tc) > 0.03:             # hidden by the bat for a few frames
                frames[p['i']].append({k: p[k] for k in ('u', 'v', 'd')})
        rng = np.random.default_rng(3)
        for f in frames:                            # flecks on a shirt
            f.append({'u': 500 + 25 * rng.random(), 'v': 900 + 25 * rng.random(), 'd': 1.5})
        paths = ball_paths(frames, [i / 60 for i in range(n)], W)
        self.assertTrue(paths)
        self.assertGreater(len(paths[0]), 0.9 * n - 5)
        self.assertLess(max(p['u'] for p in paths[0]), 480)

    def test_small_ball_is_found_at_its_true_size(self):
        """An 8 px tennis ball crossing a dark hedge, with a soft edge."""
        rng = np.random.default_rng(0)
        hedge = rng.integers(20, 45, (400, 600, 3), dtype=np.uint8)
        seeker = ColourSeeker(1.0)
        true = []
        for k in range(24):
            u, v = 60 + 18.3 * k, 200 - 3.7 * k
            big = cv2.resize(hedge, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
            cv2.circle(big, (int(round((u + 0.5) * 4)), int(round((v + 0.5) * 4))), 16, (70, 225, 195), -1)
            seeker.add(cv2.GaussianBlur(cv2.resize(big, (600, 400), interpolation=cv2.INTER_AREA), (3, 3), 0))
            true.append((u, v))
        frames = seeker.finish()
        got = [(min(f, key=lambda b: abs(b['u'] - u)), u, v) for f, (u, v) in zip(frames, true) if f]
        self.assertGreaterEqual(len(got), 23)
        self.assertLess(np.median([np.hypot(b['u'] - u, b['v'] - v) for b, u, v in got]), 0.7)
        self.assertAlmostEqual(float(np.median([b['d'] for b, _, _ in got])), 8.0, delta=0.9)


class RedBall(unittest.TestCase):
    def blobs(self, bgr, colour):
        seeker = ColourSeeker(1.0, colour)
        for k in range(20):
            f = np.full((400, 600, 3), (90, 70, 60), np.uint8)
            cv2.circle(f, (60 + 20 * k, 200), 6, bgr, -1)
            seeker.add(f)
        return sum(1 for b in seeker.finish() if b)

    def test_red_and_pink_are_seen_skin_is_not(self):
        self.assertGreaterEqual(self.blobs((30, 25, 170), 'red'), 18)      # new leather ball
        self.assertGreaterEqual(self.blobs((25, 20, 95), 'red'), 18)       # in shade
        self.assertGreaterEqual(self.blobs((150, 70, 240), 'red'), 18)     # pink ball
        self.assertEqual(self.blobs((130, 165, 215), 'red'), 0)            # skin
        self.assertEqual(self.blobs((90, 120, 165), 'red'), 0)             # darker skin
        self.assertEqual(self.blobs((30, 25, 170), 'yellow'), 0)

    def test_red_is_only_tried_when_there_is_no_yellow_ball(self):
        asked = []

        class Frames:
            def seek_colour(self, colour='yellow'):
                asked.append(colour)
                return pick[colour]
        pts, tb, tc = flight((-14, 3, 4))
        times = [i / 60 for i in range(len(pts))]
        ball = [[] for _ in pts]
        for p in pts:
            ball[p['i']].append({k: p[k] for k in ('u', 'v', 'd')})
        none = [[] for _ in pts]
        pick = {'yellow': ball, 'red': none}
        self.assertIsNotNone(clip._colour_delivery(Frames(), times, W)[0])
        self.assertEqual(asked, ['yellow'])
        pick = {'yellow': none, 'red': ball}
        read, _ = clip._colour_delivery(Frames(), times, W)
        self.assertAlmostEqual(read['contact']['t'], tc, delta=0.035)
        # Something red that comes nearer (a hand, a throw back) is not a delivery.
        pick = {'yellow': none, 'red': [[{**b, 'd': 40 - b['d']} for b in f] for f in ball], 'white': none}
        self.assertIsNone(clip._colour_delivery(Frames(), times, W)[0])


class BatterNotKeeper(unittest.TestCase):
    """Boxes as measured on real clips: the keeper stands behind the batter."""
    BATTER, KEEPER = [292, 628, 346, 732, .8], [250, 627, 310, 712, .9]

    def frames(self, *people, n=20):
        rng = np.random.default_rng(2)
        return [(i / 20, [[c + rng.normal(0, 1.0) for c in b[:4]] + [b[4]] for b in people]) for i in range(n)]

    def pick(self, frames, ball):
        return _pick_batter(frames, ball, None, list(range(len(frames))), W, H, 'bowler')

    def test_overlapping_people_stay_two_tracks(self):
        clusters = _cluster_people(self.frames(self.KEEPER, self.BATTER))
        self.assertEqual(sorted(len(c['det']) for c in clusters), [20, 20])

    def test_ball_ending_at_the_keeper_does_not_make_him_the_batter(self):
        ball = [{'t': i / 20, 'u': 268, 'v': 560 + 5 * i, 'd': 5} for i in range(20)]
        box, debug = self.pick(self.frames(self.KEEPER, self.BATTER), ball)
        self.assertAlmostEqual(box[3], self.BATTER[3], delta=2)
        self.assertTrue(any(c.get('role') == 'keeper' for c in debug['candidates']))

    def test_batter_alone_is_still_the_batter(self):
        ball = [{'t': i / 20, 'u': 300, 'v': 560 + 5 * i, 'd': 5} for i in range(20)]
        box, _ = self.pick(self.frames(self.BATTER), ball)
        self.assertAlmostEqual(box[3], self.BATTER[3], delta=2)

    def test_ball_tracked_past_the_batter_is_a_miss(self):
        far = [{'t': i / 60, 'u': 0, 'v': 0, 'd': d} for i, d in enumerate(np.linspace(6, 2.4, 20))]
        at_bat = [{**p, 'd': max(p['d'], 4.2)} for p in far]
        self.assertTrue(_passed_batter(far, self.BATTER))
        self.assertFalse(_passed_batter(at_bat, self.BATTER))


class BallWidthTest(unittest.TestCase):
    def picture(self, d, streak=0, leaves=False):
        big = np.full((800, 800, 3), (40, 70, 45), np.uint8)
        for k in range(streak + 1):                       # blur: the ball smeared along its travel
            cv2.circle(big, (400 + k * 2, 400 + k * 8), int(d * 4), (60, 230, 215), -1)
        if leaves:
            for x, y in ((290, 360), (300, 470), (520, 330), (530, 450)):
                cv2.circle(big, (x, y), 26, (70, 190, 185), -1)
        f = cv2.resize(big, (100, 100), interpolation=cv2.INTER_AREA)
        c = cv2.inRange(cv2.cvtColor(f, cv2.COLOR_BGR2HSV), (24, 70, 70), (52, 255, 255))
        return f, c, 50 + streak / 8, 50 + streak / 2

    def test_width_is_the_balls_own(self):
        for streak in (0, 8, 14):
            for leaves in (False, True):
                f, c, u, v = self.picture(12, streak, leaves)
                w = _soft_width(f, c, u, v, 12.0)
                self.assertIsNotNone(w, (streak, leaves))
                self.assertAlmostEqual(w, 12, delta=1.3, msg=str((streak, leaves)))


class FindDeliveriesTest(unittest.TestCase):
    """A long recording: each ball bowled is found once; a throw back is not a delivery."""

    def video(self, balls, seconds):
        name = tempfile.mktemp(suffix='.avi')
        out = cv2.VideoWriter(name, cv2.VideoWriter_fourcc(*'MJPG'), 60, (2 * W, 2 * H))
        shift = [[{**p, 't': p['t'] + t0} for p in path] for t0, path in balls]
        for i in range(int(seconds * 60)):
            f = np.full((2 * H, 2 * W, 3), (40, 70, 45), np.uint8)
            for path in shift:
                p = min(path, key=lambda q: abs(q['t'] - i / 60))
                if abs(p['t'] - i / 60) < 0.009:
                    cv2.circle(f, (int(round(p['u'] * 16)), int(round(p['v'] * 16))), int(p['d'] * 8), (60, 230, 215), -1, cv2.LINE_AA, 3)
            out.write(f)
        out.release()
        self.addCleanup(os.unlink, name)
        return name

    def test_two_balls_and_a_throw_back(self):
        ball = flight(shot=(3, 4, 14))[0]
        back = [{**p, 't': ball[-1]['t'] - p['t']} for p in flight()[0]][::-1]
        got = clip.find_deliveries(self.video([(0.5, ball), (2.6, back), (5.0, ball)], 7.0), 0, 7)
        self.assertEqual(len(got), 2, [(d['start'], d['end']) for d in got])
        for d, t0 in zip(got, (0.5, 5.0)):
            self.assertAlmostEqual(d['contactT'], t0 + 0.85, delta=0.06)
            self.assertLess(d['start'], t0 + 0.1)
            self.assertLessEqual(d['end'] - d['start'], 4)

    def test_a_hit_ball_is_followed_while_it_is_in_view(self):
        ball = flight(shot=(0.2, 9, 1), after=1.9)[0]
        got = clip.find_deliveries(self.video([(0.5, ball)], 4.5), 0, 4.5)
        self.assertEqual(len(got), 1)
        self.assertGreater(got[0]['end'] - got[0]['contactT'], 1.7)


class LostAtTheBounce(unittest.TestCase):
    """Real path from a live recording: the ball is lost as it pitches."""

    PATH = [(0.00, 216, 600, 12.8), (0.05, 240, 592, 10.7), (0.10, 258, 592, 10.4), (0.15, 271, 593, 8.4), (0.20, 281, 598, 8.7),
            (0.25, 290, 605, 7.5), (0.30, 297, 613, 6.6), (0.35, 303, 623, 7.2), (0.40, 308, 633, 7.0), (0.45, 312, 644, 5.9),
            (0.50, 316, 656, 5.5), (0.55, 320, 668, 4.7), (0.60, 323, 681, 4.4), (0.65, 324, 694, 4.3), (0.70, 327, 707, 4.1), (0.75, 330, 719, 3.4)]

    def path(self, size=lambda d: d, v=lambda v: v):
        t0 = np.array([p[0] for p in self.PATH])
        ts = np.arange(0, 0.751, 1 / 60)
        u, y, d = (np.interp(ts, t0, [p[i] for p in self.PATH]) for i in (1, 2, 3))
        return [{'t': float(a), 'u': float(b), 'v': float(v(c)), 'd': float(size(e))} for a, b, c, e in zip(ts, u, y, d)]

    def test_it_still_counts_as_a_ball(self):
        self.assertAlmostEqual(ball_colour.bowled_until(self.path(), W), 0.75, delta=0.02)

    def test_other_movements_do_not(self):
        self.assertIsNone(ball_colour.bowled_until(self.path(size=lambda d: 7.0), W), 'same size: carried across')
        self.assertIsNone(ball_colour.bowled_until(self.path(size=lambda d: 17 - d), W), 'growing: thrown back')
        self.assertIsNone(ball_colour.bowled_until(self.path(v=lambda v: 1300 - v), W), 'rising: thrown up')
        self.assertIsNone(ball_colour.bowled_until(self.path()[:22], W), 'too short to tell')


class GreenGround(unittest.TestCase):
    def test_grass_of_the_balls_colour_gives_the_same_blobs_quickly(self):
        import time
        rng = np.random.default_rng(5)
        ground = np.full((1920, 1080, 3), (60, 150, 130), np.uint8) + rng.integers(0, 9, (1920, 1080, 1), np.uint8)
        frames = []
        for i in range(14):
            f = ground.copy()
            cv2.circle(f, (200 + 30 * i, 700 + 12 * i), 9, (60, 255, 220), -1)
            frames.append(f)

        def run(dense):
            old, ball_colour.DENSE = ball_colour.DENSE, dense
            try:
                s, t = ball_colour.ColourSeeker(640 / 1080), time.perf_counter()
                for f in frames:
                    s.add(f)
                return s.finish(), time.perf_counter() - t
            finally:
                ball_colour.DENSE = old
        quick, a = run(0.03)
        slow, b = run(2)
        self.assertEqual(quick, slow)
        self.assertTrue(all(quick))
        self.assertLess(a, b)


if __name__ == '__main__':
    unittest.main()

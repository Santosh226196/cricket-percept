"""Ball path by colour, bounce / bat / miss reading, and batter vs wicketkeeper.

Synthetic flights use a simple camera behind the bowler; the numbers follow what
real front-camera clips show (ball 12-15 px wide at the batter in 4K).
"""
import os
import tempfile
import unittest

import cv2
import numpy as np

import clip
from ball_colour import BALL_M, ColourSeeker, _soft_width, ball_paths, read_delivery
from players import _cluster_people, _passed_batter, _pick_batter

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


if __name__ == '__main__':
    unittest.main()

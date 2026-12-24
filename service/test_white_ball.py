"""A white ball: found by what turns whiter for a moment, read by how it flies."""
import unittest

import cv2
import numpy as np

import broadcast_video as bv
import clip
from ball_colour import ColourSeeker
from white_ball import white_reads

W, FPS = 640, 30
F, H, TILT = 890.0, 1.5, 0.2          # a phone 1.5 m up behind the bowler, looking down a little
BAT, BOUNCE = 9.5, 7.4                # m from the camera


def pixel(x, y, z):
    down, on = (H - y) * np.cos(TILT) - z * np.sin(TILT), (H - y) * np.sin(TILT) + z * np.cos(TILT)
    return 320 + F * x / on, 569 + F * down / on, F * 0.0713 / on


def ball_at(s, off_bat=(-20.0, 1.0, -6.0)):
    """The ball s seconds after release: down to the bounce, up to the bat, away."""
    pace, t_bounce = 12.0, (BOUNCE - 3.6) / 12.0
    if s < t_bounce:
        return -0.7 + 1.6 * s, 1.9 - (1.86 / t_bounce - 4.9 * t_bounce) * s - 4.9 * s * s, 3.6 + pace * s
    q, t_bat = s - t_bounce, (BAT - BOUNCE) / 10.0
    if q < t_bat:
        return -0.7 + 1.6 * s, 0.04 + 3.0 * q - 4.9 * q * q, BOUNCE + 10.0 * q
    r, y = q - t_bat, 0.04 + 3.0 * t_bat - 4.9 * t_bat ** 2
    return -0.7 + 1.6 * (t_bounce + t_bat) + off_bat[0] * r, max(0.04, y + off_bat[1] * r - 4.9 * r * r), BAT + off_bat[2] * r


T_BOUNCE = (BOUNCE - 3.6) / 12.0
T_BAT = T_BOUNCE + (BAT - BOUNCE) / 10.0


def blobs(seconds=2.0, release=0.5, seen_after=0.12, noise=60, back=False):
    """Every frame's white things: the ball, and pads, lines, gloves that flicker or drift."""
    rng = np.random.default_rng(5)
    times, frames = [i / FPS for i in range(int(seconds * FPS))], []
    spots = rng.uniform((60, 300, 2), (600, 1000, 6), (noise, 3))
    for t in times:
        s, row = t - release, []
        if back:
            s = T_BOUNCE - s                                # thrown back: the same path the other way round
        if 0 <= s <= (T_BOUNCE if back else T_BAT + seen_after):
            u, v, d = pixel(*ball_at(s))
            row.append({'u': u + rng.normal(0, .5), 'v': v + rng.normal(0, .5), 'd': d * rng.uniform(.85, 1.15)})
        for u, v, d in spots:
            if rng.random() < 0.6:
                row.append({'u': u + rng.normal(0, 1.5) + 8 * t, 'v': v + rng.normal(0, 1.5), 'd': d * rng.uniform(.7, 1.3)})
        frames.append(row)
    return frames, times


class WhiteReads(unittest.TestCase):
    def test_bounce_and_bat_are_read_among_white_clutter(self):
        frames, times = blobs()
        reads = white_reads(frames, times, W)
        self.assertEqual(len(reads), 1)
        self.assertAlmostEqual(reads[0]['bounceT'], 0.5 + T_BOUNCE, delta=1 / FPS)
        self.assertAlmostEqual(reads[0]['contact']['t'], 0.5 + T_BAT, delta=1 / FPS)

    def test_two_frames_off_the_bat_are_enough_to_see_the_hit(self):
        frames, times = blobs(seen_after=0.07)
        read = white_reads(frames, times, W)[0]
        after = [p for p in read['pts'] if p['t'] > read['contact']['t']]
        self.assertIn(len(after), (2, 3))
        self.assertLess(after[-1]['u'], after[0]['u'] - 40)

    def test_a_ball_nobody_hit_has_no_contact(self):
        frames, times = blobs(seen_after=0.0, noise=0)
        self.assertIsNone(white_reads(frames, times, W)[0]['contact'])

    def test_clutter_or_a_throw_back_is_not_a_delivery(self):
        frames, times = blobs(release=9.0)
        self.assertEqual(white_reads(frames, times, W), [])
        frames, times = blobs(back=True)
        self.assertEqual(white_reads(frames, times, W), [])

    def test_every_ball_of_an_edited_video_is_listed(self):
        frames, times = blobs()
        n = len(frames)
        found = clip.deliveries_in([[dict(b) for b in row] for _ in range(3) for row in frames], [i / FPS for i in range(3 * n)], 1.0, 0.0, 'white')
        self.assertEqual([round(d['contactT'] - 0.5 - T_BAT) for d in found], [0, 2, 4])

    def test_white_is_asked_last_and_cuts_split_the_search(self):
        frames, times = blobs()
        n, none = len(frames), [[] for _ in range(2 * len(frames))]
        asked = []

        class Frames:
            def seek_colour(self, colour='yellow'):
                asked.append(colour)
                return frames * 2 if colour == 'white' else none
        read, tracks = clip._colour_delivery(Frames(), [i / FPS for i in range(2 * n)], W, [{'i0': 0, 'i1': n}, {'i0': n, 'i1': 2 * n}])
        self.assertEqual(asked, ['yellow', 'red', 'white'])
        self.assertEqual((read['colour'], len(tracks)), ('white', 2))
        self.assertEqual({k for _, _, k in tracks}, {0, 1})
        for _, pts, k in tracks:
            self.assertTrue(all(k * n <= p['i'] < (k + 1) * n for p in pts))


class WhiteSeeker(unittest.TestCase):
    def test_the_ball_is_seen_and_what_stays_white_is_not(self):
        scene = np.full((640, 360, 3), (200, 120, 20), np.uint8)       # a blue sheet
        scene[400:] = (120, 160, 185)                                   # a dusty pitch
        cv2.line(scene, (40, 450), (320, 450), (255, 255, 255), 4)      # crease line
        cv2.rectangle(scene, (250, 250), (270, 330), (250, 250, 250), -1)   # pads
        seeker, at = ColourSeeker(1.0, 'white'), []
        for i in range(16):
            f = scene.copy()
            at.append((40 + 12 * i, 200 + 14 * i))
            cv2.circle(f, at[-1], 5, (240, 250, 250), -1, cv2.LINE_AA)
            seeker.add(f)
        out = seeker.finish()
        seen = [any(abs(b['u'] - u) < 2 and abs(b['v'] - v) < 2 for b in row) for row, (u, v) in zip(out, at)]
        self.assertGreaterEqual(sum(seen), 14)
        self.assertLessEqual(max(len(row) for row in out), 2)


class SamePlaceCut(unittest.TestCase):
    def test_a_second_take_of_the_same_place_is_a_cut(self):
        rng = np.random.default_rng(2)
        wall = cv2.resize(rng.integers(0, 2, (40, 24, 1), np.uint8) * 90 + 90, (360, 600), interpolation=cv2.INTER_NEAREST)
        wall = cv2.merge([wall, wall // 2, wall // 3])
        first, second = wall[:480, :320], wall[70:550, 35:355]
        self.assertEqual(bv.scene_cuts([first] * 10 + [second] * 10), [10])

    def test_a_pan_over_the_same_place_is_not(self):
        rng = np.random.default_rng(2)
        wall = cv2.resize(rng.integers(0, 2, (40, 60, 1), np.uint8) * 90 + 90, (900, 600), interpolation=cv2.INTER_NEAREST)
        wall = cv2.merge([wall, wall // 2, wall // 3])
        self.assertEqual(bv.scene_cuts([wall[:480, 28 * i:28 * i + 320] for i in range(18)]), [])


if __name__ == '__main__':
    unittest.main()

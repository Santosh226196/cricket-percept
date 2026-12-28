import math
import unittest

import cv2
import numpy as np

from bat_track import Moving, follow_bat, reach

M = 100.0                                   # px per metre, so the batter is 170 px tall
T = [i / 60 for i in range(40)]
H = [(300.0, 300.0)] * 40


def box(angle, conf=0.4, reach=0.5, hand=(300.0, 300.0)):
    u, v = hand[0] + math.cos(angle) * reach * M, hand[1] + math.sin(angle) * reach * M
    return [u - 15, v - 15, u + 15, v + 15, conf]


def off(a, b):
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


class FollowBat(unittest.TestCase):
    swing = [-1.2 + 0.1 * i for i in range(40)]

    def test_a_hidden_bat_is_left_out_and_not_made_up(self):
        boxes = [[] if 10 <= i < 16 or i == 25 else [box(a)] for i, a in enumerate(self.swing)]
        out = follow_bat(T, H, boxes, 170)
        self.assertEqual(out[10:16], [None] * 6)
        self.assertEqual([o[1] for o in out[24:27]], ['seen', 'between', 'seen'])        # a single missed frame
        self.assertTrue(all(off(o[0], a) < 0.02 for o, a in zip(out, self.swing) if o))

    def test_the_ball_is_not_the_bat(self):
        ball = [box(a + 1.2, 0.9, 0.6) for a in self.swing]
        at = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in ball]
        out = follow_bat(T, H, [[b, box(a, 0.2)] for b, a in zip(ball, self.swing)], 170, ball=at)
        self.assertLess(max(off(o[0], a) for o, a in zip(out, self.swing)), 0.02)

    def test_one_box_on_its_own_is_dropped(self):
        boxes = [[box(0.5)] if i == 5 else [box(a)] if i > 20 else [] for i, a in enumerate(self.swing)]
        self.assertIsNone(follow_bat(T, H, boxes, 170)[5])

    def test_a_box_where_nothing_moved_is_not_the_bat(self):
        # Pictures at 100 px per metre: the bat is a bright bar, the box beside it holds only background.
        pics, boxes = [], []
        for a in self.swing:
            pic = np.zeros((600, 600, 3), np.uint8)
            for d in range(5, 86):
                u, v = int(300 + math.cos(a) * d), int(300 + math.sin(a) * d)
                pic[v - 5:v + 6, u - 5:u + 6] = 200
            pics.append((pic, 0, 0, 1.0))
            boxes.append([box(a, 0.2), box(a + 2, 0.3)])
        out = follow_bat(T, H, boxes, 170, moving=Moving(pics))
        self.assertLess(max(off(o[0], a) for o, a in zip(out, self.swing) if o), 0.2)
        self.assertGreater(sum(o is not None for o in out), 30)

    def test_stumps_that_never_move_are_not_the_bat(self):
        stumps = box(1.5, 0.9)
        out = follow_bat(T, H, [[stumps, box(a, 0.2)] for a in self.swing], 170)
        seen = [off(o[0], a) for o, a in zip(out, self.swing) if o]            # not where the bat hides them
        self.assertLess(max(seen), 0.02)
        self.assertGreater(len(seen), 30)
        self.assertEqual(follow_bat(T, H, [[stumps]] * 40, 170), [])

    def test_a_weak_box_on_the_trousers_is_dropped(self):
        joints = [None] * 17
        joints[11], joints[13], joints[15] = [300, 300], [300, 350], [300, 400]
        boxes = [[box(math.pi / 2 + 0.03 * math.sin(i), 0.1)] for i in range(40)]
        boxes = [[[b[0][0], b[0][1] + i, b[0][2], b[0][3] + i, 0.1]] for i, b in enumerate(boxes)]
        self.assertEqual(follow_bat(T, H, boxes, 170, joints=[joints] * 40), [])

    def test_impossible_jumps_are_left_out(self):
        boxes = [[box(a + (math.pi if i == 20 else 0), 0.9 if i == 20 else 0.4)] for i, a in enumerate(self.swing)]
        out = follow_bat(T, H, boxes, 170)
        self.assertLess(off(out[20][0], self.swing[20]), 0.05)

    def test_contact_fixes_the_bat_from_hands_to_ball(self):
        c = (T[20], 300 + math.cos(self.swing[20]) * 60, 300 + math.sin(self.swing[20]) * 60)
        out = follow_bat(T, H, [[box(a)] for a in self.swing], 170, contact=c)
        self.assertEqual(out[20][1], 'contact')
        self.assertLess(off(out[20][0], self.swing[20]), 1e-6)

    def test_at_contact_the_line_is_the_bat_not_the_ball_beside_it(self):
        # The ball is met by the edge, 9 degrees off the bat's own line.
        a = self.swing[20]; u, v = 300 + 60 * math.cos(a + 0.16), 300 + 60 * math.sin(a + 0.16)
        shots = []
        for k in self.swing:
            pic = np.zeros((600, 600, 3), np.uint8)
            cv2.line(pic, (300, 300), (int(300 + 85 * math.cos(k)), int(300 + 85 * math.sin(k))), (220, 220, 220), 9)
            shots.append((pic, 0, 0, 1.0))
        out = follow_bat(T, H, [[box(k)] for k in self.swing], 170, contact=(T[20], u, v), moving=Moving(shots))
        self.assertLess(off(out[20][0], a), 0.1)

    def test_too_little_seen_gives_nothing(self):
        self.assertEqual(follow_bat(T, H, [[box(0.1)]] * 3 + [[]] * 37, 170), [])
        self.assertEqual(follow_bat(T[:2], H[:2], [[], []], 170), [])


class Reach(unittest.TestCase):
    def test_reach_runs_from_the_hands_to_the_far_side_of_the_bat(self):
        self.assertAlmostEqual(reach((100, 100), 0.0, [110, 90, 180, 110, 0.8]), 80)
        self.assertIsNone(reach((100, 100), math.pi, [110, 90, 180, 110, 0.8]))


class Stills(unittest.TestCase):
    def test_pictures_show_only_frames_where_the_bat_was_seen(self):
        from players import swing_stills
        rows = [{'t': i / 60, 'u': 300, 'v': 340, 'hands': [300, 300], 'joints': [[280, 200], [280, 420]], 'reach': 0.8,
                 'bat': 'arms' if i < 12 else 'seen'} for i in range(40)]
        shots = [(np.zeros((500, 600, 3), np.uint8), 0, 0, 1.0)] * 40
        got = swing_stills(rows, shots, 20 / 60, 100.0)
        self.assertTrue(all(f['t'] >= 12 / 60 and f['img'].startswith('data:image/jpeg;base64,') for f in got['frames']))
        self.assertLess(got['box'][1], 200)
        self.assertGreater(got['box'][3], 420)
        self.assertIsNone(swing_stills([{**r, 'bat': 'arms'} for r in rows], shots, 20 / 60, 100.0))


if __name__ == '__main__':
    unittest.main()

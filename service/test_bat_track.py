import math
import unittest

from bat_track import _between, follow_bat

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

    def test_follows_the_bat_and_bridges_hidden_frames(self):
        boxes = [[] if 10 <= i < 16 else [box(a)] for i, a in enumerate(self.swing)]
        out = follow_bat(T, H, boxes, 170)
        self.assertTrue(all(off(o[0], a) < 0.02 for o, a in zip(out, self.swing)))
        self.assertEqual([o[1] for o in out[9:17]], ['seen'] + ['between'] * 6 + ['seen'])

    def test_stumps_that_never_move_are_not_the_bat(self):
        stumps = box(1.5, 0.9)
        out = follow_bat(T, H, [[stumps, box(a, 0.2)] for a in self.swing], 170)
        self.assertLess(max(off(o[0], a) for o, a in zip(out, self.swing)), 0.02)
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

    def test_too_little_seen_gives_nothing(self):
        self.assertEqual(follow_bat(T, H, [[box(0.1)]] * 3 + [[]] * 37, 170), [])
        self.assertEqual(follow_bat(T[:2], H[:2], [[], []], 170), [])

    def test_a_wide_gap_is_bridged_through_the_bottom(self):
        self.assertAlmostEqual(_between(-0.1, math.pi + 0.1), math.pi + 0.2, places=6)
        self.assertLess(_between(math.pi - 0.3, -0.5), 0)


class Reach(unittest.TestCase):
    def test_reach_runs_from_the_hands_to_the_far_side_of_the_bat(self):
        from players import bat_reach
        self.assertAlmostEqual(bat_reach((100, 100), 0.0, [[110, 90, 180, 110, 0.8]]), 80)
        self.assertIsNone(bat_reach((100, 100), math.pi, [[110, 90, 180, 110, 0.8]]))


if __name__ == '__main__':
    unittest.main()

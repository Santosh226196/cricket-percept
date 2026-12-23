import os
import unittest

import numpy as np

from clip import analyse_clip
from players import (Stabiliser, analyse_players, batter_track, batting_hand, find_contact, moving_people, peak_motion_time,
                     pick_batter, stabilised_people, swing_track)

HERE = os.path.dirname(os.path.abspath(__file__))


def delivery_then_shot():
    """Ball travels down the frame to the batter at (320, 300), then is hit away to the left."""
    pts = [{'t': i / 60, 'u': 320.0, 'v': 100.0 + i * 10} for i in range(20)]           # to the batter
    pts += [{'t': (20 + i) / 60, 'u': 320.0 - i * 18, 'v': 290.0 - i * 6} for i in range(1, 12)]  # shot
    return pts


class PlayersTest(unittest.TestCase):
    def test_batter_is_the_person_the_ball_reaches(self):
        people = [(0.1, [[280, 220, 360, 380, 1.0], [40, 60, 90, 160, 1.0]]),
                  (0.2, [[282, 222, 362, 382, 1.0]])]
        batter = pick_batter(people, delivery_then_shot())
        self.assertIsNotNone(batter)
        self.assertTrue(270 <= batter[0] <= 290)

    def test_contact_only_inside_the_batter_zone(self):
        pts = delivery_then_shot()
        c = find_contact(pts, [280, 220, 360, 380])
        self.assertTrue(c['reached'])
        self.assertIn('t', c)
        self.assertAlmostEqual(c['t'], 19 / 60, delta=3 / 60)

    def test_turn_away_from_the_batter_is_not_contact(self):
        pts = delivery_then_shot()
        c = find_contact(pts, [560, 20, 620, 120])         # someone far from the ball
        self.assertNotIn('t', c)
        self.assertFalse(c['reached'])

    def test_soft_contact_is_detected_without_a_sharp_turn(self):
        pts = [{'t': i / 60, 'u': 320.0, 'v': 100.0 + i * 10} for i in range(15)]
        pts += [{'t': 15 / 60, 'u': 321.0, 'v': 245.0},
                {'t': 16 / 60, 'u': 320.5, 'v': 247.0},
                {'t': 17 / 60, 'u': 320.0, 'v': 249.0}]
        c = find_contact(pts, [280, 220, 360, 380])
        self.assertTrue(c['reached'])
        self.assertEqual(c['kind'], 'soft')
        self.assertLess(c['speedGain'], 0.85)

    def test_model_free_fallback_finds_an_upright_figure(self):
        bg = np.full((360, 640), 40, np.uint8)
        frame = np.full((360, 640, 3), 40, np.uint8)
        frame[200:330, 300:340] = 220                       # a standing figure
        frame[50:54, 50:150] = 220                          # a thin horizontal line: not a person
        boxes = moving_people(frame, bg)
        self.assertEqual(len(boxes), 1)
        self.assertAlmostEqual(boxes[0][0], 300, delta=6)

    def test_blank_frames_do_not_crash(self):
        frames = [np.zeros((360, 640, 3), np.uint8) for _ in range(10)]
        times = [i / 30 for i in range(10)]
        out = analyse_players(frames, times, [{'t': 0.1, 'u': 10, 'v': 10}, {'t': 0.2, 'u': 20, 'v': 20}])
        self.assertIsNone(out['batter'])
        self.assertFalse(out['ballReachedBatter'])

    def test_higher_resolution_person_boxes_are_used_for_the_batter(self):
        # A far batter can be invisible at the 640 px working width (IMG_3353).
        # analyse_players must use the boxes from the source-resolution pass when
        # one is supplied, in working-frame coordinates.
        frames = [np.zeros((360, 640, 3), np.uint8) for _ in range(12)]
        times = [i / 30 for i in range(12)]
        box = [40, 40, 80, 200, 0.9]
        hires = type('Hires', (), {
            'people': lambda self, indices: {int(i): ([box], 'yolo', []) for i in indices},
        })()
        ball = [{'t': i / 60, 'u': 500, 'v': 40} for i in range(6)]
        ball += [{'t': 0.25 + i / 60, 'u': 60, 'v': 150} for i in range(3)]
        out = analyse_players(frames, times, ball, camera_end='bowler', hires=hires)
        self.assertEqual(out['batter'], box[:4])
        self.assertTrue(out['ballReachedBatter'])

    def test_clip_engine_reports_players(self):
        res = analyse_clip(os.path.join(HERE, 'sample.mp4'))
        self.assertTrue(res['ok'])
        self.assertIn('players', res)

    def test_batter_track_follows_the_batter_not_a_fielder(self):
        people = [(0.0, [[300, 200, 340, 330, 1], [40, 60, 70, 140, 1]]),
                  (0.1, [[310, 200, 350, 330, 1], [42, 60, 72, 140, 1]]),
                  (0.2, [[322, 205, 362, 335, 1]])]
        tr = batter_track(people, [300, 200, 340, 330])
        self.assertEqual(len(tr), 3)
        self.assertEqual([b['box'][0] for b in tr], [300, 310, 322])   # stepping across

    def test_chosen_cluster_is_tracked_instead_of_the_nearest_box(self):
        people = [(0.0, [[300, 200, 340, 330, 1], [40, 60, 70, 140, 1]]),
                  (0.1, [[310, 200, 350, 330, 1], [42, 60, 72, 140, 1]])]
        # Once the selector has chosen a person, follow that exact track.
        tr = batter_track(people, [300, 200, 340, 330], cluster=1)
        self.assertEqual([b['box'][0] for b in tr], [40, 42])

    def test_swing_is_the_moving_bat_near_the_batter(self):
        frames, times = [], []
        for i in range(12):
            f = np.full((360, 640, 3), 40, np.uint8)
            f[200:330, 300:340] = 120                            # still batter
            x = 250 + i * 12                                     # bat sweeping left to right
            f[230:240, x:x + 30] = 250
            frames.append(f)
            times.append(i / 30)
        sw = swing_track(frames, times, [300, 200, 340, 330], 0.2, [], window=0.5)
        self.assertGreaterEqual(len(sw), 5)
        self.assertLess(sw[0]['u'], sw[-1]['u'])                 # follows the swing direction
        self.assertTrue(all(220 <= p['v'] <= 250 for p in sw))


class BattingHandTest(unittest.TestCase):
    BOX = [100, 100, 180, 300]

    def rows(self, way, n=12, spoil=()):
        """A batter in his stance facing `way` (-1: picture left)."""
        out = []
        for i in range(n):
            j = [None] * 17
            at = lambda x, y: [140 + way * x, y]  # noqa: E731
            j[0], j[3], j[4] = at(30, 115), at(20, 113), at(19, 113)
            j[5], j[6], j[11], j[12] = at(18, 145), at(17, 146), at(0, 200), at(1, 200)
            j[13], j[14], j[15], j[16] = at(10, 250), at(11, 250), at(2, 295), at(3, 295)
            hands = at(35, 190)
            if 'face' in spoil:
                j[0] = at(5, 115)
            if 'hands' in spoil:
                hands = at(-25, 190)
            out.append({'t': i / 60, 'hands': hands, 'joints': j})
        return out

    def test_right_and_left_from_the_bowlers_end(self):
        self.assertEqual(batting_hand(self.rows(-1), self.BOX, 1.0)['hand'], 'right')
        self.assertEqual(batting_hand(self.rows(1), self.BOX, 1.0)['hand'], 'left')
        self.assertEqual(batting_hand(self.rows(1), self.BOX, 1.0, 'batter')['hand'], 'right')

    def test_cues_that_disagree_give_no_answer(self):
        self.assertIsNone(batting_hand(self.rows(-1, spoil=('hands',)), self.BOX, 1.0))
        self.assertIsNone(batting_hand([], self.BOX, 1.0))

    def test_only_the_stance_counts_not_the_swing(self):
        self.assertIsNone(batting_hand(self.rows(-1), self.BOX, 0.1))


if __name__ == '__main__':
    unittest.main()


def panning_clip(n=12, pan=3):
    """Textured background panning `pan` px a frame; a figure swinging an arm at (300..340, 200..330)."""
    rng = np.random.default_rng(1)
    world = (rng.random((360, 760)) * 255).astype(np.uint8)
    world = np.dstack([world] * 3)
    import cv2
    world = cv2.GaussianBlur(world, (7, 7), 0)
    frames = []
    for i in range(n):
        f = world[:, i * pan:i * pan + 640].copy()
        f[200:330, 300:340] = 30                                   # body
        y = 200 + (i % 4) * 14                                     # arm moving up and down
        f[y:y + 12, 340:372] = 250
        f[200:330, 300 + (i % 2) * 4:304 + (i % 2) * 4] = 250        # body edge shifting
        frames.append(f)
    return frames


class StabilisedTest(unittest.TestCase):
    def test_camera_pan_is_not_a_person(self):
        frames = panning_clip()
        boxes = stabilised_people(Stabiliser(frames), 8)
        self.assertTrue(boxes, 'the moving figure is found')
        for b in boxes:
            self.assertLess((b[2] - b[0]) * (b[3] - b[1]), 640 * 360 * 0.2)   # never the whole frame
        best = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        self.assertTrue(280 <= (best[0] + best[2]) / 2 <= 380)

    def test_peak_motion_finds_the_swing(self):
        frames = [np.full((360, 640, 3), 60, np.uint8) for _ in range(20)]
        for i in (11, 12, 13):                                     # a big movement at frames 11-13
            frames[i][200:300, 280 + i * 3:360 + i * 3] = 240
        times = [i / 30 for i in range(20)]
        t = peak_motion_time(Stabiliser(frames), times, [300, 200, 340, 330], 0.0, 0.7)
        self.assertAlmostEqual(t, 12 / 30, delta=2 / 30)

"""Ball-model assist and pose-based bat tests (no model weights needed)."""
import unittest

from clip import assist_window, merge_model, steady_sizes
from players import bat_from_hands


class AssistTest(unittest.TestCase):
    def test_model_box_replaces_blob_on_same_ball(self):
        blobs = [{'u': 100, 'v': 100, 'd': 3}, {'u': 300, 'v': 50, 'd': 4}]
        model = [{'u': 102, 'v': 101, 'd': 12, 'source': 'yolo'}]
        out = merge_model(blobs, model)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]['source'], 'yolo')
        self.assertEqual(merge_model(blobs, []), blobs)

    def test_blob_sizes_follow_model_sizes(self):
        tr = [{'t': 0.0, 'd': 20, 'source': 'yolo'}, {'t': 0.1, 'd': 3}, {'t': 0.2, 'd': 16, 'source': 'yolo'},
              {'t': 0.3, 'd': 9}, {'t': 0.4, 'd': 12, 'source': 'yolo'}]
        out = steady_sizes(tr)
        self.assertAlmostEqual(out[1]['d'], 18.0)
        self.assertAlmostEqual(out[3]['d'], 14.0)
        two = tr[:3]                      # fewer than three model points: unchanged
        self.assertEqual(steady_sizes(two), two)

    def test_window_reaches_back_to_the_delivery(self):
        times = [i / 30 for i in range(300)]
        shot = [{'t': 3.0, 'v': 500}, {'t': 3.4, 'v': 560}]
        idx, rows = assist_window([shot], times, 1000)
        self.assertIn(54, idx)           # 1.8 s: the delivery, 1.2 s before the shot
        self.assertNotIn(30, idx)
        self.assertEqual(rows, (200, 860))
        self.assertEqual(assist_window([], times, 1000), (set(), (0, 1000)))


class PoseBatTest(unittest.TestCase):
    batter = [100, 100, 200, 420]        # 320 px tall: 200 px per metre

    def test_bat_box_sets_the_direction(self):
        hands = {'u': 150, 'v': 200, 'du': 0.0, 'dv': 1.0}
        u, v = bat_from_hands(hands, [150, 60, 170, 200], self.batter)   # bat pointing up from the hands
        self.assertLess(v, 200)          # up, not along the forearms
        self.assertAlmostEqual(((u - 150) ** 2 + (v - 200) ** 2) ** 0.5, 0.43 * 200, delta=1)

    def test_forearms_without_a_bat_box(self):
        hands = {'u': 150, 'v': 200, 'du': 1.0, 'dv': 0.0}
        self.assertEqual(bat_from_hands(hands, None, self.batter), (150 + 86.0, 200))
        self.assertIsNone(bat_from_hands({**hands, 'du': 0.0}, None, self.batter))


if __name__ == '__main__':
    unittest.main()

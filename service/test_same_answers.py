"""The quick ways must give the answers of the plain ones."""
import os
import unittest

import cv2
import numpy as np

import bat_track
import clip
import crease
import players
import turbo

SAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sample.mp4')


class Result:
    def __init__(self, mean):
        self.mean = mean


class Model:
    """Stands in for a model: its answer is the picture's mean."""

    def __init__(self):
        self.calls = 0

    def predict(self, picture, verbose=False, **_):
        self.calls += 1
        return [Result(float(picture.mean()))]


class PicturesReadTogether(unittest.TestCase):
    def test_every_picture_gets_its_own_answer_once(self):
        rng, got = np.random.default_rng(0), {}
        pictures = [np.full((60, 40 + 20 * int(rng.integers(3)), 3), i, np.uint8) for i in range(23)]
        reader = turbo.Together(lambda tag, res: got.setdefault(tag, []).append(res.mean), Model())
        for i, p in enumerate(pictures):
            reader.add(i, p)
        self.assertLess(len(got), 23)
        reader.finish()
        reader.finish()
        self.assertEqual(got, {i: [float(i)] for i in range(23)})

    def test_only_pictures_the_model_sees_at_one_size_go_together(self):
        at = lambda h, w: turbo.same_input(np.zeros((h, w, 3), np.uint8))  # noqa: E731
        self.assertEqual(at(712, 712), at(711, 712))
        self.assertNotEqual(at(841, 991), at(712, 712))
        self.assertNotEqual(at(841, 991), at(841, 960))

    @unittest.skipUnless(os.path.exists(players.BAT_MODEL) and turbo.fast_device() == 'mps', 'needs the bat model and the Mac chip')
    def test_the_chip_reads_a_few_as_it_reads_one(self):
        from ultralytics import YOLO
        model, rng = YOLO(players.BAT_MODEL), np.random.default_rng(1)
        pictures = [cv2.GaussianBlur(rng.integers(0, 256, (640, 640, 3), np.uint8), (0, 0), 6 + i) for i in range(3)]
        ask = {'conf': 0.001, 'imgsz': 640}
        many = [r.boxes.data.cpu().numpy() for r in turbo.read_together(model, pictures, **ask)]
        self.assertTrue(turbo.on_chip(model))
        for p, boxes in zip(pictures, many):
            one = turbo.read_together(model, [p], **ask)[0].boxes.data.cpu().numpy()
            self.assertEqual(one.shape, boxes.shape)
            self.assertLess(float(np.abs(one - boxes).max(initial=0)), 0.01)


class CreaseSums(unittest.TestCase):
    def test_percentile_and_median(self):
        rng = np.random.default_rng(0)
        for n in (2, 3, 4, 5, 8, 9, 12, 25):
            real = [rng.uniform(0, 40, (32, 40)).astype(np.float32) for _ in range(n)]
            np.testing.assert_allclose(crease._percentile(real, 0.65), np.percentile(real, 65, axis=0), atol=1e-4)
            whole = [rng.integers(0, 256, (32, 40, 3), np.uint8) for _ in range(n)]
            np.testing.assert_array_equal(crease._median(whole), np.median(whole, axis=0).astype(np.uint8))

    def test_ridge(self):
        lab, w = np.random.default_rng(0).uniform(0, 255, (40, 90, 3)).astype(np.float32), 3
        mean, gap = cv2.blur(lab, (w, 1), borderType=cv2.BORDER_REPLICATE), 5
        a, b = mean - np.roll(mean, gap, axis=1), mean - np.roll(mean, -gap, axis=1)
        want = np.sqrt((np.where(np.sign(a) == np.sign(b), np.minimum(np.abs(a), np.abs(b)), 0) ** 2).sum(axis=2))
        want[:, :gap + w] = want[:, -(gap + w):] = 0
        np.testing.assert_allclose(crease._ridge(lab, w), np.minimum(want, 40), atol=1e-3)
        self.assertEqual(float(crease._ridge(lab[:, :12], w).max()), 0.0)


class StandingThings(unittest.TestCase):
    def test_counts_frames_not_boxes(self):
        times = [i / 10 for i in range(12)]
        hands = [(300.0, 300.0)] * 12
        stump = [100.0, 100.0, 110.0, 180.0, 0.2]
        often = [[stump] for _ in times]
        self.assertEqual(len(bat_track._standing(times, hands, often, 100.0)), 12)
        once = [[stump] * 6 if i in (0, 11) else [] for i in range(12)]
        self.assertEqual(bat_track._standing(times, hands, once, 100.0), [])


class OnePassOverTheVideo(unittest.TestCase):
    def setUp(self):
        self.seen = clip.Seen()
        clip._find_deliveries(SAMPLE, 0.0, 20.0, 'yellow', self.seen)

    def test_the_kept_part_is_the_part_read_again(self):
        for start, end in ((0.0, 0.8), (0.25, 0.75)):
            self.setUp()
            tap = clip.SeekTap()
            want = clip.read_clip(SAMPLE, start_seconds=start, end_seconds=end, max_seconds=end - start, tap=tap)
            got, seen_tap = self.seen.window(SAMPLE, start, end)
            self.assertEqual(got['times'], want['times'])
            for key in ('colors', 'grays'):
                self.assertTrue(all(np.array_equal(a, b) for a, b in zip(got[key], want[key])))
            self.assertEqual({k: v for k, v in got.items() if k not in ('colors', 'grays')}, {k: v for k, v in want.items() if k not in ('colors', 'grays')})
            self.assertEqual(seen_tap.n, tap.n)

    def test_too_long_or_used_is_read_again(self):
        self.assertIsNotNone(self.seen.window(SAMPLE, 0.0, 0.8))
        self.assertIsNone(self.seen.window(SAMPLE, 0.0, 0.8))
        long = clip.Seen()
        long.LIMIT = 5
        for _ in range(9):
            long.add(np.zeros((90, 160, 3), np.uint8))
        self.assertEqual((long.whole, long.small), (False, []))

    def test_going_straight_to_a_frame_reads_the_same_frames(self):
        got = clip.read_clip(SAMPLE, start_seconds=0.0, end_seconds=2.0)
        frames = clip.HiResFrames(SAMPLE, got, None)
        last = frames.n - 1
        want = list(range(max(0, last - 4), last + 1))
        size = (frames.src_w, frames.src_h)
        quick = frames._read(want, lambda f: f.copy(), size=size)
        frames.times = None                                  # nothing to find its place with: reads up to there
        plain = frames._read(want, lambda f: f.copy(), size=size)
        self.assertEqual(sorted(quick), sorted(plain))
        self.assertTrue(all(np.array_equal(quick[i], plain[i]) for i in plain))


if __name__ == '__main__':
    unittest.main()

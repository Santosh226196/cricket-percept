import os
import unittest

from clip import analyse_clip, read_clip
from yolo import _candidate

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, 'sample.mp4')


class ClipEngineTest(unittest.TestCase):
    def test_reads_every_frame_with_times(self):
        clip = read_clip(SAMPLE)
        self.assertIsNotNone(clip)
        self.assertGreater(len(clip['grays']), 20)
        self.assertEqual(clip['grays'][0].shape[1], 640)
        self.assertTrue(all(b > a for a, b in zip(clip['times'], clip['times'][1:])))

    def test_returns_pixel_track_in_clip_pixels(self):
        res = analyse_clip(SAMPLE)
        self.assertTrue(res['ok'], res.get('reason'))
        self.assertGreaterEqual(len(res['points']), 5)
        p = res['points'][0]
        self.assertEqual(set(p), {'t', 'u', 'v', 'd'})
        self.assertTrue(0 <= p['u'] <= res['width'])
        self.assertIn(res['detector'], ('motion', 'yolo', 'yolo-onnx'))

    def test_bad_file_is_rejected_cleanly(self):
        res = analyse_clip(os.path.join(HERE, 'does-not-exist.mp4'))
        self.assertFalse(res['ok'])

    def test_yolo_box_diameter_ignores_motion_blur(self):
        streak = _candidate(0, 0, 40, 10, 0.9)       # blurred ball: long box
        self.assertEqual(streak['d'], 10.0)


if __name__ == '__main__':
    unittest.main()


class WarningTests(unittest.TestCase):
    def test_assumptions_are_reported(self):
        from clip import _warnings, _player_warnings
        clip = {'fpsAssumed': True, 'timesRebuilt': True, 'truncated': True, 'width': 200}
        ids = {w['id'] for w in _warnings(clip, 'ball model found no ball track')}
        self.assertEqual(ids, {'server-fps', 'server-times', 'server-truncated', 'server-res', 'server-model'})
        self.assertEqual(_warnings({'width': 1280}, None), [])
        self.assertEqual(_player_warnings({'error': 'boom'})[0]['id'], 'server-players')
        self.assertEqual(_player_warnings(None), [])


class SmallBallOverPitchTest(unittest.TestCase):
    """A small tennis ball over a beige pitch has almost the pitch's brightness:
    it must still be found from its colour change, through the whole delivery."""

    def test_small_ball_tracked_over_pitch(self):
        import os, tempfile
        import cv2
        import numpy as np
        path = os.path.join(tempfile.mkdtemp(), 'small.mp4')
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (1280, 720))
        rng = np.random.default_rng(1)
        bg = np.full((720, 1280, 3), (60, 130, 60), np.uint8)
        cv2.rectangle(bg, (585, 130), (695, 720), (150, 190, 210), -1)
        for i in range(50):
            f = cv2.add(bg, rng.integers(0, 6, bg.shape, dtype=np.uint8))
            if 10 <= i < 35:
                k = i - 10
                cv2.circle(f, (640 + 2 * k, 200 + 12 * k), 3, (40, 230, 200), -1)
            vw.write(f)
        vw.release()
        r = analyse_clip(path)
        self.assertTrue(r.get('ok'), r.get('reason'))
        frames = {round(p['t'] * 30) for p in r['points']}
        self.assertGreaterEqual(len(frames & set(range(11, 34))), 18)


def _bad_clip(name, W, H, noise, gain, ballc):
    import os, tempfile
    import cv2
    import numpy as np
    path = os.path.join(tempfile.mkdtemp(), name + '.mp4')
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (W, H))
    rng = np.random.default_rng(2)
    bg = np.full((H, W, 3), (60, 130, 60), np.float32)
    cx = W // 2
    cv2.rectangle(bg, (cx - W // 14, int(H * .15)), (cx + W // 14, H), (150, 190, 210), -1)
    for i in range(50):
        f = bg.copy()
        if 10 <= i < 40:
            k = i - 10
            x = cx + (k * W / 640 if k < 20 else 20 * W / 640 + (k - 20) * W / 40)
            y = H * .25 + (k * H / 45 if k < 20 else 20 * H / 45 - (k - 20) * H / 60)
            cv2.circle(f, (int(x), int(y)), max(1, int(3 * W / 640)), ballc, -1)
        f = f * gain + rng.normal(0, noise, f.shape)
        vw.write(np.clip(f, 0, 255).astype(np.uint8))
    vw.release()
    return path


class BadQualityVideoTest(unittest.TestCase):
    """Grainy and very dark phone videos: the ball is still followed (on a
    cleaned-up copy) and the result says the video was poor."""

    def _ball_frames(self, r):
        pts = list(r.get('points') or []) + [q for a in r.get('alternatives') or [] for q in a]
        return {round(p['t'] * 30) for p in pts} & set(range(10, 40))

    def test_grainy_video(self):
        r = analyse_clip(_bad_clip('grainy', 640, 360, 14, 1.0, (235, 235, 235)))
        self.assertTrue(r.get('ok'), r.get('reason'))
        self.assertGreaterEqual(len(self._ball_frames(r)), 24)
        self.assertIn('server-low-quality', [w['id'] for w in r['warnings']])

    def test_very_dark_video(self):
        r = analyse_clip(_bad_clip('dark', 960, 540, 6, 0.22, (235, 235, 235)))
        self.assertTrue(r.get('ok'), r.get('reason'))
        self.assertGreaterEqual(len(self._ball_frames(r)), 24)
        self.assertIn('dark', next(w['label'] for w in r['warnings'] if w['id'] == 'server-low-quality'))


class GreenBallTest(unittest.TestCase):
    """A green ball shares the grass hue: it is found because it is strongly
    coloured AND moving, through most of its flight (main track + pieces)."""

    def test_green_ball_over_grass_and_pitch(self):
        import os, tempfile
        import cv2
        import numpy as np
        path = os.path.join(tempfile.mkdtemp(), 'green.mp4')
        W, H = 1280, 720
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (W, H))
        rng = np.random.default_rng(3)
        bg = np.full((H, W, 3), (50, 140, 70), np.float32)
        for y in range(0, H, 60):
            bg[y:y + 30] *= 0.9
        cv2.rectangle(bg, (W // 2 - W // 14, int(H * .15)), (W // 2 + W // 14, H), (150, 190, 210), -1)
        for i in range(50):
            f = bg.copy()
            if 10 <= i < 40:
                k = i - 10
                x = W / 2 + (2 * k if k < 20 else 40 + (k - 20) * 32)
                y = H * .25 + (16 * k if k < 20 else 320 - (k - 20) * 12)
                cv2.circle(f, (int(x), int(y)), 8, (60, 170, 50), -1)
            f = f + rng.normal(0, 3, f.shape)
            vw.write(np.clip(f, 0, 255).astype(np.uint8))
        vw.release()
        r = analyse_clip(path)
        self.assertTrue(r.get('ok'), r.get('reason'))
        pts = list(r['points']) + [q for a in r['alternatives'] for q in a]
        frames = {round(p['t'] * 30) for p in pts}
        self.assertGreaterEqual(len(frames & set(range(10, 40))), 24)
        self.assertLessEqual(len(frames - set(range(10, 40))), 2)


class FollowFaintBallTest(unittest.TestCase):
    """A worn tennis ball over dust is barely different from the pitch: the
    whole-frame search loses it, the predicted-window follow must not."""

    def _clip(self, n=60, W=320, H=480, seed=3):
        import numpy as np
        rng = np.random.default_rng(seed)
        base = np.full((H, W, 3), (95, 125, 150), np.uint8)
        colors, path = [], []
        for i in range(n):
            f = base.copy()
            f = np.clip(f.astype(np.int16) + rng.integers(-4, 5, f.shape), 0, 255).astype(np.uint8)
            # Falls toward the bounce at frame 30, then rises at 70% of the speed.
            u = 100 + 1.5 * i
            v = 150 + 8 * i if i <= 30 else 390 - 5.6 * (i - 30)
            f[int(v) - 2:int(v) + 3, int(u) - 2:int(u) + 3] = (75, 105, 140)   # ~20 levels from the dust
            colors.append(f)
            path.append((u, v))
        return {'colors': colors}, [i / 60 for i in range(n)], path

    def test_follows_through_the_bounce(self):
        from clip import extend_track
        clip, times, path = self._clip()
        seed = [{'t': times[i], 'u': path[i][0], 'v': path[i][1], 'd': 4.0} for i in range(10, 18)]
        out, added = extend_track(seed, clip, times)
        self.assertGreater(added, 30)
        after = [p for p in out if p['t'] > times[34]]
        self.assertGreater(len(after), 15, 'lost the ball at the bounce')
        for p in out:
            i = round(p['t'] * 60)
            self.assertLess(abs(p['v'] - path[i][1]), 4)
            self.assertLess(abs(p['u'] - path[i][0]), 4)

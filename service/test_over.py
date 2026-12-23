"""Many balls in one video: found once each, cut out untouched, also while still being filmed."""
import os
import shutil
import subprocess
import tempfile
import time
import unittest

os.environ.setdefault('WARM_UP', '0')

import cv2
import numpy as np
from fastapi.testclient import TestClient

import main
import over
from clip_store import ClipStore

HAVE = os.path.exists(over.FFMPEG)
FPS, W, H = 60, 720, 1280
BALLS = (3.0, 9.0, 15.0)                         # when each ball leaves the bowler
SECONDS = 19


def bowled(t, t0):
    """Ball in the picture t seconds in: away from the camera, down to the bounce, up to the bat, off it."""
    s = t - t0
    if not 0 <= s <= 1.0:
        return None
    if s < 0.42:                                 # to the bounce
        u = s / 0.42
        return 300 + 50 * u, 420 + 330 * u * u, 15 - 8 * u
    if s < 0.55:                                 # up to the bat
        u = (s - 0.42) / 0.13
        return 350 + 8 * u, 750 - 45 * u, 7 - u
    u = (s - 0.55) / 0.45                        # hit away
    return 358 + 260 * u, 705 - 300 * u + 120 * u * u, 6 + 3 * u


def film(path, fragmented=False):
    rng = np.random.default_rng(3)
    ground = np.full((H, W, 3), (70, 105, 95), np.uint8)
    ground = cv2.add(ground, rng.integers(0, 12, (H, W, 1), np.uint8).repeat(3, 2))
    flags = ['-movflags', 'frag_keyframe+empty_moov+default_base_moof'] if fragmented else []
    p = subprocess.Popen([over.FFMPEG, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '16', '-g', '60', '-pix_fmt', 'yuv420p', *flags, path], stdin=subprocess.PIPE)
    for i in range(SECONDS * FPS):
        f = ground
        for t0 in BALLS:
            if (b := bowled(i / FPS, t0)) is not None:
                f = ground.copy()
                cv2.circle(f, (int(b[0] * 16), int(b[1] * 16)), int(b[2] * 16), (60, 255, 220), -1, cv2.LINE_AA, 4)
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError('test video not made')


@unittest.skipUnless(HAVE, 'needs ffmpeg')
class OverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.whole, cls.pieces = os.path.join(cls.dir, 'a.mp4'), os.path.join(cls.dir, 'b.mp4')
        film(cls.whole)
        subprocess.run([over.FFMPEG, '-v', 'error', '-y', '-i', cls.whole, '-c', 'copy', '-movflags',
                        'frag_keyframe+empty_moov+default_base_moof', cls.pieces], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def check_balls(self, store, balls):
        self.assertEqual(len(balls), len(BALLS), balls)
        for b, t0 in zip(balls, BALLS):
            self.assertAlmostEqual(b['at'], t0 + 0.55, delta=0.2)
            path = store.items[b['clip']][0]
            cap = cv2.VideoCapture(path)
            self.assertEqual((cap.get(3), cap.get(4)), (W, H))
            seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
            self.assertLess(b['end'], seconds + 0.05, 'the whole delivery is inside its clip')
            self.assertLess(seconds, 6)
            # The clip really shows this ball: same place at the same moment.
            cap.set(cv2.CAP_PROP_POS_FRAMES, round((t0 + 0.3 - b['offset']) * FPS))
            ok, f = cap.read()
            self.assertTrue(ok)
            x, y, _ = bowled(t0 + 0.3, t0)
            ys, xs = np.nonzero(f[:, :, 1] > 200)
            self.assertLess(abs(np.median(xs) - x) + abs(np.median(ys) - y), 30)

    def test_every_ball_of_a_finished_video(self):
        store = ClipStore()
        path = store.new_path()
        shutil.copy(self.whole, path)
        f = over.BallFinder(store, store.adopt(path)).begin()
        f.thread.join(60)
        s = f.state()
        self.assertTrue(s['done'])
        self.assertIsNone(s['error'])
        self.check_balls(store, s['balls'])
        store.clear()

    def test_live_balls_are_found_before_the_over_ends(self):
        store = ClipStore()
        rec = over.Recording(store)
        f = over.BallFinder(store, rec.id, rec).begin()
        data = open(self.pieces, 'rb').read()
        cut = int(len(data) * 0.75)
        step = max(1, len(data) // 40)
        parts = [data[i:i + step] for i in range(0, len(data), step)]
        held = [i for i in range(len(parts)) if i * step >= cut]
        for i, part in enumerate(parts):
            if i == held[0]:
                end = time.time() + 40
                while not f.state()['balls'] and time.time() < end:
                    time.sleep(0.1)
                early = f.state()
                self.assertTrue(early['live'])
                self.assertGreaterEqual(len(early['balls']), 1, 'found while still filming')
                self.assertFalse(rec.add(i + 1, b'x'), 'a missing piece is refused')
            self.assertTrue(rec.add(i, part))
            self.assertTrue(rec.add(i, b'sent twice'))
        rec.end()
        f.thread.join(60)
        s = f.state()
        self.assertTrue(s['done'] and not s['live'])
        self.check_balls(store, s['balls'])
        with open(store.items[rec.id][0], 'rb') as fh:
            self.assertEqual(fh.read(), data)
        self.assertEqual(store.items[rec.id][1], len(data))
        store.clear()

    def test_a_recording_the_reader_cannot_follow_is_read_at_the_end(self):
        store = ClipStore()
        rec = over.Recording(store)
        f = over.BallFinder(store, rec.id, rec).begin()
        with open(self.whole, 'rb') as fh:              # its index comes last
            rec.add(0, fh.read())
        rec.end()
        f.thread.join(60)
        self.check_balls(store, f.state()['balls'])
        store.clear()

    def test_calls(self):
        c = TestClient(main.app)
        with open(self.whole, 'rb') as fh:
            got = c.post('/clip', content=fh.read(), headers={'content-type': 'video/mp4'}).json()
        self.assertAlmostEqual(got['seconds'], SECONDS, delta=0.1)
        self.assertEqual(c.post('/balls?clip=' + 'a' * 64).status_code, 409)
        self.assertEqual(c.get('/balls/' + 'a' * 64).status_code, 404)
        self.assertTrue(c.post('/balls?clip=' + got['clip']).json()['ok'])
        end = time.time() + 60
        while not (s := c.get('/balls/' + got['clip']).json())['done'] and time.time() < end:
            time.sleep(0.1)
        self.assertEqual(len(s['balls']), len(BALLS))
        part = c.get('/clip/' + s['balls'][0]['clip'], headers={'range': 'bytes=0-99'})
        self.assertEqual((part.status_code, len(part.content)), (206, 100))
        self.assertEqual(c.post('/record?type=text/html').status_code, 415)
        self.assertEqual(c.post('/record/' + 'a' * 64 + '?n=0', content=b'x').status_code, 404)
        rid = c.post('/record?type=video/mp4').json()['clip']
        self.assertEqual(c.post(f'/record/{rid}?n=1', content=b'x').status_code, 409)
        self.assertEqual(c.delete('/balls/' + rid).status_code, 200)

    def test_nothing_is_not_a_ball(self):
        store = ClipStore()
        path = store.new_path()
        with open(path, 'wb') as fh:
            fh.write(b'not a video')
        f = over.BallFinder(store, store.adopt(path)).begin()
        f.thread.join(20)
        self.assertTrue(f.state()['done'])
        self.assertEqual(f.state()['balls'], [])
        store.clear()


if __name__ == '__main__':
    unittest.main()

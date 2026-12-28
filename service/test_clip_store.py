import os
import unittest

os.environ.setdefault('WARM_UP', '0')

import cv2
import numpy as np
from fastapi.testclient import TestClient

import main
import turbo
from clip_store import ClipStore


class StoreTest(unittest.TestCase):
    def test_same_video_is_one_file_and_old_ones_go_first(self):
        s = ClipStore(max_files=2, max_bytes=10)
        a = s.put(b'aaa')
        self.assertEqual(a, s.put(b'aaa'))
        with s.use(a) as path:
            b = s.put(b'bbb')
            c = s.put(b'ccc')
            self.assertTrue(os.path.exists(path), 'a clip being read is never dropped')
        self.assertFalse(s.has(b))
        self.assertTrue(s.has(c))
        folder = s.folder
        s.clear()
        self.assertFalse(os.path.exists(folder))

    def test_videos_of_a_killed_engine_are_cleared(self):
        import subprocess
        import tempfile
        p = subprocess.Popen(['true'])
        p.wait()
        dead = tempfile.mkdtemp(prefix=f'cricket-clips-{p.pid}-')
        alive = tempfile.mkdtemp(prefix=f'cricket-clips-{os.getppid()}-')
        try:
            s = ClipStore()
            s.put(b'x')
            self.assertFalse(os.path.exists(dead))
            self.assertTrue(os.path.exists(alive), 'another running engine keeps its videos')
            s.clear()
        finally:
            os.rmdir(alive)

    def test_work_nobody_waits_for_is_given_up(self):
        import threading
        stop, seen = threading.Event(), []

        def work():
            for i in range(9):
                try:
                    turbo.still_wanted()
                except Exception:                            # as the analysis does around optional steps
                    pass
                seen.append(i)
                if i == 2:
                    stop.set()

        with self.assertRaises(turbo.Stopped):
            turbo.run_until(stop, work)
        self.assertEqual(seen, [0, 1, 2])
        turbo.still_wanted()                                 # a later job in this thread is not stopped

    def test_ids_are_only_ids(self):
        s = ClipStore()
        for bad in ('', None, '../main.py', 'a' * 63, 'g' * 64):
            self.assertFalse(s.has(bad))

    def test_calls_by_id(self):
        c = TestClient(main.app)
        self.assertEqual(c.post('/analyse-clip?clip=' + 'a' * 64).status_code, 409)
        cid = c.post('/clip', content=b'not really a video', headers={'content-type': 'video/mp4'}).json()['clip']
        self.assertEqual(c.get('/clip/' + cid).content, b'not really a video')
        r = c.post('/analyse-clip?clip=' + cid)
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.json()['ok'])
        self.assertEqual(c.post('/clip', content=b'x', headers={'content-type': 'text/html'}).status_code, 415)
        self.assertEqual(c.get('/clip/' + 'b' * 64).status_code, 404)


class TurboTest(unittest.TestCase):
    def test_in_order_and_errors_reach_the_caller(self):
        out = []
        with turbo.InOrder() as w:
            for i in range(50):
                w.add(out.append, i)
        self.assertEqual(out, list(range(50)))
        with self.assertRaises(ZeroDivisionError):
            with turbo.InOrder() as w:
                w.add(lambda: 1 / 0)
        self.assertEqual(turbo.pmap(lambda x: x * 2, range(9)), [x * 2 for x in range(9)])

    def test_marks_wait_for_the_analysis(self):
        with turbo.First():
            t = cv2.getTickCount()
            turbo.give_way(limit=0.2)
            self.assertGreaterEqual((cv2.getTickCount() - t) / cv2.getTickFrequency(), 0.19)
        turbo.give_way(limit=5)

    def test_one_decode_gives_the_ball_search_every_frame(self):
        import tempfile

        import clip
        path = os.path.join(tempfile.mkdtemp(), 'c.mp4')
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (1280, 720))
        for i in range(20):
            f = np.zeros((720, 1280, 3), np.uint8)
            cv2.circle(f, (100 + 20 * i, 300), 9, (60, 255, 220), -1)
            w.write(f)
        w.release()
        tap = clip.SeekTap()
        got = clip.read_clip(path, tap=tap)
        self.assertEqual(tap.n, len(got['colors']))
        fresh = clip.HiResFrames(path, got, None).seek_colour()
        self.assertEqual(clip.HiResFrames(path, got, None, tap=tap).seek_colour(), fresh)


if __name__ == '__main__':
    unittest.main()

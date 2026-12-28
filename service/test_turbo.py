"""Several workers must give the answers one worker gives."""
import os
import threading
import time
import unittest

import numpy as np

import players
import turbo


class Crew(unittest.TestCase):
    def test_answers_come_back_in_order(self):
        def slow_first(i):
            time.sleep(0.02 * (4 - i % 4))
            return i
        self.assertEqual(turbo.crew_map(slow_first, range(12)), list(range(12)))

    def test_work_ends_when_the_browser_has_gone(self):
        stop, done = threading.Event(), []

        def job():
            stop.set()
            turbo.crew(done.append, 1).result()
        with self.assertRaises(turbo.Stopped):
            turbo.run_until(stop, job)
        self.assertEqual(done, [])
        turbo.crew(done.append, 2).result()                  # the worker is free again
        self.assertEqual(done, [2])

    def test_a_stand_in_model_is_used_as_it_is(self):
        model = object()
        self.assertIs(turbo.crew(turbo.own, model).result(), model)

    @unittest.skipUnless(os.path.exists(players.POSE_MODEL), 'pose model not installed')
    def test_two_jobs_with_the_same_file_do_not_share_settings(self):
        from ultralytics import YOLO
        bats, people = YOLO(players.POSE_MODEL), YOLO(players.POSE_MODEL)
        blank = np.zeros((64, 64, 3), np.uint8)

        def both(_):
            a, b = turbo.own(bats), turbo.own(people)
            a.predict(blank, classes=[34], imgsz=64, verbose=False)
            b.predict(blank, imgsz=64, verbose=False)
            return a is not b and a is turbo.own(bats) and b.predictor.args.classes is None
        self.assertEqual(turbo.crew_map(both, range(8)), [True] * 8)


if __name__ == '__main__':
    unittest.main()

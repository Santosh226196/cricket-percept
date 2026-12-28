"""Regression tests for the detection fixes of 2026-12-15.

Each test exercises a path that was silently broken before:
- the colour+motion ball finder raised KeyError on every clip (undefined colours)
  and was swallowed, so only motion blobs were ever used;
- live camera frames used a separate, weaker tracker;
- live pace was presented as a measured km/h with no calibration.
"""
import os
import unittest

import cv2
import numpy as np

import detect
from clip import _blob_pass, live_ball_track
from metrics import pace

HERE = os.path.dirname(os.path.abspath(__file__))


def _ball_clip(colour_bgr, n=24, w=320, h=240):
    """A ball of the given colour crossing a textured, still background."""
    rng = np.random.default_rng(3)
    bg = np.clip(np.full((h, w, 3), (60, 120, 60), np.int16) + rng.integers(-12, 12, (h, w, 1)), 0, 255).astype(np.uint8)
    colors, grays, times = [], [], []
    for i in range(n):
        f = bg.copy()
        cv2.circle(f, (20 + i * 11, 40 + i * 6), 4, colour_bgr, -1)
        colors.append(f)
        grays.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        times.append(i / 30)
    return colors, grays, times


class ColourPassTests(unittest.TestCase):
    def test_every_default_colour_is_defined(self):
        for kind in detect.DEFAULT_KINDS:
            self.assertIn(kind, detect.BALL_COLOURS)

    def test_unknown_colour_names_do_not_crash(self):
        colors, grays, _ = _ball_clip((0, 0, 220))
        out = detect.colour_candidates(grays[0], colors[1], grays[1], grays[2], kinds=('red', 'nope'))
        self.assertIsInstance(out, list)

    def test_env_selects_colours(self):
        old = os.environ.get('BALL_COLOURS')
        try:
            os.environ['BALL_COLOURS'] = 'pink, red ,bogus'
            self.assertEqual(detect.colour_kinds(), ('pink', 'red'))
            os.environ['BALL_COLOURS'] = 'bogus'
            self.assertEqual(detect.colour_kinds(), detect.DEFAULT_KINDS)
        finally:
            if old is None:
                os.environ.pop('BALL_COLOURS', None)
            else:
                os.environ['BALL_COLOURS'] = old

    def test_red_ball_is_found_by_the_colour_pass(self):
        colors, grays, times = _ball_clip((20, 20, 210))   # BGR red
        scored, used, _ = _blob_pass({'colors': colors}, grays, times, 320,
                                     [{'i0': 0, 'i1': len(grays)}])
        self.assertTrue(scored, 'no track found')
        self.assertTrue(used.startswith('colour'), used)
        self.assertGreaterEqual(len(scored[0][1]), 15)


class LiveTrackTests(unittest.TestCase):
    def test_live_frames_use_the_clip_engine(self):
        colors, grays, times = _ball_clip((40, 230, 230))  # BGR yellow-ish tennis ball
        best = live_ball_track(grays, times, 320, colors=colors, detector=None)
        self.assertIsNotNone(best)
        self.assertGreaterEqual(len(best['pts']), 15)
        self.assertIn(best['detector'], ('colour', 'motion'))

    def test_live_sample_video_is_tracked(self):
        cap = cv2.VideoCapture(os.path.join(HERE, 'sample.mp4'))
        colors, grays, times, k = [], [], [], 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        while True:
            ok, f = cap.read()
            if not ok:
                break
            f = cv2.resize(f, (640, int(f.shape[0] * 640 / f.shape[1])))
            colors.append(f); grays.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)); times.append(k / fps); k += 1
        cap.release()
        best = live_ball_track(grays, times, 640, colors=colors, detector=None)
        self.assertIsNotNone(best)
        self.assertGreaterEqual(len(best['pts']), 5)

    def test_nothing_moving_gives_no_track(self):
        f = np.full((240, 320, 3), 90, np.uint8)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        self.assertIsNone(live_ball_track([g] * 12, [i / 30 for i in range(12)], 320, colors=[f] * 12))


class PaceLabelTests(unittest.TestCase):
    def test_uncalibrated_pace_is_marked_as_estimate(self):
        track = {'pts': [{'t': i / 60, 'u': 300, 'v': 100 + i * 20} for i in range(10)], 'coverage': 1.0}
        p = pace(track, width=640, height=360)
        self.assertEqual(p['status'], 'estimated')
        self.assertFalse(p['calibrated'])
        self.assertIn('20.12', p['assumption'])


if __name__ == '__main__':
    unittest.main()


class FlickerBatterTests(unittest.TestCase):
    def test_one_frame_person_is_not_the_batter(self):
        """IMG_3205: a bicycle seen as a 'person' in 1 of 47 frames, near where
        the hit ball left the frame, was chosen over the batter seen in all 47."""
        from players import _pick_batter
        batter = [1055, 1188, 1333, 1871, 0.83]
        flicker = [7, 1367, 165, 1683, 0.28]
        people = [(i / 60, [batter] + ([flicker] if i == 40 else [])) for i in range(47)]
        # the shot: from the bat to the left edge, ending at the flicker
        ball = [{'t': 1.0 + i / 60, 'u': 874 - 62 * i, 'v': 1470 - 1 * i} for i in range(15)]
        box, dbg = _pick_batter(people, ball, None, list(range(47)), 2160, 3840, camera_end='bowler')
        self.assertEqual([round(v) for v in box[:4]], batter[:4], dbg['chosen']['reason'])
        self.assertTrue(any('flicker' in c['reason'] for c in dbg['rejected']))
        self.assertGreaterEqual(dbg['confidence'], 0.55)
        self.assertTrue(dbg['reliable'])


class VisionTimingTests(unittest.TestCase):
    def test_frame_times_are_exact_video_times(self):
        """The overlay maps each sample onto video.currentTime: t must be
        index / fps, in order, inside the requested window."""
        import cv2
        from vision import analyze_video
        cap = cv2.VideoCapture('sample.mp4'); fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
        r = analyze_video('sample.mp4', 0.5, 1.5, max_frames=10)
        ts = [f['t'] for f in r['frames']]
        self.assertEqual(ts, sorted(ts))
        self.assertGreaterEqual(len(ts), 8)
        for t in ts:
            self.assertAlmostEqual(t * fps, round(t * fps), delta=0.05)
            self.assertTrue(0.5 - 1e-6 <= t <= 1.5 + 1 / fps)

    def test_ball_coordinates_survive_the_4k_downscale(self):
        import numpy as np
        from vision import detect_frame

        class Fake:
            available = True
            def __init__(self): self.shape = None
            def detect(self, frame):
                self.shape = frame.shape
                h, w = frame.shape[:2]
                return [{'u': w / 2, 'v': h / 4, 'd': 10, 'conf': 0.9}]

        det = Fake()
        r = detect_frame(np.zeros((3840, 2160, 3), np.uint8), ball_detector=det)
        self.assertLessEqual(max(det.shape[:2]), 1600)
        b = [x for x in r['balls'] if x['source'] == 'ball-model'][0]
        self.assertAlmostEqual(b['u'], 1080, delta=2)
        self.assertAlmostEqual(b['v'], 960, delta=2)
        self.assertAlmostEqual(b['d'], 24, delta=1)


class BehindBowlerTests(unittest.TestCase):
    """IMG_3235: camera low behind the bowler's stumps, batter far away."""

    def _arc(self, source, conf=0.55):
        # 44 frames, 50 px sideways, up 48 px then down 42: the real track's shape.
        pts = []
        for i in range(44):
            s = i / 43
            pts.append({'i': i, 't': 2.1 + i / 60, 'u': 190 - 50 * s, 'v': 478 - 192 * s + 186 * s * s,
                        'source': source, 'conf': conf})
        return pts

    def test_model_confirmed_arc_along_line_of_sight_is_kept(self):
        from track import pick_ball_track
        self.assertIsNotNone(pick_ball_track([self._arc('yolo')], 640))

    def test_same_shape_from_blobs_is_still_rejected(self):
        from track import pick_ball_track
        self.assertIsNone(pick_ball_track([self._arc('colour')], 640))
        self.assertIsNone(pick_ball_track([self._arc('yolo', conf=0.2)], 640))

    def test_bat_box_on_a_foreground_stump_is_dropped(self):
        from vision import _select_bat
        batter = {'role': 'batsman', 'box': [710, 1422, 899, 1852]}
        stump = {'box': [60, 2400, 260, 3300], 'score': 0.4, 'label': 'bat pose-wood'}
        held = {'box': [749, 1416, 908, 1536], 'score': 0.5, 'label': 'bat'}
        frames = [{'people': [batter], 'bats': [stump]}, {'people': [batter], 'bats': [stump, held]}]
        _select_bat(frames, 2160, 3840)
        self.assertEqual(frames[0]['bats'], [])
        self.assertEqual(frames[1]['bats'][0]['box'], held['box'])

    def test_wood_mask_skips_fluorescent_yellow(self):
        from vision import _infer_bat_from_pose
        frame = np.full((200, 320, 3), (55, 145, 65), dtype=np.uint8)
        frame[76:86, 160:220] = (0, 255, 230)  # fluorescent yellow plastic (hue 30, sat 255)
        person = {'box': [100, 50, 150, 110], 'keypoints': [[0, 0, 0] for _ in range(17)]}
        person['keypoints'][7] = [120, 80, 0.9]
        person['keypoints'][9] = [145, 80, 0.9]
        self.assertEqual(_infer_bat_from_pose(frame, person), [])

    def test_near_camera_bowler_is_not_the_batter(self):
        from players import _pick_batter
        far = [710 / 3.375, 1422 / 3.375, 899 / 3.375, 1852 / 3.375, 0.8]
        bowler = [0, 220, 250, 1138, 0.9]   # huge, bottom-anchored, cut by the frame
        people = [(i / 60, [far] + ([bowler] if i < 20 else [])) for i in range(40)]
        box, dbg = _pick_batter(people, [], None, list(range(40)), 640, 1138, camera_end='bowler')
        self.assertEqual([round(v) for v in box[:4]], [round(v) for v in far[:4]], dbg)


class NetRoleTests(unittest.TestCase):
    """cric_analysis1: camera behind the bowler's stumps in an indoor net."""

    @staticmethod
    def _kp(box, swing=0.0):
        x1, y1, x2, y2 = box
        h = y2 - y1
        k = [[(x1 + x2) / 2, y1 + h * 0.5, 0.9] for _ in range(17)]
        k[9] = [x1 + swing * h, y1 + 0.4 * h, 0.9]
        k[10] = [x2 - swing * h, y1 + 0.4 * h, 0.9]
        return k

    def _clip(self, balls=None):
        from vision import _track_people
        frames = []
        for i in range(32):
            # Bowler: runs in from the camera (big, low) and away up the pitch.
            s = 1 - (1 - i / 31) ** 2   # fast run-in, slowing after release
            # (real boxes at 0.33 s and 2.33 s: [78,644,179,1077] -> [93,520,174,766])
            bow = [78 + 15 * s, 644 - 124 * s, 179 - 5 * s, 1077 - 311 * s]
            # Batsman: holds the far crease, swinging his arms.
            bat = [318, 556, 358, 660]
            frames.append({
                't': i / 12,
                'people': [{'box': list(bow), 'keypoints': self._kp(bow, 0.3 * (i % 2))},
                           {'box': list(bat), 'keypoints': self._kp(bat, 0.15 * (i % 2))}],
                # stray "bat" boxes on the runner, as pose-wood gave
                'bats': [{'box': [bow[0], bow[1] + 100, bow[0] + 30, bow[1] + 200]}] if i % 3 == 0 else [],
                'balls': [b for b in (balls or []) if b['fi'] == i],
            })
        return frames, _track_people(frames, 720, 1280)

    def test_runner_is_bowler_and_far_player_is_batsman(self):
        from vision import _assign_roles
        frames, tracks = self._clip()
        roles = _assign_roles(frames, tracks, 720, 1280)
        by_role = {v: k for k, v in roles.items()}
        self.assertIn('batsman', by_role)
        bat_track = next(t for t in tracks if str(t['id']) == by_role['batsman'])
        self.assertLess(bat_track['box'][3] - bat_track['box'][1], 150, 'the far, small player')
        self.assertTrue(next(t for t in tracks if t['ran'])['role'] in (None, 'bowler'))

    def test_three_release_sightings_do_not_name_the_bowler_batsman(self):
        from vision import _assign_roles
        balls = [{'u': 132 + 50 * k, 'v': 527 + 55 * k, 'd': 8, 'fi': 8 + k} for k in range(3)]
        frames, tracks = self._clip(balls)
        roles = _assign_roles(frames, tracks, 720, 1280)
        runner = next(t for t in tracks if t['ran'])
        self.assertNotEqual(roles.get(str(runner['id'])), 'batsman')

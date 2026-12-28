"""Tests for bat-holding scores and the bat-primary role rule."""
import unittest

from config import role_config
import vision


def _empty_keypoints():
    return [[0.0, 0.0, 0.0] for _ in range(17)]


def _batter_person(fi):
    """Small far batsman holding a vertical bat with both hands."""
    kp = _empty_keypoints()
    kp[5] = [1010.0, 2220.0, 0.9]   # left shoulder
    kp[6] = [1100.0, 2220.0, 0.9]   # right shoulder
    kp[7] = [1005.0, 2290.0, 0.9]   # left elbow
    kp[8] = [1105.0, 2290.0, 0.9]   # right elbow
    kp[9] = [1050.0, 2360.0, 0.9]   # left wrist at handle
    kp[10] = [1058.0, 2362.0, 0.9]  # right wrist at handle
    return {
        "box": [970.0, 2100.0, 1120.0, 2470.0],
        "score": 0.8, "keypoints": kp, "source": "pose-roi", "trackId": fi,
    }


def _bowler_person(fi):
    """Large near bowler running in with the bowling arm raised."""
    x = 40.0 + 55.0 * fi
    kp = _empty_keypoints()
    kp[5] = [x + 250.0, 2200.0, 0.9]
    kp[6] = [x + 520.0, 2200.0, 0.9]
    kp[7] = [x + 260.0, 2000.0, 0.9]
    kp[8] = [x + 430.0, 1850.0, 0.9]
    kp[9] = [x + 265.0, 1780.0, 0.9]   # raised wrist above shoulder
    kp[10] = [x + 350.0, 1700.0, 0.9]
    return {
        "box": [x, 1900.0, x + 780.0, 3840.0],
        "score": 0.93, "keypoints": kp, "source": "pose", "trackId": fi,
    }


BAT_BOX = [1040.0, 2348.0, 1066.0, 2500.0]


class HoldingScoreTests(unittest.TestCase):
    def test_wrists_at_handle_score_high(self):
        score, detail = vision._holding_score(_batter_person(0), {"box": BAT_BOX}, 2160, 3840)
        self.assertGreaterEqual(score, 0.8)
        self.assertGreaterEqual(detail["hand"], 0.8)

    def test_box_alone_cannot_pass_hold_threshold(self):
        person = {**_batter_person(0), "keypoints": []}
        score, detail = vision._holding_score(person, {"box": BAT_BOX}, 2160, 3840)
        self.assertLess(score, role_config().hold_threshold)
        self.assertEqual(detail["hand"], 0.0)

    def test_bat_far_from_wrists_scores_lower(self):
        person = _batter_person(0)
        near, _ = vision._holding_score(person, {"box": BAT_BOX}, 2160, 3840)
        far, _ = vision._holding_score(person, {"box": [1500.0, 1000.0, 1520.0, 1120.0]}, 2160, 3840)
        self.assertLess(far, near)
        self.assertLess(far, role_config().hold_threshold)

    def test_naive_overlap_alone_would_have_failed(self):
        # Bowler box overlaps the far bat region in 2D, but no wrist is near it.
        score, _ = vision._holding_score(_bowler_person(0), {"box": BAT_BOX}, 2160, 3840)
        self.assertLess(score, role_config().hold_threshold)


class BatPrimaryRoleTests(unittest.TestCase):
    def _run(self, with_bat=True, bat_frames=None, source="bat-model"):
        frames = []
        for fi in range(8):
            bats = [{"box": list(BAT_BOX), "score": 0.86, "source": source}] if with_bat else []
            if bat_frames is not None and fi not in bat_frames:
                bats = []
            frames.append({
                "t": round(fi / 5.0, 3), "balls": [], "bats": bats,
                "people": [_bowler_person(fi), _batter_person(fi)],
            })
        tracks = vision._track_people(frames, 2160, 3840)
        roles = vision._assign_roles(frames, tracks, 2160, 3840, striker_end="far", debug=True)
        return frames, tracks, roles

    def test_bat_holder_is_batsman_and_bowler_is_other_person(self):
        frames, tracks, roles = self._run(with_bat=True)
        self.assertEqual(sorted(roles.values()), ["batsman", "bowler"])
        far = min(tracks, key=lambda t: t["box"][3] - t["box"][1])
        near = max(tracks, key=lambda t: t["box"][3] - t["box"][1])
        self.assertEqual(roles[str(far["id"])], "batsman")
        self.assertEqual(roles[str(near["id"])], "bowler")
        self.assertTrue(far.get("holdPersist"))
        self.assertEqual(far["roleDebug"]["reason"], "bat-holder")
        self.assertLess(near.get("holdScore", 0.0), role_config().hold_threshold)

    def test_transient_bat_does_not_trigger_bat_primary(self):
        # Bat visible for only 2 frames: below the 5-frame persistence lock.
        frames, tracks, roles = self._run(with_bat=True, bat_frames={5, 6})
        far = min(tracks, key=lambda t: t["box"][3] - t["box"][1])
        self.assertFalse(far.get("holdPersist"))
        if roles:
            # Even if the fallback picks him, the reason must show fallback.
            self.assertNotEqual(far["roleDebug"]["reason"], "bat-holder")
            self.assertIn("fallback", far["roleDebug"]["reason"])

    def test_pose_wood_bat_cannot_lock_bat_primary(self):
        # A geometric guess is only a cue; it must not override the fallback.
        frames, tracks, roles = self._run(with_bat=True, source="pose-wood")
        far = min(tracks, key=lambda t: t["box"][3] - t["box"][1])
        self.assertFalse(far.get("holdLock"))
        self.assertNotEqual(far["roleDebug"]["reason"], "bat-holder")

    def test_no_bat_falls_back_to_striker_end(self):
        frames, tracks, roles = self._run(with_bat=False)
        far = min(tracks, key=lambda t: t["box"][3] - t["box"][1])
        self.assertEqual(roles.get(str(far["id"])), "batsman")
        self.assertIn("no bat-holder; fallback", far["roleDebug"]["reason"])
        self.assertEqual(len(roles), 2)
        self.assertEqual(len(set(roles.keys())), 2)  # one role per person

    def test_one_person_never_holds_both_roles(self):
        frames, tracks, roles = self._run(with_bat=True)
        self.assertEqual(len(roles), len(set(roles.keys())))
        self.assertEqual(len(roles.values()), len(set(roles.values())))


class TreesAndNonStriker(unittest.TestCase):
    def _roles(self, extra, **kw):
        frames = [{"t": round(fi / 5.0, 3), "balls": [], "bats": [], "people": [_bowler_person(fi), _batter_person(fi), *extra(fi)]}
                  for fi in range(8)]
        tracks = vision._track_people(frames, 2160, 3840)
        return tracks, vision._assign_roles(frames, tracks, 2160, 3840, striker_end="far", **kw)

    def test_leaves_above_the_net_are_not_the_batsman(self):
        tree = lambda fi: [{"box": [300.0, 1600.0, 480.0, 1980.0], "score": 0.2, "keypoints": [], "source": "pose", "trackId": 90}]  # noqa: E731
        tracks, roles = self._roles(tree)
        leaves = next(t for t in tracks if t["box"][3] < 2000)
        self.assertNotIn(str(leaves["id"]), roles)
        self.assertEqual(sorted(roles.values()), ["batsman", "bowler"])

    def test_a_person_far_beside_the_ball_did_not_bowl_it(self):
        beside = [(0, {"box": [1700.0, 1900.0, 2100.0, 3000.0]})]
        start = {"fi": 0, "u": 400.0, "v": 1800.0}
        self.assertFalse(vision._could_have_bowled(beside, start, "far", 2160, 3840))
        self.assertTrue(vision._could_have_bowled([(0, {"box": [0.0, 1700.0, 380.0, 3840.0]})], start, "far", 2160, 3840))
        self.assertTrue(vision._could_have_bowled(beside, None, "far", 2160, 3840))


class FakeBoxes:
    def __init__(self, boxes):
        self.xyxy = [b["xyxy"] for b in boxes]
        self.conf = [b["conf"] for b in boxes]
        self.cls = [b["cls"] for b in boxes]


class FakeResult:
    names = {0: "cricket_bat", 1: "stumps"}

    def __init__(self, boxes):
        self.boxes = FakeBoxes(boxes)


class FakeBatModel:
    def __init__(self, boxes, names=None):
        self.boxes = boxes
        self.calls = []
        if names is not None:
            self.names = names

    def predict(self, crop, **kwargs):
        self.calls.append(kwargs)
        return [FakeResult(self.boxes)]


class BatModelCropTests(unittest.TestCase):
    def test_roi_box_is_mapped_back_to_full_frame(self):
        old = vision._bat_model
        self.addCleanup(setattr, vision, "_bat_model", old)
        vision._bat_model = FakeBatModel([{"xyxy": [10, 20, 30, 60], "conf": 0.8, "cls": 0}])
        frame = __import__("numpy").zeros((3840, 2160, 3), dtype="uint8")
        bats = vision._detect_bats_with_model(frame, [], "far", role_config())
        self.assertEqual(len(bats), 1)
        self.assertEqual(bats[0]["source"], "bat-model")
        # Far ROI band starts at 0.28 * 3840 = 1075.
        self.assertEqual(bats[0]["box"], [10.0, 1095.0, 30.0, 1135.0])

    def test_non_bat_class_is_ignored(self):
        old = vision._bat_model
        self.addCleanup(setattr, vision, "_bat_model", old)
        vision._bat_model = FakeBatModel([{"xyxy": [10, 20, 30, 60], "conf": 0.9, "cls": 1}])
        frame = __import__("numpy").zeros((3840, 2160, 3), dtype="uint8")
        bats = vision._detect_bats_with_model(frame, [], "far", role_config())
        self.assertEqual(bats, [])


if __name__ == "__main__":
    unittest.main()

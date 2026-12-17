"""Scene-cut detection, and what depends on getting it right.

Real cricket video is edited: broadcasts cut to replays and alternate angles, and
a highlights package is nothing but cuts. Carrying a track across one attaches a
single identity to two different people, which is not a cosmetic problem —
distance covered gains most of a frame width per boundary, and role assignment
is then decided by averaging over several people's positions.

The hard part is not noticing a cut. It is *not* noticing one when the camera
merely pans, which happens constantly in cricket and looks similar frame to
frame if you compare pixels. These tests pin both directions.
"""

from __future__ import annotations

import numpy as np
import pytest

from cricketvision.config import load_config
from cricketvision.pipeline.cuts import (
    SceneCutDetector,
    TrackIdRemapper,
    build_cut_detector,
)


def scene(hue: int, size=(720, 1280), noise: int = 4, seed: int = 0) -> np.ndarray:
    """A frame of one dominant colour, with a little texture."""
    rng = np.random.default_rng(seed)
    import cv2

    hsv = np.zeros((*size, 3), dtype=np.uint8)
    hsv[..., 0] = hue
    hsv[..., 1] = 180
    hsv[..., 2] = 160
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return np.clip(
        frame.astype(np.int16) + rng.integers(-noise, noise + 1, frame.shape), 0, 255
    ).astype(np.uint8)


def panned(base: np.ndarray, shift: int) -> np.ndarray:
    """The same scene, translated — what a camera pan produces."""
    return np.roll(base, shift, axis=1)


class TestCutDetection:
    def test_a_cut_between_different_scenes_is_found(self) -> None:
        detector = SceneCutDetector(min_gap_frames=0)
        pitch, crowd = scene(hue=60), scene(hue=140, seed=1)

        assert detector.update(pitch, 0) is False  # nothing to compare against
        assert detector.update(pitch, 1) is False
        assert detector.update(crowd, 2) is True
        assert detector.cut_frames == [2]

    def test_a_camera_pan_is_not_a_cut(self) -> None:
        """The reason this compares histograms rather than pixels.

        A pan changes most pixels while leaving the colour distribution intact.
        Comparing pixels would call every pan a cut and reset the tracker
        several times per delivery.
        """
        detector = SceneCutDetector(min_gap_frames=0)
        base = scene(hue=60)
        detector.update(base, 0)
        for index in range(1, 8):
            assert detector.update(panned(base, index * 40), index) is False
        assert detector.cut_frames == []

    def test_a_static_scene_is_not_a_cut(self) -> None:
        detector = SceneCutDetector(min_gap_frames=0)
        base = scene(hue=60)
        for index in range(6):
            detector.update(base, index)
        assert detector.cut_frames == []

    def test_a_dissolve_is_reported_once_not_many_times(self) -> None:
        """Without the guard window, a dissolve resets the tracker repeatedly."""
        detector = SceneCutDetector(min_gap_frames=8)
        a, b = scene(hue=60), scene(hue=140, seed=1)
        detector.update(a, 0)
        # Alternating frames: every one differs sharply from the last.
        for index in range(1, 8):
            detector.update(b if index % 2 else a, index)
        assert len(detector.cut_frames) == 1

    def test_disabled_detects_nothing(self) -> None:
        detector = SceneCutDetector(enabled=False)
        assert detector.update(scene(hue=60), 0) is False
        assert detector.update(scene(hue=140, seed=1), 1) is False
        assert detector.cut_frames == []

    def test_the_summary_reports_what_it_saw(self) -> None:
        detector = SceneCutDetector(min_gap_frames=0)
        detector.update(scene(hue=60), 0)
        detector.update(scene(hue=140, seed=1), 1)
        summary = detector.summary()
        assert summary["n_cuts"] == 1
        assert summary["cut_frames"] == [1]
        assert summary["min_similarity"] is not None
        assert summary["frames_compared"] == 1

    def test_similarity_stats_do_not_grow_with_the_video(self) -> None:
        """A full match is hundreds of thousands of frames; the summary keeps
        aggregates, not one score per frame."""
        detector = SceneCutDetector(min_gap_frames=0)
        base = scene(hue=60)
        for index in range(400):
            detector.update(base, index)
        assert detector.summary()["frames_compared"] == 399
        assert not hasattr(detector, "scores")

    def test_the_approximate_median_is_close_enough(self) -> None:
        detector = SceneCutDetector(min_gap_frames=0)
        base = scene(hue=60)
        for index in range(50):
            detector.update(base, index)
        # A static scene correlates ~1.0 with itself.
        assert detector.summary()["median_similarity"] > 0.9


class TestConfig:
    def test_it_is_on_by_default(self) -> None:
        detector = build_cut_detector(load_config("inference"))
        assert detector.enabled is True
        assert 0.0 < detector.threshold < 1.0
        assert detector.min_gap_frames >= 1


class TestTrackIdRemapper:
    def test_ids_are_stable_within_one_shot(self) -> None:
        remapper = TrackIdRemapper()
        assert remapper.remap(1) == remapper.remap(1)
        assert remapper.remap(1) != remapper.remap(2)

    def test_the_same_raw_id_after_a_cut_is_a_different_track(self) -> None:
        """The bug this prevents.

        The tracker restarts its IDs from 1 after a reset, so without
        renumbering the first player of the new shot silently becomes the first
        player of the old one — and inherits their whole movement history.
        """
        remapper = TrackIdRemapper()
        before = remapper.remap(1)
        remapper.mark_cut()
        after = remapper.remap(1)
        assert before != after

    def test_ids_never_repeat_across_many_shots(self) -> None:
        remapper = TrackIdRemapper()
        seen = set()
        for _ in range(5):
            for raw in (1, 2, 3):
                seen.add(remapper.remap(raw))
            remapper.mark_cut()
        assert len(seen) == 15
        assert remapper.n_shots == 6


class TestBallTrajectoriesSplitAtCuts:
    def _detections(self, frames_and_points):
        from cricketvision.constants import CLASS_TO_ID
        from cricketvision.schema import BBox, Detection

        by_frame: dict[int, list[Detection]] = {}
        for frame, (x, y) in frames_and_points:
            by_frame.setdefault(frame, []).append(
                Detection(
                    frame=frame,
                    class_id=CLASS_TO_ID["ball"],
                    confidence=0.8,
                    bbox=BBox(x1=x - 4, y1=y - 4, x2=x + 4, y2=y + 4),
                )
            )
        return by_frame

    def test_one_continuous_flight_stays_one_trajectory(self) -> None:
        from cricketvision.ball.tracker import track_ball

        flight = [(i, (100.0 + i * 10, 200.0 + i * 5)) for i in range(20)]
        trajectories = track_ball(self._detections(flight), fps=25.0)
        assert len(trajectories) == 1

    def test_a_cut_splits_it_in_two(self) -> None:
        """Two unrelated ball positions a frame apart otherwise read as one
        very fast delivery, and the speed derived from it carries a unit."""
        from cricketvision.ball.tracker import track_ball

        flight = [(i, (100.0 + i * 10, 200.0 + i * 5)) for i in range(20)]
        trajectories = track_ball(self._detections(flight), fps=25.0, cut_frames=[10])
        assert len(trajectories) == 2
        assert max(p.frame for p in trajectories[0].points) < 10
        assert min(p.frame for p in trajectories[1].points) >= 10

    def test_the_new_shot_is_not_gated_against_the_old_one(self) -> None:
        """After a cut the ball is somewhere else entirely; gating that against
        a prediction made from the previous scene would reject it outright."""
        from cricketvision.ball.tracker import track_ball

        before = [(i, (100.0 + i * 10, 200.0)) for i in range(10)]
        # Far away — well outside the association gate.
        after = [(10 + i, (1700.0 - i * 10, 900.0)) for i in range(10)]
        trajectories, stats = track_ball(
            self._detections(before + after), fps=25.0,
            cut_frames=[10], return_stats=True,
        )
        assert len(trajectories) == 2
        assert stats["accepted"] == 20
        assert stats["rejected_by_gate"] == 0

    def test_without_the_cut_that_jump_is_rejected(self) -> None:
        """Control for the test above: the gate is doing its job otherwise."""
        from cricketvision.ball.tracker import track_ball

        before = [(i, (100.0 + i * 10, 200.0)) for i in range(10)]
        after = [(10 + i, (1700.0 - i * 10, 900.0)) for i in range(10)]
        _, stats = track_ball(
            self._detections(before + after), fps=25.0, return_stats=True
        )
        assert stats["rejected_by_gate"] > 0


@pytest.mark.parametrize("hue_a, hue_b", [(60, 140), (20, 100), (0, 90)])
def test_distinct_scenes_are_always_cuts(hue_a: int, hue_b: int) -> None:
    detector = SceneCutDetector(min_gap_frames=0)
    detector.update(scene(hue=hue_a), 0)
    assert detector.update(scene(hue=hue_b, seed=2), 1) is True


class TestRolesArePerShot:
    """Roles are exclusive *within a scene*, not across a whole edited video.

    `assign_roles` gives the batsman role to exactly one track, which is right
    for one continuous clip. On a twelve-clip reel there are twelve batsmen, and
    the greedy exclusive assignment labels eleven of them fielders — which is
    exactly what the first cut-aware run produced: 1 batsman, 1 bowler and 88
    fielders across fourteen shots.
    """

    #: One cricket scene, offset in time and given its own track IDs. The
    #: geometry mirrors the conftest fixtures, which are laid out so that
    #: geometric role assignment can actually reach a confident answer.
    def _scene(self, first_frame: int, base_id: int, frames: int = 120):
        from cricketvision.constants import CLASS_TO_ID
        from helpers import make_track

        return [
            make_track(base_id + 0, 1, start=(950.0, 820.0), end=(980.0, 840.0),
                       frames=frames, first_frame=first_frame),           # batsman
            make_track(base_id + 1, 2, start=(940.0, 240.0), end=(950.0, 520.0),
                       frames=frames, first_frame=first_frame),           # bowler
            make_track(base_id + 2, 3, start=(960.0, 960.0), end=(966.0, 962.0),
                       frames=frames, first_frame=first_frame),           # keeper
            make_track(base_id + 3, 3, start=(300.0, 600.0), end=(420.0, 660.0),
                       frames=frames, first_frame=first_frame),           # fielder
            make_track(base_id + 4, CLASS_TO_ID["wicket"], start=(962.0, 880.0),
                       frames=frames, size=(24.0, 74.0), first_frame=first_frame),
        ]

    def _ball(self, first_frame: int, frames: int = 120):
        from cricketvision.schema import BallPoint

        return [
            BallPoint(
                frame=first_frame + f,
                timestamp=(first_frame + f) / 30.0,
                x=945.0 + (f / (frames - 2)) * 20.0,
                y=300.0 + (f / (frames - 2)) * 520.0,
                confidence=0.5,
            )
            for f in range(0, frames, 2)
        ]

    def test_a_single_scene_finds_a_batsman(self) -> None:
        """The premise: without this, the test below proves nothing."""
        from cricketvision.tracking.roles import assign_roles

        assignment = assign_roles(self._scene(0, 1), None, self._ball(0))
        roles = [role for role, _ in assignment.values()]
        assert "batsman" in roles

    def test_across_a_cut_each_shot_gets_its_own_batsman(self) -> None:
        """The fix. Two scenes, two batsmen — not one batsman and one fielder."""
        from cricketvision.tracking.roles import assign_roles, assign_roles_per_shot

        tracks = self._scene(0, 1) + self._scene(200, 100)
        ball = self._ball(0) + self._ball(200)

        without = assign_roles(tracks, None, ball)
        with_cuts = assign_roles_per_shot(tracks, [200], None, ball)

        n_without = sum(1 for role, _ in without.values() if role == "batsman")
        n_with = sum(1 for role, _ in with_cuts.values() if role == "batsman")

        assert n_without == 1, "the whole-video assignment rations the role"
        assert n_with == 2, "each shot should get its own batsman"

    def test_the_second_shot_is_not_labelled_from_the_first(self) -> None:
        from cricketvision.tracking.roles import assign_roles_per_shot

        tracks = self._scene(0, 1) + self._scene(200, 100)
        assignment = assign_roles_per_shot(
            tracks, [200], None, self._ball(0) + self._ball(200)
        )
        second_shot = {
            t.track_id for t in tracks
            if t.first_frame >= 200 and t.class_name != "wicket"
        }
        assert {assignment[t][0] for t in second_shot} != {"fielder"}

    def test_with_no_cuts_it_matches_the_plain_assignment(self) -> None:
        from cricketvision.tracking.roles import assign_roles, assign_roles_per_shot

        tracks = self._scene(0, 1)
        ball = self._ball(0)
        assert assign_roles_per_shot(tracks, [], None, ball) == assign_roles(
            tracks, None, ball
        )
        assert assign_roles_per_shot(tracks, None, None, ball) == assign_roles(
            tracks, None, ball
        )

    def test_every_track_is_scored_exactly_once(self) -> None:
        from cricketvision.tracking.roles import assign_roles_per_shot

        tracks = self._scene(0, 1) + self._scene(200, 100)
        assignment = assign_roles_per_shot(tracks, [200])
        people = [t for t in tracks if t.class_name != "wicket"]
        assert set(assignment) == {t.track_id for t in people}


class TestShotWindowsRespectCuts:
    """A classification clip must come from one scene.

    The video model is handed a fixed-length clip and asked which shot it
    contains. A clip that jumps to a different match half way through contains
    two, and the model will still return one confident label — the worst kind of
    wrong answer, because nothing downstream can tell it apart from a real one.
    """

    def _windows(self, **kwargs):
        from cricketvision.shots.predict import build_windows

        return build_windows(n_frames=400, fps=25.0, clip_len=16, frame_stride=2, **kwargs)

    def _events(self, **kwargs):
        """Only the contact-driven windows.

        Scenes with no contact of their own are swept, so the total count is
        not what these tests are about.
        """
        return [w for w in self._windows(**kwargs) if w.source == "events"]

    def test_a_window_is_clamped_to_its_own_scene(self) -> None:
        # Contact at 105, five frames after a cut at 100. Unclamped the window
        # would reach back to frame 84, twenty frames into the previous scene.
        windows = self._events(contact_frames=[105], cut_frames=[100])
        assert len(windows) == 1
        assert windows[0].start_frame >= 100

    def test_it_does_not_reach_forward_past_a_cut_either(self) -> None:
        windows = self._events(contact_frames=[195], cut_frames=[200])
        assert len(windows) == 1
        assert windows[0].end_frame < 200

    def test_a_window_with_too_little_of_its_scene_is_dropped(self) -> None:
        """Contact three frames after a cut leaves almost nothing to classify,
        and a clip that is mostly padding is not evidence of anything."""
        assert self._events(contact_frames=[103], cut_frames=[100]) == []

    def test_a_scene_with_no_contact_is_swept_rather_than_abandoned(self) -> None:
        """Contact detection needs a ball trajectory that reaches the batsman.

        On real footage it does not always get one — nine of twelve deliveries
        on the demo reel. Reading "a contact somewhere" as "every delivery is
        covered" silently drops the rest, so the scenes without one are still
        swept, and only those.
        """
        windows = self._windows(contact_frames=[105], cut_frames=[100, 200])
        scene_of = lambda w: (0 if w.end_frame < 100 else 1 if w.end_frame < 200 else 2)  # noqa: E731
        by_scene = {0: [], 1: [], 2: []}
        for window in windows:
            by_scene[scene_of(window)].append(window)

        assert [w.source for w in by_scene[1]] == ["events"], (
            "the scene that had a contact is not also swept"
        )
        assert by_scene[0] and all(w.source == "stride" for w in by_scene[0])
        assert by_scene[2] and all(w.source == "stride" for w in by_scene[2])

    def test_without_cuts_the_window_is_unchanged(self) -> None:
        plain = self._windows(contact_frames=[105])
        assert len(plain) == 1
        assert plain[0].start_frame < 100  # free to reach back

    def test_stride_windows_stay_inside_one_scene(self) -> None:
        windows = self._windows(cut_frames=[100, 200, 300])
        assert windows
        for window in windows:
            crossed = [c for c in (100, 200, 300)
                       if window.start_frame < c <= window.end_frame]
            assert not crossed, f"window {window} crosses {crossed}"

    def test_every_scene_gets_stride_windows(self) -> None:
        windows = self._windows(cut_frames=[100, 200, 300])
        # The scene a window belongs to is the latest boundary at or before it.
        scenes = {max(s for s in (0, 100, 200, 300) if s <= w.start_frame)
                  for w in windows}
        assert scenes == {0, 100, 200, 300}


class TestEditedVideoAnalyticsAreLabelledHonestly:
    """Aggregates over an edited video are aggregates over unrelated scenes.

    A track cannot cross a cut, and people are deliberately not re-identified
    across one, so on a fifteen-scene reel there are 92 *tracks* and an unknown
    number of people. Reporting "92 players" would be a false claim about how
    many people were seen, not a rounding of an uncertain one.
    """

    def _movements(self, n: int):
        from cricketvision.analytics.movement import PlayerMovement
        from cricketvision.schema import Estimate

        return [
            PlayerMovement(
                track_id=i,
                label="fielder",
                display_name=f"Fielder #{i}",
                frames_tracked=45,
                duration_s=1.8,
                distance=Estimate(value=1000.0 + i, unit="px", calibrated=False),
                mean_speed=Estimate(value=500.0, unit="px/s", calibrated=False),
                max_speed=Estimate(value=900.0, unit="px/s", calibrated=False),
                average_position=(640.0, 360.0),
                direction_deg=0.0,
                calibrated=False,
                positions=[],
            )
            for i in range(1, n + 1)
        ]

    def test_a_single_scene_still_reports_players(self) -> None:
        from cricketvision.analytics.movement import team_movement_summary

        summary = team_movement_summary(self._movements(6), n_shots=1)
        assert summary["n_players"] == 6
        assert summary["n_tracks"] == 6
        assert summary["edited"] is False

    def test_an_edited_video_does_not_claim_a_player_count(self) -> None:
        from cricketvision.analytics.movement import team_movement_summary

        summary = team_movement_summary(self._movements(92), n_shots=15)
        assert summary["n_players"] is None
        assert summary["n_tracks"] == 92
        assert summary["n_shots"] == 15
        assert summary["edited"] is True

    def test_it_says_why_the_totals_are_not_a_workload(self) -> None:
        from cricketvision.analytics.movement import team_movement_summary

        note = team_movement_summary(self._movements(92), n_shots=15)["note"]
        assert "15 scenes" in note
        assert "not a person" in note

    def test_the_uncalibrated_caveat_survives_alongside_it(self) -> None:
        """Two independent caveats; neither may displace the other."""
        from cricketvision.analytics.movement import team_movement_summary

        note = team_movement_summary(self._movements(92), n_shots=15)["note"]
        assert "Pixel-space" in note
        assert "scenes" in note

    def test_no_movements_at_all(self) -> None:
        from cricketvision.analytics.movement import team_movement_summary

        summary = team_movement_summary([], n_shots=3)
        assert summary["n_tracks"] == 0


class TestEnvOverride:
    """A deployment must be able to turn the check off without editing configs
    baked into an image."""

    def test_it_can_be_disabled_by_environment(self, monkeypatch) -> None:
        from cricketvision.config import env_override, load_config
        from cricketvision.pipeline.cuts import build_cut_detector
        from cricketvision.pipeline.inference import _ENV_MAP

        monkeypatch.setenv("CV_SCENE_CUTS", "false")
        cfg = env_override(load_config("inference"), _ENV_MAP)
        assert build_cut_detector(cfg).enabled is False

    def test_the_threshold_can_be_tuned_by_environment(self, monkeypatch) -> None:
        from cricketvision.config import env_override, load_config
        from cricketvision.pipeline.cuts import build_cut_detector
        from cricketvision.pipeline.inference import _ENV_MAP

        monkeypatch.setenv("CV_SCENE_CUT_THRESHOLD", "0.85")
        cfg = env_override(load_config("inference"), _ENV_MAP)
        assert build_cut_detector(cfg).threshold == 0.85

    def test_it_is_on_when_nothing_is_set(self, monkeypatch) -> None:
        from cricketvision.config import env_override, load_config
        from cricketvision.pipeline.cuts import build_cut_detector
        from cricketvision.pipeline.inference import _ENV_MAP

        monkeypatch.delenv("CV_SCENE_CUTS", raising=False)
        cfg = env_override(load_config("inference"), _ENV_MAP)
        assert build_cut_detector(cfg).enabled is True


class TestFrameSkipInteraction:
    """`--frame-skip` must not break cut handling.

    Two ways it could. Comparing frames `frame_skip` apart makes a continuous
    shot look less continuous — at skip=10 that is a third of a second, by which
    point a fast pan no longer resembles the frame before it and every pan
    becomes a cut. And a cut landing on a skipped frame would be missed
    entirely, which puts the tracker back where it started.
    """

    def _detections(self, frames_and_points):
        from cricketvision.constants import CLASS_TO_ID
        from cricketvision.schema import BBox, Detection

        by_frame: dict[int, list[Detection]] = {}
        for frame, (x, y) in frames_and_points:
            by_frame.setdefault(frame, []).append(
                Detection(
                    frame=frame,
                    class_id=CLASS_TO_ID["ball"],
                    confidence=0.8,
                    bbox=BBox(x1=x - 4, y1=y - 4, x2=x + 4, y2=y + 4),
                )
            )
        return by_frame

    def test_a_cut_on_a_skipped_frame_still_splits_the_trajectory(self) -> None:
        """Even frames are processed; the cut is at 21, which is not one.

        Both halves are long enough to survive the minimum-length filter, so a
        failure here is a missed split rather than a dropped short run.
        """
        from cricketvision.ball.tracker import track_ball

        flight = [(i, (100.0 + i * 10, 200.0)) for i in range(0, 42, 2)]
        assert len(track_ball(self._detections(flight), fps=25.0)) == 1  # control

        trajectories = track_ball(
            self._detections(flight), fps=25.0, cut_frames=[21]
        )
        assert len(trajectories) == 2
        assert max(p.frame for p in trajectories[0].points) < 21
        assert min(p.frame for p in trajectories[1].points) > 21

    def test_a_cut_before_the_first_processed_frame_is_honoured(self) -> None:
        from cricketvision.ball.tracker import track_ball

        flight = [(i, (100.0 + i * 10, 200.0)) for i in range(20, 40)]
        trajectories, stats = track_ball(
            self._detections(flight), fps=25.0, cut_frames=[5], return_stats=True
        )
        # Nothing to split, but the motion model must start clean rather than
        # carrying a prediction from a scene it never saw.
        assert len(trajectories) == 1
        assert stats["rejected_by_gate"] == 0

    def test_several_cuts_between_two_processed_frames_split_once(self) -> None:
        from cricketvision.ball.tracker import track_ball

        flight = [(0, (100.0, 200.0)), (5, (150.0, 210.0)), (30, (400.0, 260.0)),
                  (31, (410.0, 262.0)), (32, (420.0, 264.0)), (33, (430.0, 266.0)),
                  (34, (440.0, 268.0)), (35, (450.0, 270.0))]
        trajectories = track_ball(
            self._detections(flight), fps=25.0, cut_frames=[10, 20]
        )
        # Two boundaries fall in the same gap; the run before them is too short
        # to survive, so what matters is that the later run is not joined to it.
        assert all(min(p.frame for p in t.points) >= 30 for t in trajectories)

    def test_the_pipeline_checks_every_decoded_frame(self) -> None:
        """Guard the ordering: cut detection must run before the skip."""
        from cricketvision.constants import PROJECT_ROOT

        source = (
            PROJECT_ROOT / "src" / "cricketvision" / "pipeline" / "inference.py"
        ).read_text(encoding="utf-8")
        cut_call = source.index("cut_detector.update(frame, frame_index)")
        skip_check = source.index("if frame_skip > 1 and frame_index % frame_skip")
        assert cut_call < skip_check, "cut detection must precede the frame skip"
        assert "pending_cut" in source


class TestDeliveriesBelongToOneScene:
    """A delivery is one ball bowled, in one scene.

    Deliveries run from one release to the next, so on edited footage the last
    delivery of a scene ran on until the next release several cuts later — and
    collected the bounce, the contact and the duration used for its speed from
    unrelated matches. Its batsman and bowler came from whichever scene happened
    to win the whole-video role assignment.
    """

    def _events(self, frames):
        from cricketvision.constants import EventType
        from cricketvision.schema import CricketEvent

        return [
            CricketEvent(
                event_id=i,
                event_type=EventType.DELIVERY_START.value,
                frame=f,
                timestamp=f / 25.0,
                confidence=0.5,
                metadata={"trajectory_id": i},
            )
            for i, f in enumerate(frames)
        ]

    def _trajectory(self, tid, start, end):
        from cricketvision.schema import BallPoint, BallTrajectory

        return BallTrajectory(
            trajectory_id=tid,
            points=[
                BallPoint(frame=f, timestamp=f / 25.0, x=100.0 + f, y=200.0,
                          confidence=0.8)
                for f in range(start, end + 1)
            ],
        )

    def test_a_delivery_does_not_run_past_a_cut(self) -> None:
        from cricketvision.events.detector import build_deliveries

        events = self._events([10, 300])
        trajectories = [self._trajectory(0, 10, 40), self._trajectory(1, 300, 330)]

        without = build_deliveries(events, trajectories, fps=25.0)
        assert without[0].end_frame == 299  # runs all the way to the next release

        with_cuts = build_deliveries(
            events, trajectories, fps=25.0, cut_frames=[100, 200]
        )
        assert with_cuts[0].end_frame == 99
        assert with_cuts[0].start_frame == 10

    def test_the_last_delivery_of_the_video_is_unaffected(self) -> None:
        from cricketvision.events.detector import build_deliveries

        events = self._events([300])
        trajectories = [self._trajectory(0, 300, 330)]
        deliveries = build_deliveries(
            events, trajectories, fps=25.0, cut_frames=[100, 200]
        )
        assert deliveries[0].end_frame == 330

    def test_each_delivery_names_its_own_scene_s_players(self) -> None:
        from cricketvision.events.detector import build_deliveries
        from helpers import make_track

        events = self._events([10, 300])
        trajectories = [self._trajectory(0, 10, 40), self._trajectory(1, 300, 330)]
        tracks = [
            make_track(1, 1, start=(900.0, 800.0), frames=80, first_frame=5),
            make_track(2, 2, start=(940.0, 300.0), frames=80, first_frame=5),
            make_track(11, 1, start=(900.0, 800.0), frames=80, first_frame=295),
            make_track(12, 2, start=(940.0, 300.0), frames=80, first_frame=295),
        ]
        roles = {
            1: ("batsman", 0.8), 2: ("bowler", 0.9),
            11: ("batsman", 0.8), 12: ("bowler", 0.9),
        }

        deliveries = build_deliveries(
            events, trajectories, fps=25.0, cut_frames=[100, 200],
            tracks=tracks, role_assignment=roles,
            batsman_track_id=1, bowler_track_id=2,
        )
        assert deliveries[0].batsman_track_id == 1
        assert deliveries[0].bowler_track_id == 2
        # The second delivery is a different match; naming players 1 and 2 there
        # would attribute one innings' deliveries to another player entirely.
        assert deliveries[1].batsman_track_id == 11
        assert deliveries[1].bowler_track_id == 12

    def test_it_falls_back_to_the_whole_video_pair(self) -> None:
        """One continuous clip: no per-scene answer needed, and none invented."""
        from cricketvision.events.detector import build_deliveries

        events = self._events([10])
        deliveries = build_deliveries(
            events, [self._trajectory(0, 10, 40)], fps=25.0,
            batsman_track_id=7, bowler_track_id=8,
        )
        assert deliveries[0].batsman_track_id == 7
        assert deliveries[0].bowler_track_id == 8


class TestTheOverlayDoesNotBridgeACut:
    """The data is split at a cut; the drawn overlay has to be split too.

    The tracker was fixed to stop carrying one identity across a cut, and ball
    trajectories are split rather than bridged. The annotated video was still
    joining them: the ball trail was one running list that nothing reset, and
    every bounce that had ever happened was redrawn on every later frame. On a
    reel of twelve unrelated clips that draws a line from one match's ball to
    another's — in the one artefact a viewer watches rather than reads.
    """

    def _trail(self, cuts=(), max_points=45):
        from cricketvision.pipeline.inference import _BallTrail

        return _BallTrail(cuts, max_points)

    def test_a_cut_ends_the_trail(self) -> None:
        trail = self._trail(cuts=[10])
        trail.advance(0, (0, "a0"))
        assert trail.advance(1, (0, "a1")) == ["a0", "a1"]
        assert trail.advance(10, None) == [], "the cut clears it"

    def test_a_new_trajectory_starts_a_new_trail(self) -> None:
        """Consecutive deliveries are separate flights inside one scene too."""
        trail = self._trail()
        trail.advance(0, (0, "a0"))
        trail.advance(1, (0, "a1"))
        assert trail.advance(2, (1, "b0")) == ["b0"]

    def test_two_deliveries_are_never_drawn_as_one_line(self) -> None:
        trail = self._trail(cuts=[10])
        points = {0: (0, "a0"), 1: (0, "a1"), 12: (1, "b0"), 13: (1, "b1")}
        for frame in range(16):
            drawn = set(trail.advance(frame, points.get(frame)))
            assert not (drawn & {"a0", "a1"} and drawn & {"b0", "b1"}), (
                f"frame {frame} draws two deliveries as one trail: {drawn}"
            )

    def test_the_trail_stays_bounded(self) -> None:
        """It is a tail, not a recording of the whole flight."""
        trail = self._trail(max_points=5)
        for frame in range(60):
            drawn = trail.advance(frame, (0, frame))
            assert len(drawn) <= 10

    def test_a_frame_with_no_ball_keeps_the_trail(self) -> None:
        """The ball disappears behind the batsman constantly; that is not a cut."""
        trail = self._trail()
        trail.advance(0, (0, "a0"))
        assert trail.advance(1, None) == ["a0"]

    def test_bounce_markers_are_scoped_to_the_scene(self) -> None:
        """Otherwise the last frame of a reel carries every match's pitch marks.

        The pipeline passes `annotate_frame` only the bounces at or after the
        current scene's first frame; this is that selection, over the reel's own
        bounce frames and cut list.
        """
        from bisect import bisect_right

        cuts = [244, 295, 374]
        scene_starts = sorted({0, *cuts})
        bounces = [(28, 0.0, 0.0), (104, 0.0, 0.0), (253, 0.0, 0.0), (303, 0.0, 0.0)]

        def visible(frame: int) -> list[int]:
            scene_from = scene_starts[max(0, bisect_right(scene_starts, frame) - 1)]
            return [b[0] for b in bounces if b[0] >= scene_from and b[0] <= frame]

        assert visible(150) == [28, 104]
        assert visible(260) == [253], "the earlier scenes' bounces are gone"
        assert visible(310) == [303]
        assert visible(700) == [], "nothing from four scenes ago"

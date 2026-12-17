"""Multi-object tracking, trajectory smoothing and role assignment.

Spec sections 18, 19 and the role-inference layer that turns anonymous person
tracks into "batsman", "bowler", "keeper".
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cricketvision.config import Config, load_config
from cricketvision.constants import CLASS_TO_ID
from cricketvision.schema import BallPoint, BBox, Detection, Track, TrackPoint
from cricketvision.tracking.roles import (
    apply_roles,
    assign_roles,
    compute_features,
    estimate_pitch_axis,
    propagate_roles_to_detections,
)
from cricketvision.tracking.tracker import (
    TRACKER_PARAM_KEYS,
    SimpleIoUTracker,
    TrackAccumulator,
    build_tracker_config,
    resolve_tracker_yaml,
    tracker_name_for,
    tracker_params,
    tracker_yaml_for,
)
from cricketvision.tracking.trajectory import (
    MAX_PLAUSIBLE_PLAYER_M_S,
    average_position,
    interpolate_gaps,
    motion_profile,
    movement_direction,
    moving_average,
    resample,
    savitzky_golay,
    smooth_track,
)
from helpers import FPS, make_track


class TestTrackAccumulator:
    def test_groups_detections_into_tracks_by_id(self) -> None:
        accumulator = TrackAccumulator(fps=FPS, min_track_length=2)
        for frame in range(10):
            accumulator.update(
                [
                    Detection(frame, 1, 0.9, BBox(100, 100, 160, 270), track_id=1),
                    Detection(frame, 2, 0.9, BBox(500, 100, 560, 270), track_id=2),
                ]
            )
        tracks = accumulator.finalise()
        assert {t.track_id for t in tracks} == {1, 2}
        assert all(t.length == 10 for t in tracks)

    def test_drops_tracks_shorter_than_the_minimum(self) -> None:
        """A two-frame flicker is detector noise, not a player; keeping it
        would put phantom fielders in the movement analytics."""
        accumulator = TrackAccumulator(fps=FPS, min_track_length=8)
        for frame in range(10):
            accumulator.update([Detection(frame, 1, 0.9, BBox(0, 0, 10, 10), track_id=1)])
        for frame in range(2):
            accumulator.update([Detection(frame, 1, 0.9, BBox(0, 0, 10, 10), track_id=99)])

        tracks = accumulator.finalise()
        assert {t.track_id for t in tracks} == {1}

    def test_ignores_untracked_detections(self) -> None:
        accumulator = TrackAccumulator(fps=FPS, min_track_length=1)
        accumulator.update([Detection(0, 1, 0.9, BBox(0, 0, 10, 10), track_id=None)])
        assert accumulator.finalise() == []

    def test_quality_metrics_report_continuity(self) -> None:
        accumulator = TrackAccumulator(fps=FPS, min_track_length=2)
        for frame in range(20):
            accumulator.update([Detection(frame, 1, 0.9, BBox(0, 0, 10, 10), track_id=1)])
        tracks = accumulator.finalise()
        metrics = accumulator.quality_metrics(tracks)
        assert metrics["n_tracks"] == 1
        assert set(metrics) >= {"n_tracks"}


class TestSimpleIoUTracker:
    def test_keeps_one_id_for_a_slowly_moving_object(self) -> None:
        tracker = SimpleIoUTracker(iou_threshold=0.3, max_age=5)
        ids = []
        for frame in range(15):
            x = 100 + frame * 4
            out = tracker.update([Detection(frame, 1, 0.9, BBox(x, 100, x + 80, 280))], frame)
            ids.append(out[0].track_id)
        assert len(set(ids)) == 1, f"identity switched: {ids}"

    def test_assigns_separate_ids_to_separate_objects(self) -> None:
        tracker = SimpleIoUTracker()
        out = tracker.update(
            [
                Detection(0, 1, 0.9, BBox(0, 0, 50, 100)),
                Detection(0, 1, 0.9, BBox(500, 0, 550, 100)),
            ],
            0,
        )
        assert out[0].track_id != out[1].track_id

    def test_reset_clears_state(self) -> None:
        tracker = SimpleIoUTracker()
        tracker.update([Detection(0, 1, 0.9, BBox(0, 0, 50, 100))], 0)
        tracker.reset()
        out = tracker.update([Detection(0, 1, 0.9, BBox(0, 0, 50, 100))], 0)
        assert out[0].track_id is not None


class TestTrackerConfig:
    @pytest.mark.parametrize("name", ["bytetrack", "botsort"])
    def test_known_trackers_resolve_to_ultralytics_yaml(self, name: str) -> None:
        assert tracker_yaml_for(name).endswith(".yaml")

    def test_unknown_tracker_falls_back_rather_than_crashing(self) -> None:
        assert tracker_yaml_for("not-a-tracker").endswith(".yaml")

    def test_build_tracker_config_returns_a_mapping(self) -> None:
        assert isinstance(build_tracker_config(), dict)


class TestTrackerThresholds:
    """The five ByteTrack association thresholds reach Ultralytics.

    They spent a while declared in ``configs/inference.yaml`` and read by
    nothing, which is worse than not having them: the config claimed a
    ``track_buffer`` of 45 while the tracker ran the stock 30.
    """

    def test_declared_params_are_read_from_the_config(self) -> None:
        params = tracker_params()
        assert params, "configs/inference.yaml declares tracker thresholds"
        assert set(params) <= set(TRACKER_PARAM_KEYS)

    def test_only_tracker_keys_are_forwarded(self) -> None:
        """``min_track_length`` and the role settings live in the same config
        section but are this project's own, not Ultralytics'."""
        assert "min_track_length" not in tracker_params()
        assert "roles" not in tracker_params()
        assert "enabled" not in tracker_params()

    def test_types_survive_the_round_trip(self) -> None:
        params = tracker_params()
        assert isinstance(params["track_buffer"], int)
        assert isinstance(params["track_high_thresh"], float)

    def test_a_generated_yaml_carries_the_declared_values(self, tmp_path) -> None:
        import yaml as _yaml

        path = resolve_tracker_yaml(out_dir=tmp_path)
        written = _yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        for key, value in tracker_params().items():
            assert written[key] == value
        # Merging overrides onto a base must not leave the file claiming to be
        # a tracker it is not.
        assert written["tracker_type"] == tracker_name_for(
            load_config("inference").get("tracking.tracker", "bytetrack")
        )

    def test_the_generated_file_keeps_keys_the_project_does_not_set(
        self, tmp_path
    ) -> None:
        """Only the declared keys are overridden; the rest of the stock file
        survives, so a future Ultralytics setting is inherited rather than
        dropped."""
        import yaml as _yaml

        written = _yaml.safe_load(
            Path(resolve_tracker_yaml(out_dir=tmp_path)).read_text(encoding="utf-8")
        )
        assert "fuse_score" in written

    def test_the_same_settings_reuse_one_file(self, tmp_path) -> None:
        first = resolve_tracker_yaml(out_dir=tmp_path)
        second = resolve_tracker_yaml(out_dir=tmp_path)
        assert first == second
        assert len(list(tmp_path.glob("*.yaml"))) == 1
        assert not list(tmp_path.glob("*.tmp")), "no half-written files left behind"

    def test_a_changed_setting_produces_a_different_file(self, tmp_path) -> None:
        base = load_config("inference")
        first = resolve_tracker_yaml(base, out_dir=tmp_path)
        bumped = base.merged({"tracking": {"track_buffer": 999}})
        second = resolve_tracker_yaml(bumped, out_dir=tmp_path)
        assert first != second, "the hash must follow the contents"

    def test_no_declared_params_means_the_stock_file(self, tmp_path) -> None:
        """With nothing overridden the pipeline must behave exactly as before
        this was wired — Ultralytics resolves the stock name itself."""
        stripped = {
            k: v
            for k, v in load_config("inference").section("tracking").to_dict().items()
            if k not in TRACKER_PARAM_KEYS
        }
        cfg = Config({"tracking": stripped})
        assert resolve_tracker_yaml(cfg, out_dir=tmp_path) == "bytetrack.yaml"
        assert not list(tmp_path.glob("*.yaml"))

    def test_an_unknown_tracker_falls_back_to_bytetrack(self) -> None:
        cfg = Config({"tracking": {"tracker": "not-a-tracker", "track_buffer": 45}})
        assert tracker_name_for(cfg.get("tracking.tracker")) == "bytetrack"


class TestSmoothing:
    def test_moving_average_preserves_length_and_reduces_noise(self) -> None:
        noisy = [0.0, 10.0, 0.0, 10.0, 0.0, 10.0, 0.0]
        smoothed = moving_average(noisy, 3)
        assert len(smoothed) == len(noisy)
        assert max(smoothed) - min(smoothed) < max(noisy) - min(noisy)

    def test_moving_average_of_a_constant_is_that_constant(self) -> None:
        assert moving_average([5.0] * 10, 5) == pytest.approx([5.0] * 10)

    def test_savitzky_golay_preserves_a_linear_ramp(self) -> None:
        """Unlike a boxcar, a quadratic SG filter must not flatten a straight
        line — ball trajectories are close to polynomial and blunting them
        would bias every speed estimate."""
        ramp = [float(i) for i in range(30)]
        smoothed = savitzky_golay(ramp, window=9, order=2)
        assert smoothed == pytest.approx(ramp, abs=1e-6)

    def test_window_larger_than_the_series_is_handled(self) -> None:
        assert len(moving_average([1.0, 2.0], 15)) == 2
        assert len(savitzky_golay([1.0, 2.0], window=15)) == 2

    def test_smooth_track_returns_a_track_of_the_same_length(self, batsman_track: Track) -> None:
        smoothed = smooth_track(batsman_track, window=5)
        assert smoothed.length == batsman_track.length
        assert smoothed.track_id == batsman_track.track_id


class TestInterpolateGaps:
    def test_fills_a_short_gap_linearly(self) -> None:
        points = [
            TrackPoint(0, 0.0, 0.0, 0.0, 10, 10, 0.9),
            TrackPoint(4, 4 / 30, 40.0, 40.0, 10, 10, 0.9),
        ]
        filled = interpolate_gaps(points, max_gap=8)
        frames = [p.frame for p in filled]
        assert frames == [0, 1, 2, 3, 4]
        midpoint = next(p for p in filled if p.frame == 2)
        assert midpoint.x == pytest.approx(20.0)

    def test_leaves_a_long_gap_alone(self) -> None:
        """Interpolating across 50 frames would invent a path nobody observed."""
        points = [
            TrackPoint(0, 0.0, 0.0, 0.0, 10, 10, 0.9),
            TrackPoint(50, 50 / 30, 500.0, 500.0, 10, 10, 0.9),
        ]
        assert len(interpolate_gaps(points, max_gap=8)) == 2

    def test_empty_input_is_safe(self) -> None:
        assert interpolate_gaps([], max_gap=8) == []


class TestMotionProfile:
    def test_distance_matches_the_geometry(self) -> None:
        # 300 px horizontally over 60 frames at 30 fps.
        track = make_track(1, 3, start=(100.0, 500.0), end=(400.0, 500.0), frames=61)
        profile = motion_profile(track, fps=FPS, smoothing_window=3, min_step_px=0.0)
        assert profile.distance_px == pytest.approx(300.0, rel=0.05)

    def test_a_stationary_player_accumulates_no_distance(self) -> None:
        """min_step_px exists to stop box jitter becoming fictitious metres."""
        track = make_track(1, 3, start=(500.0, 500.0), frames=200)
        profile = motion_profile(track, fps=FPS, min_step_px=1.0)
        assert profile.distance_px == pytest.approx(0.0, abs=1.0)

    def test_short_track_returns_an_empty_profile_not_an_error(self) -> None:
        track = Track(track_id=1, class_id=3, points=[TrackPoint(0, 0.0, 1, 1, 10, 10, 0.9)])
        profile = motion_profile(track, fps=FPS)
        assert profile.distance_px == 0.0

    def test_speed_is_distance_over_time(self) -> None:
        track = make_track(1, 3, start=(0.0, 500.0), end=(300.0, 500.0), frames=31)
        profile = motion_profile(track, fps=FPS, smoothing_window=3, min_step_px=0.0)
        # 300 px in one second.
        assert profile.mean_speed_px_s == pytest.approx(300.0, rel=0.25)

    def test_to_dict_carries_units_and_calibration_flag(self, batsman_track: Track) -> None:
        payload = motion_profile(batsman_track, fps=FPS).to_dict()
        assert "distance" in payload
        assert payload["distance"]["unit"] in {"px", "m"}
        assert payload["distance"]["calibrated"] is False

    def test_calibrated_profile_reports_metres(self, batsman_track: Track, calibration) -> None:
        payload = motion_profile(batsman_track, fps=FPS, homography=calibration).to_dict()
        assert payload["distance"]["unit"] == "m"
        assert payload["distance"]["calibrated"] is True


class TestIdentitySwapsDoNotBecomeDistance:
    """A ceiling on step size, matching the floor that already existed.

    ``min_step_px`` stops box jitter becoming fictitious distance. Nothing
    stopped the opposite and larger error: an identity swap puts the box on the
    other side of the frame and back, entering the sum as two steps of several
    hundred pixels. Jitter is small and averages out; one of these outweighs
    everything the player genuinely did. On the calibrated ``cover_0006`` clip
    six of them reported a batsman covering 103 m in 2.5 seconds.
    """

    def _walk_with_a_swap(self, at: int | None) -> Track:
        """A player walking steadily right, optionally teleporting for one frame."""
        track = make_track(1, 3, start=(400.0, 600.0), end=(700.0, 600.0), frames=60)
        if at is not None:
            track.points[at].x = 1800.0
        return track

    def test_one_bad_frame_does_not_dominate_the_total(self) -> None:
        clean = motion_profile(
            self._walk_with_a_swap(None), fps=FPS, smoothing_window=3, min_step_px=0.0
        )
        swapped = motion_profile(
            self._walk_with_a_swap(30), fps=FPS, smoothing_window=3, min_step_px=0.0
        )
        assert swapped.distance_px == pytest.approx(clean.distance_px, rel=0.2), (
            f"one mis-associated frame moved distance covered from "
            f"{clean.distance_px:.0f} to {swapped.distance_px:.0f} px"
        )

    def test_the_discarded_steps_are_counted_not_hidden(self) -> None:
        profile = motion_profile(
            self._walk_with_a_swap(30), fps=FPS, smoothing_window=3, min_step_px=0.0
        )
        assert profile.steps_rejected > 0
        assert profile.steps_total == 59

    def test_a_clean_track_loses_nothing(self) -> None:
        """The cut must not quietly shave distance off an honest track."""
        profile = motion_profile(
            self._walk_with_a_swap(None), fps=FPS, smoothing_window=3, min_step_px=0.0
        )
        assert profile.steps_rejected == 0
        assert profile.distance_px == pytest.approx(300.0, rel=0.05)

    def test_a_calibrated_track_cannot_report_a_superhuman_pace(
        self, calibration
    ) -> None:
        """With metres available the bound is physical, not relative."""
        track = self._walk_with_a_swap(30)
        profile = motion_profile(
            track, fps=FPS, smoothing_window=3, homography=calibration
        )
        assert profile.max_speed_m_s <= MAX_PLAUSIBLE_PLAYER_M_S

    def test_a_sprinting_player_is_not_mistaken_for_an_error(
        self, calibration
    ) -> None:
        """The guard must leave real running alone.

        A batsman running a single covers about 17 m in roughly 3 seconds.

        The path is built at constant speed *in world metres* and then
        projected into the image, because that is what a real runner does. A
        track drawn as a straight line across the frame instead is not a
        constant pace at all — perspective makes it accelerate towards the far
        end — and would test the guard against a runner nobody has ever been.
        """
        frames = 90
        points = []
        for i in range(frames):
            wy = 1.0 + (17.0 * i / (frames - 1))
            x, y = calibration.to_image(0.0, wy)
            points.append(
                TrackPoint(
                    frame=i, timestamp=i / FPS,
                    # to_image gives the feet; the box centre sits above them.
                    x=x, y=y - 85.0, width=60.0, height=170.0, confidence=0.9,
                )
            )
        track = Track(track_id=1, class_id=3, points=points)

        profile = motion_profile(
            track, fps=FPS, smoothing_window=3, homography=calibration
        )
        assert profile.steps_rejected == 0
        assert profile.distance_m == pytest.approx(17.0, rel=0.25)


class TestTrajectoryHelpers:
    def test_average_position_is_the_mean_foot_position(self) -> None:
        """It reports where the player *stands*, so y is offset to the feet —
        a fielding-position map drawn from box centres would float everyone
        half a body above the ground."""
        track = make_track(
            1, 3, start=(0.0, 0.0), end=(100.0, 200.0), frames=101, size=(60.0, 170.0)
        )
        x, y = average_position(track)
        assert x == pytest.approx(50.0, abs=1.0)
        assert y == pytest.approx(100.0 + 85.0, abs=1.0)

    def test_movement_direction_east_is_zero_degrees(self) -> None:
        track = make_track(1, 3, start=(0.0, 500.0), end=(500.0, 500.0), frames=30)
        assert abs(movement_direction(track)) < 5.0

    def test_resample_reduces_the_point_count(self, batsman_track: Track) -> None:
        assert len(resample(batsman_track.points, step=4)) < batsman_track.length


class TestRoleAssignment:
    def test_the_bowler_runs_in_and_the_batsman_waits(
        self, tracks: list[Track], wicket_track: Track, ball_points: list[BallPoint]
    ) -> None:
        """The geometric prior: the bowler covers ground down the pitch axis,
        while the batsman is the player at the stumps nearest the ball."""
        assignment = assign_roles([*tracks, wicket_track], ball_points=ball_points)
        roles = {tid: role for tid, (role, _) in assignment.items()}
        assert roles.get(2) == "bowler", roles
        assert roles.get(1) == "batsman", roles

    def test_without_ball_or_stumps_the_batsman_is_undetermined_not_invented(
        self, tracks: list[Track]
    ) -> None:
        """Both batsman cues (near the ball, near the stumps) are unavailable
        here. The assignment still has to terminate and stay in range rather
        than confidently naming someone off a coin flip."""
        assignment = assign_roles(tracks)
        batsman = [tid for tid, (role, _) in assignment.items() if role == "batsman"]
        assert len(batsman) <= 1
        assert all(c <= 0.75 for role, c in assignment.values() if role == "batsman")

    def test_every_person_track_gets_a_role(self, tracks: list[Track]) -> None:
        assignment = assign_roles(tracks)
        assert set(assignment) == {t.track_id for t in tracks}
        assert all(role for role, _ in assignment.values())

    def test_unmatched_players_default_to_fielder(self, tracks: list[Track]) -> None:
        assignment = assign_roles(tracks)
        assert "fielder" in {role for role, _ in assignment.values()}

    def test_confidences_are_probabilities(self, tracks: list[Track]) -> None:
        for _, confidence in assign_roles(tracks).values():
            assert 0.0 <= confidence <= 1.0

    def test_a_trained_detector_keeps_its_own_classes(self, tracks: list[Track]) -> None:
        """When the detector was actually trained on cricket roles its label is
        evidence; geometry should only fill gaps, not overrule it."""
        assignment = assign_roles(tracks, detector_is_authoritative=True)
        for track in tracks:
            assert assignment[track.track_id][0] == track.class_name

    def test_no_person_tracks_returns_empty(self) -> None:
        ball_only = [make_track(1, CLASS_TO_ID["ball"], start=(10.0, 10.0), frames=20)]
        assert assign_roles(ball_only) == {}

    def test_apply_roles_writes_back_onto_the_tracks(self, tracks: list[Track]) -> None:
        assignment = assign_roles(tracks)
        apply_roles(tracks, assignment)
        assert all(t.role for t in tracks)
        assert all(0.0 <= t.role_confidence <= 1.0 for t in tracks)

    def test_propagate_roles_relabels_detections(self, tracks: list[Track]) -> None:
        assignment = assign_roles(tracks)
        detections = [
            Detection(0, 3, 0.9, BBox(940, 800, 1000, 900), track_id=1),
            Detection(0, 3, 0.9, BBox(100, 100, 160, 270), track_id=None),
        ]
        propagate_roles_to_detections(detections, assignment)
        assert detections[0].role == assignment[1][0]
        # An untracked detection has no role to inherit and must be left alone.
        assert detections[1].role is None

    def test_pitch_axis_points_down_the_wicket(self, tracks: list[Track]) -> None:
        axis = estimate_pitch_axis(tracks)
        assert len(axis) == 2
        assert abs((axis[0] ** 2 + axis[1] ** 2) ** 0.5 - 1.0) < 1e-6

    def test_features_are_computed_for_each_person(
        self, tracks: list[Track], ball_points: list[BallPoint]
    ) -> None:
        axis = estimate_pitch_axis(tracks)
        features = compute_features(tracks, [(960.0, 900.0)], ball_points, axis)
        assert set(features) == {t.track_id for t in tracks}
        for feature in features.values():
            assert isinstance(feature.to_dict(), dict)
            assert feature.path_length >= 0.0

    def test_the_bowler_has_the_longest_run(
        self, tracks: list[Track], ball_points: list[BallPoint]
    ) -> None:
        """The feature that drives the bowler score, asserted directly."""
        axis = estimate_pitch_axis(tracks)
        features = compute_features(tracks, [], ball_points, axis)
        assert features[2].along_axis == max(f.along_axis for f in features.values())

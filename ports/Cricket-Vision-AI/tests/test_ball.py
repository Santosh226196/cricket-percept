"""Ball tracking, bounce detection, speed estimation and pitch calibration.

Spec sections 20-24. The recurring theme in the assertions: a reconstructed
point must be distinguishable from an observed one, and a pixel speed must
never be presented as km/h.
"""

from __future__ import annotations

import json
import math

import pytest

from cricketvision.ball.calibration import (
    PITCH_LANDMARKS,
    PitchCalibration,
    classify_length,
    classify_line,
    pitch_map_coordinates,
)
from cricketvision.ball.speed import (
    MAX_PLAUSIBLE_BALL_KMH,
    analyse_trajectory,
    bounce_positions,
    detect_bounces,
    estimate_speed,
    frame_speeds,
)
from cricketvision.ball.tracker import BallTracker, ConstantAccelerationKalman, track_ball
from cricketvision.constants import CREASE_TO_CREASE_M, PITCH_LENGTH_M
from cricketvision.schema import BallPoint, BallTrajectory, BBox, Detection
from helpers import FPS, make_delivery_trajectory, make_pitch_length_trajectory


class TestKalman:
    def test_predicts_along_a_constant_velocity(self) -> None:
        kalman = ConstantAccelerationKalman()
        kalman.init(100.0, 100.0)
        for i in range(1, 12):
            kalman.predict(1.0)
            kalman.update(100.0 + i * 10.0, 100.0)
        x, _ = kalman.predict(1.0)
        assert x > 200.0, "filter did not learn the rightward velocity"

    def test_is_not_initialised_before_the_first_observation(self) -> None:
        assert not ConstantAccelerationKalman().initialised

    def test_velocity_estimate_has_the_right_sign(self) -> None:
        kalman = ConstantAccelerationKalman()
        kalman.init(500.0, 100.0)
        for i in range(1, 10):
            kalman.predict(1.0)
            kalman.update(500.0 - i * 8.0, 100.0 + i * 4.0)
        vx, vy = kalman.velocity
        assert vx < 0 and vy > 0


class TestBallTracker:
    def test_tracks_a_ball_across_frames(self, detections_by_frame) -> None:
        trajectories = track_ball(detections_by_frame, fps=FPS)
        assert trajectories, "no trajectory reconstructed from a clean ball path"
        assert sum(len(t.points) for t in trajectories) > 20

    def test_ignores_non_ball_classes(self) -> None:
        """Only class 0 is the ball; feeding it a batsman box must not create
        a trajectory."""
        people = {
            frame: [Detection(frame, 1, 0.95, BBox(900, 700, 990, 900))] for frame in range(40)
        }
        assert track_ball(people, fps=FPS) == []

    def test_fills_short_gaps_and_marks_them_interpolated(self) -> None:
        """Spec section 21: an occluded ball may be reconstructed, but the
        dashboard has to be able to tell that it was."""
        detections: dict[int, list[Detection]] = {}
        for frame in range(40):
            if 15 <= frame <= 18:  # ball hidden behind the batsman
                detections[frame] = []
                continue
            x, y = 400.0 + frame * 18.0, 300.0 + frame * 9.0
            detections[frame] = [Detection(frame, 0, 0.6, BBox(x - 6, y - 6, x + 6, y + 6))]

        trajectories = track_ball(detections, fps=FPS)
        assert trajectories
        longest = max(trajectories, key=lambda t: len(t.points))
        assert longest.detection_rate < 1.0, "gap was not filled at all"
        assert any(p.interpolated for p in longest.points)
        assert longest.observed_count < len(longest.points)

    def test_detection_rate_is_one_when_nothing_was_filled(self, detections_by_frame) -> None:
        trajectories = track_ball(detections_by_frame, fps=FPS)
        longest = max(trajectories, key=lambda t: len(t.points))
        assert longest.detection_rate == pytest.approx(1.0)

    def test_reset_clears_the_tracker(self, detections_by_frame) -> None:
        tracker = BallTracker(fps=FPS)
        for frame in sorted(detections_by_frame):
            tracker.update(detections_by_frame[frame], frame)
        tracker.reset()
        assert tracker.finalise() == []

    def test_empty_input_produces_no_trajectories(self) -> None:
        assert track_ball({}, fps=FPS) == []


class TestBounceDetection:
    def test_finds_the_bounce_in_a_bowled_delivery(self) -> None:
        trajectory = make_delivery_trajectory(bounce_at=22, n=40)
        detect_bounces(trajectory)
        assert trajectory.bounce_frames, "no bounce found in a clearly bouncing path"
        assert any(abs(f - 22) <= 4 for f in trajectory.bounce_frames), trajectory.bounce_frames

    def test_a_flat_path_has_no_bounce(self) -> None:
        """A full toss must not be given a phantom bounce."""
        points = [
            BallPoint(i, i / FPS, 400.0 + i * 20, 500.0 - i * 2, 0.6) for i in range(30)
        ]
        trajectory = BallTrajectory(trajectory_id=0, points=points)
        detect_bounces(trajectory)
        assert trajectory.bounce_frames == []

    def test_bounce_positions_returns_coordinates(self) -> None:
        trajectory = make_delivery_trajectory(bounce_at=22, n=40)
        detect_bounces(trajectory)
        positions = bounce_positions(trajectory)
        assert len(positions) == len(trajectory.bounce_frames)
        for frame, x, y in positions:
            assert isinstance(frame, int)
            assert 0 < x < 3000 and 0 < y < 2000


class TestSpeed:
    def test_frame_speeds_ignore_interpolated_points_by_default(self) -> None:
        """A speed measured between two invented points measures the
        interpolator, not the ball."""
        points = [
            BallPoint(i, i / FPS, i * 10.0, 100.0, 0.5, interpolated=(i in (3, 4)))
            for i in range(10)
        ]
        with_all = frame_speeds(points, skip_interpolated=False)
        without = frame_speeds(points, skip_interpolated=True)
        assert len(without) < len(with_all)

    def test_uncalibrated_speed_is_reported_in_pixels(self, trajectory) -> None:
        profile = estimate_speed(trajectory).to_dict()
        assert profile["release_speed"]["unit"] == "px/s"
        assert profile["release_speed"]["calibrated"] is False

    def test_calibrated_speed_is_reported_in_kmh(self, trajectory, calibration) -> None:
        """Spec section 23: km/h only exists once a homography does."""
        profile = estimate_speed(trajectory, homography=calibration).to_dict()
        assert profile["release_speed"]["unit"] == "km/h"
        assert profile["release_speed"]["calibrated"] is True
        assert profile["release_speed"]["value"] > 0

    def test_a_faster_ball_measures_faster(self) -> None:
        slow = BallTrajectory(
            0, [BallPoint(i, i / FPS, i * 5.0, 500.0, 0.6) for i in range(20)]
        )
        fast = BallTrajectory(
            1, [BallPoint(i, i / FPS, i * 25.0, 500.0, 0.6) for i in range(20)]
        )
        assert estimate_speed(fast).mean_speed_px_s > estimate_speed(slow).mean_speed_px_s

    def test_speed_of_a_known_displacement(self) -> None:
        # 30 px per frame at 30 fps = 900 px/s.
        points = [BallPoint(i, i / FPS, i * 30.0, 500.0, 0.6) for i in range(20)]
        profile = estimate_speed(BallTrajectory(0, points))
        assert profile.mean_speed_px_s == pytest.approx(900.0, rel=0.05)

    def test_empty_trajectory_yields_a_zero_profile_not_an_error(self) -> None:
        profile = estimate_speed(BallTrajectory(trajectory_id=0))
        assert profile.mean_speed_px_s == 0.0

    def test_a_single_outlier_does_not_dominate(self) -> None:
        """One mis-associated detection implies an absurd ball speed twice —
        the jump out to the bad point and the jump back — so the robust trim
        has to remove both, not just the larger one."""
        clean = [BallPoint(i, i / FPS, i * 20.0, 500.0, 0.6) for i in range(30)]
        corrupted = list(clean)
        corrupted[15] = BallPoint(15, 15 / FPS, 9000.0, 500.0, 0.6)

        expected = estimate_speed(BallTrajectory(0, clean)).mean_speed_px_s
        actual = estimate_speed(BallTrajectory(1, corrupted)).mean_speed_px_s
        assert actual == pytest.approx(expected, rel=0.15), (
            f"one bad detection moved the mean from {expected:.0f} to {actual:.0f} px/s"
        )

    def test_trimming_does_not_bias_a_clean_trajectory(self) -> None:
        """The outlier filter must not quietly shave real speed off a ball
        that simply accelerates."""
        points = [
            BallPoint(i, i / FPS, 0.5 * i * i + 10.0 * i, 500.0, 0.6) for i in range(25)
        ]
        profile = estimate_speed(BallTrajectory(0, points))
        assert profile.max_speed_px_s > profile.mean_speed_px_s

    def test_release_is_not_measured_from_the_ball_in_the_hand(self) -> None:
        """The trajectory does not begin at release, and the code must not
        assume it does.

        The tracker picks the ball up wherever it first becomes visible, which
        for a front-on camera is in the bowler's hand during the delivery
        stride. Averaging the *first* few steps therefore measures a ball
        being carried, not a ball being bowled. On ``cover_0006`` that put the
        reported release speed at 2.9 km/h.
        """
        held = [BallPoint(i, i / FPS, 600.0 + i * 0.4, 300.0, 0.6) for i in range(8)]
        bowled = [
            BallPoint(8 + i, (8 + i) / FPS, 603.2 + i * 40.0, 300.0 + i * 12.0, 0.6)
            for i in range(14)
        ]
        profile = estimate_speed(BallTrajectory(0, held + bowled))

        carried = 0.4 * FPS
        assert profile.release_speed_px_s > 20 * carried, (
            f"release speed {profile.release_speed_px_s:.0f} px/s is in the range of "
            f"the ball being carried ({carried:.0f} px/s), not bowled"
        )
        assert profile.release_speed_px_s > profile.mean_speed_px_s, (
            "the release phase is the fastest part of a delivery"
        )

    def test_a_long_occlusion_gap_does_not_outweigh_a_single_frame(self) -> None:
        """Steps are not equally weighted evidence; they are weighted by time."""
        # Eight frames of steady 20 px/frame, then one step across a 10-frame
        # occlusion at the same real speed. An unweighted mean would let the
        # gap-spanning step count once; a time-weighted mean lets it count for
        # the ten frames it actually covers. Either way the answer is the same
        # speed — which is the point: the weighting must not distort a
        # trajectory that never changed pace.
        points = [BallPoint(i, i / FPS, i * 20.0, 500.0, 0.6) for i in range(9)]
        points.append(BallPoint(19, 19 / FPS, 19 * 20.0, 500.0, 0.6))
        profile = estimate_speed(BallTrajectory(0, points))
        assert profile.mean_speed_px_s == pytest.approx(20.0 * FPS, rel=0.02)

    def test_analyse_trajectory_bundles_speed_bounces_and_quality(self, trajectory) -> None:
        analysis = analyse_trajectory(trajectory)
        assert analysis["trajectory_id"] == trajectory.trajectory_id
        assert 0.0 <= analysis["detection_rate"] <= 1.0
        assert "speed" in analysis and "bounces" in analysis
        json.dumps(analysis)  # must survive the API boundary

    def test_analyse_trajectory_carries_the_path_itself(self, trajectory) -> None:
        """The chart renderer and the dashboard draw from this payload, so a
        summary without the points leaves them with nothing to plot."""
        analysis = analyse_trajectory(trajectory)
        assert len(analysis["points"]) == len(trajectory.points)
        assert {"x", "y", "frame", "interpolated"} <= set(analysis["points"][0])


class TestImplausibleCalibratedSpeed:
    """A homography that implies an impossible speed is not a measurement.

    The ground plane is the only plane a pitch homography knows, so a ball in
    the air projects as though it were rolling along the pitch and reads as
    having travelled much further than it did. Near the far end of the pitch,
    where a few pixels span metres, that inflation is unbounded. The system
    already documents the effect; these tests pin that it also refuses to
    publish a km/h number once the effect has clearly taken over.
    """

    def _ball_crossing_the_pitch_in(self, seconds: float, calibration) -> BallTrajectory:
        return make_pitch_length_trajectory(calibration, seconds)

    def test_a_plausible_delivery_still_reports_kmh(self, calibration) -> None:
        """The guard must not swallow the feature it protects.

        ~19 m in 0.55 s is about 125 km/h — an ordinary fast-medium delivery.
        """
        profile = estimate_speed(
            self._ball_crossing_the_pitch_in(0.55, calibration), homography=calibration
        )
        assert profile.calibrated is True
        assert profile.implausible_kmh is None
        assert 90 < profile.release_speed_kmh < MAX_PLAUSIBLE_BALL_KMH

    def test_an_impossible_speed_is_refused_rather_than_published(
        self, calibration
    ) -> None:
        """Crossing the pitch in a twentieth of a second is not a cricket ball."""
        profile = estimate_speed(
            self._ball_crossing_the_pitch_in(0.05, calibration), homography=calibration
        )
        assert profile.calibrated is False, "no km/h figure is published"
        assert profile.release_speed_kmh is None
        assert profile.implausible_kmh > MAX_PLAUSIBLE_BALL_KMH

    def test_the_refusal_is_explained_not_silent(self, calibration) -> None:
        """A missing number invites the reader to assume calibration failed.

        It did not: the calibration was supplied and applied, and its answer
        was rejected. The output has to say which, or the refusal reads as the
        uncalibrated case and the reader draws the wrong conclusion.
        """
        payload = estimate_speed(
            self._ball_crossing_the_pitch_in(0.05, calibration), homography=calibration
        ).to_dict()

        rejection = payload["calibration_rejected"]
        assert rejection["reason"] == "ground_plane_projection_implausible"
        assert rejection["kmh"] > rejection["limit_kmh"]
        assert "km/h" in payload["release_speed"]["note"]
        assert payload["release_speed"]["unit"] == "px/s", (
            "the image-plane number is still true and is still reported"
        )

    def test_no_rejection_key_when_nothing_was_rejected(
        self, trajectory, calibration
    ) -> None:
        payload = estimate_speed(trajectory, homography=calibration).to_dict()
        assert "calibration_rejected" not in payload


class TestCalibration:
    def test_round_trips_a_known_landmark(self, calibration: PitchCalibration) -> None:
        """The whole point of the homography: image pixels back to metres."""
        image_x, image_y = calibration.landmarks["striker_crease_left"]
        world = calibration.to_world(image_x, image_y)
        expected = PITCH_LANDMARKS["striker_crease_left"]
        assert world[0] == pytest.approx(expected[0], abs=0.05)
        assert world[1] == pytest.approx(expected[1], abs=0.05)

    def test_image_and_world_transforms_are_inverses(self, calibration: PitchCalibration) -> None:
        x, y = 960.0, 700.0
        wx, wy = calibration.to_world(x, y)
        bx, by = calibration.to_image(wx, wy)
        assert bx == pytest.approx(x, abs=1.0)
        assert by == pytest.approx(y, abs=1.0)

    def test_crease_to_crease_measures_the_right_distance(
        self, calibration: PitchCalibration
    ) -> None:
        """The strongest available sanity check.

        A pitch is 20.12 m *stump to stump*, but the two popping creases are
        1.22 m in front of their stumps at each end, so crease to crease is
        17.68 m. Asserting 20.12 here would enshrine the very error this
        distinction exists to prevent: a calibration built from crease points
        placed on the stump lines fits perfectly, reports a near-zero
        reprojection error, and overstates every speed by 14%.
        """
        near = calibration.landmarks["striker_crease_left"]
        far = calibration.landmarks["bowler_crease_left"]
        distance = calibration.distance_m(tuple(near), tuple(far))
        assert distance == pytest.approx(CREASE_TO_CREASE_M, rel=0.02)
        assert distance < PITCH_LENGTH_M

    def test_stump_to_stump_measures_twenty_metres(
        self, calibration: PitchCalibration
    ) -> None:
        """And the stump line, projected through the same homography, is 20.12 m."""
        striker = calibration.to_image(*PITCH_LANDMARKS["striker_stumps"])
        bowler = calibration.to_image(*PITCH_LANDMARKS["bowler_stumps"])
        assert calibration.distance_m(striker, bowler) == pytest.approx(
            PITCH_LENGTH_M, rel=0.02
        )

    def test_fewer_than_four_points_is_rejected(self) -> None:
        """Three points cannot determine a homography; accepting them would
        produce confident nonsense."""
        with pytest.raises(ValueError, match="4"):
            PitchCalibration.from_points(
                {
                    "striker_crease_left": (700.0, 950.0),
                    "striker_crease_right": (1220.0, 950.0),
                    "bowler_crease_left": (890.0, 380.0),
                }
            )

    def test_unknown_landmark_names_are_ignored_not_fatal(self) -> None:
        calibration = PitchCalibration.from_points(
            {
                "striker_crease_left": (700.0, 950.0),
                "striker_crease_right": (1220.0, 950.0),
                "bowler_crease_right": (1030.0, 380.0),
                "bowler_crease_left": (890.0, 380.0),
                "not_a_landmark": (0.0, 0.0),
            }
        )
        assert calibration.n_points == 4

    def test_save_and_load_round_trip(self, calibration: PitchCalibration, tmp_path) -> None:
        path = calibration.save(tmp_path / "calibration.json")
        restored = PitchCalibration.load(path)
        assert restored.matrix == calibration.matrix
        assert restored.to_world(960.0, 700.0) == pytest.approx(
            calibration.to_world(960.0, 700.0)
        )

    def test_reprojection_error_is_reported(self, calibration: PitchCalibration) -> None:
        """A calibration is only as trustworthy as its residual, so it must
        travel with one."""
        assert calibration.reprojection_error_px < 5.0
        assert "reprojection_error_px" in calibration.to_dict()

    def test_pitch_map_coordinates_convert_bounces_to_metres(
        self, calibration: PitchCalibration
    ) -> None:
        bounces = [(960.0, 700.0), (900.0, 750.0)]
        mapped = pitch_map_coordinates(bounces, calibration)
        assert len(mapped) == 2
        for entry in mapped:
            assert entry["calibrated"] is True
            assert entry["length"] and entry["line"]
            assert isinstance(entry["distance_from_striker_m"], float)

    def test_pitch_map_without_calibration_returns_no_line_or_length(self) -> None:
        """Spec section 38: physical line/length needs real coordinates."""
        mapped = pitch_map_coordinates([(960.0, 700.0)], None, frame_shape=(1080, 1920))
        assert mapped[0]["length"] is None
        assert mapped[0]["line"] is None
        assert mapped[0]["calibrated"] is False
        assert "note" in mapped[0]
        assert 0.0 <= mapped[0]["normalised_x"] <= 1.0


class TestLineAndLength:
    @pytest.mark.parametrize(
        "distance_m,expected",
        [
            (0.5, "yorker"),
            (2.0, "full"),
            (4.5, "good"),
            (7.0, "back_of_length"),
            (12.0, "short"),
            (-1.0, "beyond_stumps"),
        ],
    )
    def test_length_bands(self, distance_m: float, expected: str) -> None:
        assert classify_length(distance_m) == expected

    def test_length_bands_are_monotonic(self) -> None:
        """Adjacent bands must not interleave as the ball pitches further up."""
        order = ["yorker", "full", "good", "back_of_length", "short"]
        seen = [classify_length(d) for d in [0.3, 1.0, 2.5, 5.0, 8.0, 11.0, 14.0]]
        indices = [order.index(name) for name in seen if name in order]
        assert indices == sorted(indices), seen

    def test_line_is_symmetric_about_the_stumps(self) -> None:
        assert classify_line(0.0) == "stumps"
        assert classify_line(-1.5) == "wide_leg"
        assert classify_line(1.5) == "wide_off"
        assert classify_line(-0.3) == "leg_side"
        assert classify_line(0.3) == "off_side"

    def test_line_never_returns_none(self) -> None:
        for x in (-3.0, -0.2, 0.0, 0.2, 3.0):
            assert isinstance(classify_line(x), str)


def test_ball_speed_kmh_is_physically_plausible(calibration: PitchCalibration) -> None:
    """End-to-end sanity: a ball crossing the pitch in ~0.6 s is fast but not
    relativistic. Catching an order-of-magnitude unit error is the point."""
    near = calibration.to_image(0.0, 1.0)
    far = calibration.to_image(0.0, 18.0)
    n = 18
    points = [
        BallPoint(
            i,
            i / FPS,
            far[0] + (near[0] - far[0]) * i / (n - 1),
            far[1] + (near[1] - far[1]) * i / (n - 1),
            0.6,
        )
        for i in range(n)
    ]
    profile = estimate_speed(BallTrajectory(0, points), homography=calibration)
    speed = profile.to_dict()["mean_speed"]["value"]
    assert 20.0 < speed < 250.0, f"{speed} km/h is not a cricket ball"
    assert not math.isnan(speed)


class TestTrackerAccounting:
    """An empty ball result must say where the detections went.

    "0 trajectories from 78 detections" is unreadable on its own: it could mean
    the detector fired intermittently across a video (nothing the tracker can
    fix) or that the association gate is rejecting real detections (a bug). The
    tracker keeps the tally that tells them apart.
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

    def test_isolated_detections_are_reported_not_silently_dropped(self) -> None:
        """One detection per scene: no path is possible, and the count says so."""
        from cricketvision.ball.tracker import track_ball

        # Six detections, each 40 frames from the next — six runs of one point.
        scattered = [(i * 40, (100.0 + i * 5, 200.0)) for i in range(6)]
        trajectories, stats = track_ball(
            self._detections(scattered), fps=25.0, return_stats=True
        )

        assert trajectories == []
        assert stats["accepted"] == 6
        assert stats["segments"] == 6
        assert stats["segments_too_short"] == 6
        # Nothing was thrown away by the gate, so this is a detector problem.
        assert stats["rejected_by_gate"] == 0

    def test_a_real_flight_is_accepted_and_counted(self) -> None:
        from cricketvision.ball.tracker import track_ball

        flight = [(i, (100.0 + i * 12, 200.0 + i * 6)) for i in range(12)]
        trajectories, stats = track_ball(
            self._detections(flight), fps=25.0, return_stats=True
        )

        assert len(trajectories) == 1
        assert stats["accepted"] == 12
        assert stats["segments"] == 1
        assert stats["segments_too_short"] == 0

    def test_a_detection_across_the_frame_is_counted_as_gated_out(self) -> None:
        """A false positive on a sightscreen must be attributed to the gate."""
        from cricketvision.ball.tracker import track_ball

        flight = [(i, (100.0 + i * 12, 200.0 + i * 6)) for i in range(12)]
        flight.append((6, (1800.0, 60.0)))  # far from the predicted position
        trajectories, stats = track_ball(
            self._detections(flight), fps=25.0, return_stats=True
        )

        assert len(trajectories) == 1
        assert stats["candidates"] == 13
        assert stats["accepted"] == 12

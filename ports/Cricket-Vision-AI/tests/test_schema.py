"""The shared data contract: geometry, tracks, trajectories and estimates."""

from __future__ import annotations

import json
import math

import pytest

from cricketvision.constants import CLASS_NAMES
from cricketvision.schema import (
    BallPoint,
    BallTrajectory,
    BBox,
    Delivery,
    Detection,
    Estimate,
    Keypoint,
    PoseFrame,
    ShotPrediction,
    Track,
    TrackPoint,
)


class TestBBox:
    def test_derived_geometry(self) -> None:
        box = BBox(10, 20, 110, 220)
        assert box.width == 100
        assert box.height == 200
        assert box.area == 20000
        assert box.centre == (60, 120)

    def test_inverted_box_is_normalised(self) -> None:
        """A detector can emit x2 < x1; a negative area would poison every
        downstream IoU and area comparison."""
        box = BBox(110, 220, 10, 20)
        assert box.as_xyxy() == (10, 20, 110, 220)
        assert box.area > 0

    def test_foot_is_bottom_centre(self) -> None:
        """Movement analytics tracks feet, not box centres: box height changes
        when a player crouches, which would read as vertical movement."""
        box = BBox(0, 0, 100, 200)
        assert box.foot == (50.0, 200.0)

    def test_yolo_round_trip(self) -> None:
        original = BBox(100, 200, 300, 500)
        cx, cy, w, h = original.to_yolo(1920, 1080)
        assert 0 <= cx <= 1 and 0 <= cy <= 1
        restored = BBox.from_yolo(cx, cy, w, h, 1920, 1080)
        for a, b in zip(original.as_xyxy(), restored.as_xyxy(), strict=True):
            assert a == pytest.approx(b, abs=1e-6)

    def test_iou_identical_and_disjoint(self) -> None:
        a = BBox(0, 0, 100, 100)
        assert a.iou(a) == pytest.approx(1.0)
        assert a.iou(BBox(200, 200, 300, 300)) == 0.0

    def test_iou_half_overlap(self) -> None:
        a, b = BBox(0, 0, 100, 100), BBox(50, 0, 150, 100)
        # intersection 5000, union 15000
        assert a.iou(b) == pytest.approx(1 / 3)

    def test_zero_area_boxes_do_not_divide_by_zero(self) -> None:
        assert BBox(5, 5, 5, 5).iou(BBox(5, 5, 5, 5)) == 0.0

    def test_clipped_stays_inside_the_frame(self) -> None:
        box = BBox(-50, -50, 5000, 5000).clipped(1920, 1080)
        assert box.x1 >= 0 and box.y1 >= 0
        assert box.x2 <= 1919 and box.y2 <= 1079

    def test_expanded_grows_symmetrically(self) -> None:
        box = BBox(100, 100, 200, 200).expanded(0.5)
        assert box.width == pytest.approx(200)
        assert box.centre == (150, 150)


class TestDetection:
    def test_class_name_maps_through_the_ontology(self) -> None:
        assert Detection(0, 0, 0.9, BBox(0, 0, 1, 1)).class_name == "ball"
        assert Detection(0, 1, 0.9, BBox(0, 0, 1, 1)).class_name == "batsman"

    def test_unknown_class_id_does_not_crash(self) -> None:
        assert Detection(0, 99, 0.9, BBox(0, 0, 1, 1)).class_name == "class_99"

    def test_role_overrides_the_detector_class_for_display(self) -> None:
        """A COCO 'person' promoted to 'batsman' by role assignment must show
        as batsman while keeping its original class for provenance."""
        detection = Detection(0, 3, 0.9, BBox(0, 0, 1, 1), role="batsman")
        assert detection.class_name == "fielder"
        assert detection.label == "batsman"

    def test_to_dict_is_json_serialisable(self) -> None:
        payload = Detection(7, 0, 0.812345, BBox(1, 2, 3, 4), track_id=3).to_dict()
        assert json.loads(json.dumps(payload))["confidence"] == pytest.approx(0.8123, abs=1e-4)


class TestTrack:
    def test_empty_track_reports_sentinel_frames(self) -> None:
        track = Track(track_id=1, class_id=1)
        assert track.first_frame == -1
        assert track.last_frame == -1
        assert track.length == 0

    def test_frame_range_and_display_name(self, batsman_track: Track) -> None:
        assert batsman_track.first_frame == 0
        assert batsman_track.last_frame == 119
        assert batsman_track.length == 120
        assert batsman_track.display_name == "Batsman #1"

    def test_role_changes_the_display_name(self) -> None:
        track = Track(track_id=4, class_id=3, role="wicket_keeper")
        assert track.label == "wicket_keeper"
        assert track.display_name == "Wicket Keeper #4"


class TestBallTrajectory:
    def test_detection_rate_counts_only_observed_points(self) -> None:
        points = [
            BallPoint(i, i / 30, float(i), 100.0, 0.5, interpolated=i in (2, 3))
            for i in range(10)
        ]
        trajectory = BallTrajectory(trajectory_id=0, points=points)
        assert trajectory.observed_count == 8
        assert trajectory.detection_rate == pytest.approx(0.8)

    def test_empty_trajectory_has_zero_rate_not_a_zero_division(self) -> None:
        assert BallTrajectory(trajectory_id=0).detection_rate == 0.0

    def test_to_dict_marks_interpolated_points(self) -> None:
        """The dashboard draws reconstructed points hollow, so the flag has to
        survive serialisation."""
        trajectory = BallTrajectory(
            0, [BallPoint(0, 0.0, 1.0, 2.0, 0.4, interpolated=True)]
        )
        assert trajectory.to_dict()["points"][0]["interpolated"] is True


class TestPose:
    def test_keypoint_visibility_threshold(self) -> None:
        assert Keypoint("nose", 0, 0, 0.31).visible
        assert not Keypoint("nose", 0, 0, 0.29).visible

    def test_keypoint_lookup_by_name(self, pose_frames: list[PoseFrame]) -> None:
        pose = pose_frames[0]
        assert pose.keypoint("left_wrist") is not None
        assert pose.keypoint("tail") is None

    def test_mean_confidence_of_empty_pose(self) -> None:
        assert PoseFrame(frame=0, track_id=None).mean_confidence == 0.0


class TestShotPrediction:
    def test_top_k_is_sorted_descending(self) -> None:
        shot = ShotPrediction(
            0, 0, 10, 0.0, 0.33, "cover", 0.6,
            probabilities={"cover": 0.6, "pull": 0.3, "sweep": 0.1},
        )
        assert [name for name, _ in shot.top_k] == ["cover", "pull", "sweep"]


class TestDelivery:
    def test_runs_default_to_none_not_zero(self) -> None:
        """Zero would silently claim a dot ball was observed. Runs are never
        inferred from video, so 'unknown' must be representable."""
        delivery = Delivery(0, 0, 30, 0.0, 1.0)
        assert delivery.runs is None
        assert delivery.to_dict()["runs"] is None

    def test_to_dict_is_json_serialisable(self, deliveries: list[Delivery]) -> None:
        json.dumps([d.to_dict() for d in deliveries])


class TestEstimate:
    def test_uncalibrated_value_is_not_physical_and_says_so(self) -> None:
        estimate = Estimate(value=940.0, unit="px/s", calibrated=False)
        assert not estimate.is_physical
        assert "Uncalibrated" in estimate.to_dict()["note"]

    def test_calibrated_value_carries_no_warning(self) -> None:
        estimate = Estimate(value=132.4, unit="km/h", calibrated=True)
        assert estimate.is_physical
        assert estimate.to_dict()["note"] == ""

    def test_unit_always_travels_with_the_value(self) -> None:
        payload = Estimate(value=1.0, unit="m").to_dict()
        assert {"value", "unit", "calibrated", "confidence", "note"} <= set(payload)


def test_class_names_match_track_class_ids() -> None:
    """Track/Detection resolve names by index, so the enum and the list must
    stay aligned or every label silently shifts by one."""
    for index, name in enumerate(CLASS_NAMES):
        assert Track(track_id=0, class_id=index).class_name == name


def test_trackpoint_serialisation_rounds_without_losing_frame_identity() -> None:
    point = TrackPoint(41, 41 / 30, 123.456789, 234.5, 60.0, 170.0, 0.87654321)
    payload = point.to_dict()
    assert payload["frame"] == 41
    assert payload["x"] == pytest.approx(123.46, abs=0.01)
    assert not math.isnan(payload["timestamp"])

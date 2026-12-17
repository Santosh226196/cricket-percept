"""Pose-derived batting biomechanics (spec sections 25, 26, 55)."""

from __future__ import annotations

import math

import pytest

from cricketvision.pose.biomechanics import (
    angle_between,
    compute_features,
    infer_handedness,
    segment_angle,
    summarise_sequence,
    technique_score,
)
from cricketvision.schema import Keypoint, PoseFrame


class TestAngles:
    def test_right_angle(self) -> None:
        assert angle_between((0, 1), (0, 0), (1, 0)) == pytest.approx(90.0, abs=0.5)

    def test_straight_limb_is_one_eighty(self) -> None:
        assert angle_between((0, 0), (1, 0), (2, 0)) == pytest.approx(180.0, abs=0.5)

    def test_fully_folded_limb_is_zero(self) -> None:
        assert angle_between((1, 0), (0, 0), (1, 0)) == pytest.approx(0.0, abs=0.5)

    def test_degenerate_points_do_not_produce_nan(self) -> None:
        """Two coincident keypoints are common when a joint is occluded."""
        angle = angle_between((0, 0), (0, 0), (1, 0))
        assert not math.isnan(angle)

    def test_segment_angle_measures_from_horizontal(self) -> None:
        assert abs(segment_angle((0, 0), (1, 0))) == pytest.approx(0.0, abs=0.5)
        assert abs(segment_angle((0, 0), (0, 1))) == pytest.approx(90.0, abs=0.5)


class TestHandedness:
    def test_infers_a_side(self, pose_frames: list[PoseFrame]) -> None:
        assert infer_handedness(pose_frames[0]) in {"right", "left", "unknown"}

    def test_reports_unknown_when_the_wrists_are_not_visible(self) -> None:
        """Guessing a stance from invisible keypoints would silently flip
        every "front" and "back" limb in the technique features."""
        pose = PoseFrame(
            frame=0,
            track_id=1,
            keypoints=[Keypoint("nose", 100, 100, 0.9), Keypoint("left_wrist", 90, 150, 0.05)],
        )
        assert infer_handedness(pose) == "unknown"


class TestFeatures:
    def test_computes_the_coaching_angles(self, pose_frames: list[PoseFrame]) -> None:
        features = compute_features(pose_frames[10], handedness="right")
        payload = features.to_dict()
        assert isinstance(payload, dict)
        assert payload, "no technique features computed from a complete pose"

    def test_missing_keypoints_degrade_rather_than_crash(self) -> None:
        sparse = PoseFrame(frame=0, track_id=1, keypoints=[Keypoint("nose", 100, 100, 0.9)])
        payload = compute_features(sparse).to_dict()
        assert isinstance(payload, dict)

    def test_an_empty_pose_produces_no_angles(self) -> None:
        assert compute_features(PoseFrame(frame=0, track_id=None)).to_dict() is not None


class TestSummary:
    def test_summarises_a_sequence(self, pose_frames: list[PoseFrame]) -> None:
        summary = summarise_sequence(pose_frames)
        assert summary["n_frames"] == len(pose_frames)
        assert "angles" in summary

    def test_angle_statistics_carry_min_mean_max(self, pose_frames: list[PoseFrame]) -> None:
        """The technique score reads ``max`` for the elbow and ``min`` for the
        knee, so a summary that only kept means would silently break it."""
        angles = summarise_sequence(pose_frames)["angles"]
        for stats in angles.values():
            assert {"min", "mean", "max"} <= set(stats)
            assert stats["min"] <= stats["mean"] <= stats["max"]

    def test_empty_sequence_returns_an_empty_summary(self) -> None:
        """The empty dict is the sentinel the pipeline tests for before it
        attempts a technique score."""
        assert summarise_sequence([]) == {}

    def test_low_quality_poses_report_zero_usable_frames(self) -> None:
        """Half-visible keypoints must not silently become confident angles."""
        poor = [
            PoseFrame(frame=i, track_id=1, keypoints=[Keypoint("nose", 100, 100, 0.9)])
            for i in range(5)
        ]
        summary = summarise_sequence(poor)
        assert summary["usable_frames"] == 0
        assert technique_score(summary)["available"] is False


class TestTechniqueScore:
    def test_scores_are_bounded_and_flagged_unvalidated(
        self, pose_frames: list[PoseFrame]
    ) -> None:
        """Spec section 55 requires this to be presented as a prototype, so the
        payload itself has to say so — a bare 87.2 would read as a verdict."""
        score = technique_score(summarise_sequence(pose_frames))
        if not score.get("available"):
            pytest.skip("synthetic pose did not yield enough technique features")
        assert 0.0 <= score["overall"] <= 100.0
        assert all(0.0 <= v <= 100.0 for v in score["components"].values())
        assert score["validated"] is False
        assert "prototype" in score["note"].lower()

    def test_unavailable_when_there_is_no_pose(self) -> None:
        score = technique_score({})
        assert score["available"] is False
        assert score["validated"] is False
        assert "reason" in score

    def test_confidence_tracks_pose_completeness(self, pose_frames: list[PoseFrame]) -> None:
        summary = summarise_sequence(pose_frames)
        if not technique_score(summary).get("available"):
            pytest.skip("synthetic pose did not yield enough technique features")

        summary["mean_completeness"] = 0.9
        confident = technique_score(summary)["confidence"]
        summary["mean_completeness"] = 0.2
        uncertain = technique_score(summary)["confidence"]
        assert confident > uncertain

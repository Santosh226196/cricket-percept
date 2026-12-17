"""Batting, bowling, movement, statistics, comparison and the outcome model.

Spec sections 33-39, 52-56. The invariant these tests exist to protect: a
metric that needs runs must be absent, not zero, until a human supplies runs —
a zeroed strike rate is a fabricated scorecard.
"""

from __future__ import annotations

import json

import pytest

from cricketvision.analytics.batting import (
    batting_summary,
    shot_distribution,
    shot_timeline,
    shot_transitions,
)
from cricketvision.analytics.bowling import bowling_summary, consistency_score
from cricketvision.analytics.comparison import PlayerProfile, compare_players
from cricketvision.analytics.movement import (
    analyse_movement,
    fielding_positions,
    movement_heatmap,
    team_movement_summary,
)
from cricketvision.analytics.outcome_model import (
    ShotOutcomeModel,
    ShotRecommendationModel,
)
from cricketvision.analytics.statistics import (
    build_delivery_table,
    exploratory_analysis,
    full_analysis,
    save_delivery_table,
)
from helpers import make_pitch_length_trajectory

# ---------------------------------------------------------------------------
# Batting
# ---------------------------------------------------------------------------


class TestShotDistribution:
    def test_shares_sum_to_one_hundred(self, shots) -> None:
        distribution = shot_distribution(shots)
        assert sum(distribution.values()) == pytest.approx(100.0, abs=0.5)

    def test_counts_repeats(self, shots) -> None:
        # The fixture plays 'cover' twice out of five shots.
        assert shot_distribution(shots)["cover"] == pytest.approx(40.0)

    def test_empty_input_is_empty_not_a_zero_division(self) -> None:
        assert shot_distribution([]) == {}


class TestBattingSummary:
    def test_counts_shots_without_needing_runs(self, shots, deliveries) -> None:
        summary = batting_summary(shots, deliveries, track_id=1).to_dict()
        assert summary["shots_classified"] == len(shots)
        assert summary["shot_distribution"]

    def test_run_metrics_are_none_until_runs_are_supplied(self, shots, deliveries) -> None:
        """The central honesty guarantee. ``None`` means unknown; 0 would be a
        claim that the batsman scored nothing."""
        summary = batting_summary(shots, deliveries, track_id=1).to_dict()
        assert summary["runs"] is None
        assert summary["strike_rate"] is None
        assert summary["fours"] is None
        assert summary["runs_available"] is False
        assert "does not infer runs" in summary["note"]

    def test_run_metrics_appear_once_runs_are_supplied(
        self, shots, scored_deliveries
    ) -> None:
        summary = batting_summary(shots, scored_deliveries, track_id=1).to_dict()
        assert summary["runs"] == 13  # 4 + 1 + 0 + 6 + 2
        assert summary["fours"] == 1
        assert summary["sixes"] == 1
        assert summary["strike_rate"] == pytest.approx(100.0 * 13 / 5, abs=0.5)
        assert summary["runs_available"] is True

    def test_partial_run_coverage_is_reported(self, shots, deliveries) -> None:
        """Two of five deliveries scored: the strike rate is real but computed
        from 40% of the innings, and the payload has to say which."""
        deliveries[0].runs = 4
        deliveries[1].runs = 1
        summary = batting_summary(shots, deliveries, track_id=1).to_dict()
        assert summary["runs"] == 5
        assert summary["runs_coverage_pct"] == pytest.approx(40.0, abs=0.1)

    def test_attacking_and_defensive_shares_are_complementary(self, shots, deliveries) -> None:
        summary = batting_summary(shots, deliveries, track_id=1).to_dict()
        total = summary["attacking_shot_pct"] + summary["defensive_shot_pct"]
        assert total == pytest.approx(100.0, abs=0.5)

    def test_display_names_are_used_in_the_distribution(self, shots, deliveries) -> None:
        summary = batting_summary(shots, deliveries, track_id=1).to_dict()
        assert "Cover Drive" in summary["shot_distribution"]

    def test_empty_input_produces_an_empty_summary(self) -> None:
        summary = batting_summary([], [], track_id=None).to_dict()
        assert summary["shots_classified"] == 0
        assert summary["runs"] is None

    def test_shot_stats_report_effectiveness_only_where_runs_exist(
        self, shots, scored_deliveries
    ) -> None:
        """Spec section 36's effectiveness table, with the same rule applied
        per shot type rather than only in aggregate."""
        summary = batting_summary(shots, scored_deliveries, track_id=1).to_dict()
        for stat in summary["shot_stats"]:
            if stat["runs_available"]:
                assert stat["average_runs"] is not None
                assert stat["balls_with_runs"] > 0
            else:
                assert stat["average_runs"] is None
                assert stat["boundary_pct"] is None


class TestShotTimeline:
    def test_is_chronological(self, shots) -> None:
        timeline = shot_timeline(shots)
        assert [row["time"] for row in timeline] == sorted(row["time"] for row in timeline)

    def test_marks_attacking_shots(self, shots) -> None:
        timeline = shot_timeline(shots)
        by_key = {row["shot_key"]: row["attacking"] for row in timeline}
        assert by_key["cover"] is True
        assert by_key["defense"] is False

    def test_transitions_count_consecutive_pairs(self, shots) -> None:
        """Shot selection is not independent; this matrix is what makes the
        dependence visible."""
        transitions = shot_transitions(shots)
        total = sum(sum(row.values()) for row in transitions.values())
        assert total == len(shots) - 1


# ---------------------------------------------------------------------------
# Bowling
# ---------------------------------------------------------------------------


class TestBowlingSummary:
    def test_uncalibrated_speeds_stay_in_pixels(self, trajectories, deliveries) -> None:
        summary = bowling_summary(
            trajectories, deliveries, frame_shape=(1080, 1920), track_id=2
        ).to_dict()
        assert summary["calibrated"] is False
        assert summary["mean_speed"]["unit"] == "px/s"
        assert "Uncalibrated" in summary["note"]

    def test_calibrated_speeds_become_kmh(self, trajectories, deliveries, calibration) -> None:
        summary = bowling_summary(
            trajectories,
            deliveries,
            calibration=calibration,
            frame_shape=(1080, 1920),
            track_id=2,
        ).to_dict()
        assert summary["calibrated"] is True
        assert summary["mean_speed"]["unit"] == "km/h"
        assert summary["note"] is None

    def test_a_refused_projection_is_never_published_as_kmh(
        self, deliveries, calibration
    ) -> None:
        """The bug this pins put 2,736 px/s on the dashboard as 2,736 km/h.

        When the ground-plane projection is refused (``ball.speed`` rejects a
        speed no cricket ball reaches), the trajectory still has a perfectly
        good image-plane figure — and the old code appended that pixel number
        to the same list while labelling the unit from whether a calibration
        *existed*. The number was true; the unit was a fabrication, and it was
        the more visible half.
        """
        impossible = make_pitch_length_trajectory(calibration, 0.05)
        summary = bowling_summary(
            [impossible], deliveries, calibration=calibration,
            frame_shape=(1080, 1920), track_id=2,
        ).to_dict()

        assert summary["calibrated"] is True, "the homography was supplied and still maps the ground"
        assert summary["speed_calibrated"] is False
        assert summary["speeds_rejected"] == 1
        assert summary["mean_speed"]["unit"] == "px/s"
        assert summary["mean_speed"]["calibrated"] is False
        assert summary["max_speed"]["unit"] == "px/s"
        assert summary["mean_speed"]["value"] < 1e5

    def test_the_fallback_to_pixels_says_why(self, deliveries, calibration) -> None:
        """Falling back silently reads as an uncalibrated camera, which is a
        different fact about the video than the one that occurred."""
        summary = bowling_summary(
            [make_pitch_length_trajectory(calibration, 0.05)], deliveries,
            calibration=calibration, frame_shape=(1080, 1920),
        ).to_dict()
        assert "Uncalibrated" not in (summary["note"] or "")
        assert "ground plane" in summary["note"]
        assert "Line and length are calibrated" in summary["note"]

    def test_one_bad_trajectory_does_not_cost_the_others_their_units(
        self, deliveries, calibration
    ) -> None:
        """A reel contains more than one delivery, and one airborne ball is not
        a reason to demote every other measurement to pixels."""
        summary = bowling_summary(
            [
                make_pitch_length_trajectory(calibration, 0.55, 0),
                make_pitch_length_trajectory(calibration, 0.60, 1),
                make_pitch_length_trajectory(calibration, 0.05, 2),
            ],
            deliveries,
            calibration=calibration,
            frame_shape=(1080, 1920),
        ).to_dict()

        assert summary["speed_calibrated"] is True
        assert summary["mean_speed"]["unit"] == "km/h"
        assert len(summary["speed_samples"]) == 2, "the refused trajectory is left out"
        assert summary["speeds_rejected"] == 1
        assert "left out of the speed average" in summary["note"]
        assert summary["mean_speed"]["value"] < 200

    def test_line_and_length_require_calibration(self, trajectories, deliveries) -> None:
        """Spec section 38: 'good length' is a distance in metres. Without a
        homography there is nothing to measure it against."""
        summary = bowling_summary(
            trajectories, deliveries, frame_shape=(1080, 1920)
        ).to_dict()
        assert summary["length_distribution"] == {}
        assert summary["line_distribution"] == {}

    def test_economy_is_none_without_runs(self, trajectories, deliveries) -> None:
        summary = bowling_summary(trajectories, deliveries).to_dict()
        assert summary["economy"] is None
        assert summary["runs_conceded"] is None
        assert summary["dot_balls"] is None

    def test_economy_appears_with_runs(self, trajectories, scored_deliveries) -> None:
        summary = bowling_summary(trajectories, scored_deliveries).to_dict()
        assert summary["runs_conceded"] == 13
        assert summary["dot_balls"] == 1
        assert summary["boundaries_conceded"] == 2

    def test_consistency_of_identical_speeds_is_maximal(self) -> None:
        steady = consistency_score([120.0] * 6)
        erratic = consistency_score([90.0, 140.0, 100.0, 135.0, 95.0, 145.0])
        assert steady["consistency_pct"] > erratic["consistency_pct"]
        assert steady["coefficient_of_variation"] == pytest.approx(0.0, abs=1e-9)

    def test_consistency_survives_without_calibration(self) -> None:
        """A coefficient of variation is unit-free, so the pixel scale cancels.
        Doubling every speed must not change the score."""
        speeds = [900.0, 1000.0, 1100.0, 950.0]
        assert consistency_score(speeds)["coefficient_of_variation"] == pytest.approx(
            consistency_score([s * 2 for s in speeds])["coefficient_of_variation"]
        )

    def test_consistency_of_too_few_samples_is_unavailable_not_zero(self) -> None:
        result = consistency_score([100.0, 110.0])
        assert result["available"] is False
        assert result["reason"]


# ---------------------------------------------------------------------------
# Movement
# ---------------------------------------------------------------------------


class TestMovement:
    def test_only_people_are_analysed(self, tracks, wicket_track) -> None:
        """A set of stumps does not have a movement profile."""
        movements = analyse_movement([*tracks, wicket_track], fps=30.0)
        assert wicket_track.track_id not in {m.track_id for m in movements}

    def test_uncalibrated_distances_are_pixels(self, tracks) -> None:
        for movement in analyse_movement(tracks, fps=30.0):
            payload = movement.to_dict()
            assert payload["distance"]["unit"] == "px"
            assert payload["calibrated"] is False

    def test_calibrated_distances_are_metres(self, tracks, calibration) -> None:
        movements = analyse_movement(tracks, fps=30.0, calibration=calibration)
        for movement in movements:
            assert movement.to_dict()["distance"]["unit"] == "m"

    def test_team_summary_warns_that_pixels_are_not_comparable(self, tracks) -> None:
        """Two fielders at different depths cover different real distances for
        the same pixel displacement; the summary has to say so."""
        summary = team_movement_summary(analyse_movement(tracks, fps=30.0))
        assert summary["n_players"] > 0
        assert summary["unit"] == "px"
        assert summary["note"] and "not physically comparable" in summary["note"]

    def test_team_summary_of_nobody(self) -> None:
        assert team_movement_summary([])["n_players"] == 0

    def test_fielding_positions_only_include_fielders_and_the_keeper(self, tracks) -> None:
        from cricketvision.tracking.roles import apply_roles, assign_roles

        apply_roles(tracks, assign_roles(tracks))
        positions = fielding_positions(analyse_movement(tracks, fps=30.0))
        assert all(p["label"] in {"fielder", "wicket_keeper"} for p in positions)

    def test_heatmap_is_normalised_and_correctly_shaped(self, tracks) -> None:
        heatmap = movement_heatmap(analyse_movement(tracks, fps=30.0), (1080, 1920), grid=16)
        assert len(heatmap["cells"]) == 16
        assert all(len(row) == 16 for row in heatmap["cells"])
        assert all(0.0 <= v <= 1.0 for row in heatmap["cells"] for v in row)

    def test_heatmap_of_nobody_does_not_divide_by_zero(self) -> None:
        heatmap = movement_heatmap([], (1080, 1920), grid=8)
        assert heatmap["total_samples"] == 0
        assert all(v == 0.0 for row in heatmap["cells"] for v in row)


# ---------------------------------------------------------------------------
# The delivery table and statistics
# ---------------------------------------------------------------------------


class TestDeliveryTable:
    def test_one_row_per_delivery(self, delivery_rows, scored_deliveries) -> None:
        assert len(delivery_rows) == len(scored_deliveries)

    def test_rows_carry_the_spec_schema(self, delivery_rows) -> None:
        """Spec section 52 names these columns as the structured dataset that
        makes this a data-science project rather than only a CV one."""
        required = {
            "video_id",
            "delivery_id",
            "shot_type",
            "ball_speed_px_s",
            "ball_speed_kmh",
            "bounce_x",
            "bounce_y",
            "runs",
        }
        assert required <= set(delivery_rows[0])

    def test_rows_are_json_serialisable(self, delivery_rows) -> None:
        json.dumps(delivery_rows)

    def test_saves_to_csv(self, delivery_rows, tmp_path) -> None:
        path = save_delivery_table(delivery_rows, tmp_path / "deliveries.csv")
        assert path.exists()
        text = path.read_text(encoding="utf-8")
        assert "delivery_id" in text.splitlines()[0]
        assert len(text.strip().splitlines()) == len(delivery_rows) + 1


class TestStatistics:
    def test_reports_coverage_of_each_signal(self, delivery_rows) -> None:
        """Every downstream reader needs to know how much of the table was
        actually measured versus missing."""
        analysis = exploratory_analysis(delivery_rows)
        assert analysis["n_deliveries"] == len(delivery_rows)
        assert analysis["n_with_shot"] <= analysis["n_deliveries"]
        assert analysis["n_with_runs"] <= analysis["n_deliveries"]

    def test_shot_frequency_shares_sum_to_one_hundred(self, delivery_rows) -> None:
        frequency = exploratory_analysis(delivery_rows)["shot_frequency"]
        assert sum(v["pct"] for v in frequency.values()) == pytest.approx(100.0, abs=0.5)

    def test_speed_block_carries_its_unit(self, delivery_rows) -> None:
        analysis = exploratory_analysis(delivery_rows)
        if "speed" in analysis:
            assert analysis["speed"]["unit"] in {"km/h", "px/s"}
            assert isinstance(analysis["speed"]["calibrated"], bool)

    def test_run_analysis_only_when_runs_exist(self, delivery_rows) -> None:
        analysis = exploratory_analysis(delivery_rows)
        assert analysis["runs"]["total"] == 13
        assert analysis["runs"]["boundary_pct"] == pytest.approx(40.0, abs=0.1)

    def test_no_run_block_without_runs(self, deliveries, trajectories, shots) -> None:
        rows = build_delivery_table(deliveries, trajectories, shots, video_id="v")
        assert "runs" not in exploratory_analysis(rows)

    def test_empty_table_is_handled(self) -> None:
        assert exploratory_analysis([])["n_deliveries"] == 0

    def test_full_analysis_includes_hypothesis_tests(self, delivery_rows) -> None:
        """Spec section 52 asks explicit questions ('does ball speed affect
        shot type?'), so the report has to carry tests, not only descriptives."""
        report = full_analysis(delivery_rows)
        assert "exploratory" in report and "tests" in report
        assert isinstance(report["tests"], list)
        json.dumps(report)

    def test_full_analysis_writes_to_disk(self, delivery_rows, tmp_path) -> None:
        full_analysis(delivery_rows, tmp_path)
        assert (tmp_path / "statistical_analysis.json").exists()


class TestStatisticsOnRowsThatCameBackFromPandas:
    """The rows do not always arrive from the pipeline.

    Every notebook builds a DataFrame from the delivery table, filters it, and
    hands back ``df.to_dict("records")`` — and pandas writes a missing value as
    ``float("nan")``. NaN is truthy, so it passes an ``if row["shot_type"]``
    guard; it is unorderable against strings, so it crashes ``sorted()``; and
    as a number of runs it is neither None nor a score, so it averages into
    every mean without raising anything at all. Notebook 04 hit the first of
    those (``TypeError: '<' not supported between instances of 'str' and
    'float'``); the third is the one that would have been believed.
    """

    def _rows(self, delivery_rows: list[dict]) -> list[dict]:
        pd = pytest.importorskip("pandas")
        frame = pd.DataFrame(delivery_rows)
        frame.loc[frame.index[0], "shot_type"] = None
        return frame.to_dict("records")

    def test_a_missing_shot_type_is_not_a_shot_called_nan(self, delivery_rows) -> None:
        analysis = exploratory_analysis(self._rows(delivery_rows))
        assert all(isinstance(k, str) for k in analysis["shot_frequency"])
        assert "nan" not in analysis["shot_frequency"]
        assert analysis["n_with_shot"] == len(delivery_rows) - 1

    def test_runs_by_shot_can_still_be_sorted(self, delivery_rows) -> None:
        by_shot = exploratory_analysis(self._rows(delivery_rows))["runs_by_shot"]
        assert all(isinstance(k, str) for k in by_shot)

    def test_a_nan_score_is_missing_rather_than_averaged(self, delivery_rows) -> None:
        """The quiet one. A run-dependent metric must be absent, not wrong."""
        pd = pytest.importorskip("pandas")
        frame = pd.DataFrame(delivery_rows)
        frame.loc[frame.index[0], "runs"] = None  # -> NaN in a numeric column
        rows = frame.to_dict("records")

        analysis = exploratory_analysis(rows)
        assert analysis["n_with_runs"] == len(delivery_rows) - 1
        total = analysis["runs"]["total"]
        assert total == total, "a NaN reached the total"
        assert total == 13 - (delivery_rows[0]["runs"] or 0)

    def test_the_full_report_survives_the_round_trip(self, delivery_rows) -> None:
        report = full_analysis(self._rows(delivery_rows))
        json.dumps(report)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


class TestComparison:
    def _profiles(self, shots, deliveries, scored) -> list[PlayerProfile]:
        return [
            PlayerProfile.from_summary(
                "Player A", batting_summary(shots, scored, track_id=1).to_dict()
            ),
            PlayerProfile.from_summary(
                "Player B", batting_summary(shots[:3], scored[:3], track_id=2).to_dict()
            ),
        ]

    def test_needs_at_least_two_players(self) -> None:
        result = compare_players([PlayerProfile.from_summary("Solo", {})])
        assert result["available"] is False
        assert "2" in result["reason"]

    def test_produces_one_row_per_metric(self, shots, deliveries, scored_deliveries) -> None:
        result = compare_players(self._profiles(shots, deliveries, scored_deliveries))
        assert result["rows"]
        metrics = {row["metric"] for row in result["rows"]}
        assert "Balls faced" in metrics
        assert "Strike rate" in metrics

    def test_marks_strike_rate_incomparable_without_runs(self, shots, deliveries) -> None:
        profiles = [
            PlayerProfile.from_summary(
                "A", batting_summary(shots, deliveries, track_id=1).to_dict()
            ),
            PlayerProfile.from_summary(
                "B", batting_summary(shots[:2], deliveries[:2], track_id=2).to_dict()
            ),
        ]
        row = next(r for r in compare_players(profiles)["rows"] if r["metric"] == "Strike rate")
        assert row["comparable"] is False
        assert "not inferred from video" in row["note"]

    def test_attacking_share_is_not_ranked_as_better(
        self, shots, deliveries, scored_deliveries
    ) -> None:
        """Attacking more is a description of intent, not a quality score;
        showing a winner would be a judgement the data cannot support."""
        result = compare_players(self._profiles(shots, deliveries, scored_deliveries))
        row = next(r for r in result["rows"] if r["metric"] == "Attacking shot %")
        assert row["higher_is_better"] is None

    def test_is_json_serialisable(self, shots, deliveries, scored_deliveries) -> None:
        json.dumps(compare_players(self._profiles(shots, deliveries, scored_deliveries)))


# ---------------------------------------------------------------------------
# Predictive models (spec section 53)
# ---------------------------------------------------------------------------


class TestOutcomeModel:
    def test_refuses_to_fit_on_too_little_data(self, delivery_rows) -> None:
        """Five deliveries cannot train an outcome model. Returning a
        confident-looking model here would be the worst possible failure."""
        report = ShotOutcomeModel().fit(delivery_rows).to_dict()
        assert report["trained"] is False
        assert report["reason"]
        assert report["cv_accuracy"] is None

    def test_trains_on_a_sufficient_table(self, training_rows) -> None:
        report = ShotOutcomeModel().fit(training_rows).to_dict()
        assert report["trained"] is True
        assert 0.0 <= report["cv_accuracy"] <= 1.0
        assert report["n_rows"] == len(training_rows)
        assert report["backend"]
        # Small single-source samples do not generalise; the report says so.
        assert "exploratory" in report["caveat"]

    def test_beats_the_majority_class_baseline(self, training_rows) -> None:
        """A model that cannot beat 'always predict the most common outcome'
        has learned nothing, and the report must expose that comparison."""
        report = ShotOutcomeModel().fit(training_rows).to_dict()
        assert report["baseline_accuracy"] is not None
        assert report["cv_accuracy"] >= report["baseline_accuracy"]
        assert report["beats_baseline"] is True

    def test_predicts_a_probability_distribution(self, training_rows) -> None:
        model = ShotOutcomeModel()
        model.fit(training_rows)
        prediction = model.predict(training_rows[0])
        assert sum(prediction["probabilities"].values()) == pytest.approx(1.0, abs=0.02)
        assert prediction["prediction"] in prediction["probabilities"]

    def test_reports_feature_importance(self, training_rows) -> None:
        report = ShotOutcomeModel().fit(training_rows).to_dict()
        assert report["feature_importance"]

    def test_save_and_load_round_trip(self, training_rows, tmp_path) -> None:
        model = ShotOutcomeModel()
        model.fit(training_rows)
        before = model.predict(training_rows[0])
        path = model.save(tmp_path / "outcome.joblib")

        restored = ShotOutcomeModel()
        restored.load(path)
        assert restored.predict(training_rows[0])["prediction"] == before["prediction"]


class TestRecommendationModel:
    def test_trains_and_predicts_a_shot(self, training_rows) -> None:
        model = ShotRecommendationModel()
        report = model.fit(training_rows).to_dict()
        if not report["trained"]:
            pytest.skip(f"recommendation model not trainable: {report.get('reason')}")
        prediction = model.predict(training_rows[0])
        assert prediction["prediction"]
        assert 0.0 <= max(prediction["probabilities"].values()) <= 1.0

    def test_previous_shot_is_accepted_as_context(self, training_rows) -> None:
        model = ShotRecommendationModel()
        if not model.fit(training_rows).to_dict()["trained"]:
            pytest.skip("recommendation model not trainable")
        assert model.predict(training_rows[0], previous_shot="defense")["prediction"]


class TestSignificanceIsThreeStated:
    """A test that could not run has no finding, and must not report one.

    "Not significant" means the test ran and found no effect. Collapsing the
    two into a boolean is how a dashboard comes to say "no significant
    difference in ball speed across shot types" about a video with no measured
    speeds in it — which is what it said, because the panel read a field the
    API had never sent and fell through to the null-result branch.
    """

    def _test(self, **kwargs):
        from cricketvision.analytics.statistics import StatisticalTest

        defaults = {
            "name": "speed_vs_shot_type",
            "question": "Does ball speed affect which shot is played?",
            "statistic": None,
            "p_value": None,
            "valid": False,
            "conclusion": "Not enough data.",
            "detail": {},
        }
        defaults.update(kwargs)
        return StatisticalTest(**defaults)

    def test_a_test_that_could_not_run_is_null_not_false(self) -> None:
        assert self._test().significant is None
        assert self._test().to_dict()["significant"] is None

    def test_a_test_that_ran_and_found_nothing_is_false(self) -> None:
        ran = self._test(valid=True, statistic=1.1, p_value=0.42)
        assert ran.significant is False

    def test_a_test_that_ran_and_found_something_is_true(self) -> None:
        ran = self._test(valid=True, statistic=9.9, p_value=0.001)
        assert ran.significant is True

    def test_a_p_value_without_a_valid_test_is_still_null(self) -> None:
        """Validity is the gate; a p-value from an invalid test means nothing."""
        assert self._test(valid=False, p_value=0.001).significant is None

    def test_the_flag_and_the_sentence_use_one_threshold(self) -> None:
        """Otherwise a conclusion reading "p >= 0.05" can carry a true flag."""
        from cricketvision.analytics.statistics import ALPHA

        assert self._test(valid=True, p_value=ALPHA).significant is False
        assert self._test(valid=True, p_value=ALPHA - 1e-9).significant is True

    def test_every_published_test_carries_the_field(self) -> None:
        """The dashboard reads it on every row, so it cannot be conditional."""
        for kwargs in ({}, {"valid": True, "p_value": 0.2}):
            assert "significant" in self._test(**kwargs).to_dict()

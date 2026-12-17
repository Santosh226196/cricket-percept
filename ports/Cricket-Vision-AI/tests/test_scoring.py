"""Supplying runs must actually make run-based analytics appear.

The analytics payload is built once, at the end of an analysis run. If a
delivery edit does not refresh it, the whole scoring feature is decorative: the
delivery row shows the runs, the API documents that scoring unlocks strike rate,
the dashboard prompts for it — and the Batting tab keeps saying "no run data"
until the video is re-analysed from scratch, which is minutes of GPU work to
incorporate a number the user just typed.

These tests pin that behaviour, and equally pin what the refresh must *not* do:
silently discard the video-derived analytics, or invent a calibration.
"""

from __future__ import annotations

import pytest


def seed_analysis(video_id: str, n: int = 3) -> None:
    """Insert deliveries, shots and an analytics record as an analysis run
    would leave them: everything present except the runs."""
    from api.database import SessionLocal
    from api.models import AnalyticsRecord, DeliveryRecord, ShotRecord

    shot_types = ["cover", "pull", "defense"]
    db = SessionLocal()
    try:
        for i in range(n):
            db.add(
                DeliveryRecord(
                    video_id=video_id,
                    delivery_id=i,
                    start_frame=i * 60,
                    end_frame=i * 60 + 50,
                    start_time=i * 2.0,
                    end_time=i * 2.0 + 1.6,
                    batsman_track_id=1,
                    bowler_track_id=2,
                    shot_type=shot_types[i % 3],
                    shot_confidence=0.7,
                )
            )
            db.add(
                ShotRecord(
                    video_id=video_id,
                    shot_id=i,
                    track_id=1,
                    start_frame=i * 60 + 10,
                    end_frame=i * 60 + 26,
                    start_time=i * 2.0 + 0.3,
                    end_time=i * 2.0 + 0.9,
                    shot_type=shot_types[i % 3],
                    confidence=0.7,
                    probabilities={shot_types[i % 3]: 0.7, "straight": 0.3},
                )
            )

        batting = {"track_id": 1, "label": "Batsman #1", "runs": None, "runs_available": False}
        bowling = {"track_id": 2, "label": "Bowler #2", "pitch_map": []}
        db.add(
            AnalyticsRecord(
                video_id=video_id,
                calibrated=False,
                batting=batting,
                bowling=bowling,
                movement=[{"track_id": 1, "label": "batsman"}],
                statistics={},
                payload={
                    "frame_shape": [1080, 1920],
                    "calibrated": False,
                    "batting": batting,
                    "bowling": bowling,
                    # None of the following is derived from runs, and all of it
                    # costs GPU time to produce. It must survive the refresh.
                    "movement": [{"track_id": 1, "label": "batsman"}],
                    "movement_heatmap": {"grid": 8, "total_samples": 42},
                    "technique_score": {
                        "available": True,
                        "overall": 71.0,
                        "validated": False,
                    },
                    "ball_trajectories": [],
                    "delivery_table": [],
                    "statistics": {},
                },
            )
        )
        db.commit()
    finally:
        db.close()


def analytics_of(api_client, video_id: str) -> dict:
    return api_client.get(f"/api/videos/{video_id}/analytics").json()


class TestScoringUnlocksAnalytics:
    def test_analytics_report_no_runs_before_scoring(self, api_client, uploaded_video) -> None:
        seed_analysis(uploaded_video["id"])
        batting = analytics_of(api_client, uploaded_video["id"])["batting"]
        assert batting["runs"] is None
        assert batting["runs_available"] is False

    def test_scoring_a_delivery_unlocks_run_metrics(self, api_client, uploaded_video) -> None:
        video_id = uploaded_video["id"]
        seed_analysis(video_id)

        for delivery_id, runs in [(0, 4), (1, 1), (2, 0)]:
            response = api_client.patch(
                f"/api/videos/{video_id}/deliveries/{delivery_id}", json={"runs": runs}
            )
            assert response.status_code == 200

        batting = analytics_of(api_client, video_id)["batting"]
        assert batting["runs_available"] is True
        assert batting["runs"] == 5
        assert batting["strike_rate"] is not None
        assert batting["fours"] == 1
        assert batting["sixes"] == 0

    def test_partial_scoring_reports_its_coverage(self, api_client, uploaded_video) -> None:
        """One of three deliveries scored: the total is real, but it covers a
        third of the innings and the payload has to say which."""
        video_id = uploaded_video["id"]
        seed_analysis(video_id)
        api_client.patch(f"/api/videos/{video_id}/deliveries/0", json={"runs": 4})

        batting = analytics_of(api_client, video_id)["batting"]
        assert batting["runs"] == 4
        assert batting["runs_coverage_pct"] == pytest.approx(33.3, abs=0.5)

    def test_shot_effectiveness_appears_per_shot(self, api_client, uploaded_video) -> None:
        video_id = uploaded_video["id"]
        seed_analysis(video_id)
        for delivery_id, runs in [(0, 4), (1, 2), (2, 0)]:
            api_client.patch(
                f"/api/videos/{video_id}/deliveries/{delivery_id}", json={"runs": runs}
            )

        stats = analytics_of(api_client, video_id)["batting"]["shot_stats"]
        assert stats, "no per-shot statistics after scoring"
        assert any(s["runs_available"] and s["average_runs"] is not None for s in stats)

    def test_bowling_economy_unlocks_too(self, api_client, uploaded_video) -> None:
        video_id = uploaded_video["id"]
        seed_analysis(video_id)
        for delivery_id, runs in [(0, 4), (1, 1), (2, 0)]:
            api_client.patch(
                f"/api/videos/{video_id}/deliveries/{delivery_id}", json={"runs": runs}
            )

        bowling = analytics_of(api_client, video_id)["bowling"]
        assert bowling["runs_conceded"] == 5
        assert bowling["dot_balls"] == 1
        assert bowling["boundaries_conceded"] == 1

    def test_the_delivery_table_carries_the_runs(self, api_client, uploaded_video) -> None:
        video_id = uploaded_video["id"]
        seed_analysis(video_id)
        api_client.patch(f"/api/videos/{video_id}/deliveries/0", json={"runs": 4})

        table = analytics_of(api_client, video_id)["delivery_table"]
        assert table, "the delivery table was not rebuilt"
        assert table[0]["runs"] == 4


class TestRecomputeSafety:
    def test_it_preserves_video_derived_analytics(self, api_client, uploaded_video) -> None:
        """Movement, the heat map and the technique score cost minutes of GPU
        time and do not depend on runs. Scoring must not wipe them."""
        video_id = uploaded_video["id"]
        seed_analysis(video_id)
        api_client.patch(f"/api/videos/{video_id}/deliveries/0", json={"runs": 4})

        analytics = analytics_of(api_client, video_id)
        assert analytics["movement"] == [{"track_id": 1, "label": "batsman"}]
        assert analytics["movement_heatmap"]["total_samples"] == 42
        assert analytics["technique_score"]["overall"] == 71.0
        assert analytics["technique_score"]["validated"] is False

    def test_it_does_not_invent_a_calibration(self, api_client, uploaded_video) -> None:
        """Scoring says nothing about the camera. An uncalibrated run stays
        uncalibrated rather than having its pixels promoted to metres."""
        video_id = uploaded_video["id"]
        seed_analysis(video_id)
        api_client.patch(f"/api/videos/{video_id}/deliveries/0", json={"runs": 4})

        assert analytics_of(api_client, video_id)["calibrated"] is False

    def test_it_keeps_the_batsman_and_bowler_labels(self, api_client, uploaded_video) -> None:
        video_id = uploaded_video["id"]
        seed_analysis(video_id)
        api_client.patch(f"/api/videos/{video_id}/deliveries/0", json={"runs": 1})

        analytics = analytics_of(api_client, video_id)
        assert analytics["batting"]["label"] == "Batsman #1"
        assert analytics["batting"]["track_id"] == 1
        assert analytics["bowling"]["label"] == "Bowler #2"

    def test_correcting_a_shot_updates_the_analytics(self, api_client, uploaded_video) -> None:
        video_id = uploaded_video["id"]
        seed_analysis(video_id)
        api_client.patch(
            f"/api/videos/{video_id}/deliveries/0", json={"runs": 4, "shot_type": "sweep"}
        )

        table = analytics_of(api_client, video_id)["delivery_table"]
        assert table[0]["shot_type"] == "sweep"
        assert table[0]["runs"] == 4

    def test_scoring_without_an_analytics_record_is_not_an_error(
        self, api_client, uploaded_video
    ) -> None:
        """A delivery can exist before analytics do — an analysis that failed
        after persisting deliveries, say. The edit must still apply."""
        from api.database import SessionLocal
        from api.models import DeliveryRecord

        db = SessionLocal()
        try:
            db.add(
                DeliveryRecord(
                    video_id=uploaded_video["id"],
                    delivery_id=0,
                    start_frame=0,
                    end_frame=50,
                    start_time=0.0,
                    end_time=1.6,
                )
            )
            db.commit()
        finally:
            db.close()

        response = api_client.patch(
            f"/api/videos/{uploaded_video['id']}/deliveries/0", json={"runs": 2}
        )
        assert response.status_code == 200
        assert response.json()["runs"] == 2

    def test_rescoring_replaces_rather_than_accumulates(
        self, api_client, uploaded_video
    ) -> None:
        """Correcting a mis-entered score must overwrite it, not add to it."""
        video_id = uploaded_video["id"]
        seed_analysis(video_id)
        api_client.patch(f"/api/videos/{video_id}/deliveries/0", json={"runs": 6})
        api_client.patch(f"/api/videos/{video_id}/deliveries/0", json={"runs": 1})

        batting = analytics_of(api_client, video_id)["batting"]
        assert batting["runs"] == 1
        assert batting["sixes"] == 0


class TestBulkScoring:
    """Scoring a whole innings in one request.

    The per-delivery endpoint recomputes the entire analytics payload after
    every row, so scoring sixty deliveries means sixty identical aggregations.
    The bulk endpoint exists to apply the set and recompute once — but it is
    only worth having if it produces exactly the same answer.
    """

    def test_it_matches_scoring_one_at_a_time(self, api_client, uploaded_video) -> None:
        video_id = uploaded_video["id"]
        seed_analysis(video_id)
        response = api_client.patch(
            f"/api/videos/{video_id}/deliveries",
            json={"updates": [
                {"delivery_id": 0, "runs": 4},
                {"delivery_id": 1, "runs": 1},
                {"delivery_id": 2, "runs": 0},
            ]},
        )
        assert response.status_code == 200
        assert response.json()["updated"] == 3

        batting = analytics_of(api_client, video_id)["batting"]
        assert batting["runs_available"] is True
        assert batting["runs"] == 5
        assert batting["fours"] == 1
        assert batting["sixes"] == 0

    def test_it_recomputes_once_not_per_delivery(self, api_client, uploaded_video) -> None:
        """The whole point: one aggregation for the batch, not one per row."""
        import api.routes.videos as videos_module

        video_id = uploaded_video["id"]
        seed_analysis(video_id)

        calls = []
        original = videos_module.recompute_run_analytics
        videos_module.recompute_run_analytics = lambda db, vid: (
            calls.append(vid) or original(db, vid)
        )
        try:
            api_client.patch(
                f"/api/videos/{video_id}/deliveries",
                json={"updates": [{"delivery_id": i, "runs": i} for i in range(3)]},
            )
        finally:
            videos_module.recompute_run_analytics = original

        assert calls == [video_id]

    def test_one_unknown_id_does_not_discard_the_rest(
        self, api_client, uploaded_video
    ) -> None:
        video_id = uploaded_video["id"]
        seed_analysis(video_id)
        response = api_client.patch(
            f"/api/videos/{video_id}/deliveries",
            json={"updates": [
                {"delivery_id": 0, "runs": 4},
                {"delivery_id": 99, "runs": 6},
            ]},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["updated"] == 1
        assert body["not_found"] == [99]
        assert analytics_of(api_client, video_id)["batting"]["runs"] == 4

    def test_all_unknown_ids_is_a_404(self, api_client, uploaded_video) -> None:
        video_id = uploaded_video["id"]
        seed_analysis(video_id)
        response = api_client.patch(
            f"/api/videos/{video_id}/deliveries",
            json={"updates": [{"delivery_id": 99, "runs": 4}]},
        )
        assert response.status_code == 404

    def test_shot_corrections_apply_in_bulk_too(self, api_client, uploaded_video) -> None:
        video_id = uploaded_video["id"]
        seed_analysis(video_id)
        response = api_client.patch(
            f"/api/videos/{video_id}/deliveries",
            json={"updates": [{"delivery_id": 0, "shot_type": "sweep"}]},
        )
        assert response.status_code == 200
        delivery = response.json()["deliveries"][0]
        assert delivery["shot_type"] == "sweep"
        # A human correction is ground truth, not a model guess.
        assert delivery["shot_confidence"] == 1.0


class TestRecomputeKeepsWhatItCannotRebuild:
    """Scoring a run must not cost the analysis that produced the row.

    The recompute rebuilds the delivery table from the database, and poses are
    not stored relationally — they live in the run's `analysis.json`. So the
    three pose columns would be blanked the first time anyone typed a number
    into the Deliveries tab: the user's edit silently deleting a measurement
    they never touched. Calibration and the pitch map are carried forward for
    the same reason.
    """

    def test_pose_columns_survive_a_score(self) -> None:
        from api.recompute import POSE_COLUMNS, _carry_forward_pose

        previous = [
            {"delivery_id": 0, "front_elbow_angle": 128.4,
             "front_knee_angle": 160.9, "trunk_lean": 19.7},
            {"delivery_id": 1, "front_elbow_angle": 131.0,
             "front_knee_angle": None, "trunk_lean": 12.2},
        ]
        rows = [
            {"delivery_id": 0, "runs": 4, **dict.fromkeys(POSE_COLUMNS)},
            {"delivery_id": 1, "runs": 1, **dict.fromkeys(POSE_COLUMNS)},
        ]
        _carry_forward_pose(rows, previous)

        assert rows[0]["front_elbow_angle"] == 128.4
        assert rows[0]["trunk_lean"] == 19.7
        assert rows[1]["front_knee_angle"] is None, "a blank stays blank"
        assert rows[0]["runs"] == 4, "the runs the recompute exists for are untouched"

    def test_a_freshly_measured_value_is_not_overwritten_by_an_old_one(self) -> None:
        from api.recompute import _carry_forward_pose

        rows = [{"delivery_id": 0, "front_elbow_angle": 140.0}]
        _carry_forward_pose(rows, [{"delivery_id": 0, "front_elbow_angle": 100.0}])
        assert rows[0]["front_elbow_angle"] == 140.0

    def test_deliveries_are_matched_by_id_not_by_position(self) -> None:
        """Row order is not a contract; the delivery id is."""
        from api.recompute import _carry_forward_pose

        rows = [{"delivery_id": 7, "trunk_lean": None},
                {"delivery_id": 3, "trunk_lean": None}]
        _carry_forward_pose(rows, [{"delivery_id": 3, "trunk_lean": 11.1},
                                   {"delivery_id": 7, "trunk_lean": 22.2}])
        assert rows[0]["trunk_lean"] == 22.2
        assert rows[1]["trunk_lean"] == 11.1

    def test_a_table_with_no_history_is_left_alone(self) -> None:
        from api.recompute import _carry_forward_pose

        rows = [{"delivery_id": 0, "trunk_lean": None}]
        _carry_forward_pose(rows, [])
        assert rows[0]["trunk_lean"] is None

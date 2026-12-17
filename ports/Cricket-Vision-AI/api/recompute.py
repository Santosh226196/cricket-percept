"""Recompute run-dependent analytics after a human supplies ground truth.

The analytics payload is built once, at the end of an analysis run. That is
right for everything derived from the video — tracks, trajectories, pose, the
movement heat map — because none of it changes without re-analysing the footage.

Runs are the exception. They are the one input the vision system never produces,
and the product's whole scoring story depends on supplying them *afterwards*:
enter runs on the Deliveries tab and strike rate, shot effectiveness, economy
and the statistical tests become available. Without this module that promise is
empty — the delivery row updates and every dependent metric stays blank until
the video is analysed again from scratch, which is minutes of GPU work to
incorporate a number the user just typed.

So a delivery edit triggers a recompute of exactly the run-dependent parts. It
costs milliseconds: no decoding, no model, just aggregation over a handful of
rows that are already in the database.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from api.models import AnalyticsRecord, BallTrajectoryRecord, DeliveryRecord, ShotRecord
from cricketvision.logging_utils import get_logger
from cricketvision.schema import BallPoint, BallTrajectory, Delivery, ShotPrediction

log = get_logger(__name__)


def recompute_run_analytics(db: Session, video_id: str) -> bool:
    """Refresh the run-dependent analytics for one video.

    Returns True when a record was updated. Everything not derived from runs is
    carried over untouched, so this never silently discards the movement,
    trajectory or pose analysis that only a full re-run could reproduce.
    """
    record = (
        db.query(AnalyticsRecord).filter(AnalyticsRecord.video_id == video_id).first()
    )
    if record is None:
        # Nothing analysed yet; the next run will pick the runs up from the
        # delivery rows anyway.
        return False

    from cricketvision.analytics.batting import batting_summary
    from cricketvision.analytics.bowling import bowling_summary
    from cricketvision.analytics.statistics import build_delivery_table, full_analysis

    deliveries = _load_deliveries(db, video_id)
    shots = _load_shots(db, video_id)
    trajectories = _load_trajectories(db, video_id)

    payload: dict[str, Any] = dict(record.payload or {})
    previous_batting = payload.get("batting") or {}
    previous_bowling = payload.get("bowling") or {}
    frame_shape = payload.get("frame_shape") or [1080, 1920]

    batting = batting_summary(
        shots,
        deliveries,
        track_id=previous_batting.get("track_id"),
        label=previous_batting.get("label") or "Batsman",
    )
    bowling = bowling_summary(
        trajectories,
        deliveries,
        # Calibration is a property of the *run*, not of the runs data, so the
        # recompute must not silently promote pixels to metres. The stored flag
        # is authoritative.
        calibration=None,
        frame_shape=(int(frame_shape[0]), int(frame_shape[1])),
        track_id=previous_bowling.get("track_id"),
        label=previous_bowling.get("label") or "Bowler",
    )

    # The pitch map is geometry, not scoring: keep the one the analysis run
    # produced rather than a recomputed version that lost its calibration.
    pitch_map = previous_bowling.get("pitch_map") or []
    bowling_payload = bowling.to_dict()
    bowling_payload["pitch_map"] = pitch_map
    for key in ("calibrated", "speed_calibrated", "speeds_rejected",
                "mean_speed", "max_speed", "speed_samples",
                "length_distribution", "line_distribution", "note"):
        if key in previous_bowling:
            bowling_payload[key] = previous_bowling[key]

    rows = build_delivery_table(
        deliveries, trajectories, shots, video_id=video_id, pitch_map=pitch_map
    )
    _carry_forward_pose(rows, payload.get("delivery_table") or [])

    payload["batting"] = batting.to_dict()
    payload["bowling"] = bowling_payload
    payload["delivery_table"] = rows
    payload["statistics"] = full_analysis(rows)

    record.batting = payload["batting"]
    record.bowling = payload["bowling"]
    record.statistics = payload["statistics"]
    record.payload = payload
    db.commit()

    scored = sum(1 for d in deliveries if d.runs is not None)
    log.info(
        "Recomputed run analytics for %s: %d/%d deliveries scored%s",
        video_id, scored, len(deliveries),
        f", {batting.runs} run(s)" if batting.runs is not None else "",
    )
    return True


# ---------------------------------------------------------------------------
# Database records -> pipeline schema objects
# ---------------------------------------------------------------------------


def _load_deliveries(db: Session, video_id: str) -> list[Delivery]:
    records = (
        db.query(DeliveryRecord)
        .filter(DeliveryRecord.video_id == video_id)
        .order_by(DeliveryRecord.delivery_id)
        .all()
    )
    return [
        Delivery(
            delivery_id=r.delivery_id,
            start_frame=r.start_frame,
            end_frame=r.end_frame,
            start_time=r.start_time,
            end_time=r.end_time,
            bowler_track_id=r.bowler_track_id,
            batsman_track_id=r.batsman_track_id,
            shot_type=r.shot_type,
            shot_confidence=r.shot_confidence,
            # Trajectory ids were assigned in delivery order by the pipeline.
            ball_trajectory_id=r.delivery_id,
            ball_speed_px_s=r.ball_speed_px_s,
            ball_speed_kmh=r.ball_speed_kmh,
            bounce_x=r.bounce_x,
            bounce_y=r.bounce_y,
            contact_frame=r.contact_frame,
            runs=r.runs,
            outcome=r.outcome,
        )
        for r in records
    ]


def _load_shots(db: Session, video_id: str) -> list[ShotPrediction]:
    records = (
        db.query(ShotRecord)
        .filter(ShotRecord.video_id == video_id)
        .order_by(ShotRecord.start_frame)
        .all()
    )
    return [
        ShotPrediction(
            shot_id=r.shot_id,
            start_frame=r.start_frame,
            end_frame=r.end_frame,
            start_time=r.start_time,
            end_time=r.end_time,
            shot_type=r.shot_type,
            confidence=r.confidence,
            probabilities=r.probabilities or {},
            track_id=r.track_id,
        )
        for r in records
    ]


def _load_trajectories(db: Session, video_id: str) -> list[BallTrajectory]:
    records = (
        db.query(BallTrajectoryRecord)
        .filter(BallTrajectoryRecord.video_id == video_id)
        .order_by(BallTrajectoryRecord.start_frame)
        .all()
    )
    return [
        BallTrajectory(
            trajectory_id=r.trajectory_id,
            points=[
                BallPoint(
                    frame=int(p["frame"]),
                    timestamp=float(p["timestamp"]),
                    x=float(p["x"]),
                    y=float(p["y"]),
                    confidence=float(p["confidence"]),
                    interpolated=bool(p.get("interpolated", False)),
                    radius=float(p.get("radius", 0.0)),
                )
                for p in (r.points or [])
            ],
            bounce_frames=list(r.bounce_frames or []),
        )
        for r in records
    ]


#: Delivery-table columns that come from pose, which this module cannot rebuild.
#: Poses are not stored relationally — they live in the run's `analysis.json` —
#: so recomputing the table from the database would blank these three columns
#: the first time anyone scored a run. Calibration and the pitch map are carried
#: forward above for the same reason: a recompute must not lose information it
#: has no way to regenerate.
POSE_COLUMNS = ("front_elbow_angle", "front_knee_angle", "trunk_lean")


def _carry_forward_pose(rows: list[dict[str, Any]], previous: list[dict[str, Any]]) -> None:
    """Copy the pose columns from the stored table onto freshly built rows."""
    by_id = {
        row.get("delivery_id"): row
        for row in previous
        if isinstance(row, dict) and row.get("delivery_id") is not None
    }
    for row in rows:
        old = by_id.get(row.get("delivery_id"))
        if not old:
            continue
        for column in POSE_COLUMNS:
            if row.get(column) is None and old.get(column) is not None:
                row[column] = old[column]


__all__ = ["recompute_run_analytics"]

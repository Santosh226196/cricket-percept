"""Player registry, statistics and comparison (spec sections 43, 56)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from api.database import get_db
from api.models import AnalyticsRecord, Player, TrackRecord, Video
from api.schemas import (
    ComparisonRequest,
    PlayerCreate,
    PlayerOut,
    PlayerStatisticsOut,
)
from cricketvision.analytics.comparison import PlayerProfile, compare_players
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/api/players", tags=["players"])


@router.post("", response_model=PlayerOut, status_code=status.HTTP_201_CREATED)
def create_player(payload: PlayerCreate, db: Session = Depends(get_db)) -> Player:
    player = Player(**payload.model_dump())
    db.add(player)
    db.commit()
    db.refresh(player)
    log.info("Registered player %s (%s)", player.name, player.id)
    return player


@router.get("", response_model=list[PlayerOut])
def list_players(db: Session = Depends(get_db)) -> list[Player]:
    return db.query(Player).order_by(Player.name).all()


@router.get("/{player_id}", response_model=PlayerOut)
def get_player(player_id: str, db: Session = Depends(get_db)) -> Player:
    return _require_player(db, player_id)


@router.post("/{player_id}/link/{video_id}/{track_id}", response_model=PlayerOut)
def link_track(
    player_id: str, video_id: str, track_id: int, db: Session = Depends(get_db)
) -> Player:
    """Associate a tracked object with a named player.

    Track IDs are per-video, so cross-video statistics are only possible once
    a human says "track #3 in this video is the same person as track #7 in
    that one". The system never guesses this: matching people by appearance
    across videos would be face/person re-identification, which the spec
    explicitly steers away from on privacy grounds (section 58).
    """
    player = _require_player(db, player_id)
    track = (
        db.query(TrackRecord)
        .filter(TrackRecord.video_id == video_id, TrackRecord.track_id == track_id)
        .first()
    )
    if track is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, f"Track {track_id} not found in video {video_id}"
        )
    track.player_id = player.id
    db.commit()
    log.info("Linked track %s#%d to player %s", video_id, track_id, player.name)
    return player


@router.get("/{player_id}/statistics", response_model=PlayerStatisticsOut)
def player_statistics(player_id: str, db: Session = Depends(get_db)) -> PlayerStatisticsOut:
    """Aggregate statistics across every video linked to this player.

    Spec endpoint: ``GET /api/players/{id}/statistics``.
    """
    player = _require_player(db, player_id)
    tracks = db.query(TrackRecord).filter(TrackRecord.player_id == player_id).all()
    video_ids = sorted({t.video_id for t in tracks})

    if not video_ids:
        return PlayerStatisticsOut(
            player=PlayerOut.model_validate(player),
            videos_analysed=0,
            balls_faced=0,
            shots_classified=0,
            note=(
                "No tracks are linked to this player yet. Link them with "
                "POST /api/players/{player_id}/link/{video_id}/{track_id}."
            ),
        )

    records = (
        db.query(AnalyticsRecord).filter(AnalyticsRecord.video_id.in_(video_ids)).all()
    )

    balls = 0
    shots = 0
    distribution: Counter[str] = Counter()
    runs_total = 0
    runs_balls = 0
    technique_scores: list[float] = []
    distances: list[tuple[float, str, bool]] = []

    for record in records:
        batting = record.batting or {}
        balls += int(batting.get("balls_faced", 0) or 0)
        shots += int(batting.get("shots_classified", 0) or 0)
        for name, share in (batting.get("shot_distribution") or {}).items():
            # Weight each video's percentages by how many shots it contributed,
            # so a 3-shot video does not count as much as a 40-shot one.
            distribution[name] += float(share) * int(batting.get("shots_classified", 0) or 0)
        if batting.get("runs") is not None:
            runs_total += int(batting["runs"])
            runs_balls += int(batting.get("balls_faced", 0) or 0)

        technique = record.technique or {}
        if technique.get("available") and technique.get("overall") is not None:
            technique_scores.append(float(technique["overall"]))

    total_weight = sum(distribution.values())
    normalised = (
        {name: round(100.0 * value / total_weight, 1) for name, value in distribution.most_common()}
        if total_weight
        else {}
    )

    for track in tracks:
        distances.append((track.distance, track.distance_unit, track.calibrated))

    aggregate: dict[str, Any] = {
        "videos": video_ids,
        "n_tracks_linked": len(tracks),
        "runs": runs_total if runs_balls else None,
        "strike_rate": round(100.0 * runs_total / runs_balls, 1) if runs_balls else None,
        "mean_technique_score": (
            round(sum(technique_scores) / len(technique_scores), 1)
            if technique_scores else None
        ),
        "technique_validated": False,
    }
    if distances:
        calibrated = all(c for _, _, c in distances)
        aggregate["total_distance"] = round(sum(d for d, _, _ in distances), 1)
        aggregate["distance_unit"] = distances[0][1]
        aggregate["distance_calibrated"] = calibrated

    return PlayerStatisticsOut(
        player=PlayerOut.model_validate(player),
        videos_analysed=len(video_ids),
        balls_faced=balls,
        shots_classified=shots,
        shot_distribution=normalised,
        aggregate=aggregate,
        note=(
            ""
            if runs_balls
            else "Run-based metrics require ball-by-ball run data supplied via "
                 "PATCH /api/videos/{id}/deliveries/{delivery_id}."
        ),
    )


@router.post("/compare")
def compare(request: ComparisonRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Compare batting profiles across videos (spec section 56)."""
    records = (
        db.query(AnalyticsRecord)
        .filter(AnalyticsRecord.video_id.in_(request.video_ids))
        .all()
    )
    found = {r.video_id for r in records}
    missing = [v for v in request.video_ids if v not in found]
    if missing:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"No analytics for video(s): {missing}. Analyse them first.",
        )

    by_id = {r.video_id: r for r in records}
    labels = request.labels or []
    profiles = []
    for index, video_id in enumerate(request.video_ids):
        record = by_id[video_id]
        label = labels[index] if index < len(labels) else _default_label(db, video_id)
        movement = (record.movement or [])
        # Compare the batsman's movement where one was identified.
        batsman_movement = next(
            (m for m in movement if m.get("label") == "batsman"), None
        )
        profiles.append(
            PlayerProfile.from_summary(
                label,
                record.batting or {},
                technique=record.technique,
                movement=batsman_movement,
            )
        )

    return compare_players(profiles)


def _default_label(db: Session, video_id: str) -> str:
    video = db.get(Video, video_id)
    return (video.original_name or video_id) if video else video_id


def _require_player(db: Session, player_id: str) -> Player:
    player = db.get(Player, player_id)
    if player is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Player {player_id} not found")
    return player

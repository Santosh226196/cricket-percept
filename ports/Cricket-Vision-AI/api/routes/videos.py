"""Video upload, analysis and result endpoints (spec section 43)."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from api.database import get_db, settings
from api.jobs import submit_job
from api.models import (
    AnalysisJob,
    AnalyticsRecord,
    BallTrajectoryRecord,
    DeliveryRecord,
    EventRecord,
    JobStatus,
    ShotRecord,
    TrackRecord,
    Video,
    VideoStatus,
)
from api.recompute import recompute_run_analytics
from api.schemas import (
    AnalyseRequest,
    AnalyticsOut,
    BallTrajectoryOut,
    DeliveryBulkUpdate,
    DeliveryBulkUpdateOut,
    DeliveryOut,
    DeliveryUpdate,
    EventOut,
    JobOut,
    ShotOut,
    StatusOut,
    TrackOut,
    VideoListOut,
    VideoOut,
)
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/api/videos", tags=["videos"])

ALLOWED_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
_CHUNK = 1024 * 1024


@router.post("/upload", response_model=VideoOut, status_code=status.HTTP_201_CREATED)
async def upload_video(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> Video:
    """Upload a cricket video (spec: ``POST /api/videos/upload``)."""
    original = Path(file.filename or "upload.mp4").name
    suffix = Path(original).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Unsupported video format {suffix!r}. Allowed: {sorted(ALLOWED_SUFFIXES)}",
        )

    video_id = uuid.uuid4().hex
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    # Store under the generated id, never the client-supplied name: that name
    # is untrusted input and could otherwise traverse or overwrite.
    target = settings.upload_path / f"{video_id}{suffix}"

    size = 0
    limit = settings.max_upload_mb * 1024 * 1024
    try:
        with target.open("wb") as out:
            while chunk := await file.read(_CHUNK):
                size += len(chunk)
                if size > limit:
                    out.close()
                    target.unlink(missing_ok=True)
                    raise HTTPException(
                        status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        f"Upload exceeds the {settings.max_upload_mb} MB limit",
                    )
                out.write(chunk)
    finally:
        await file.close()

    video = Video(
        id=video_id,
        filename=target.name,
        original_name=original,
        path=str(target),
        size_bytes=size,
        status=VideoStatus.UPLOADED,
    )

    # Probe now so the client immediately knows duration/fps/resolution.
    try:
        from cricketvision.pipeline.inference import probe_video

        meta = probe_video(target)
        video.duration = meta.duration
        video.fps = meta.fps
        video.width = meta.width
        video.height = meta.height
        video.frame_count = meta.frame_count
        video.codec = meta.codec
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not probe %s: %s", target.name, exc)
        video.notes = f"Could not read video metadata: {exc}"

    db.add(video)
    db.commit()
    db.refresh(video)
    log.info("Uploaded %s (%.1f MB, %.1fs) as %s", original, size / 1e6, video.duration, video_id)
    return video


@router.get("", response_model=VideoListOut)
def list_videos(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> VideoListOut:
    total = db.query(Video).count()
    videos = (
        db.execute(select(Video).order_by(desc(Video.uploaded_at)).limit(limit).offset(offset))
        .scalars()
        .all()
    )
    return VideoListOut(videos=[VideoOut.model_validate(v) for v in videos], total=total)


@router.get("/{video_id}", response_model=VideoOut)
def get_video(video_id: str, db: Session = Depends(get_db)) -> Video:
    return _require_video(db, video_id)


@router.delete("/{video_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_video(video_id: str, db: Session = Depends(get_db)) -> None:
    """Delete a video, its analysis records and its output artefacts."""
    video = _require_video(db, video_id)

    Path(video.path).unlink(missing_ok=True)
    output_dir = settings.output_path / video.id
    if output_dir.exists():
        shutil.rmtree(output_dir, ignore_errors=True)

    for model in (TrackRecord, BallTrajectoryRecord, DeliveryRecord, ShotRecord, EventRecord):
        db.query(model).filter(model.video_id == video_id).delete(synchronize_session=False)
    db.query(AnalyticsRecord).filter(AnalyticsRecord.video_id == video_id).delete(
        synchronize_session=False
    )
    db.delete(video)
    db.commit()
    log.info("Deleted video %s and its artefacts", video_id)


@router.post("/{video_id}/analyze", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
def analyze_video(
    video_id: str,
    request: AnalyseRequest | None = None,
    db: Session = Depends(get_db),
) -> AnalysisJob:
    """Queue analysis (spec: ``POST /api/videos/{id}/analyze``).

    Returns 202 immediately; poll ``/status`` or subscribe to the WebSocket.
    """
    video = _require_video(db, video_id)
    options = (request or AnalyseRequest()).model_dump()

    # Refuse to queue a second run while one is in flight — with one GPU that
    # would just deadlock the queue behind a duplicate.
    active = (
        db.query(AnalysisJob)
        .filter(
            AnalysisJob.video_id == video_id,
            AnalysisJob.status.in_([JobStatus.PENDING, JobStatus.RUNNING]),
        )
        .first()
    )
    if active is not None:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"Analysis job {active.id} is already {active.status.value} for this video",
        )

    job = AnalysisJob(video_id=video_id, options=options, status=JobStatus.PENDING)
    db.add(job)
    video.status = VideoStatus.QUEUED
    db.commit()
    db.refresh(job)

    backend = submit_job(job.id)
    log.info("Queued analysis job %s for video %s via %s", job.id, video_id, backend)
    return job


@router.get("/{video_id}/status", response_model=StatusOut)
def get_status(video_id: str, db: Session = Depends(get_db)) -> StatusOut:
    """Poll analysis progress (spec: ``GET /api/videos/{id}/status``)."""
    video = _require_video(db, video_id)
    job = _latest_job(db, video_id)
    if job is None:
        return StatusOut(
            video_id=video_id,
            video_status=video.status.value,
            status="not_started",
            progress=0.0,
            stage="none",
            message="No analysis has been requested for this video",
        )
    return StatusOut(
        video_id=video_id,
        video_status=video.status.value,
        job_id=job.id,
        status=job.status.value,
        progress=job.progress,
        stage=job.stage,
        message=job.message,
        error=job.error,
    )


@router.get("/{video_id}/jobs", response_model=list[JobOut])
def list_jobs(video_id: str, db: Session = Depends(get_db)) -> list[AnalysisJob]:
    _require_video(db, video_id)
    return (
        db.query(AnalysisJob)
        .filter(AnalysisJob.video_id == video_id)
        .order_by(desc(AnalysisJob.created_at))
        .all()
    )


@router.get("/{video_id}/detections")
def get_detections(
    video_id: str,
    frame: int | None = Query(None, ge=0, description="Return only this frame"),
    limit: int = Query(2000, ge=1, le=50000),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Per-frame detections (spec: ``GET /api/videos/{id}/detections``).

    Served from the analysis JSON artefact rather than the database: per-frame
    detections are tens of thousands of rows that only the video player needs,
    and storing them relationally would bloat the database for no query value.
    """
    _require_video(db, video_id)
    payload = _load_artefact(video_id)

    detections: list[dict[str, Any]] = []
    for track in payload.get("tracks", []):
        for point in track.get("points", []):
            if frame is not None and point["frame"] != frame:
                continue
            half_w, half_h = point["width"] / 2, point["height"] / 2
            detections.append(
                {
                    "frame": point["frame"],
                    "track_id": track["track_id"],
                    "class_name": track["class_name"],
                    "label": track.get("label") or track["class_name"],
                    "confidence": point["confidence"],
                    "bbox": [
                        round(point["x"] - half_w, 1),
                        round(point["y"] - half_h, 1),
                        round(point["x"] + half_w, 1),
                        round(point["y"] + half_h, 1),
                    ],
                }
            )
            if len(detections) >= limit:
                break
        if len(detections) >= limit:
            break

    detections.sort(key=lambda d: (d["frame"], d["track_id"]))
    return {
        "video_id": video_id,
        "n_detections": len(detections),
        "truncated": len(detections) >= limit,
        "detections": detections,
    }


@router.get("/{video_id}/tracking", response_model=list[TrackOut])
def get_tracking(video_id: str, db: Session = Depends(get_db)) -> list[TrackRecord]:
    """Tracked objects (spec: ``GET /api/videos/{id}/tracking``)."""
    _require_video(db, video_id)
    return (
        db.query(TrackRecord)
        .filter(TrackRecord.video_id == video_id)
        .order_by(TrackRecord.first_frame)
        .all()
    )


@router.get("/{video_id}/ball", response_model=list[BallTrajectoryOut])
def get_ball(video_id: str, db: Session = Depends(get_db)) -> list[BallTrajectoryRecord]:
    """Reconstructed ball trajectories (spec section 22)."""
    _require_video(db, video_id)
    return (
        db.query(BallTrajectoryRecord)
        .filter(BallTrajectoryRecord.video_id == video_id)
        .order_by(BallTrajectoryRecord.start_frame)
        .all()
    )


@router.get("/{video_id}/shots", response_model=list[ShotOut])
def get_shots(video_id: str, db: Session = Depends(get_db)) -> list[ShotRecord]:
    """Classified shots (spec: ``GET /api/videos/{id}/shots``)."""
    _require_video(db, video_id)
    return (
        db.query(ShotRecord)
        .filter(ShotRecord.video_id == video_id)
        .order_by(ShotRecord.start_frame)
        .all()
    )


@router.get("/{video_id}/events", response_model=list[EventOut])
def get_events(video_id: str, db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    """Inferred cricket events (spec section 32)."""
    _require_video(db, video_id)
    records = (
        db.query(EventRecord)
        .filter(EventRecord.video_id == video_id)
        .order_by(EventRecord.frame)
        .all()
    )
    return [
        {
            "event_id": r.event_id,
            "event_type": r.event_type,
            "frame": r.frame,
            "timestamp": r.timestamp,
            "confidence": r.confidence,
            "metadata": r.event_metadata,
        }
        for r in records
    ]


@router.get("/{video_id}/deliveries", response_model=list[DeliveryOut])
def get_deliveries(video_id: str, db: Session = Depends(get_db)) -> list[DeliveryRecord]:
    """The structured delivery table (spec section 33)."""
    _require_video(db, video_id)
    return (
        db.query(DeliveryRecord)
        .filter(DeliveryRecord.video_id == video_id)
        .order_by(DeliveryRecord.delivery_id)
        .all()
    )


def _apply_delivery_update(record: DeliveryRecord, update: DeliveryUpdate) -> None:
    """Write one delivery's human-supplied ground truth onto its row."""
    if update.runs is not None:
        record.runs = update.runs
        record.outcome = (
            "dot" if update.runs == 0
            else "four" if update.runs == 4
            else "six" if update.runs == 6
            else f"{update.runs}_runs"
        )
    if update.outcome is not None:
        record.outcome = update.outcome
    if update.shot_type is not None:
        record.shot_type = update.shot_type
        # A human correction is ground truth, so it supersedes the model's
        # confidence rather than keeping a stale number beside it.
        record.shot_confidence = 1.0


@router.patch("/{video_id}/deliveries", response_model=DeliveryBulkUpdateOut)
def update_deliveries(
    video_id: str,
    payload: DeliveryBulkUpdate,
    db: Session = Depends(get_db),
) -> DeliveryBulkUpdateOut:
    """Score several deliveries at once.

    Scoring an innings through the single-delivery endpoint re-aggregates the
    entire analytics payload once per row — sixty deliveries means sixty
    recomputes of the same numbers. This applies every update, then recomputes
    once, which is the behaviour the dashboard wants when a user scores a whole
    innings and saves.

    Unknown delivery IDs are reported in ``not_found`` rather than failing the
    whole request, so one stale ID in a batch cannot discard the other
    fifty-nine edits.
    """
    _require_video(db, video_id)

    wanted = {item.delivery_id for item in payload.updates}
    records = {
        record.delivery_id: record
        for record in db.query(DeliveryRecord)
        .filter(
            DeliveryRecord.video_id == video_id,
            DeliveryRecord.delivery_id.in_(wanted),
        )
        .all()
    }

    updated: list[DeliveryRecord] = []
    for item in payload.updates:
        record = records.get(item.delivery_id)
        if record is None:
            continue
        _apply_delivery_update(record, item)
        updated.append(record)

    if not updated:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"None of the {len(wanted)} delivery IDs exist on video {video_id}",
        )

    db.commit()
    recompute_run_analytics(db, video_id)
    for record in updated:
        db.refresh(record)

    return DeliveryBulkUpdateOut(
        updated=len(updated),
        not_found=sorted(wanted - set(records)),
        deliveries=[DeliveryOut.model_validate(r) for r in updated],
    )


@router.patch("/{video_id}/deliveries/{delivery_id}", response_model=DeliveryOut)
def update_delivery(
    video_id: str,
    delivery_id: int,
    update: DeliveryUpdate,
    db: Session = Depends(get_db),
) -> DeliveryRecord:
    """Supply ground truth for a delivery.

    This is how run-based analytics become available: the vision system never
    infers runs, so a human supplies them here and strike rate, shot
    effectiveness and the outcome model unlock.
    """
    _require_video(db, video_id)
    record = (
        db.query(DeliveryRecord)
        .filter(
            DeliveryRecord.video_id == video_id,
            DeliveryRecord.delivery_id == delivery_id,
        )
        .first()
    )
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Delivery {delivery_id} not found")

    _apply_delivery_update(record, update)

    db.commit()
    db.refresh(record)

    # The analytics payload was computed at the end of the analysis run and
    # would otherwise still report "no run data" while this row plainly has
    # some. Refreshing the run-dependent parts here is what actually makes
    # scoring unlock strike rate and shot effectiveness; it costs milliseconds
    # because it re-aggregates rows rather than re-analysing the video.
    recompute_run_analytics(db, video_id)
    db.refresh(record)
    return record


@router.get("/{video_id}/analytics", response_model=AnalyticsOut)
def get_analytics(video_id: str, db: Session = Depends(get_db)) -> AnalyticsOut:
    """Full analytics payload (spec: ``GET /api/videos/{id}/analytics``)."""
    _require_video(db, video_id)
    record = (
        db.query(AnalyticsRecord).filter(AnalyticsRecord.video_id == video_id).first()
    )
    if record is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            "No analytics for this video yet. Run POST /analyze first.",
        )
    payload = record.payload or {}
    return AnalyticsOut(
        video_id=video_id,
        calibrated=record.calibrated,
        batting=payload.get("batting", {}),
        bowling=payload.get("bowling", {}),
        movement=payload.get("movement", []),
        movement_summary=payload.get("movement_summary", {}),
        technique_score=payload.get("technique_score", {}),
        shot_timeline=payload.get("shot_timeline", []),
        statistics=payload.get("statistics", {}),
        ball_trajectories=payload.get("ball_trajectories", []),
        fielding_positions=payload.get("fielding_positions", []),
        movement_heatmap=payload.get("movement_heatmap", {}),
        delivery_table=payload.get("delivery_table", []),
    )


@router.get("/{video_id}/stream")
def stream_video(
    video_id: str,
    annotated: bool = Query(True, description="Serve the annotated output if available"),
    db: Session = Depends(get_db),
) -> FileResponse:
    """Serve the video file for the player."""
    video = _require_video(db, video_id)

    path = Path(video.path)
    if annotated:
        job = _latest_job(db, video_id)
        if job and job.output_video and Path(job.output_video).exists():
            path = Path(job.output_video)

    if not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Video file missing: {path.name}")
    # `inline`, not the `attachment` that passing `filename=` to FileResponse
    # produces. This endpoint feeds a <video> element; an attachment
    # disposition tells the browser to download the file instead of playing it.
    return FileResponse(
        path,
        media_type="video/mp4",
        headers={"Content-Disposition": f'inline; filename="{path.name}"'},
    )


@router.get("/{video_id}/artefacts/{name:path}")
def get_artefact(video_id: str, name: str, db: Session = Depends(get_db)) -> FileResponse:
    """Download a generated artefact (CSV, chart PNG, analysis JSON).

    `{name:path}` rather than `{name}`, because a run's charts live in a
    `charts/` subdirectory and the default converter stops at the first slash.
    Percent-encoding the slash does not help: uvicorn unquotes the path before
    Starlette routes it, so `charts%2Fpitch_map.png` arrives already split.
    With the plain converter every chart in the Reports tab was a 404.
    """
    _require_video(db, video_id)
    output_dir = (settings.output_path / video_id).resolve()

    candidate = (output_dir / name).resolve()
    # Containment check: `name` is client-supplied and must not escape the
    # video's own output directory. `is_relative_to` compares path components,
    # so a sibling directory whose name merely starts with this one's — the
    # hole a string prefix check leaves open — is not containment.
    if not candidate.is_relative_to(output_dir):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid artefact path")
    if not candidate.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Artefact not found: {name}")
    return FileResponse(candidate, filename=candidate.name)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_video(db: Session, video_id: str) -> Video:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Video {video_id} not found")
    return video


def _latest_job(db: Session, video_id: str) -> AnalysisJob | None:
    return (
        db.query(AnalysisJob)
        .filter(AnalysisJob.video_id == video_id)
        .order_by(desc(AnalysisJob.created_at))
        .first()
    )


def _load_artefact(video_id: str) -> dict[str, Any]:
    path = settings.output_path / video_id / "analysis.json"
    if not path.exists():
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            "Detection data is not available. Run the analysis first.",
        )
    return json.loads(path.read_text(encoding="utf-8"))

"""Background analysis jobs (spec section 44).

Video analysis must not block the API, so an upload creates a job and returns
immediately while the work happens elsewhere.

Two execution modes behind one interface:

* **In-process worker** (default) — a single background thread with a queue.
  Deliberately *one* worker: there is one GPU, so running two analyses
  concurrently would thrash VRAM and finish both slower than running them in
  sequence. The queue makes that serialisation explicit rather than accidental.
* **Celery** — used automatically when ``CV_CELERY_BROKER_URL`` is set, for
  when the GPU worker lives on another machine.

Progress is written to the database on every stage change, so the frontend can
poll ``/api/videos/{id}/status`` (or subscribe over the WebSocket) and show a
real progress bar rather than an indeterminate spinner.
"""

from __future__ import annotations

import queue
import threading
import traceback
from datetime import datetime, timezone
from typing import Any

from api.database import SessionLocal, settings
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
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)

#: Listeners for live progress, keyed by job id. The WebSocket route
#: subscribes here so it does not have to poll the database.
_progress_listeners: dict[str, list[Any]] = {}
_listener_lock = threading.Lock()


def subscribe(job_id: str, callback) -> None:
    with _listener_lock:
        _progress_listeners.setdefault(job_id, []).append(callback)


def unsubscribe(job_id: str, callback) -> None:
    with _listener_lock:
        listeners = _progress_listeners.get(job_id) or []
        if callback in listeners:
            listeners.remove(callback)
        if not listeners:
            _progress_listeners.pop(job_id, None)


def _notify(job_id: str, payload: dict[str, Any]) -> None:
    with _listener_lock:
        listeners = list(_progress_listeners.get(job_id) or [])
    for callback in listeners:
        try:
            callback(payload)
        except Exception:  # noqa: BLE001 - a dead listener must not fail the job
            log.debug("Progress listener failed for job %s", job_id, exc_info=True)


# ---------------------------------------------------------------------------
# The actual work
# ---------------------------------------------------------------------------


def run_analysis_job(job_id: str) -> dict[str, Any]:
    """Execute one analysis job. Safe to call from a thread or a Celery task."""
    from cricketvision.config import load_config
    from cricketvision.pipeline.inference import CricketPipeline

    db = SessionLocal()
    try:
        job = db.get(AnalysisJob, job_id)
        if job is None:
            log.error("Job %s not found", job_id)
            return {"error": "job not found"}

        video = db.get(Video, job.video_id)
        if video is None:
            _fail(db, job, "Video record not found")
            return {"error": "video not found"}

        job.status = JobStatus.RUNNING
        job.started_at = datetime.now(timezone.utc)
        job.stage = "starting"
        job.progress = 0.0
        video.status = VideoStatus.PROCESSING
        db.commit()
        _notify(job_id, _status_payload(job))

        options = dict(job.options or {})

        def on_progress(stage: str, pct: float, message: str) -> None:
            # A short-lived session per update: the pipeline runs for minutes,
            # and holding one open transaction across it would block readers.
            inner = SessionLocal()
            try:
                current = inner.get(AnalysisJob, job_id)
                if current is None:
                    return
                current.stage = stage
                current.progress = round(float(pct), 4)
                current.message = message
                inner.commit()
                _notify(job_id, _status_payload(current))
            finally:
                inner.close()

        cfg = load_config("inference")
        overrides: dict[str, Any] = {}
        if options.get("enable_pose") is False:
            overrides.setdefault("pose", {})["enabled"] = False
        if options.get("enable_shots") is False:
            overrides.setdefault("shots", {})["enabled"] = False
        if options.get("enable_events") is False:
            overrides.setdefault("events", {})["enabled"] = False
        if overrides:
            cfg = cfg.merged(overrides)

        pipeline = CricketPipeline(
            cfg,
            progress=on_progress,
            calibration_path=options.get("calibration_path"),
        )
        output_dir = settings.output_path / video.id
        result = pipeline.analyse(
            video.path,
            output_dir,
            max_frames=options.get("max_frames"),
            frame_skip=int(options.get("frame_skip", 1) or 1),
            write_video=bool(options.get("write_video", True)),
            video_id=video.id,
        )

        _persist_result(db, video, job, result)

        job.status = JobStatus.COMPLETED
        job.progress = 1.0
        job.stage = "done"
        job.message = "Analysis complete"
        job.finished_at = datetime.now(timezone.utc)
        job.stages = result.stages
        job.timings = result.timings
        job.output_video = result.output_video or ""
        job.artefacts = result.artefacts
        video.status = VideoStatus.ANALYSED
        db.commit()
        _notify(job_id, _status_payload(job))

        log.info("Job %s completed in %.1fs", job_id, result.timings.get("total", 0.0))
        return {"job_id": job_id, "status": "completed"}

    except Exception as exc:  # noqa: BLE001 - a failed job must be recorded, not crash the worker
        log.exception("Job %s failed", job_id)
        job = db.get(AnalysisJob, job_id)
        if job is not None:
            _fail(db, job, f"{type(exc).__name__}: {exc}", traceback.format_exc())
            _notify(job_id, _status_payload(job))
        return {"job_id": job_id, "status": "failed", "error": str(exc)}
    finally:
        db.close()


def _fail(db, job: AnalysisJob, message: str, detail: str = "") -> None:
    job.status = JobStatus.FAILED
    job.stage = "failed"
    job.error = (message + ("\n\n" + detail if detail else ""))[:8000]
    job.finished_at = datetime.now(timezone.utc)
    video = db.get(Video, job.video_id)
    if video is not None:
        video.status = VideoStatus.FAILED
    db.commit()


def _status_payload(job: AnalysisJob) -> dict[str, Any]:
    return {
        "job_id": job.id,
        "video_id": job.video_id,
        "status": job.status.value if hasattr(job.status, "value") else str(job.status),
        "progress": job.progress,
        "stage": job.stage,
        "message": job.message,
        "error": job.error,
    }


def _persist_result(db, video: Video, job: AnalysisJob, result) -> None:
    """Write the pipeline output into the database."""
    # Re-running an analysis replaces the previous results for that video
    # rather than accumulating duplicates.
    for model in (TrackRecord, BallTrajectoryRecord, DeliveryRecord, ShotRecord, EventRecord):
        db.query(model).filter(model.video_id == video.id).delete(synchronize_session=False)
    db.query(AnalyticsRecord).filter(AnalyticsRecord.video_id == video.id).delete(
        synchronize_session=False
    )

    meta = result.video
    video.duration = meta.duration
    video.fps = meta.fps
    video.width = meta.width
    video.height = meta.height
    video.frame_count = meta.frame_count
    video.codec = meta.codec

    movement_by_track = {
        m.get("track_id"): m for m in (result.analytics.get("movement") or [])
    }
    for track in result.tracks:
        movement = movement_by_track.get(track.track_id, {})
        distance = movement.get("distance", {})
        db.add(
            TrackRecord(
                video_id=video.id,
                track_id=track.track_id,
                class_name=track.class_name,
                role=track.role or "",
                role_confidence=track.role_confidence,
                first_frame=track.first_frame,
                last_frame=track.last_frame,
                n_points=track.length,
                distance=float(distance.get("value", 0.0)),
                distance_unit=str(distance.get("unit", "px")),
                mean_speed=float((movement.get("mean_speed") or {}).get("value", 0.0)),
                max_speed=float((movement.get("max_speed") or {}).get("value", 0.0)),
                calibrated=bool(distance.get("calibrated", False)),
                path=movement.get("positions", []),
            )
        )

    speed_by_trajectory = {
        a["trajectory_id"]: a.get("speed", {})
        for a in (result.analytics.get("ball_trajectories") or [])
    }
    for trajectory in result.ball_trajectories:
        db.add(
            BallTrajectoryRecord(
                video_id=video.id,
                trajectory_id=trajectory.trajectory_id,
                start_frame=trajectory.start_frame,
                end_frame=trajectory.end_frame,
                n_points=len(trajectory.points),
                observed_points=trajectory.observed_count,
                detection_rate=trajectory.detection_rate,
                bounce_frames=trajectory.bounce_frames,
                points=[p.to_dict() for p in trajectory.points],
                speed=speed_by_trajectory.get(trajectory.trajectory_id, {}),
            )
        )

    pitch_map = (result.analytics.get("bowling") or {}).get("pitch_map") or []
    for index, delivery in enumerate(result.deliveries):
        pitch = pitch_map[index] if index < len(pitch_map) else {}
        db.add(
            DeliveryRecord(
                video_id=video.id,
                delivery_id=delivery.delivery_id,
                start_time=delivery.start_time,
                end_time=delivery.end_time,
                start_frame=delivery.start_frame,
                end_frame=delivery.end_frame,
                bowler_track_id=delivery.bowler_track_id,
                batsman_track_id=delivery.batsman_track_id,
                shot_type=delivery.shot_type,
                shot_confidence=delivery.shot_confidence,
                ball_speed_px_s=delivery.ball_speed_px_s,
                ball_speed_kmh=delivery.ball_speed_kmh,
                bounce_x=delivery.bounce_x,
                bounce_y=delivery.bounce_y,
                length=pitch.get("length"),
                line=pitch.get("line"),
                contact_frame=delivery.contact_frame,
                runs=delivery.runs,
                outcome=delivery.outcome,
            )
        )

    for shot in result.shots:
        db.add(
            ShotRecord(
                video_id=video.id,
                shot_id=shot.shot_id,
                track_id=shot.track_id,
                start_time=shot.start_time,
                end_time=shot.end_time,
                start_frame=shot.start_frame,
                end_frame=shot.end_frame,
                shot_type=shot.shot_type,
                confidence=shot.confidence,
                probabilities=shot.probabilities,
            )
        )

    for event in result.events:
        db.add(
            EventRecord(
                video_id=video.id,
                event_id=event.event_id,
                event_type=event.event_type,
                frame=event.frame,
                timestamp=event.timestamp,
                confidence=event.confidence,
                event_metadata=event.metadata,
            )
        )

    analytics = result.analytics
    db.add(
        AnalyticsRecord(
            video_id=video.id,
            job_id=job.id,
            calibrated=bool(analytics.get("calibrated")),
            batting=analytics.get("batting", {}),
            bowling=analytics.get("bowling", {}),
            movement=analytics.get("movement", []),
            technique=analytics.get("technique_score", {}),
            statistics=analytics.get("statistics", {}),
            payload=analytics,
        )
    )
    db.commit()


# ---------------------------------------------------------------------------
# In-process worker
# ---------------------------------------------------------------------------


class InProcessWorker:
    """A single background thread consuming a FIFO job queue.

    One worker by design: the GPU is the bottleneck and running two analyses
    at once makes both slower while risking an out-of-memory failure.
    """

    def __init__(self) -> None:
        self._queue: queue.Queue[str] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._current: str | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="cv-worker", daemon=True)
        self._thread.start()
        log.info("In-process analysis worker started (single GPU slot)")

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        # Sentinel so the blocking get() returns promptly.
        self._queue.put("")
        if self._thread:
            self._thread.join(timeout=timeout)
        log.info("In-process analysis worker stopped")

    def submit(self, job_id: str) -> None:
        self._queue.put(job_id)
        log.info("Queued job %s (queue depth %d)", job_id, self._queue.qsize())

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                job_id = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if not job_id:
                continue
            self._current = job_id
            try:
                run_analysis_job(job_id)
            except Exception:  # noqa: BLE001 - the worker must survive a bad job
                log.exception("Worker loop error on job %s", job_id)
            finally:
                self._current = None
                self._queue.task_done()

    @property
    def status(self) -> dict[str, Any]:
        return {
            "mode": "in-process",
            "running": bool(self._thread and self._thread.is_alive()),
            "queue_depth": self._queue.qsize(),
            "current_job": self._current,
        }


worker = InProcessWorker()


def submit_job(job_id: str) -> str:
    """Dispatch a job to whichever backend is configured."""
    if settings.use_celery:
        from api.worker import analyse_video_task

        analyse_video_task.delay(job_id)
        log.info("Dispatched job %s to Celery", job_id)
        return "celery"
    worker.submit(job_id)
    return "in-process"


def worker_status() -> dict[str, Any]:
    if settings.use_celery:
        return {"mode": "celery", "broker": settings.celery_broker_url.split("@")[-1]}
    return worker.status

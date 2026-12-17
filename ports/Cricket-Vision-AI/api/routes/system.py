"""Health, capability and live-progress endpoints.

``/api/health`` is deliberately detailed: it reports which models are actually
present, whether the detector is running on pretrained fallback weights, and
whether the GPU is being used. That means the frontend can tell the user
"shot classification unavailable — no trained model" instead of silently
showing an empty chart, and an operator can diagnose a slow run without
reading logs.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.database import get_db, settings
from api.jobs import subscribe, unsubscribe, worker_status
from api.models import AnalysisJob
from api.schemas import HealthOut
from cricketvision import __version__
from cricketvision.config import load_config, resolve_path
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)
router = APIRouter(tags=["system"])


@router.get("/api/health", response_model=HealthOut)
def health(db: Session = Depends(get_db)) -> HealthOut:
    """Report what this deployment can actually do right now."""
    database_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        log.error("Database health check failed: %s", exc)
        database_ok = False

    gpu_available = False
    gpu_name = None
    try:
        import torch

        gpu_available = torch.cuda.is_available()
        if gpu_available:
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    cfg = load_config("inference")
    detector_weights = resolve_path(settings.detector_weights or cfg.get("detection.weights"))
    detector_ready = bool(detector_weights and detector_weights.exists())
    shot_weights = resolve_path(settings.shot_weights or cfg.get("shots.weights"))

    return HealthOut(
        status="ok" if database_ok else "degraded",
        version=__version__,
        database=database_ok,
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        detector_ready=detector_ready,
        # The fallback still works, but the client must be able to say so.
        detector_is_fallback=not detector_ready,
        shot_classifier_ready=bool(shot_weights and shot_weights.exists()),
        worker=worker_status().get("mode", "unknown"),
    )


#: Capabilities depend only on which model files exist, and that changes when a
#: training run promotes new weights — rarely, but not never. Re-reading
#: ``inference.yaml`` and re-resolving three paths on every dashboard page load
#: is waste, so the answer is cached against the on-disk state of the files it
#: depends on: (path, mtime, size). Promoting a detector therefore shows up on
#: the very next request rather than after a timeout, and a stale answer cannot
#: outlive the file that produced it.
_CAPABILITIES_CACHE: dict[str, Any] = {"key": None, "value": None}


def _model_paths() -> dict[str, Any]:
    """Resolve the three model paths capabilities depends on."""
    cfg = load_config("inference")
    return {
        "cfg": cfg,
        "detector": resolve_path(settings.detector_weights or cfg.get("detection.weights")),
        "shots": resolve_path(settings.shot_weights or cfg.get("shots.weights")),
        "calibration": resolve_path(cfg.get("ball.speed.calibration")),
    }


def _fingerprint(paths: dict[str, Any]) -> tuple:
    stamps = []
    for name in ("detector", "shots", "calibration"):
        path = paths[name]
        try:
            stat = path.stat() if path is not None else None
        except OSError:
            stat = None
        stamps.append((str(path), None if stat is None else (stat.st_mtime_ns, stat.st_size)))
    return tuple(stamps)


def invalidate_capabilities_cache() -> None:
    """Drop the cached capabilities. Only needed if a path itself is reconfigured."""
    _CAPABILITIES_CACHE["key"] = None
    _CAPABILITIES_CACHE["value"] = None


@router.get("/api/capabilities")
def capabilities() -> dict[str, Any]:
    """What each pipeline stage can do given the models currently installed.

    The frontend uses this to decide which dashboard panels to render and what
    caveat to show on each, so a missing model produces an explanation rather
    than an empty chart.
    """
    paths = _model_paths()
    key = _fingerprint(paths)
    if _CAPABILITIES_CACHE["key"] == key:
        return _CAPABILITIES_CACHE["value"]

    payload = _build_capabilities(paths)
    _CAPABILITIES_CACHE["key"] = key
    _CAPABILITIES_CACHE["value"] = payload
    return payload


def _build_capabilities(paths: dict[str, Any]) -> dict[str, Any]:
    cfg = paths["cfg"]
    detector_weights = paths["detector"]
    shot_weights = paths["shots"]
    calibration = paths["calibration"]

    detector_trained = bool(detector_weights and detector_weights.exists())
    shots_trained = bool(shot_weights and shot_weights.exists())
    calibrated = bool(calibration and calibration.exists())

    return {
        "detection": {
            "available": True,
            "trained": detector_trained,
            "mode": "custom" if detector_trained else "coco_fallback",
            "note": (
                "Custom cricket detector."
                if detector_trained
                else "Running pretrained COCO weights remapped into the cricket "
                     "ontology. Players and ball are detected; specific roles are "
                     "inferred geometrically from tracking."
            ),
        },
        "tracking": {"available": True, "tracker": cfg.get("tracking.tracker", "bytetrack")},
        "ball_tracking": {
            "available": True,
            "trained_detector": detector_trained,
            # Reported because it changes what the numbers mean, not only how
            # fast they arrive: without it the ball's detections are whatever
            # survived the player tracker's frame-to-frame association, which a
            # ball crossing ~100 px per frame does not survive.
            "detection_pass": bool(
                cfg.get("ball.enabled", True) and cfg.get("ball.detection_pass", True)
            ),
            "note": (
                "The ball is detected in a pass of its own, so its detections are "
                "not filtered by the player tracker's association step."
                if cfg.get("ball.enabled", True) and cfg.get("ball.detection_pass", True)
                else "ball.detection_pass is off: ball detections come from the "
                     "tracked pass, which keeps only boxes ByteTrack could "
                     "associate between frames — a fast ball has no overlap to "
                     "associate on, so expect far fewer trajectories."
            ),
        },
        "pose": {"available": True, "backend": cfg.get("pose.backend", "yolo")},
        "shot_classification": {
            "available": shots_trained,
            "note": (
                "Trained cricket shot classifier."
                if shots_trained
                else "No trained model. There is no pretrained model for cricket "
                     "shots, so this stage is skipped rather than producing "
                     "guessed labels. Train one with scripts/train_shots.py."
            ),
        },
        "events": {"available": True, "note": "Inferred with per-event confidence."},
        "physical_units": {
            "available": calibrated,
            "note": (
                "Camera calibrated: speeds in km/h, distances in metres, real pitch map."
                if calibrated
                else "Uncalibrated: speeds are image-plane px/s, distances are pixels, "
                     "and line/length classification is unavailable."
            ),
        },
        "runs_and_scoring": {
            "available": False,
            "note": (
                "Runs are never inferred from video. Supply them per delivery via "
                "PATCH /api/videos/{id}/deliveries/{delivery_id} to unlock strike "
                "rate, shot effectiveness and outcome modelling."
            ),
        },
    }


@router.get("/api/worker")
def worker() -> dict[str, Any]:
    return worker_status()


@router.websocket("/ws/jobs/{job_id}")
async def job_progress(websocket: WebSocket, job_id: str) -> None:
    """Stream live progress for one job (spec section 44).

    Avoids the frontend polling every second during a multi-minute analysis.
    """
    await websocket.accept()
    loop = asyncio.get_running_loop()
    outbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def on_progress(payload: dict[str, Any]) -> None:
        # Called from the worker thread; hop back onto the event loop.
        loop.call_soon_threadsafe(outbox.put_nowait, payload)

    subscribe(job_id, on_progress)
    try:
        from api.database import SessionLocal

        db = SessionLocal()
        try:
            job = db.get(AnalysisJob, job_id)
            if job is not None:
                await websocket.send_json(
                    {
                        "job_id": job.id,
                        "video_id": job.video_id,
                        "status": job.status.value,
                        "progress": job.progress,
                        "stage": job.stage,
                        "message": job.message,
                        "error": job.error,
                    }
                )
        finally:
            db.close()

        while True:
            try:
                payload = await asyncio.wait_for(outbox.get(), timeout=30.0)
            except asyncio.TimeoutError:
                # Keep-alive: proxies drop idle WebSockets, and an analysis
                # stage can legitimately run for minutes without an update.
                await websocket.send_json({"type": "ping"})
                continue

            await websocket.send_json(payload)
            if payload.get("status") in {"completed", "failed", "cancelled"}:
                break
    except WebSocketDisconnect:
        log.debug("WebSocket disconnected for job %s", job_id)
    except Exception as exc:  # noqa: BLE001
        log.warning("WebSocket error for job %s: %s", job_id, exc)
    finally:
        unsubscribe(job_id, on_progress)
        # The client may already be gone; closing an closed socket is not an
        # error worth reporting.
        with contextlib.suppress(Exception):
            await websocket.close()

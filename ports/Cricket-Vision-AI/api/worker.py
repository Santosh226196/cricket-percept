"""Celery GPU worker (spec section 44, production path).

Only used when ``CV_CELERY_BROKER_URL`` is set; otherwise the API runs the
in-process thread worker in ``api.jobs``, which is the better choice on a
single-GPU development box.

Run with:
    celery -A api.worker.celery_app worker --loglevel=info --pool=solo

``--pool=solo`` is not optional on Windows *and* is the right choice anywhere
for this workload: the default prefork pool forks after CUDA has been
initialised, which corrupts the CUDA context in the child. One process, one
GPU, one job at a time.
"""

from __future__ import annotations

from typing import Any

from celery import Celery

from api.database import settings
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)

celery_app = Celery(
    "cricketvision",
    broker=settings.celery_broker_url or "redis://localhost:6379/0",
    backend=settings.celery_result_backend or settings.celery_broker_url or "redis://localhost:6379/1",
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    # A long video legitimately takes many minutes; the defaults would kill it.
    task_time_limit=7200,
    task_soft_time_limit=6900,
    # One task at a time: they all contend for the same GPU.
    worker_concurrency=1,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    # If the worker dies mid-analysis, requeue rather than losing the job.
    task_reject_on_worker_lost=True,
    result_expires=86400,
)


@celery_app.task(name="cricketvision.analyse_video", bind=True, max_retries=1)
def analyse_video_task(self, job_id: str) -> dict[str, Any]:
    """Run one analysis job on the GPU worker."""
    from api.jobs import run_analysis_job

    log.info("Celery task %s starting analysis job %s", self.request.id, job_id)
    return run_analysis_job(job_id)


@celery_app.task(name="cricketvision.health")
def health_task() -> dict[str, Any]:
    """Report the worker's GPU status, for monitoring."""
    payload: dict[str, Any] = {"ok": True}
    try:
        import torch

        payload["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            payload["device"] = torch.cuda.get_device_name(0)
            payload["memory_allocated_mb"] = round(
                torch.cuda.memory_allocated(0) / 1024**2, 1
            )
            payload["memory_reserved_mb"] = round(
                torch.cuda.memory_reserved(0) / 1024**2, 1
            )
    except ImportError:
        payload["cuda_available"] = False
    return payload

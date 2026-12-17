"""CricketVision AI — FastAPI application (spec sections 42, 43, 44).

Run with:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Interactive docs at http://localhost:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from api.database import init_db, settings
from api.jobs import worker
from api.routes import players, system, videos
from cricketvision import __version__
from cricketvision.logging_utils import get_logger, setup_logging

setup_logging()
log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create tables and start the background worker on boot."""
    init_db()
    if not settings.use_celery:
        worker.start()
    else:
        log.info("Celery broker configured; not starting the in-process worker")
    log.info("CricketVision AI API v%s ready on %s:%s",
             __version__, settings.api_host, settings.api_port)
    yield
    if not settings.use_celery:
        worker.stop()


app = FastAPI(
    title="CricketVision AI",
    version=__version__,
    lifespan=lifespan,
    description=(
        "End-to-end cricket computer vision and analytics API.\n\n"
        "**On interpreting results.** Unless a pitch calibration is supplied, "
        "speeds and distances are image-plane estimates in pixels, not physical "
        "units — every such value is returned with its unit and a `calibrated` "
        "flag. Runs are never inferred from video; supply them per delivery to "
        "unlock strike rate and shot effectiveness. Check `/api/capabilities` "
        "to see which stages have trained models available."
    ),
    openapi_tags=[
        {"name": "videos", "description": "Upload, analyse and query cricket videos"},
        {"name": "players", "description": "Player registry, statistics and comparison"},
        {"name": "system", "description": "Health, capabilities and live job progress"},
    ],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(videos.router)
app.include_router(players.router)
app.include_router(system.router)

# Charts and annotated videos are served straight off disk; the API only ever
# writes into this directory, so exposing it read-only is safe and saves
# routing every PNG through a handler.
settings.output_path.mkdir(parents=True, exist_ok=True)
app.mount("/static/outputs", StaticFiles(directory=str(settings.output_path)), name="outputs")


@app.get("/", tags=["system"])
def root() -> dict[str, object]:
    return {
        "name": "CricketVision AI",
        "version": __version__,
        "docs": "/docs",
        "health": "/api/health",
        "capabilities": "/api/capabilities",
        "endpoints": {
            "upload": "POST /api/videos/upload",
            "analyze": "POST /api/videos/{id}/analyze",
            "status": "GET /api/videos/{id}/status",
            "detections": "GET /api/videos/{id}/detections",
            "tracking": "GET /api/videos/{id}/tracking",
            "ball": "GET /api/videos/{id}/ball",
            "shots": "GET /api/videos/{id}/shots",
            "events": "GET /api/videos/{id}/events",
            "deliveries": "GET /api/videos/{id}/deliveries",
            "analytics": "GET /api/videos/{id}/analytics",
            "player_statistics": "GET /api/players/{id}/statistics",
            "compare": "POST /api/players/compare",
            "live_progress": "WS /ws/jobs/{job_id}",
        },
    }


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return a structured error instead of leaking a stack trace to the client."""
    log.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "type": type(exc).__name__,
            "path": request.url.path,
        },
    )


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )

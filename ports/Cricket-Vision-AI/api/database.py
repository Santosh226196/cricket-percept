"""Database engine, session management and settings (spec section 45).

PostgreSQL in production (via ``CV_DATABASE_URL``), SQLite as the zero-setup
default so the API runs immediately after a clone. The switch is one env var
and the schema is identical, because everything goes through SQLAlchemy's
declarative layer rather than raw SQL.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from cricketvision.constants import PROJECT_ROOT
from cricketvision.logging_utils import get_logger

log = get_logger(__name__)

#: Zero-setup default. Absolute, so the database is the same file whether the
#: server was started from the project root, from `.venv/Scripts`, or anywhere
#: else — a relative SQLite path would silently create a second, empty database
#: next to whatever directory the process happened to start in.
SQLITE_URL = f"sqlite:///{(PROJECT_ROOT / 'cricketvision.db').as_posix()}"


class Settings(BaseSettings):
    """Runtime configuration, read from the environment and ``.env``."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"), env_prefix="CV_", extra="ignore"
    )

    # SQLite default: no external service needed to run the API.
    database_url: str = SQLITE_URL
    upload_dir: str = "data/uploads"
    output_dir: str = "outputs"
    model_dir: str = "models"

    detector_weights: str = "models/detector/best.pt"
    pose_weights: str = "yolo11n-pose.pt"
    shot_weights: str = "models/shots/best.pt"
    device: str = "cuda:0"

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:3000"

    celery_broker_url: str = ""
    celery_result_backend: str = ""

    #: Guard against a browser upload filling the disk.
    max_upload_mb: int = 2048

    @field_validator("database_url", mode="before")
    @classmethod
    def _blank_means_sqlite(cls, value: str | None) -> str:
        """Treat an empty ``CV_DATABASE_URL`` as "use the default".

        ``.env`` files commonly carry a key with no value — either as a
        placeholder or because the operator cleared it to fall back. Pydantic
        reads that as the empty string, which would override the SQLite default
        and hand SQLAlchemy an unparseable URL. Blank should mean "unset", so
        that clearing the variable does the obvious thing.
        """
        if value is None or not str(value).strip():
            return SQLITE_URL
        return str(value).strip()

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def upload_path(self) -> Path:
        path = Path(self.upload_dir)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def output_path(self) -> Path:
        path = Path(self.output_dir)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def use_celery(self) -> bool:
        """Celery only when a broker is configured; otherwise an in-process worker.

        For a single-GPU dev box the thread worker is genuinely better: it
        avoids a second CUDA context and there is only one GPU to serialise on
        anyway. Celery matters when the worker moves to another machine.
        """
        return bool(self.celery_broker_url.strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

_connect_args = {}
if settings.database_url.startswith("sqlite"):
    # FastAPI serves requests from a thread pool; SQLite's default
    # same-thread check would reject those connections.
    _connect_args = {"check_same_thread": False}

engine = create_engine(
    settings.database_url,
    connect_args=_connect_args,
    pool_pre_ping=True,
    future=True,
)

if settings.database_url.startswith("sqlite"):

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection, _record):  # pragma: no cover
        cursor = dbapi_connection.cursor()
        # WAL lets the background worker write results while the API reads.
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.close()


SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, future=True)


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a scoped session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create tables if they do not exist."""
    from api.models import Base

    settings.upload_path.mkdir(parents=True, exist_ok=True)
    settings.output_path.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)
    log.info(
        "Database ready at %s",
        settings.database_url.split("@")[-1],  # never log credentials
    )

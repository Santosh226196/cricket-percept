"""SQLAlchemy models (spec section 45).

Tables: ``users``, ``videos``, ``analysis_jobs``, ``players``, ``tracks``,
``detections``, ``ball_trajectories``, ``deliveries``, ``shots``, ``events``
and ``analytics``.

Two storage decisions worth stating:

* **Per-frame data is summarised, not row-per-frame.** A 3-minute video at
  30 fps with 8 tracked players is ~43,000 track points; writing one row each
  makes the database large and slow for no analytical gain, since the frontend
  draws from the JSON artefact. Tracks store their summary plus a compact
  points blob; full detail stays in ``analysis.json`` on disk.
* **``deliveries`` is the analytical table.** It is one row per delivery with
  proper columns and indexes, because that is the table anyone will actually
  query, join and aggregate over.
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


def _uuid() -> str:
    return uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(timezone.utc)


class JobStatus(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class VideoStatus(str, enum.Enum):
    UPLOADED = "uploaded"
    QUEUED = "queued"
    PROCESSING = "processing"
    ANALYSED = "analysed"
    FAILED = "failed"


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    display_name: Mapped[str] = mapped_column(String(120), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    videos: Mapped[list[Video]] = relationship(back_populates="owner")


class Video(Base):
    __tablename__ = "videos"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    filename: Mapped[str] = mapped_column(String(512))
    original_name: Mapped[str] = mapped_column(String(512), default="")
    path: Mapped[str] = mapped_column(String(1024))
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    duration: Mapped[float] = mapped_column(Float, default=0.0)
    fps: Mapped[float] = mapped_column(Float, default=0.0)
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    codec: Mapped[str] = mapped_column(String(16), default="")
    frame_count: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[VideoStatus] = mapped_column(
        Enum(VideoStatus, native_enum=False), default=VideoStatus.UPLOADED, index=True
    )
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    owner_id: Mapped[str | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    notes: Mapped[str] = mapped_column(Text, default="")

    owner: Mapped[User | None] = relationship(back_populates="videos")
    jobs: Mapped[list[AnalysisJob]] = relationship(
        back_populates="video", cascade="all, delete-orphan"
    )
    tracks: Mapped[list[TrackRecord]] = relationship(
        back_populates="video", cascade="all, delete-orphan"
    )
    deliveries: Mapped[list[DeliveryRecord]] = relationship(
        back_populates="video", cascade="all, delete-orphan"
    )

    @property
    def resolution(self) -> str:
        return f"{self.width}x{self.height}"


class AnalysisJob(Base):
    __tablename__ = "analysis_jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.id"), index=True)
    status: Mapped[JobStatus] = mapped_column(
        Enum(JobStatus, native_enum=False), default=JobStatus.PENDING, index=True
    )
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    stage: Mapped[str] = mapped_column(String(64), default="pending")
    message: Mapped[str] = mapped_column(Text, default="")
    error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    #: Options the run was launched with, so a result is reproducible.
    options: Mapped[dict] = mapped_column(JSON, default=dict)
    #: Which stages actually ran and with what model — the provenance record.
    stages: Mapped[dict] = mapped_column(JSON, default=dict)
    timings: Mapped[dict] = mapped_column(JSON, default=dict)
    output_video: Mapped[str] = mapped_column(String(1024), default="")
    artefacts: Mapped[dict] = mapped_column(JSON, default=dict)

    video: Mapped[Video] = relationship(back_populates="jobs")

    @property
    def duration_seconds(self) -> float | None:
        if self.started_at and self.finished_at:
            return (self.finished_at - self.started_at).total_seconds()
        return None


class Player(Base):
    """A named player, optionally linked to tracks across videos."""

    __tablename__ = "players"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(120), index=True)
    role: Mapped[str] = mapped_column(String(32), default="")
    handedness: Mapped[str] = mapped_column(String(16), default="unknown")
    team: Mapped[str] = mapped_column(String(120), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    tracks: Mapped[list[TrackRecord]] = relationship(back_populates="player")


class TrackRecord(Base):
    """One tracked object over one video."""

    __tablename__ = "tracks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.id"), index=True)
    track_id: Mapped[int] = mapped_column(Integer)
    class_name: Mapped[str] = mapped_column(String(32), index=True)
    role: Mapped[str] = mapped_column(String(32), default="")
    role_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    first_frame: Mapped[int] = mapped_column(Integer, default=0)
    last_frame: Mapped[int] = mapped_column(Integer, default=0)
    n_points: Mapped[int] = mapped_column(Integer, default=0)
    distance: Mapped[float] = mapped_column(Float, default=0.0)
    distance_unit: Mapped[str] = mapped_column(String(8), default="px")
    mean_speed: Mapped[float] = mapped_column(Float, default=0.0)
    max_speed: Mapped[float] = mapped_column(Float, default=0.0)
    calibrated: Mapped[bool] = mapped_column(Boolean, default=False)
    #: Sub-sampled path, enough to draw the movement map without a join.
    path: Mapped[list] = mapped_column(JSON, default=list)
    player_id: Mapped[str | None] = mapped_column(ForeignKey("players.id"), nullable=True)

    video: Mapped[Video] = relationship(back_populates="tracks")
    player: Mapped[Player | None] = relationship(back_populates="tracks")

    __table_args__ = (Index("ix_tracks_video_track", "video_id", "track_id", unique=True),)


class BallTrajectoryRecord(Base):
    __tablename__ = "ball_trajectories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.id"), index=True)
    trajectory_id: Mapped[int] = mapped_column(Integer)
    start_frame: Mapped[int] = mapped_column(Integer, default=0)
    end_frame: Mapped[int] = mapped_column(Integer, default=0)
    n_points: Mapped[int] = mapped_column(Integer, default=0)
    observed_points: Mapped[int] = mapped_column(Integer, default=0)
    #: The honest quality metric: what fraction was measured, not interpolated.
    detection_rate: Mapped[float] = mapped_column(Float, default=0.0)
    bounce_frames: Mapped[list] = mapped_column(JSON, default=list)
    points: Mapped[list] = mapped_column(JSON, default=list)
    speed: Mapped[dict] = mapped_column(JSON, default=dict)


class DeliveryRecord(Base):
    """One delivery — the analytical unit (spec sections 33, 52)."""

    __tablename__ = "deliveries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.id"), index=True)
    delivery_id: Mapped[int] = mapped_column(Integer)
    start_time: Mapped[float] = mapped_column(Float, default=0.0)
    end_time: Mapped[float] = mapped_column(Float, default=0.0)
    start_frame: Mapped[int] = mapped_column(Integer, default=0)
    end_frame: Mapped[int] = mapped_column(Integer, default=0)
    bowler_track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    batsman_track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    shot_type: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    shot_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    ball_speed_px_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    ball_speed_kmh: Mapped[float | None] = mapped_column(Float, nullable=True)
    bounce_x: Mapped[float | None] = mapped_column(Float, nullable=True)
    bounce_y: Mapped[float | None] = mapped_column(Float, nullable=True)
    length: Mapped[str | None] = mapped_column(String(24), nullable=True)
    line: Mapped[str | None] = mapped_column(String(24), nullable=True)
    contact_frame: Mapped[int | None] = mapped_column(Integer, nullable=True)
    #: Nullable by design: runs are supplied by a human, never inferred.
    runs: Mapped[int | None] = mapped_column(Integer, nullable=True)
    outcome: Mapped[str | None] = mapped_column(String(24), nullable=True)

    video: Mapped[Video] = relationship(back_populates="deliveries")

    __table_args__ = (
        Index("ix_deliveries_video_delivery", "video_id", "delivery_id", unique=True),
    )


class ShotRecord(Base):
    __tablename__ = "shots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.id"), index=True)
    shot_id: Mapped[int] = mapped_column(Integer)
    track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    start_time: Mapped[float] = mapped_column(Float, default=0.0)
    end_time: Mapped[float] = mapped_column(Float, default=0.0)
    start_frame: Mapped[int] = mapped_column(Integer, default=0)
    end_frame: Mapped[int] = mapped_column(Integer, default=0)
    shot_type: Mapped[str] = mapped_column(String(32), index=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    probabilities: Mapped[dict] = mapped_column(JSON, default=dict)


class EventRecord(Base):
    __tablename__ = "events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.id"), index=True)
    event_id: Mapped[int] = mapped_column(Integer)
    event_type: Mapped[str] = mapped_column(String(32), index=True)
    frame: Mapped[int] = mapped_column(Integer, default=0)
    timestamp: Mapped[float] = mapped_column(Float, default=0.0)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    event_metadata: Mapped[dict] = mapped_column(JSON, default=dict)


class AnalyticsRecord(Base):
    """The computed analytics payload for one video."""

    __tablename__ = "analytics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.id"), unique=True, index=True)
    job_id: Mapped[str | None] = mapped_column(ForeignKey("analysis_jobs.id"), nullable=True)
    calibrated: Mapped[bool] = mapped_column(Boolean, default=False)
    batting: Mapped[dict] = mapped_column(JSON, default=dict)
    bowling: Mapped[dict] = mapped_column(JSON, default=dict)
    movement: Mapped[list] = mapped_column(JSON, default=list)
    technique: Mapped[dict] = mapped_column(JSON, default=dict)
    statistics: Mapped[dict] = mapped_column(JSON, default=dict)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

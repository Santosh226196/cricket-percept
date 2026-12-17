"""Pydantic request/response schemas for the API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class VideoOut(BaseModel):
    """A stored video (spec section 45)."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    original_name: str = ""
    size_bytes: int = 0
    duration: float = 0.0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    frame_count: int = 0
    codec: str = ""
    status: str
    uploaded_at: datetime
    notes: str = ""

    @property
    def resolution(self) -> str:
        return f"{self.width}x{self.height}"


class VideoListOut(BaseModel):
    videos: list[VideoOut]
    total: int


class AnalyseRequest(BaseModel):
    """Options for launching an analysis run."""

    max_frames: int | None = Field(
        default=None, ge=1,
        description="Stop after this many frames. Useful for a quick preview.",
    )
    frame_skip: int = Field(
        default=1, ge=1, le=10,
        description="Process every Nth frame. Trades temporal resolution for speed.",
    )
    write_video: bool = Field(default=True, description="Render the annotated video")
    enable_pose: bool = Field(default=True)
    enable_shots: bool = Field(default=True)
    enable_events: bool = Field(default=True)
    calibration_path: str | None = Field(
        default=None,
        description="Path to a pitch calibration JSON. Without it, speeds and "
                    "distances are uncalibrated image-plane estimates.",
    )


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    video_id: str
    status: str
    progress: float
    stage: str
    message: str = ""
    error: str = ""
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    options: dict[str, Any] = Field(default_factory=dict)
    stages: dict[str, Any] = Field(default_factory=dict)
    timings: dict[str, Any] = Field(default_factory=dict)
    output_video: str = ""
    artefacts: dict[str, Any] = Field(default_factory=dict)


class StatusOut(BaseModel):
    """Compact polling response for the frontend progress bar."""

    video_id: str
    video_status: str
    job_id: str | None = None
    status: str
    progress: float
    stage: str
    message: str = ""
    error: str = ""


class TrackOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    track_id: int
    class_name: str
    role: str = ""
    role_confidence: float = 0.0
    first_frame: int
    last_frame: int
    n_points: int
    distance: float = 0.0
    distance_unit: str = "px"
    mean_speed: float = 0.0
    max_speed: float = 0.0
    calibrated: bool = False
    path: list[Any] = Field(default_factory=list)


class DetectionOut(BaseModel):
    frame: int
    class_name: str
    label: str
    confidence: float
    track_id: int | None = None
    bbox: list[float]


class BallTrajectoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    trajectory_id: int
    start_frame: int
    end_frame: int
    n_points: int
    observed_points: int
    detection_rate: float
    bounce_frames: list[int] = Field(default_factory=list)
    points: list[Any] = Field(default_factory=list)
    speed: dict[str, Any] = Field(default_factory=dict)


class ShotOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    shot_id: int
    track_id: int | None = None
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    shot_type: str
    confidence: float
    probabilities: dict[str, float] = Field(default_factory=dict)


class EventOut(BaseModel):
    event_id: int
    event_type: str
    frame: int
    timestamp: float
    confidence: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class DeliveryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    delivery_id: int
    start_time: float
    end_time: float
    start_frame: int
    end_frame: int
    bowler_track_id: int | None = None
    batsman_track_id: int | None = None
    shot_type: str | None = None
    shot_confidence: float | None = None
    ball_speed_px_s: float | None = None
    ball_speed_kmh: float | None = None
    bounce_x: float | None = None
    bounce_y: float | None = None
    length: str | None = None
    line: str | None = None
    contact_frame: int | None = None
    runs: int | None = None
    outcome: str | None = None


class DeliveryUpdate(BaseModel):
    """Human-supplied ground truth for a delivery.

    Runs are never inferred from video, so this is how run-based analytics
    (strike rate, shot effectiveness) become available.
    """

    runs: int | None = Field(default=None, ge=0, le=8)
    outcome: str | None = None
    shot_type: str | None = Field(
        default=None, description="Correct the classifier's label"
    )


class DeliveryBulkUpdateItem(DeliveryUpdate):
    """One delivery's ground truth inside a bulk update."""

    delivery_id: int = Field(description="Which delivery this update applies to")


class DeliveryBulkUpdate(BaseModel):
    """Score several deliveries in one request.

    Scoring an innings one delivery at a time re-aggregates the whole analytics
    payload after every row. This applies the whole set and recomputes once.
    """

    updates: list[DeliveryBulkUpdateItem] = Field(min_length=1, max_length=600)


class DeliveryBulkUpdateOut(BaseModel):
    updated: int
    not_found: list[int] = Field(default_factory=list)
    deliveries: list[DeliveryOut] = Field(default_factory=list)


class AnalyticsOut(BaseModel):
    video_id: str
    calibrated: bool = False
    batting: dict[str, Any] = Field(default_factory=dict)
    bowling: dict[str, Any] = Field(default_factory=dict)
    movement: list[Any] = Field(default_factory=list)
    movement_summary: dict[str, Any] = Field(default_factory=dict)
    technique_score: dict[str, Any] = Field(default_factory=dict)
    shot_timeline: list[Any] = Field(default_factory=list)
    statistics: dict[str, Any] = Field(default_factory=dict)
    ball_trajectories: list[Any] = Field(default_factory=list)
    fielding_positions: list[Any] = Field(default_factory=list)
    movement_heatmap: dict[str, Any] = Field(default_factory=dict)
    delivery_table: list[Any] = Field(default_factory=list)


class PlayerOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    role: str = ""
    handedness: str = "unknown"
    team: str = ""


class PlayerCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    role: str = ""
    handedness: str = "unknown"
    team: str = ""


class PlayerStatisticsOut(BaseModel):
    player: PlayerOut
    videos_analysed: int
    balls_faced: int
    shots_classified: int
    shot_distribution: dict[str, float] = Field(default_factory=dict)
    aggregate: dict[str, Any] = Field(default_factory=dict)
    note: str = ""


class ComparisonRequest(BaseModel):
    video_ids: list[str] = Field(min_length=2, max_length=4)
    labels: list[str] | None = None


class HealthOut(BaseModel):
    status: str
    version: str
    database: bool
    gpu_available: bool
    gpu_name: str | None = None
    detector_ready: bool
    detector_is_fallback: bool
    shot_classifier_ready: bool
    worker: str


__all__ = [
    "AnalyseRequest",
    "AnalyticsOut",
    "BallTrajectoryOut",
    "ComparisonRequest",
    "DeliveryBulkUpdate",
    "DeliveryBulkUpdateItem",
    "DeliveryBulkUpdateOut",
    "DeliveryOut",
    "DeliveryUpdate",
    "DetectionOut",
    "EventOut",
    "HealthOut",
    "JobOut",
    "PlayerCreate",
    "PlayerOut",
    "PlayerStatisticsOut",
    "ShotOut",
    "StatusOut",
    "TrackOut",
    "VideoListOut",
    "VideoOut",
]

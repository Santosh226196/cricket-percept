"""Shared fixtures.

The fixtures here build *synthetic but physically plausible* cricket data: a
ball that is bowled, bounces and is struck; players who stand roughly where a
batsman, bowler and keeper stand. That matters because most of the analytics
under test are geometric — a fixture of random numbers would pass assertions
about shapes while proving nothing about whether the maths is right.

Nothing here needs a GPU, a trained model or a real video file. Tests that do
are marked ``slow``/``gpu`` and skip themselves when the assets are absent.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cricketvision.constants import CLASS_TO_ID  # noqa: E402
from cricketvision.schema import (  # noqa: E402
    BallPoint,
    BallTrajectory,
    BBox,
    Delivery,
    Detection,
    Keypoint,
    PoseFrame,
    ShotPrediction,
    Track,
)
from helpers import (  # noqa: E402
    FPS,
    FRAME_H,
    FRAME_W,
    make_delivery_trajectory,
    make_track,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def frame_shape() -> tuple[int, int]:
    return FRAME_H, FRAME_W


@pytest.fixture
def batsman_track() -> Track:
    # Near the bottom of the frame, close to the striker's end.
    return make_track(1, 1, start=(950.0, 820.0), end=(980.0, 840.0), frames=120)


@pytest.fixture
def bowler_track() -> Track:
    # Runs in from the far end: large vertical displacement, small horizontal.
    return make_track(2, 2, start=(940.0, 240.0), end=(950.0, 520.0), frames=120)


@pytest.fixture
def keeper_track() -> Track:
    # Behind the striker, barely moves.
    return make_track(3, 3, start=(960.0, 960.0), end=(966.0, 962.0), frames=120)


@pytest.fixture
def fielder_tracks() -> list[Track]:
    return [
        make_track(4, 3, start=(300.0, 600.0), end=(420.0, 660.0), frames=120),
        make_track(5, 3, start=(1600.0, 620.0), end=(1500.0, 700.0), frames=120),
    ]


@pytest.fixture
def wicket_track() -> Track:
    """The striker's stumps: static, small, and the anchor for "near the wicket"."""
    return make_track(
        6, CLASS_TO_ID["wicket"], start=(962.0, 880.0), frames=120, size=(24.0, 74.0)
    )


@pytest.fixture
def ball_points() -> list[BallPoint]:
    """Ball positions that finish beside the batsman, which is the cue role
    assignment uses to tell a batsman from any other player at the stumps."""
    points = []
    for frame in range(0, 120, 2):
        t = frame / 118.0
        points.append(
            BallPoint(
                frame=frame,
                timestamp=frame / FPS,
                x=945.0 + t * 20.0,
                y=300.0 + t * 520.0,
                confidence=0.5,
            )
        )
    return points


@pytest.fixture
def tracks(batsman_track, bowler_track, keeper_track, fielder_tracks) -> list[Track]:
    return [batsman_track, bowler_track, keeper_track, *fielder_tracks]


@pytest.fixture
def trajectory() -> BallTrajectory:
    return make_delivery_trajectory()


@pytest.fixture
def trajectories() -> list[BallTrajectory]:
    return [
        make_delivery_trajectory(0, first_frame=0),
        make_delivery_trajectory(1, first_frame=90),
        make_delivery_trajectory(2, first_frame=180),
    ]


@pytest.fixture
def shots() -> list[ShotPrediction]:
    types = ["cover", "pull", "defense", "cover", "flick"]
    out = []
    for i, shot_type in enumerate(types):
        start = i * 90 + 20
        probabilities = {shot_type: 0.7, "straight": 0.15, "sweep": 0.15}
        out.append(
            ShotPrediction(
                shot_id=i,
                start_frame=start,
                end_frame=start + 16,
                start_time=start / FPS,
                end_time=(start + 16) / FPS,
                shot_type=shot_type,
                confidence=0.7,
                probabilities=probabilities,
                track_id=1,
            )
        )
    return out


@pytest.fixture
def deliveries() -> list[Delivery]:
    out = []
    for i in range(5):
        start = i * 90
        out.append(
            Delivery(
                delivery_id=i,
                start_frame=start,
                end_frame=start + 60,
                start_time=start / FPS,
                end_time=(start + 60) / FPS,
                bowler_track_id=2,
                batsman_track_id=1,
                ball_trajectory_id=i,
                ball_speed_px_s=900.0 + i * 20,
                bounce_x=960.0,
                bounce_y=780.0,
                contact_frame=start + 30,
            )
        )
    return out


@pytest.fixture
def scored_deliveries(deliveries) -> list[Delivery]:
    """The same deliveries with human-supplied runs, which unlocks run metrics."""
    runs = [4, 1, 0, 6, 2]
    shot_types = ["cover", "pull", "defense", "cover", "flick"]
    for delivery, run, shot in zip(deliveries, runs, shot_types, strict=True):
        delivery.runs = run
        delivery.shot_type = shot
        delivery.shot_confidence = 0.7
        delivery.outcome = (
            "dot" if run == 0 else "four" if run == 4 else "six" if run == 6 else f"{run}_runs"
        )
    return deliveries


@pytest.fixture
def detections_by_frame() -> dict[int, list[Detection]]:
    """Per-frame detections for a ball moving across the frame plus two people."""
    out: dict[int, list[Detection]] = {}
    for frame in range(60):
        x = 400.0 + frame * 20.0
        y = 300.0 + frame * 8.0
        out[frame] = [
            Detection(frame, 0, 0.6, BBox(x - 6, y - 6, x + 6, y + 6)),
            Detection(frame, 1, 0.9, BBox(920, 760, 990, 930)),
            Detection(frame, 2, 0.9, BBox(920, 230, 990, 400)),
        ]
    return out


@pytest.fixture
def pose_frames() -> list[PoseFrame]:
    """A right-handed batsman's pose over a short window.

    Keypoint layout is COCO-17 naming, which is what both YOLO-pose and the
    MediaPipe adapter emit.
    """
    frames = []
    for i in range(20):
        lean = i * 0.6
        keypoints = [
            Keypoint("nose", 960 + lean, 600, 0.9),
            Keypoint("left_shoulder", 930, 660, 0.9),
            Keypoint("right_shoulder", 990, 655, 0.9),
            Keypoint("left_elbow", 905, 715 - i, 0.85),
            Keypoint("right_elbow", 1015, 710, 0.85),
            Keypoint("left_wrist", 940, 690 - i, 0.8),
            Keypoint("right_wrist", 1000, 688, 0.8),
            Keypoint("left_hip", 940, 790, 0.9),
            Keypoint("right_hip", 985, 788, 0.9),
            Keypoint("left_knee", 930 + i, 880, 0.85),
            Keypoint("right_knee", 995, 878, 0.85),
            Keypoint("left_ankle", 925 + i * 2, 970, 0.8),
            Keypoint("right_ankle", 1000, 968, 0.8),
        ]
        frames.append(PoseFrame(frame=i, track_id=1, keypoints=keypoints))
    return frames


@pytest.fixture
def calibration():
    """A synthetic but well-conditioned pitch homography.

    The four crease corners are projected through a plausible perspective
    transform, so ``to_world`` should invert it to within a few centimetres.
    """
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    from cricketvision.ball.calibration import PITCH_LANDMARKS, PitchCalibration

    names = [
        "striker_crease_left",
        "striker_crease_right",
        "bowler_crease_right",
        "bowler_crease_left",
    ]
    world = np.array([PITCH_LANDMARKS[n] for n in names], dtype=np.float32)
    # Near crease wide at the bottom, far crease narrow at the top: a camera
    # behind the bowler's arm.
    image = np.array(
        [[700.0, 950.0], [1220.0, 950.0], [1030.0, 380.0], [890.0, 380.0]],
        dtype=np.float32,
    )
    _ = cv2.getPerspectiveTransform(image, world)  # assert it is solvable
    return PitchCalibration.from_points(
        {name: tuple(pt) for name, pt in zip(names, image.tolist(), strict=True)},
        method="test",
    )


@pytest.fixture
def delivery_rows(scored_deliveries, trajectories, shots) -> list[dict]:
    """The structured delivery table, the input to the statistics layer."""
    from cricketvision.analytics.statistics import build_delivery_table

    return build_delivery_table(
        scored_deliveries, trajectories, shots, video_id="test-video"
    )


@pytest.fixture
def training_rows() -> list[dict]:
    """Enough delivery rows to actually fit the outcome model.

    The relationship is deliberately learnable: fast balls outside off driven
    on the up score more, defensive shots score nothing. A model that cannot
    beat the majority-class baseline on this is broken.
    """
    rows = []
    shot_types = ["cover", "pull", "defense", "flick", "straight"]
    for i in range(160):
        shot = shot_types[i % len(shot_types)]
        speed = 100.0 + (i % 7) * 5.0
        if shot == "defense":
            runs = 0
        elif speed > 120:
            runs = 4 if i % 3 == 0 else 1
        else:
            runs = 2 if i % 2 == 0 else 1
        rows.append(
            {
                "video_id": "train",
                "delivery_id": i,
                "shot_type": shot,
                "ball_speed_kmh": speed,
                "ball_speed_px_s": None,
                "bounce_x": 900.0 + (i % 11) * 10,
                "bounce_y": 700.0 + (i % 5) * 12,
                "length": ["full", "good", "short"][i % 3],
                "line": ["off", "middle", "leg"][i % 3],
                "runs": runs,
                "front_elbow_angle": 100.0 + (i % 9),
                "front_knee_angle": 130.0 + (i % 6),
                "trunk_lean": 12.0 + (i % 4),
                "detection_rate": 0.8,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# API fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    """A FastAPI TestClient backed by a throwaway SQLite file.

    The env vars must be set before ``api.database`` is imported, since the
    engine is created at module import time; the modules are therefore purged
    from ``sys.modules`` first so each test gets a genuinely isolated database
    rather than the developer's real ``cricketvision.db``.
    """
    from fastapi.testclient import TestClient

    db_path = tmp_path / "test.db"
    monkeypatch.setenv("CV_DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("CV_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("CV_OUTPUT_DIR", str(tmp_path / "outputs"))
    # Never let a test queue real GPU work.
    monkeypatch.setenv("CV_CELERY_BROKER_URL", "")

    for name in [m for m in list(sys.modules) if m == "api" or m.startswith("api.")]:
        del sys.modules[name]

    import api.jobs as jobs
    import api.main as main

    # The lifespan starts the background worker; replace its submit with a
    # recorder so tests can assert a job was queued without running it.
    submitted: list[str] = []
    monkeypatch.setattr(jobs.worker, "submit", lambda job_id: submitted.append(job_id))

    with TestClient(main.app) as client:
        client.submitted_jobs = submitted  # type: ignore[attr-defined]
        yield client


@pytest.fixture
def uploaded_video(api_client, tmp_path):
    """Upload a tiny real video and return its record."""
    path = _write_tiny_video(tmp_path / "clip.mp4")
    with path.open("rb") as fh:
        response = api_client.post(
            "/api/videos/upload", files={"file": ("clip.mp4", fh, "video/mp4")}
        )
    assert response.status_code == 201, response.text
    return response.json()


def _write_tiny_video(path: Path, *, frames: int = 12, size: tuple[int, int] = (160, 120)) -> Path:
    """Write a small valid mp4 so upload/probe paths exercise real decoding."""
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    width, height = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (width, height))
    if not writer.isOpened():  # pragma: no cover - depends on local codecs
        pytest.skip("No mp4v encoder available in this OpenCV build")
    for i in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cx = int(width * (0.2 + 0.6 * i / max(1, frames - 1)))
        cv2.circle(frame, (cx, height // 2), 6, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def tiny_video(tmp_path) -> Path:
    return _write_tiny_video(tmp_path / "tiny.mp4")


# ---------------------------------------------------------------------------
# Dataset fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def yolo_dataset(tmp_path):
    """A miniature YOLO-format dataset: images, labels and a data.yaml."""
    cv2 = pytest.importorskip("cv2")
    import numpy as np
    import yaml

    root = tmp_path / "source"
    for split in ("train", "valid"):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for i in range(6):
            image = np.full((120, 160, 3), 40 + i * 7, dtype=np.uint8)
            # Vary the content so duplicate detection does not flag them all.
            cv2.rectangle(image, (10 + i, 20), (60 + i, 90), (200, 200, 200), -1)
            cv2.imwrite(str(root / split / "images" / f"img_{i}.jpg"), image)
            (root / split / "labels" / f"img_{i}.txt").write_text(
                f"{i % 3} 0.5 0.5 0.2 0.3\n1 0.25 0.4 0.1 0.2\n", encoding="utf-8"
            )

    (root / "data.yaml").write_text(
        yaml.safe_dump({"names": ["Ball", "Batsman", "Bowler"], "nc": 3}), encoding="utf-8"
    )
    return root


def pytest_configure(config: pytest.Config) -> None:
    # Matplotlib must not try to open a window on a headless CI runner.
    os.environ.setdefault("MPLBACKEND", "Agg")
    config.addinivalue_line("markers", "slow: needs real model weights or a GPU")
    config.addinivalue_line("markers", "gpu: requires CUDA")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip GPU-marked tests when there is no CUDA device."""
    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except ImportError:  # pragma: no cover
        has_cuda = False
    if has_cuda:
        return
    skip = pytest.mark.skip(reason="no CUDA device available")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


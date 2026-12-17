"""Builders for synthetic cricket data, shared by conftest and the test modules.

Kept out of ``conftest.py`` so tests can import them explicitly
(``from helpers import make_track``) rather than reaching into a fixture file.
"""

from __future__ import annotations

from cricketvision.schema import BallPoint, BallTrajectory, Track, TrackPoint

FPS = 30.0
FRAME_W, FRAME_H = 1920, 1080



def make_track(
    track_id: int,
    class_id: int,
    *,
    start: tuple[float, float],
    end: tuple[float, float] | None = None,
    frames: int = 60,
    size: tuple[float, float] = (60.0, 170.0),
    first_frame: int = 0,
    confidence: float = 0.9,
) -> Track:
    """A track moving linearly from ``start`` to ``end`` over ``frames``."""
    end = end or start
    width, height = size
    points = []
    for i in range(frames):
        t = i / max(1, frames - 1)
        points.append(
            TrackPoint(
                frame=first_frame + i,
                timestamp=(first_frame + i) / FPS,
                x=start[0] + (end[0] - start[0]) * t,
                y=start[1] + (end[1] - start[1]) * t,
                width=width,
                height=height,
                confidence=confidence,
            )
        )
    return Track(track_id=track_id, class_id=class_id, points=points)


def make_pitch_length_trajectory(
    calibration,
    seconds: float,
    trajectory_id: int = 0,
    *,
    n: int = 10,
) -> BallTrajectory:
    """A ball running straight down the pitch, timed to give a chosen speed.

    Built through the calibration rather than in pixels, so the world speed is
    known by construction: nearly the full 20.12 m in ``seconds``. That is what
    makes it usable for both the plausible case (0.55 s, about 125 km/h) and
    the impossible one.
    """
    from cricketvision.ball.calibration import PITCH_LENGTH_M

    start = calibration.to_image(0.0, 0.5)
    end = calibration.to_image(0.0, PITCH_LENGTH_M - 0.5)
    points = []
    for i in range(n):
        f = i / (n - 1)
        points.append(
            BallPoint(
                frame=i,
                timestamp=f * seconds,
                x=start[0] + f * (end[0] - start[0]),
                y=start[1] + f * (end[1] - start[1]),
                confidence=0.6,
            )
        )
    return BallTrajectory(trajectory_id=trajectory_id, points=points)


def make_delivery_trajectory(
    trajectory_id: int = 0,
    *,
    first_frame: int = 0,
    n: int = 40,
    bounce_at: int = 22,
    drop_frames: tuple[int, ...] = (),
) -> BallTrajectory:
    """A ball bowled from the far stumps, bouncing, then rising to the bat.

    Horizontal motion is steady; vertical motion falls to the bounce and then
    rises, which is exactly the sign change the bounce detector looks for.
    """
    points: list[BallPoint] = []
    for i in range(n):
        frame = first_frame + i
        x = 960.0 + (i - n / 2) * 4.0
        if i <= bounce_at:
            y = 300.0 + (i / bounce_at) ** 2 * 500.0
        else:
            y = 800.0 - ((i - bounce_at) / max(1, n - bounce_at)) * 260.0
        points.append(
            BallPoint(
                frame=frame,
                timestamp=frame / FPS,
                x=x,
                y=y,
                confidence=0.55,
                interpolated=i in drop_frames,
                radius=6.0,
            )
        )
    return BallTrajectory(trajectory_id=trajectory_id, points=points)



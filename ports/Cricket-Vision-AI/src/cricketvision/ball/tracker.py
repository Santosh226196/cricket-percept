"""Cricket ball tracking (spec sections 20, 21, 22).

The spec is right that the ball must not be handed to the ordinary player
tracker. It is small, fast, motion-blurred, frequently occluded, and appears at
most once per frame -- an appearance-and-IoU tracker built for people fails on
all five counts. In particular, IoU between the ball's box in consecutive
frames is often **zero**: it can move further than its own diameter between
frames, so there is nothing to overlap.

So ball tracking is a *motion* problem, solved here as:

1. take all ball candidates per frame from the detector,
2. predict the next position with a constant-acceleration Kalman filter,
3. associate the candidate closest to the prediction, gated by a maximum jump,
4. coast through short occlusions on prediction alone,
5. close gaps by interpolation, marking every filled point as such,
6. split the result into separate trajectories where the gap was too long to
   bridge honestly.

The critical honesty property: ``BallPoint.interpolated`` is never lost. The
overlay draws reconstructed points hollow, and ``detection_rate`` reports what
fraction of a trajectory was actually seen.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from cricketvision.config import Config, load_config
from cricketvision.constants import CLASS_TO_ID
from cricketvision.logging_utils import get_logger
from cricketvision.schema import BallPoint, BallTrajectory, Detection

log = get_logger(__name__)

BALL_CLASS_ID = CLASS_TO_ID["ball"]


class ConstantAccelerationKalman:
    """A 6-state Kalman filter: [x, y, vx, vy, ax, ay].

    Constant *acceleration* rather than constant velocity because a cricket
    ball in flight is dominated by gravity in the image's vertical axis; a
    constant-velocity model systematically predicts too high on the way down
    and loses the ball exactly when it matters (around the bounce).

    Implemented directly with NumPy rather than pulling in filterpy, so the
    ball stage has no hard dependency beyond NumPy and the maths is inspectable.
    """

    def __init__(self, process_noise: float = 12.0, measurement_noise: float = 6.0):
        import numpy as np

        self.np = np
        self.q = float(process_noise)
        self.r = float(measurement_noise)
        self.x: Any | None = None  # state vector (6,)
        self.P: Any | None = None  # covariance (6, 6)
        self._build_matrices(dt=1.0)

    def _build_matrices(self, dt: float) -> None:
        np = self.np
        self.F = np.array(
            [
                [1, 0, dt, 0, 0.5 * dt * dt, 0],
                [0, 1, 0, dt, 0, 0.5 * dt * dt],
                [0, 0, 1, 0, dt, 0],
                [0, 0, 0, 1, 0, dt],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 1],
            ],
            dtype=float,
        )
        self.H = np.array(
            [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], dtype=float
        )
        # Process noise concentrated on acceleration: that is the term the
        # model genuinely does not know (swing, seam, bat contact).
        self.Q = np.diag([0.25, 0.25, 1.0, 1.0, self.q, self.q]).astype(float)
        self.R = np.eye(2, dtype=float) * self.r

    def init(self, x: float, y: float) -> None:
        np = self.np
        self.x = np.array([x, y, 0.0, 0.0, 0.0, 0.0], dtype=float)
        # Large initial uncertainty on the unobserved derivatives, so the first
        # few measurements dominate rather than the zero-velocity prior.
        self.P = np.diag([10.0, 10.0, 500.0, 500.0, 200.0, 200.0]).astype(float)

    @property
    def initialised(self) -> bool:
        return self.x is not None

    def predict(self, dt: float = 1.0) -> tuple[float, float]:
        if self.x is None:
            raise RuntimeError("Kalman filter used before init()")
        self._build_matrices(dt)
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return float(self.x[0]), float(self.x[1])

    def update(self, x: float, y: float) -> None:
        np = self.np
        if self.x is None:
            self.init(x, y)
            return
        z = np.array([x, y], dtype=float)
        y_residual = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_residual
        self.P = (np.eye(6) - K @ self.H) @ self.P

    @property
    def velocity(self) -> tuple[float, float]:
        if self.x is None:
            return 0.0, 0.0
        return float(self.x[2]), float(self.x[3])

    @property
    def position(self) -> tuple[float, float]:
        if self.x is None:
            return 0.0, 0.0
        return float(self.x[0]), float(self.x[1])


@dataclass
class BallCandidate:
    frame: int
    x: float
    y: float
    confidence: float
    radius: float


class BallTracker:
    """Motion-model ball tracker with occlusion coasting and gap filling."""

    def __init__(self, cfg: Config | None = None, fps: float = 30.0):
        cfg = cfg or load_config("inference")
        section = cfg.section("ball")
        self.fps = fps if fps > 0 else 30.0
        self.max_gap = int(section.get("max_gap_frames", 8))
        self.max_jump = float(section.get("max_jump_px", 220))
        self.min_length = int(section.get("min_track_length", 5))
        self.use_kalman = bool(section.get("kalman.enabled", True))
        self.process_noise = float(section.get("kalman.process_noise", 12.0))
        self.measurement_noise = float(section.get("kalman.measurement_noise", 6.0))
        self.smoothing_window = int(section.get("smoothing_window", 5))

        self._observations: list[BallPoint] = []
        self._kalman: ConstantAccelerationKalman | None = None
        self._last_frame: int | None = None

        # Where the detections went. Reporting "0 trajectories from 78 ball
        # detections" without this leaves the reader unable to tell a detector
        # problem from a tracker problem: detections scattered one per scene
        # cannot form a path no matter how good the tracker is, whereas
        # detections rejected by the association gate mean the gate is wrong.
        self.stats: dict[str, int] = {
            "candidates": 0,
            "frames_with_candidates": 0,
            "accepted": 0,
            "rejected_by_gate": 0,
            "segments": 0,
            "segments_too_short": 0,
        }
        #: Frames at which the video cuts to another shot. A trajectory must
        #: never bridge one: two unrelated ball positions a frame apart look
        #: exactly like one very fast delivery, and the speed derived from it
        #: would be nonsense presented with a unit.
        self._cut_frames: set[int] = set()

    # --- ingestion ----------------------------------------------------------
    def mark_cut(self, frame_index: int) -> None:
        """Declare that the video cuts to a new shot at ``frame_index``.

        The motion model is dropped, so the first detection of the new shot is
        accepted on its own merits rather than being gated against a prediction
        made from the previous scene.
        """
        self._cut_frames.add(int(frame_index))
        self._kalman = None
        self._last_frame = None

    def update(self, detections: list[Detection], frame_index: int) -> BallPoint | None:
        """Feed one frame's detections; returns the accepted ball point, if any."""
        candidates = [
            BallCandidate(
                frame=frame_index,
                x=d.bbox.cx,
                y=d.bbox.cy,
                confidence=d.confidence,
                radius=max(d.bbox.width, d.bbox.height) / 2.0,
            )
            for d in detections
            if d.class_id == BALL_CLASS_ID
        ]
        if not candidates:
            return None

        self.stats["candidates"] += len(candidates)
        self.stats["frames_with_candidates"] += 1

        chosen = self._select(candidates, frame_index)
        if chosen is None:
            self.stats["rejected_by_gate"] += len(candidates)
            return None

        self.stats["accepted"] += 1

        point = BallPoint(
            frame=frame_index,
            timestamp=frame_index / self.fps,
            x=chosen.x,
            y=chosen.y,
            confidence=chosen.confidence,
            interpolated=False,
            radius=chosen.radius,
        )
        self._observations.append(point)
        self._last_frame = frame_index
        return point

    def _select(self, candidates: list[BallCandidate], frame_index: int) -> BallCandidate | None:
        """Pick the candidate most consistent with the motion model.

        With no history, take the most confident. With history, score by
        distance from the Kalman prediction, gated by ``max_jump`` -- a
        detection on the other side of the frame is a false positive (an
        advertising board, a helmet, a distant fielder's head), not the ball.
        """
        # No history, or the history was dropped at a scene cut: take the most
        # confident candidate on its own merits rather than gating it against a
        # prediction made from a scene that is no longer on screen.
        starting_fresh = self._last_frame is None
        if not self._observations or starting_fresh:
            best = max(candidates, key=lambda c: c.confidence)
            if self.use_kalman:
                self._kalman = ConstantAccelerationKalman(
                    self.process_noise, self.measurement_noise
                )
                self._kalman.init(best.x, best.y)
            return best

        last = self._observations[-1]
        dt = max(1, frame_index - last.frame)

        if self.use_kalman and self._kalman is not None and self._kalman.initialised:
            px, py = self._kalman.predict(float(dt))
        else:
            # Linear extrapolation from the last two observations.
            if len(self._observations) >= 2:
                prev = self._observations[-2]
                span = max(1, last.frame - prev.frame)
                vx = (last.x - prev.x) / span
                vy = (last.y - prev.y) / span
                px, py = last.x + vx * dt, last.y + vy * dt
            else:
                px, py = last.x, last.y

        # The gate grows with the gap: after coasting through an occlusion we
        # legitimately know less about where the ball is.
        gate = self.max_jump * (1.0 + 0.35 * (dt - 1))

        scored: list[tuple[float, BallCandidate]] = []
        for candidate in candidates:
            distance = math.hypot(candidate.x - px, candidate.y - py)
            if distance > gate:
                continue
            # Prefer proximity to the prediction, but let a strong detection
            # outweigh a marginally closer weak one.
            score = distance - candidate.confidence * 40.0
            scored.append((score, candidate))

        if not scored:
            log.debug("Frame %d: %d ball candidate(s), all outside the %.0fpx gate",
                      frame_index, len(candidates), gate)
            return None

        best = min(scored, key=lambda kv: kv[0])[1]
        if self.use_kalman and self._kalman is not None:
            self._kalman.update(best.x, best.y)
        return best

    # --- finalisation -------------------------------------------------------
    def finalise(self) -> list[BallTrajectory]:
        """Split observations into trajectories and fill short gaps."""
        if len(self._observations) < 2:
            if self._observations:
                log.warning("Only %d ball observation(s); no trajectory reconstructed",
                            len(self._observations))
            return []

        segments: list[list[BallPoint]] = [[self._observations[0]]]
        for prev, curr in zip(self._observations, self._observations[1:], strict=False):
            crossed_cut = any(prev.frame < cut <= curr.frame for cut in self._cut_frames)
            if curr.frame - prev.frame > self.max_gap or crossed_cut:
                segments.append([curr])
            else:
                segments[-1].append(curr)

        self.stats["segments"] = len(segments)

        trajectories: list[BallTrajectory] = []
        for index, segment in enumerate(segments):
            if len(segment) < self.min_length:
                self.stats["segments_too_short"] += 1
                continue
            filled = self._fill_gaps(segment)
            filled = self._smooth(filled)
            trajectories.append(BallTrajectory(trajectory_id=index, points=filled))

        observed = sum(t.observed_count for t in trajectories)
        total = sum(len(t.points) for t in trajectories)
        log.info(
            "Ball: %d trajectory(ies), %d points (%d observed, %d interpolated, "
            "%.0f%% detection rate)",
            len(trajectories), total, observed, total - observed,
            100.0 * observed / total if total else 0.0,
        )
        if not trajectories and self.stats["segments"]:
            # The common case, and the one that looks like a bug if unexplained:
            # detections did arrive, but never `min_length` of them close enough
            # together in time to be one flight of the ball.
            log.warning(
                "Ball: %d detection(s) grouped into %d run(s), none of them "
                "%d frames long, so no trajectory was reconstructed. The "
                "detector is finding the ball intermittently rather than the "
                "tracker losing it.",
                self.stats["accepted"], self.stats["segments"], self.min_length,
            )
        return trajectories

    def _fill_gaps(self, points: list[BallPoint]) -> list[BallPoint]:
        """Linear interpolation across short gaps (spec section 21)."""
        out: list[BallPoint] = [points[0]]
        for prev, curr in zip(points, points[1:], strict=False):
            gap = curr.frame - prev.frame
            if gap > 1:
                for step in range(1, gap):
                    t = step / gap
                    out.append(
                        BallPoint(
                            frame=prev.frame + step,
                            timestamp=(prev.frame + step) / self.fps,
                            x=prev.x + (curr.x - prev.x) * t,
                            y=prev.y + (curr.y - prev.y) * t,
                            confidence=min(prev.confidence, curr.confidence) * 0.4,
                            interpolated=True,
                            radius=(prev.radius + curr.radius) / 2.0,
                        )
                    )
            out.append(curr)
        return out

    def _smooth(self, points: list[BallPoint]) -> list[BallPoint]:
        """Light smoothing that preserves the bounce discontinuity."""
        if len(points) < 5 or self.smoothing_window < 3:
            return points
        from cricketvision.tracking.trajectory import savitzky_golay

        xs = savitzky_golay([p.x for p in points], self.smoothing_window, 2)
        ys = savitzky_golay([p.y for p in points], self.smoothing_window, 2)
        for point, x, y in zip(points, xs, ys, strict=True):
            point.x, point.y = x, y
        return points

    @property
    def observations(self) -> list[BallPoint]:
        return list(self._observations)

    def reset(self) -> None:
        self._observations.clear()
        self._kalman = None
        self._last_frame = None


def track_ball(
    detections_by_frame: dict[int, list[Detection]],
    fps: float = 30.0,
    cfg: Config | None = None,
    *,
    cut_frames: Iterable[int] | None = None,
    return_stats: bool = False,
) -> list[BallTrajectory] | tuple[list[BallTrajectory], dict[str, int]]:
    """Convenience wrapper: run ball tracking over pre-computed detections.

    ``cut_frames`` are shot boundaries, at which the motion model is dropped and
    the trajectory is split. With ``return_stats``, also returns the tracker's
    account of where the ball detections went — which is what makes an empty
    result readable.
    """
    tracker = BallTracker(cfg=cfg, fps=fps)
    cuts = sorted({int(f) for f in (cut_frames or ())})
    previous: int | None = None
    for frame_index in sorted(detections_by_frame):
        # A cut can land on a frame that `--frame-skip` skipped, so membership
        # is not enough: any boundary between the last processed frame and this
        # one must still break the trajectory.
        if any(
            (previous is None and cut <= frame_index) or
            (previous is not None and previous < cut <= frame_index)
            for cut in cuts
        ):
            tracker.mark_cut(frame_index)
        tracker.update(detections_by_frame[frame_index], frame_index)
        previous = frame_index
    trajectories = tracker.finalise()
    return (trajectories, dict(tracker.stats)) if return_stats else trajectories

"""End-to-end video analysis pipeline (spec sections 17-42, 49).

Runs the full chain over a video:

    decode -> detect -> track -> assign roles -> ball trajectory -> pose
           -> events -> shot classification -> analytics -> annotated video

Structured as **two passes over the video**, which is the key design decision:

* **Pass 1** runs detection and tracking frame by frame and accumulates raw
  observations. Nothing that needs global context is decided here.
* Between the passes, the stages that genuinely require the whole video run
  once: role assignment (who is the batsman is a property of the delivery, not
  of frame 37), ball trajectory reconstruction with gap filling, bounce
  detection, and event inference.
* **Pass 2** re-decodes the video and draws overlays, now able to render
  information that was only knowable after seeing the whole clip -- the
  batsman's label, the reconstructed ball path, the classified shot.

A single-pass design would have to draw "person #4" and then discover on the
last frame that #4 was the batsman all along.

Every stage is individually skippable, degrades to a documented no-op when its
model is missing, and records what it actually did in the result's ``stages``
block, so the output always says which parts of the system produced it.
"""

from __future__ import annotations

import json
import time
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cricketvision.config import Config, env_override, load_config, resolve_path
from cricketvision.constants import CLASS_TO_ID, OUTPUTS_DIR
from cricketvision.logging_utils import get_logger
from cricketvision.schema import (
    BallTrajectory,
    CricketEvent,
    Delivery,
    Detection,
    PoseFrame,
    ShotPrediction,
    Track,
    VideoMeta,
)

log = get_logger(__name__)

ProgressCallback = Callable[[str, float, str], None]

_ENV_MAP = {
    "CV_DETECTOR_WEIGHTS": "detection.weights",
    "CV_POSE_WEIGHTS": "pose.weights",
    "CV_SHOT_WEIGHTS": "shots.weights",
    "CV_DEVICE": "device",
    # A CPU deployment has no FP16: Ultralytics' quantize=16 path is ~30x
    # slower there (measured 16.7s/frame against 0.5s in FP32). Reducing the
    # detector input is likewise a local, per-deployment choice, not a change
    # to the published measurement config.
    "CV_HALF": "half",
    "CV_DETECTOR_IMGSZ": "detection.imgsz",
    # Footage from one fixed camera has no cuts to find, and a deployment that
    # only ever sees such footage can turn the check off without editing a
    # config file inside an image.
    "CV_SCENE_CUTS": "scene_cuts.enabled",
    "CV_SCENE_CUT_THRESHOLD": "scene_cuts.threshold",
}


@dataclass
class PipelineResult:
    """Everything one analysis run produced."""

    video: VideoMeta
    tracks: list[Track] = field(default_factory=list)
    ball_trajectories: list[BallTrajectory] = field(default_factory=list)
    poses: list[PoseFrame] = field(default_factory=list)
    events: list[CricketEvent] = field(default_factory=list)
    shots: list[ShotPrediction] = field(default_factory=list)
    deliveries: list[Delivery] = field(default_factory=list)
    analytics: dict[str, Any] = field(default_factory=dict)
    stages: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    output_video: str | None = None
    artefacts: dict[str, str] = field(default_factory=dict)

    def to_dict(self, *, include_points: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "video": self.video.to_dict(),
            "stages": self.stages,
            "timings": {k: round(v, 2) for k, v in self.timings.items()},
            "analytics": self.analytics,
            "output_video": self.output_video,
            "artefacts": self.artefacts,
            "n_tracks": len(self.tracks),
            "n_ball_trajectories": len(self.ball_trajectories),
            "n_events": len(self.events),
            "n_shots": len(self.shots),
            "n_deliveries": len(self.deliveries),
            "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        if include_points:
            payload["tracks"] = [t.to_dict() for t in self.tracks]
            payload["ball_trajectories"] = [t.to_dict() for t in self.ball_trajectories]
            payload["poses"] = [p.to_dict() for p in self.poses]
        else:
            payload["tracks"] = [
                {k: v for k, v in t.to_dict().items() if k != "points"} for t in self.tracks
            ]
        payload["events"] = [e.to_dict() for e in self.events]
        payload["shots"] = [s.to_dict() for s in self.shots]
        payload["deliveries"] = [d.to_dict() for d in self.deliveries]
        return payload


class CricketPipeline:
    """The full CricketVision analysis pipeline."""

    def __init__(
        self,
        cfg: Config | None = None,
        *,
        progress: ProgressCallback | None = None,
        calibration_path: str | Path | None = None,
    ):
        self.cfg = env_override(cfg or load_config("inference"), _ENV_MAP)
        self.progress = progress or (lambda stage, pct, message: None)
        self.calibration = self._load_calibration(calibration_path)
        self._detector = None
        self._pose = None
        self._shots = None
        self._track_quality: dict = {}
        self._scene_cuts: dict = {}
        self._ball_pass: dict = {"enabled": False, "from_tracker": 0, "recovered": 0}

    # --- lazy components ----------------------------------------------------
    @property
    def detector(self):
        if self._detector is None:
            from cricketvision.detection.predict import CricketDetector

            self._detector = CricketDetector(cfg=self.cfg)
        return self._detector

    @property
    def pose_estimator(self):
        if self._pose is None:
            from cricketvision.pose.estimator import PoseEstimator

            self._pose = PoseEstimator(cfg=self.cfg)
        return self._pose

    @property
    def shot_classifier(self):
        if self._shots is None:
            from cricketvision.shots.predict import ShotClassifier

            self._shots = ShotClassifier(cfg=self.cfg)
        return self._shots

    def _load_calibration(self, path: str | Path | None):
        path = path or self.cfg.get("ball.speed.calibration")
        resolved = resolve_path(path)
        if resolved is None or not resolved.exists():
            return None
        from cricketvision.ball.calibration import PitchCalibration

        calibration = PitchCalibration.load(resolved)
        log.info("Loaded pitch calibration (confidence %.2f) from %s",
                 calibration.confidence, resolved)
        return calibration

    # --- entry point --------------------------------------------------------
    def analyse(
        self,
        video_path: str | Path,
        output_dir: str | Path | None = None,
        *,
        max_frames: int | None = None,
        frame_skip: int = 1,
        write_video: bool | None = None,
        video_id: str | None = None,
    ) -> PipelineResult:
        """Analyse a video end to end."""

        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        output_dir = Path(output_dir) if output_dir else (OUTPUTS_DIR / video_path.stem)
        output_dir.mkdir(parents=True, exist_ok=True)
        video_id = video_id or video_path.stem

        meta = probe_video(video_path)
        log.info(
            "Analysing %s — %dx%d, %.2f fps, %d frames (%.1fs)",
            video_path.name, meta.width, meta.height, meta.fps, meta.frame_count,
            meta.duration,
        )

        result = PipelineResult(video=meta)
        result.stages["detector"] = self.detector.info()

        # ---------------- Pass 1: detection + tracking ----------------------
        self.progress("detection", 0.0, "Starting detection and tracking")
        started = time.time()
        detections_by_frame, tracks = self._pass_one(
            video_path, meta, max_frames=max_frames, frame_skip=frame_skip
        )
        result.timings["detection_tracking"] = time.time() - started
        result.tracks = tracks
        log.info(
            "Pass 1 complete in %.1fs — %d frames, %d tracks",
            result.timings["detection_tracking"], len(detections_by_frame), len(tracks),
        )

        # ---------------- Global stages -------------------------------------
        self.progress("ball", 0.45, "Reconstructing ball trajectory")
        started = time.time()
        result.ball_trajectories = self._ball_stage(detections_by_frame, meta, result)
        result.timings["ball"] = time.time() - started

        self.progress("roles", 0.5, "Assigning player roles")
        started = time.time()
        role_assignment = self._roles_stage(tracks, detections_by_frame, result)
        result.timings["roles"] = time.time() - started

        self.progress("events", 0.55, "Inferring cricket events")
        started = time.time()
        result.events, result.deliveries = self._events_stage(result, meta, role_assignment)
        result.timings["events"] = time.time() - started

        # ---------------- Pass 2: pose, shots, annotated video --------------
        self.progress("render", 0.6, "Pose, shot classification and rendering")
        started = time.time()
        should_write = (
            write_video
            if write_video is not None
            else bool(self.cfg.get("output.write_video", True))
        )
        self._pass_two(
            video_path, meta, result, detections_by_frame, role_assignment,
            output_dir=output_dir, write_video=should_write,
            max_frames=max_frames, frame_skip=frame_skip,
        )
        result.timings["render"] = time.time() - started

        # ---------------- Analytics -----------------------------------------
        self.progress("analytics", 0.9, "Computing analytics")
        started = time.time()
        result.analytics = self._analytics_stage(result, meta, video_id)
        result.timings["analytics"] = time.time() - started

        self._write_artefacts(result, output_dir, video_id)
        result.timings["total"] = sum(
            v for k, v in result.timings.items() if k != "total"
        )
        self.progress("done", 1.0, "Analysis complete")
        log.info(
            "Analysis finished in %.1fs (%.2fx realtime)",
            result.timings["total"],
            meta.duration / result.timings["total"] if result.timings["total"] else 0,
        )
        return result

    # --- pass 1 -------------------------------------------------------------
    def _pass_one(
        self, video_path: Path, meta: VideoMeta, *, max_frames: int | None, frame_skip: int
    ) -> tuple[dict[int, list[Detection]], list[Track]]:
        import cv2

        from cricketvision.pipeline.cuts import TrackIdRemapper, build_cut_detector
        from cricketvision.tracking.tracker import TrackAccumulator, build_tracker_config

        tracker_cfg = build_tracker_config(self.cfg)
        accumulator = TrackAccumulator(
            fps=meta.fps, min_track_length=tracker_cfg["min_track_length"]
        )
        self.detector.reset_tracker()

        # Edited footage cuts between shots. Carrying a track ID across a cut
        # attaches one identity to two different people, which corrupts every
        # per-track number downstream — most visibly distance covered, which
        # gains the width of the frame at each boundary.
        cut_detector = build_cut_detector(self.cfg)
        remapper = TrackIdRemapper()

        # The ball gets its own untracked pass. See `_merge_ball_pass`.
        ball_pass = (
            tracker_cfg["enabled"]
            and self.cfg.get("ball.enabled", True)
            and self.cfg.get("ball.detection_pass", True)
        )
        ball_from_tracker = 0
        ball_recovered = 0

        cap = cv2.VideoCapture(str(video_path))
        detections_by_frame: dict[int, list[Detection]] = {}
        frame_index = 0
        processed = 0
        # A cut landing on a skipped frame must still reset the tracker, at the
        # next frame we actually process.
        pending_cut = False
        limit = max_frames or meta.frame_count or 10**9
        report_every = max(1, limit // 20)

        try:
            while processed < limit:
                ok, frame = cap.read()
                if not ok:
                    break
                # Cut detection runs on *every* decoded frame, before the skip.
                # It is a downscaled histogram and costs almost nothing, whereas
                # comparing frames `frame_skip` apart would compare images a
                # third of a second apart at skip=10 — by which point a fast pan
                # no longer looks like the frame before it, and every pan
                # becomes a cut.
                cut_here = cut_detector.update(frame, frame_index)

                if frame_skip > 1 and frame_index % frame_skip != 0:
                    if cut_here:
                        pending_cut = True
                    frame_index += 1
                    continue

                if cut_here or pending_cut:
                    # Everything the tracker believes about who is who refers to
                    # the previous shot, so none of it should survive.
                    self.detector.reset_tracker()
                    remapper.mark_cut()
                    pending_cut = False

                if tracker_cfg["enabled"]:
                    detections = self.detector.track_frame(
                        frame, frame_index, tracker_yaml=tracker_cfg["tracker"]
                    )
                    for detection in detections:
                        if detection.track_id is not None:
                            detection.track_id = remapper.remap(detection.track_id)
                    if ball_pass:
                        detections, kept, recovered = self._merge_ball_pass(
                            detections, self.detector.detect_ball_frame(frame, frame_index)
                        )
                        ball_from_tracker += kept
                        ball_recovered += recovered
                else:
                    detections = self.detector.predict_frame(frame, frame_index)

                detections_by_frame[frame_index] = detections
                accumulator.update(detections)

                frame_index += 1
                processed += 1
                if processed % report_every == 0:
                    self.progress(
                        "detection",
                        0.4 * processed / limit,
                        f"Detection {processed}/{limit} frames",
                    )
        finally:
            cap.release()

        tracks = accumulator.finalise()
        self._track_quality = accumulator.quality_metrics(tracks)
        # Record what produced these tracks. The association thresholds are the
        # difference between 28 batsman tracks and one, and Ultralytics' own
        # defaults for them have changed between releases — so a run's numbers
        # are only reproducible if the run says which values it used.
        self._track_quality["tracker"] = {
            "name": tracker_cfg["tracker_name"],
            "config": tracker_cfg["tracker"],
            "params": tracker_cfg["tracker_params"],
        }
        self._ball_pass = {
            "enabled": bool(ball_pass),
            "from_tracker": ball_from_tracker,
            "recovered": ball_recovered,
        }
        if ball_pass and ball_recovered:
            log.info(
                "Ball pass recovered %d detection(s) the tracker dropped, on top of "
                "the %d it kept", ball_recovered, ball_from_tracker,
            )
        self._scene_cuts = cut_detector.summary()
        if cut_detector.cut_frames:
            log.info(
                "%d scene cut(s) detected; tracker reset at each, %d shot(s) total",
                len(cut_detector.cut_frames), remapper.n_shots,
            )
        return detections_by_frame, tracks

    @staticmethod
    def _merge_ball_pass(
        tracked: list[Detection], ball_only: list[Detection]
    ) -> tuple[list[Detection], int, int]:
        """Replace the tracker's ball boxes with the untracked pass's.

        ``track()`` returns only what ByteTrack associated, and the ball is the
        one class its association cannot hold: at 6 px wide and 100 px of
        travel per frame there is no overlap between consecutive frames to
        associate on. Measured on ``cover_0006``, 78 ball detections became 25.
        The ball tracker downstream does its own association with a motion
        model built for exactly this, so it wants the detections, not the
        survivors of a different association step.

        Everything else keeps its track ID: players are what ByteTrack is good
        at. A tracked ball box that the ball pass also found is dropped in
        favour of the untracked one rather than kept alongside it, so a
        detection is never counted twice.

        Returns the merged list plus ``(kept_from_tracker, recovered)`` — the
        recovery is worth reporting, because it is the difference between the
        ball stage having evidence and not having any.
        """
        ball = CLASS_TO_ID["ball"]
        from_tracker = sum(1 for d in tracked if d.class_id == ball)
        if not ball_only:
            # The ball pass is authoritative for the ball class, including when
            # it finds nothing: it runs at the ball's own threshold over the
            # whole frame, so a ball box the tracker still reports here has no
            # detection behind it — ByteTrack's output box is a Kalman estimate,
            # not necessarily an observation. `from_tracker` is still counted,
            # because it answers "what would the ball stage have received
            # without this pass", and that is exactly such a frame.
            return [d for d in tracked if d.class_id != ball], from_tracker, 0
        merged = [d for d in tracked if d.class_id != ball] + ball_only
        return merged, from_tracker, max(0, len(ball_only) - from_tracker)

    # --- global stages ------------------------------------------------------
    def _ball_stage(
        self, detections_by_frame: dict[int, list[Detection]], meta: VideoMeta,
        result: PipelineResult,
    ) -> list[BallTrajectory]:
        if not self.cfg.get("ball.enabled", True):
            result.stages["ball"] = {"enabled": False}
            return []

        from cricketvision.ball.speed import detect_bounces
        from cricketvision.ball.tracker import track_ball

        trajectories, ball_stats = track_ball(
            detections_by_frame,
            fps=meta.fps,
            cfg=self.cfg,
            # A trajectory must not bridge a scene cut.
            cut_frames=self._scene_cuts.get("cut_frames") or (),
            return_stats=True,
        )
        if self.cfg.get("ball.bounce.enabled", True):
            for trajectory in trajectories:
                detect_bounces(trajectory, cfg=self.cfg)

        ball_detections = sum(
            1
            for dets in detections_by_frame.values()
            for d in dets
            if d.class_id == CLASS_TO_ID["ball"]
        )
        result.stages["ball"] = {
            "enabled": True,
            "raw_ball_detections": ball_detections,
            "detection_pass": self._ball_pass,
            "n_trajectories": len(trajectories),
            "mean_detection_rate": round(
                sum(t.detection_rate for t in trajectories) / len(trajectories), 3
            ) if trajectories else 0.0,
            "n_bounces": sum(len(t.bounce_frames) for t in trajectories),
            # Where the detections went, so an empty result can be read as
            # either a detector problem or a tracker problem rather than
            # neither.
            "detections_accepted": ball_stats.get("accepted", 0),
            "detections_rejected_by_gate": ball_stats.get("rejected_by_gate", 0),
            "runs_formed": ball_stats.get("segments", 0),
            "runs_too_short": ball_stats.get("segments_too_short", 0),
        }
        if not trajectories:
            log.warning(
                "No ball trajectory reconstructed from %d raw ball detection(s): "
                "%d accepted by the motion model, %d rejected as too far from the "
                "prediction, forming %d run(s) of which %d were shorter than the "
                "minimum. The ball is the hardest class: try lowering "
                "detection.class_conf.ball or raising detection.imgsz.",
                ball_detections,
                ball_stats.get("accepted", 0),
                ball_stats.get("rejected_by_gate", 0),
                ball_stats.get("segments", 0),
                ball_stats.get("segments_too_short", 0),
            )
        return trajectories

    def _roles_stage(
        self, tracks: list[Track], detections_by_frame: dict[int, list[Detection]],
        result: PipelineResult,
    ) -> dict[int, tuple[str, float]]:
        from cricketvision.tracking.roles import apply_roles, assign_roles_per_shot

        if not self.cfg.get("tracking.roles.enabled", True):
            result.stages["roles"] = {"enabled": False}
            return {}

        ball_points = [p for t in result.ball_trajectories for p in t.points]
        # A detector trained on cricket roles knows better than our geometry.
        authoritative = not self.detector.is_fallback
        # Roles are exclusive *within a scene*: one batsman, one bowler, one
        # keeper. Across a cut there is a whole new set of them, so an edited
        # video is assigned shot by shot rather than once overall.
        cut_frames = self._scene_cuts.get("cut_frames") or ()
        assignment = assign_roles_per_shot(
            tracks,
            cut_frames,
            detections_by_frame,
            ball_points,
            min_confidence=float(self.cfg.get("tracking.roles.stability", 0.6)) * 0.6,
            detector_is_authoritative=authoritative,
        )
        apply_roles(tracks, assignment)

        result.stages["roles"] = {
            "enabled": True,
            "method": "detector" if authoritative else "geometric",
            "n_shots": len(cut_frames) + 1,
            "assignments": {
                str(tid): {"role": role, "confidence": round(conf, 3)}
                for tid, (role, conf) in assignment.items()
            },
        }
        result.stages["tracking"] = getattr(self, "_track_quality", {})
        result.stages["scene_cuts"] = getattr(self, "_scene_cuts", {})
        return assignment

    def _events_stage(
        self, result: PipelineResult, meta: VideoMeta,
        role_assignment: dict[int, tuple[str, float]],
    ) -> tuple[list[CricketEvent], list[Delivery]]:
        if not self.cfg.get("events.enabled", True):
            result.stages["events"] = {"enabled": False}
            return [], []

        from cricketvision.events.detector import EventDetector, build_deliveries

        batsman_id = _find_role(role_assignment, "batsman")
        bowler_id = _find_role(role_assignment, "bowler")

        detector = EventDetector(cfg=self.cfg, fps=meta.fps, frame_width=meta.width)
        events = detector.detect(
            result.ball_trajectories,
            result.tracks,
            batsman_track_id=batsman_id,
            bowler_track_id=bowler_id,
        )
        deliveries = build_deliveries(
            events, result.ball_trajectories, meta.fps,
            batsman_track_id=batsman_id, bowler_track_id=bowler_id,
            # A delivery belongs to one scene, and so do its batsman and bowler.
            cut_frames=self._scene_cuts.get("cut_frames") or (),
            tracks=result.tracks,
            role_assignment=role_assignment,
        )

        counts: dict[str, int] = defaultdict(int)
        for event in events:
            counts[event.event_type] += 1
        result.stages["events"] = {
            "enabled": True,
            "counts": dict(counts),
            "batsman_track_id": batsman_id,
            "bowler_track_id": bowler_id,
        }
        return events, deliveries

    # --- pass 2 -------------------------------------------------------------
    def _pass_two(
        self,
        video_path: Path,
        meta: VideoMeta,
        result: PipelineResult,
        detections_by_frame: dict[int, list[Detection]],
        role_assignment: dict[int, tuple[str, float]],
        *,
        output_dir: Path,
        write_video: bool,
        max_frames: int | None,
        frame_skip: int,
    ) -> None:
        import cv2

        from cricketvision.events.detector import attach_shots, contact_frames
        from cricketvision.shots.predict import build_windows
        from cricketvision.tracking.roles import propagate_roles_to_detections
        from cricketvision.viz.overlays import annotate_frame

        pose_enabled = bool(self.cfg.get("pose.enabled", True))
        shots_enabled = bool(self.cfg.get("shots.enabled", True))
        pose_roles = set(self.cfg.get("pose.roles", ["batsman", "bowler"]) or [])
        draw_config = self.cfg.section("output.draw").to_dict()

        # Which windows the shot classifier should look at.
        windows = []
        if shots_enabled and self.shot_classifier.available:
            source = str(self.cfg.get("shots.window_source", "events"))
            contacts = contact_frames(result.events) if source == "events" else []
            windows = build_windows(
                meta.frame_count,
                meta.fps,
                contact_frames=contacts or None,
                clip_len=self.shot_classifier.clip_len,
                frame_stride=self.shot_classifier.frame_stride,
                stride_frames=int(self.cfg.get("shots.stride_frames", 30)),
                batsman_track_id=_find_role(role_assignment, "batsman"),
                # A clip that jumps to another scene mid-way is two shots, and
                # the classifier will name only one of them.
                cut_frames=self._scene_cuts.get("cut_frames") or (),
            )
            # Report what was produced, not what was asked for: `source` is the
            # config's preference, and with no contacts detected an
            # "events" preference yields a swept window every time.
            from_events = sum(1 for w in windows if w.source == "events")
            log.info(
                "Shot classification: %d window(s) — %d on a detected contact, "
                "%d swept (%d contact(s) found, preference %s)",
                len(windows), from_events, len(windows) - from_events, len(contacts), source,
            )

        needed_frames: set[int] = set()
        for window in windows:
            needed_frames.update(range(window.start_frame, window.end_frame + 1))

        # Each point is kept with the trajectory it belongs to, so the drawn
        # trail can be broken where the data is already broken. Without the id
        # the overlay has no way to tell one delivery's ball from the next
        # one's, and joins them with a line.
        ball_by_frame: dict[int, tuple[int, Any]] = {}
        bounces: list[tuple[int, float, float]] = []
        for trajectory in result.ball_trajectories:
            for point in trajectory.points:
                ball_by_frame[point.frame] = (trajectory.trajectory_id, point)
            by_frame = {p.frame: p for p in trajectory.points}
            for frame in trajectory.bounce_frames:
                point = by_frame.get(frame)
                if point:
                    bounces.append((frame, point.x, point.y))

        cut_frames = self._scene_cuts.get("cut_frames") or ()
        trail = _BallTrail(cut_frames, int(draw_config.get("trail_length", 45)))
        ball_trail: list = []
        scene_starts = sorted({0, *(int(f) for f in cut_frames)})
        writer = None
        video_codec = ""
        output_path = output_dir / f"{video_path.stem}_analysed.mp4"
        window_frames: dict[int, Any] = {}
        pose_frames: list[PoseFrame] = []

        cap = cv2.VideoCapture(str(video_path))
        frame_index = 0
        processed = 0
        limit = max_frames or meta.frame_count or 10**9
        report_every = max(1, limit // 20)
        render_started = time.time()

        try:
            while processed < limit:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_skip > 1 and frame_index % frame_skip != 0:
                    frame_index += 1
                    continue

                if frame_index in needed_frames:
                    window_frames[frame_index] = frame.copy()

                detections = detections_by_frame.get(frame_index, [])
                propagate_roles_to_detections(detections, role_assignment)

                # --- pose ---------------------------------------------------
                frame_poses: list[PoseFrame] = []
                if pose_enabled:
                    targets = {
                        d.track_id: d.bbox
                        for d in detections
                        if d.track_id is not None and (not pose_roles or d.label in pose_roles)
                    }
                    if targets:
                        frame_poses = self.pose_estimator.estimate_frame(
                            frame, frame_index, boxes=targets
                        )
                        for pose in frame_poses:
                            from cricketvision.pose.biomechanics import compute_features

                            features = compute_features(pose)
                            pose.angles = features.angles
                        pose_frames.extend(frame_poses)

                # --- overlays -----------------------------------------------
                if write_video:
                    if writer is None:
                        writer, video_codec = open_video_writer(
                            output_path,
                            meta.fps,
                            (meta.width, meta.height),
                            preferred=self.cfg.get("output.video_codec", None),
                        )
                        if writer is None:
                            log.error("Could not open video writer for %s", output_path)
                            write_video = False

                    ball_trail = trail.advance(frame_index, ball_by_frame.get(frame_index))

                    elapsed = time.time() - render_started
                    hud = {
                        "frame": frame_index,
                        "total_frames": meta.frame_count,
                        "time": frame_index / meta.fps,
                        "fps_processing": processed / elapsed if elapsed > 0 else 0.0,
                        "counts": _count_labels(detections),
                        "fallback_detector": self.detector.is_fallback,
                        "uncalibrated": self.calibration is None,
                        "current_shot": _shot_at(result.shots, frame_index),
                    }
                    if writer is not None:
                        # Bounces persist after the ball pitches, but only
                        # within the scene they happened in. Passing the whole
                        # video's bounces means that by the last frame of a
                        # highlights reel every pitch mark from every unrelated
                        # match is drawn on the ground at once.
                        scene_start = bisect_right(scene_starts, frame_index) - 1
                        scene_from = scene_starts[max(0, scene_start)]
                        annotate_frame(
                            frame,
                            detections=detections,
                            ball_trail=ball_trail,
                            bounces=[b for b in bounces if b[0] >= scene_from],
                            poses=frame_poses,
                            events=result.events,
                            hud=hud,
                            draw_config=draw_config,
                        )
                        writer.write(frame)

                frame_index += 1
                processed += 1
                if processed % report_every == 0:
                    self.progress(
                        "render", 0.6 + 0.3 * processed / limit,
                        f"Rendering {processed}/{limit} frames",
                    )
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        # Say which codec actually came out, because the preferred one is not
        # always available and the difference decides whether the dashboard's
        # player works at all.
        result.stages["render"] = {
            "enabled": bool(write_video),
            "codec": video_codec,
            "browser_playable": video_codec in BROWSER_PLAYABLE_CODECS,
            "output": str(output_path) if write_video else "",
        }

        result.poses = pose_frames
        result.stages["pose"] = (
            {"enabled": True, "n_pose_frames": len(pose_frames),
             **self.pose_estimator.info()}
            if pose_enabled
            else {"enabled": False}
        )

        # --- shots ---------------------------------------------------------
        if windows and window_frames:
            result.shots = self.shot_classifier.classify_windows(
                window_frames, windows, fps=meta.fps
            )
            attach_shots(result.deliveries, result.shots)
            result.stages["shots"] = {
                "enabled": True,
                "n_windows": len(windows),
                # Where the windows came from, because the two are not equally
                # good and a run should say which it got. A window centred on a
                # detected bat contact sits on the shot; a swept one is a guess
                # every `stride_frames`, and several of them land on the same
                # delivery. The stage used to report only a total, and the log
                # line said "from events" whenever the config asked for events —
                # including when no contact had been detected at all.
                "n_windows_from_events": sum(1 for w in windows if w.source == "events"),
                "n_windows_from_stride": sum(1 for w in windows if w.source != "events"),
                "n_classified": len(result.shots),
                **self.shot_classifier.info(),
            }
        else:
            result.stages["shots"] = {
                "enabled": shots_enabled,
                "available": shots_enabled and self.shot_classifier.available,
                "n_classified": 0,
                "reason": (
                    "No trained shot classifier — train one with scripts/train_shots.py"
                    if shots_enabled and not self.shot_classifier.available
                    else ("Disabled in config" if not shots_enabled else "No candidate windows")
                ),
            }

        if write_video and output_path.exists():
            result.output_video = str(output_path)
            log.info("Wrote annotated video -> %s", output_path)

    # --- analytics ----------------------------------------------------------
    def _analytics_stage(
        self, result: PipelineResult, meta: VideoMeta, video_id: str
    ) -> dict[str, Any]:
        from cricketvision.analytics.batting import (
            batting_summary,
            shot_timeline,
            shot_transitions,
        )
        from cricketvision.analytics.bowling import bowling_summary, consistency_score
        from cricketvision.analytics.movement import (
            analyse_movement,
            fielding_positions,
            movement_heatmap,
            team_movement_summary,
        )
        from cricketvision.analytics.statistics import build_delivery_table, full_analysis
        from cricketvision.ball.speed import analyse_trajectory
        from cricketvision.pose.biomechanics import summarise_sequence, technique_score

        movement_cfg = self.cfg.section("analytics.movement")
        movements = analyse_movement(
            result.tracks,
            meta.fps,
            calibration=self.calibration,
            smoothing_window=int(movement_cfg.get("smoothing_window", 9)),
            min_speed_px=float(movement_cfg.get("min_speed_px", 1.0)),
        )

        batsman_id = result.stages.get("events", {}).get("batsman_track_id")
        bowler_id = result.stages.get("events", {}).get("bowler_track_id")

        batting = batting_summary(
            result.shots,
            result.deliveries,
            track_id=batsman_id,
            label=f"Batsman #{batsman_id}" if batsman_id is not None else "Batsman",
        )
        bowling = bowling_summary(
            result.ball_trajectories,
            result.deliveries,
            calibration=self.calibration,
            frame_shape=(meta.height, meta.width),
            track_id=bowler_id,
            label=f"Bowler #{bowler_id}" if bowler_id is not None else "Bowler",
        )

        ball_analysis = [
            analyse_trajectory(t, homography=self.calibration, cfg=self.cfg)
            for t in result.ball_trajectories
        ]
        # Fold the measured speed back onto each delivery so the structured
        # table carries it.
        speed_by_trajectory = {a["trajectory_id"]: a["speed"] for a in ball_analysis}
        for delivery in result.deliveries:
            speed = speed_by_trajectory.get(delivery.ball_trajectory_id)
            if not speed:
                continue
            release = speed.get("release_speed", {})
            if release.get("calibrated"):
                delivery.ball_speed_kmh = release.get("value")
            else:
                delivery.ball_speed_px_s = release.get("value")

        # Pose runs on the bowler as well as the batsman, so `result.poses` is
        # both of them. Batting technique measured over that mixture is measured
        # partly on a body that is bowling — on the demo reel, 228 of 645 pose
        # frames, 35% of the evidence behind a "batting technique" score.
        batsman_ids = {t.track_id for t in result.tracks if t.label == "batsman"}
        batsman_poses = [p for p in result.poses if p.track_id in batsman_ids]
        pose_summary = summarise_sequence(batsman_poses) if batsman_poses else {}
        technique = technique_score(pose_summary) if pose_summary else {
            "available": False,
            "reason": "No pose data for a batsman",
            "validated": False,
        }

        rows = build_delivery_table(
            result.deliveries,
            result.ball_trajectories,
            result.shots,
            video_id=video_id,
            pitch_map=bowling.pitch_map,
            pose_summaries=_pose_by_delivery(result, batsman_ids),
        )
        statistics = full_analysis(rows)

        return {
            "video_id": video_id,
            "frame_shape": [meta.height, meta.width],
            "calibrated": self.calibration is not None,
            "batting": batting.to_dict(),
            "bowling": bowling.to_dict(),
            "bowling_consistency": consistency_score(bowling.speed_samples),
            "movement": [m.to_dict() for m in movements],
            "movement_summary": team_movement_summary(
                movements, n_shots=len(self._scene_cuts.get("cut_frames") or ()) + 1
            ),
            "fielding_positions": fielding_positions(movements),
            "movement_heatmap": movement_heatmap(movements, (meta.height, meta.width)),
            "ball_trajectories": ball_analysis,
            "shot_timeline": shot_timeline(result.shots),
            "shot_transitions": shot_transitions(result.shots),
            "pose_summary": {k: v for k, v in pose_summary.items() if k != "frames"},
            "technique_score": technique,
            "delivery_table": rows,
            "statistics": statistics,
        }

    # --- artefacts ----------------------------------------------------------
    def _write_artefacts(self, result: PipelineResult, output_dir: Path, video_id: str) -> None:
        from cricketvision.analytics.statistics import save_delivery_table

        artefacts: dict[str, str] = {}

        if self.cfg.get("output.write_json", True):
            path = output_dir / "analysis.json"
            path.write_text(
                json.dumps(result.to_dict(include_points=True), indent=2, default=str),
                encoding="utf-8",
            )
            artefacts["analysis_json"] = str(path)

            summary_path = output_dir / "summary.json"
            summary_path.write_text(
                json.dumps(result.to_dict(include_points=False), indent=2, default=str),
                encoding="utf-8",
            )
            artefacts["summary_json"] = str(summary_path)

        if self.cfg.get("output.write_csv", True):
            rows = result.analytics.get("delivery_table") or []
            if rows:
                artefacts["delivery_csv"] = str(
                    save_delivery_table(rows, output_dir / "deliveries.csv")
                )
            artefacts["tracks_csv"] = str(_write_tracks_csv(result, output_dir))
            if result.ball_trajectories:
                artefacts["ball_csv"] = str(_write_ball_csv(result, output_dir))

        try:
            from cricketvision.viz.charts import render_all

            charts = render_all(result.analytics, output_dir / "charts")
            for chart in charts:
                artefacts[f"chart_{chart.stem}"] = str(chart)
        except Exception as exc:  # noqa: BLE001 - charts must not fail the run
            log.warning("Chart rendering failed: %s", exc)

        result.artefacts = artefacts


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Codecs a browser can decode in a <video> element, in preference order. The
# dashboard's whole point is watching the footage with the overlays on it, and
# an MP4 the browser cannot decode fails silently: the page lays out correctly,
# the player renders, and nothing ever plays. The screenshot pass cannot catch
# it either, because a <video> that fails to decode still occupies its box.
#
# `mp4v` — MPEG-4 Part 2, which OpenCV writes by default and which this project
# shipped for its whole life — is decoded by no current browser. It stays as the
# last resort, because a file that plays in VLC beats no file at all, but it is
# never chosen while anything else works.
BROWSER_PLAYABLE_CODECS = ("avc1", "H264")
FALLBACK_CODECS = ("mp4v",)


def open_video_writer(
    output_path: Path,
    fps: float,
    size: tuple[int, int],
    preferred: str | None = None,
) -> tuple[Any, str] | tuple[None, str]:
    """Open a VideoWriter, preferring a codec a browser can actually play.

    Returns ``(writer, codec)``. OpenCV's `VideoWriter` reports success far too
    readily — `isOpened()` can return True for a backend that then writes
    nothing — so each candidate is opened, probed with a single frame and
    reopened, rather than trusted. The codec that survives is recorded in the
    analysis under `stages.render.codec`, so a run always says what it wrote
    instead of leaving it to be inferred from the file.
    """
    import cv2
    import numpy as np

    candidates: list[str] = []
    for codec in (preferred, *BROWSER_PLAYABLE_CODECS, *FALLBACK_CODECS):
        if codec and codec not in candidates:
            candidates.append(codec)

    probe = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    for codec in candidates:
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*codec), fps, size
        )
        if not writer.isOpened():
            writer.release()
            continue
        # A writer that opens but encodes nothing leaves a file of a few hundred
        # bytes. Write one frame and look, rather than believing isOpened().
        writer.write(probe)
        writer.release()
        wrote = output_path.exists() and output_path.stat().st_size > 1024
        if not wrote:
            log.debug("Codec %s opened but wrote nothing; trying the next", codec)
            continue
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*codec), fps, size
        )
        if writer.isOpened():
            if codec not in BROWSER_PLAYABLE_CODECS:
                log.warning(
                    "Writing %s with %s: no browser decodes it, so the dashboard "
                    "player will stay blank. Install an H.264 encoder (ffmpeg, or "
                    "OpenCV's openh264 DLL) to get a playable file.",
                    output_path.name, codec,
                )
            else:
                log.info("Writing %s with %s", output_path.name, codec)
            return writer, codec
        writer.release()

    return None, ""


def probe_video(path: Path) -> VideoMeta:
    """Read a video's properties without decoding it fully."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video: {path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()

    # Some containers report a nonsense fps; fall back rather than dividing by it.
    if not fps or fps <= 1 or fps > 1000:
        log.warning("Video reports fps=%s; falling back to 30", fps)
        fps = 30.0

    codec = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).strip()
    return VideoMeta(
        path=str(path),
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration=frame_count / fps if fps else 0.0,
        codec=codec,
    )


class _BallTrail:
    """The ball trail as drawn, which is not the same list as the ball's path.

    The trail is the line the annotated video draws behind the ball, and it has
    to break wherever the underlying data breaks. It was a single running list
    that nothing ever reset, so on edited footage it drew a line from one
    match's ball to the next match's — the overlay making exactly the claim the
    tracker was fixed to stop making, in the one artefact a viewer watches
    rather than reads.

    Two things end a trail: a scene cut, and the ball belonging to a different
    trajectory than the point before it. The second matters even inside one
    continuous scene, where consecutive deliveries are separate flights.
    """

    def __init__(self, cut_frames, max_points: int = 45):
        self._cuts = {int(f) for f in (cut_frames or ())}
        self._max = max(1, max_points)
        self._points: list = []
        self._trajectory: int | None = None

    def advance(self, frame_index: int, entry: tuple[int, Any] | None) -> list:
        """Take this frame's ball point, if any, and return the trail to draw."""
        if frame_index in self._cuts:
            self._points, self._trajectory = [], None

        if entry is not None:
            trajectory_id, point = entry
            if trajectory_id != self._trajectory:
                self._points, self._trajectory = [], trajectory_id
            self._points.append(point)
            if len(self._points) > self._max * 2:
                self._points = self._points[-self._max :]
        return self._points


def _pose_by_delivery(result: PipelineResult, batsman_ids: set[int]) -> dict[int, dict[str, Any]]:
    """Technique features per delivery, for the delivery table's pose columns.

    `summarise_sequence` is documented as aggregating "across a shot's frames",
    which is what this passes it. The pipeline had been handing
    `build_delivery_table` an empty dict, so `front_elbow_angle`,
    `front_knee_angle` and `trunk_lean` — three of the columns spec section 52
    names — were blank on every row of every run, while the pose data they
    describe was sitting in the same result object.

    Each delivery uses *its own* batsman where one was identified, falling back
    to any batsman track. On edited footage the delivery's batsman is not the
    video's batsman, and averaging a stranger's elbow into this delivery's row
    is the mistake the per-scene rules elsewhere exist to prevent.
    """
    from cricketvision.pose.biomechanics import summarise_sequence

    if not result.poses:
        return {}

    summaries: dict[int, dict[str, Any]] = {}
    for delivery in result.deliveries:
        wanted = (
            {delivery.batsman_track_id}
            if delivery.batsman_track_id is not None
            else batsman_ids
        )
        window = [
            pose
            for pose in result.poses
            if delivery.start_frame <= pose.frame <= delivery.end_frame
            and pose.track_id in wanted
        ]
        if window:
            summaries[delivery.delivery_id] = summarise_sequence(window)
    return summaries


def _find_role(assignment: dict[int, tuple[str, float]], role: str) -> int | None:
    best: tuple[float, int] | None = None
    for track_id, (assigned, confidence) in assignment.items():
        if assigned == role and (best is None or confidence > best[0]):
            best = (confidence, track_id)
    return best[1] if best else None


def _count_labels(detections: list[Detection]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for det in detections:
        counts[det.label] += 1
    return dict(counts)


def _shot_at(shots: list[ShotPrediction], frame: int) -> dict[str, Any] | None:
    for shot in shots:
        if shot.start_frame <= frame <= shot.end_frame:
            return {"shot_type": shot.shot_type, "confidence": shot.confidence}
    return None


def _write_tracks_csv(result: PipelineResult, output_dir: Path) -> Path:
    """Per-frame track rows — the schema from spec section 19."""
    import csv

    path = output_dir / "tracks.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["track_id", "class", "role", "frame", "timestamp", "x", "y",
             "width", "height", "confidence"]
        )
        for track in result.tracks:
            for point in track.points:
                writer.writerow([
                    track.track_id, track.class_name, track.role or "",
                    point.frame, round(point.timestamp, 3),
                    round(point.x, 2), round(point.y, 2),
                    round(point.width, 2), round(point.height, 2),
                    round(point.confidence, 4),
                ])
    return path


def _write_ball_csv(result: PipelineResult, output_dir: Path) -> Path:
    """Ball trajectory rows — the schema from spec section 22."""
    import csv

    path = output_dir / "ball_trajectory.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["trajectory_id", "frame", "timestamp", "x", "y", "confidence",
             "interpolated", "is_bounce"]
        )
        for trajectory in result.ball_trajectories:
            bounces = set(trajectory.bounce_frames)
            for point in trajectory.points:
                writer.writerow([
                    trajectory.trajectory_id, point.frame, round(point.timestamp, 3),
                    round(point.x, 2), round(point.y, 2), round(point.confidence, 4),
                    int(point.interpolated), int(point.frame in bounces),
                ])
    return path


def analyse_video(
    video_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    config: str | Path = "inference",
    progress: ProgressCallback | None = None,
    **kwargs: Any,
) -> PipelineResult:
    """Convenience wrapper: build the pipeline and analyse one video."""
    pipeline = CricketPipeline(load_config(config), progress=progress)
    return pipeline.analyse(video_path, output_dir, **kwargs)

#!/usr/bin/env python
"""Run the full analysis pipeline on a cricket video (spec sections 17-42).

    python scripts/run_pipeline.py --video match.mp4
    python scripts/run_pipeline.py --video match.mp4 --max-frames 300 --no-pose
    python scripts/run_pipeline.py --video match.mp4 --calibration models/pitch.json

Outputs land in ``outputs/<video_stem>/``: the annotated video, ``analysis.json``,
``deliveries.csv``, ``tracks.csv``, ``ball_trajectory.csv`` and a set of charts.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cricketvision.config import load_config  # noqa: E402
from cricketvision.constants import OUTPUTS_DIR  # noqa: E402
from cricketvision.logging_utils import get_logger, setup_logging  # noqa: E402
from cricketvision.pipeline.inference import CricketPipeline  # noqa: E402

log = get_logger(__name__)


class _ProgressBar:
    """A single-line progress bar that does not spam the log."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled and sys.stderr.isatty()
        self._last = 0.0

    def __call__(self, stage: str, pct: float, message: str) -> None:
        if not self.enabled:
            # Non-TTY (a log file, CI): print only on meaningful jumps.
            if pct - self._last >= 0.1 or pct >= 1.0:
                self._last = pct
                print(f"  [{pct * 100:5.1f}%] {stage}: {message}", flush=True)
            return
        width = 34
        filled = int(width * min(1.0, max(0.0, pct)))
        bar = "█" * filled + "─" * (width - filled)
        sys.stderr.write(f"\r  {bar} {pct * 100:5.1f}%  {message[:52]:<52}")
        sys.stderr.flush()
        if pct >= 1.0:
            sys.stderr.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyse a cricket video end to end")
    parser.add_argument("--video", "-v", required=True, help="path to the input video")
    parser.add_argument("--output", "-o", default=None,
                        help="parent directory for the run (default: outputs/). "
                             "Results land in <output>/<video stem>/.")
    parser.add_argument("--output-exact", default=None,
                        help="write directly into this directory instead of a "
                             "per-video subdirectory")
    parser.add_argument("--config", default="inference")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="stop after N frames (useful for a quick preview)")
    parser.add_argument("--frame-skip", type=int, default=1,
                        help="process every Nth frame")
    parser.add_argument("--device", default=None)
    parser.add_argument("--weights", default=None, help="detector weights override")
    parser.add_argument("--calibration", default=None,
                        help="pitch calibration JSON — unlocks km/h and metres")
    parser.add_argument("--no-video", action="store_true", help="skip the annotated video")
    parser.add_argument("--no-pose", action="store_true")
    parser.add_argument("--no-shots", action="store_true")
    parser.add_argument("--no-events", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    setup_logging("WARNING" if args.quiet else "INFO")

    video = Path(args.video)
    if not video.exists():
        log.error("Video not found: %s", video)
        return 1

    overrides: dict = {}
    if args.no_pose:
        overrides.setdefault("pose", {})["enabled"] = False
    if args.no_shots:
        overrides.setdefault("shots", {})["enabled"] = False
    if args.no_events:
        overrides.setdefault("events", {})["enabled"] = False
    if args.device:
        overrides["device"] = args.device
    if args.weights:
        overrides.setdefault("detection", {})["weights"] = args.weights

    cfg = load_config(args.config)
    if overrides:
        cfg = cfg.merged(overrides)

    # `--output` names the *parent*; the run always gets its own subdirectory.
    # Treating it as the run directory means `--output outputs/` — which the
    # Makefile and every usage hint suggest — writes every video's results over
    # the last one's, and leaves `outputs/*/analysis.json` matching nothing.
    if args.output_exact:
        output_dir = Path(args.output_exact)
    else:
        parent = Path(args.output) if args.output else OUTPUTS_DIR
        output_dir = parent / video.stem

    print("=" * 78)
    print("CricketVision AI — video analysis")
    print("=" * 78)
    print(f"  input  : {video}")
    print(f"  output : {output_dir}")

    pipeline = CricketPipeline(
        cfg, progress=_ProgressBar(not args.quiet), calibration_path=args.calibration
    )
    detector_info = pipeline.detector.info()
    print(f"  detector: {Path(detector_info['weights']).name}"
          f"{'  (COCO FALLBACK)' if detector_info['is_fallback'] else ''}")
    if detector_info["is_fallback"]:
        print("            No trained cricket detector found. Players and the ball are")
        print("            still detected; roles are inferred geometrically from tracking.")
    if pipeline.calibration is None:
        print("  calibration: none — speeds/distances are image-plane estimates, not km/h")
    else:
        print(f"  calibration: loaded (confidence {pipeline.calibration.confidence:.2f})")
    print("=" * 78 + "\n")

    started = time.time()
    result = pipeline.analyse(
        video,
        output_dir,
        max_frames=args.max_frames,
        frame_skip=args.frame_skip,
        write_video=not args.no_video,
    )
    elapsed = time.time() - started

    # --- report -------------------------------------------------------------
    meta = result.video
    print("\n" + "=" * 78)
    print("Analysis complete")
    print("=" * 78)
    print(f"  video        : {meta.width}x{meta.height} @ {meta.fps:.1f} fps, "
          f"{meta.frame_count} frames ({meta.duration:.1f}s)")
    print(f"  wall time    : {elapsed:.1f}s "
          f"({meta.duration / elapsed:.2f}x realtime)" if elapsed else "")

    print("\n  Stage timings:")
    for stage, seconds in result.timings.items():
        if stage != "total":
            print(f"    {stage:<22}{seconds:>8.1f}s")

    print(f"\n  Tracks              : {len(result.tracks)}")
    roles: dict[str, list[int]] = {}
    for track in result.tracks:
        roles.setdefault(track.label, []).append(track.track_id)
    for role, ids in sorted(roles.items()):
        preview = ", ".join(f"#{i}" for i in ids[:6])
        more = f" (+{len(ids) - 6} more)" if len(ids) > 6 else ""
        print(f"    {role:<20}{len(ids):>3}  {preview}{more}")

    ball = result.stages.get("ball", {})
    print(f"\n  Ball trajectories   : {len(result.ball_trajectories)}")
    if ball.get("enabled"):
        print(f"    raw detections     : {ball.get('raw_ball_detections', 0)}")
        print(f"    mean detection rate: {ball.get('mean_detection_rate', 0) * 100:.0f}% "
              f"(rest reconstructed)")
        print(f"    bounces            : {ball.get('n_bounces', 0)}")

    events = result.stages.get("events", {}).get("counts", {})
    print(f"\n  Events              : {len(result.events)}")
    for name, count in sorted(events.items()):
        print(f"    {name:<20}{count:>3}")

    shots_stage = result.stages.get("shots", {})
    print(f"\n  Shots classified    : {len(result.shots)}")
    if not result.shots and shots_stage.get("reason"):
        print(f"    {shots_stage['reason']}")
    for shot in result.shots[:8]:
        print(f"    t={shot.start_time:6.2f}s  {shot.shot_type:<12} "
              f"{shot.confidence * 100:5.1f}%")

    print(f"\n  Deliveries          : {len(result.deliveries)}")

    batting = result.analytics.get("batting", {})
    distribution = batting.get("shot_distribution") or {}
    if distribution:
        print("\n  Shot distribution:")
        for name, share in list(distribution.items())[:10]:
            bar = "█" * int(share / 3)
            print(f"    {name:<18}{share:>5.1f}%  {bar}")

    movement = result.analytics.get("movement_summary", {})
    if movement.get("n_players"):
        unit = movement.get("unit", "px")
        print(f"\n  Movement: {movement['n_players']} players, "
              f"{movement['total_distance']:.0f} {unit} total "
              f"(most active: {movement.get('most_active')})")
        if not movement.get("calibrated"):
            print("    Pixel distances — calibrate the camera for metres.")

    print("\n  Artefacts:")
    if result.output_video:
        print(f"    annotated video : {result.output_video}")
    for name, path in sorted(result.artefacts.items()):
        if name.startswith("chart_"):
            continue
        print(f"    {name:<16}: {path}")
    charts = [v for k, v in result.artefacts.items() if k.startswith("chart_")]
    if charts:
        print(f"    charts          : {len(charts)} PNGs in {output_dir / 'charts'}")

    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

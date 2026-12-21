#!/usr/bin/env python3
"""CLI for cricket shot detection on videos or a webcam."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cricket_shots.src.infer.pipeline import analyse_video, load_yaml, run_smoke  # noqa: E402
from cricket_shots.src.infer.realtime import run_webcam  # noqa: E402
from cricket_shots.src.utils import config_path  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create the inference CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", help="Input video file, or folder with --batch")
    parser.add_argument("--out", default="out", help="Output folder")
    parser.add_argument("--handedness", choices=["auto", "left", "right"], default="auto")
    parser.add_argument("--save-video", action="store_true", help="Write annotated.mp4")
    parser.add_argument("--no-video", action="store_true", help="Do not write annotated.mp4")
    parser.add_argument("--save-json", action="store_true", help="Write JSONL/CSV shot logs")
    parser.add_argument("--no-json", action="store_true", help="Do not write shot logs")
    parser.add_argument("--batch", action="store_true", help="Treat --video as a folder of videos")
    parser.add_argument("--webcam", type=int, help="Webcam index, e.g. 0")
    parser.add_argument("--realtime", action="store_true", help="Run sliding-window webcam mode")
    parser.add_argument("--config", default=str(config_path("infer.yaml")))
    parser.add_argument("--pose", default="auto", help="Pose backend: auto, yolo, mediapipe")
    parser.add_argument("--model", default="", help="Pose model/checkpoint path")
    parser.add_argument("--smoke", action="store_true", help="Synthetic end-to-end smoke test")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    config = load_yaml(args.config)
    if args.save_video:
        config.setdefault("output", {})["save_video"] = True
    if args.no_video:
        config.setdefault("output", {})["save_video"] = False
    if args.save_json:
        config.setdefault("output", {})["save_json"] = True
    if args.no_json:
        config.setdefault("output", {})["save_json"] = False

    if args.smoke:
        records = run_smoke()
        print(json.dumps([asdict(record) for record in records], indent=2))
        return 0
    if args.webcam is not None or args.realtime:
        run_webcam(camera=0 if args.webcam is None else args.webcam, backend=args.pose)
        return 0
    if not args.video:
        print("--video is required unless --smoke or --webcam is used", file=sys.stderr)
        return 2

    video_path = Path(args.video)
    videos = sorted(video_path.glob("*")) if args.batch else [video_path]
    all_rows = []
    for video in videos:
        if not video.is_file() or video.suffix.lower() not in (".mp4", ".mov", ".webm", ".mkv", ".avi"):
            continue
        out = Path(args.out) / (video.stem if args.batch else args.out)
        try:
            records = analyse_video(
                video, out, config=config, handedness=args.handedness, pose_backend=None,
            )
        except Exception as exc:  # keep batch mode usable when one clip fails
            print(f"Failed {video}: {exc}", file=sys.stderr)
            continue
        all_rows.extend(asdict(record) for record in records)
    print(json.dumps(all_rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run YOLOv8 pose estimation on a video and save an annotated output.

Usage:
  .venv/bin/python run_pose_demo.py --source input.mp4 --output output_pose.mp4
  .venv/bin/python run_pose_demo.py --source input.mp4 --output output_pose.mp4 --model yolov8n-pose.pt

If --source is omitted, the script looks for a local sample video; otherwise it exits with instructions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pose-enhanced video demo (YOLOv8 pose)")
    p.add_argument("--source", type=str, default=None, help="Path to input video")
    p.add_argument("--output", type=str, default="pose_output.mp4", help="Path to output video")
    p.add_argument("--model", type=str, default="yolov8n-pose.pt", help="YOLOv8 pose model weights")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not args.source:
        print("No --source provided.")
        print("Example: .venv/bin/python run_pose_demo.py --source path/to/shot.mp4 --output shot_pose.mp4")
        print("Note: the CricPose360 dataset videos are available upon request (see README).")
        return 2

    src = Path(args.source)
    if not src.exists():
        print(f"Source not found: {src}")
        return 2

    model = YOLO(args.model)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        print(f"Could not open video: {src}")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        results = model(frame, conf=args.conf, verbose=False)
        annotated = results[0].plot()
        writer.write(annotated)
        frames += 1
        if frames % 50 == 0:
            print(f"processed {frames} frames...")

    cap.release()
    writer.release()
    print(f"Done. Wrote {frames} frames to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

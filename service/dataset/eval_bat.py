#!/usr/bin/env python3
"""Evaluate the fine-tuned cricket bat detector on the val split and videos."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None

VIDEO_EXT = {".mov", ".mp4", ".m4v", ".avi", ".mkv"}


def resolve_yaml(data_path: Path) -> Path:
    data = yaml.safe_load(data_path.read_text())
    root = Path(data.get("path") or ".")
    if str(root) in (".", "./"):
        root = data_path.parent
    elif not root.is_absolute():
        root = (data_path.parent / root).resolve()
    data["path"] = str(root)
    out = data_path.with_name(data_path.stem + ".resolved.yaml")
    out.write_text(yaml.safe_dump(data, sort_keys=False))
    return out


def scan_videos(weights: Path, videos: Path, imgsz: int, conf: float, iou: float,
                striker_end: str, step: float, max_frames: int):
    """Count frames with a detected bat on the striker-end crop."""
    import cv2
    from ultralytics import YOLO
    service_dir = Path(__file__).resolve().parent.parent
    import sys
    sys.path.insert(0, str(service_dir))
    os.environ["BAT_MODEL"] = str(weights)
    import vision
    cfg = vision.role_config()
    model = YOLO(str(weights))
    files = sorted(p for p in videos.rglob("*") if p.suffix.lower() in VIDEO_EXT) if videos.is_dir() else [videos]
    print(f"\nVideo scan ({striker_end}-end ROI, conf={conf}, iou={iou}):")
    for video in files:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            print(f"  {video.name}: cannot open")
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total / fps if total and fps else 0.0
        times = []
        t = 0.0
        while t < max(0.0, duration - 1e-6) and len(times) < max_frames:
            times.append(t)
            t += step
        seen = 0
        boxes = 0
        for t in times:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
            ok, frame = cap.read()
            if not ok:
                continue
            x0, y0, x1, y1 = vision._roi_band(frame, striker_end)
            crop = frame[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            results = model.predict(crop, conf=conf, imgsz=imgsz, iou=iou, verbose=False)
            n = sum(len(getattr(res.boxes, "xyxy", []) or []) for res in results)
            if n:
                seen += 1
                boxes += n
        cap.release()
        print(f"  {video.name}: {seen}/{len(times)} frames with bat, {boxes} boxes")


def main():
    root = Path(__file__).resolve().parent
    service_dir = root.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default=str(service_dir / "models" / "cricket-bat-yolov8.pt"))
    ap.add_argument("--data", default=str(root / "cricket_bat.yaml"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--device", default="")
    ap.add_argument("--videos", default="", help="Optional video file/folder for a detection-rate scan.")
    ap.add_argument("--striker-end", default="far", choices=["far", "near"])
    ap.add_argument("--step", type=float, default=0.5, help="Seconds between scanned frames.")
    ap.add_argument("--max-frames", type=int, default=40, help="Max scanned frames per video.")
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"Weights not found: {weights}. Train first with train_bat.py --install")
    if yaml is None:
        raise SystemExit("PyYAML is missing in this environment.")
    data_yaml = resolve_yaml(Path(args.data))
    from ultralytics import YOLO
    model = YOLO(str(weights))
    kwargs = dict(data=str(data_yaml), imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                  plots=True, verbose=True)
    if args.device:
        kwargs["device"] = args.device
    metrics = model.val(**kwargs)
    box = getattr(metrics, "box", None)
    print("\nValidation summary:")
    for key in ("map50", "map", "mp", "mr"):
        value = getattr(box, key, None) if box is not None else None
        if value is not None:
            print(f"  {key}: {float(value):.3f}")
    if args.videos:
        scan_videos(weights, Path(args.videos), args.imgsz, args.conf, args.iou,
                    args.striker_end, args.step, args.max_frames)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Extract candidate frames from cricket videos for bat labeling.

Samples evenly in time and writes JPEG frames to dataset/images/all. Frames are
resized to a maximum long side so labeling and training stay fast while a far
bat still has enough pixels to see and draw a box around.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

VIDEO_EXT = {".mov", ".mp4", ".m4v", ".avi", ".mkv"}


def video_files(path: Path):
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.suffix.lower() in VIDEO_EXT)


def extract(video: Path, out_dir: Path, interval: float, max_frames: int,
            max_side: int, start: float, end: float) -> int:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"skip (cannot open): {video}")
        return 0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0:
            fps = 30.0
        duration = total / fps if total > 0 else None
        stop = min(end, duration) if (end is not None and duration) else (end or duration)
        start_s = max(0.0, float(start))
        if stop is not None and stop <= start_s:
            return 0
        step = max(1, int(round(interval * fps)))
        first = int(round(start_s * fps))
        last = int(round(stop * fps)) if stop else (total - 1 if total else first + step * max_frames)
        if total:
            last = min(last, total - 1)
        indices = list(range(first, last + 1, step))
        if max_frames and len(indices) > max_frames:
            # Spread the samples over the whole clip instead of only the start.
            pick = [indices[round(i * (len(indices) - 1) / max(1, max_frames - 1))]
                    for i in range(max_frames)]
            indices = sorted(set(pick))
        if not indices:
            return 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, indices[0])
        idx = indices[0]
        wanted = set(indices)
        written = 0
        while idx <= indices[-1]:
            if idx not in wanted:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / fps
            h, w = frame.shape[:2]
            scale = min(1.0, max_side / max(h, w))
            if scale < 1.0:
                frame = cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))),
                                   interpolation=cv2.INTER_AREA)
            name = f"{video.stem}_{t:06.2f}s.jpg"
            target = out_dir / name
            cv2.imwrite(str(target), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            written += 1
            idx += 1
        return written
    finally:
        cap.release()


def main():
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--videos", default="/Users/mac/Desktop/test-video",
                    help="Video file or folder (searched recursively).")
    ap.add_argument("--out", default=str(root / "images" / "all"))
    ap.add_argument("--interval", type=float, default=0.5, help="Seconds between frames.")
    ap.add_argument("--max-frames", type=int, default=24, help="Max frames per video (0 = no limit).")
    ap.add_argument("--max-side", type=int, default=1600, help="Resize long side to this many pixels.")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0, help="Stop time in seconds (0 = end of clip).")
    args = ap.parse_args()

    videos = video_files(Path(args.videos))
    if not videos:
        raise SystemExit(f"No video files in {args.videos}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for video in videos:
        n = extract(video, out_dir, args.interval, args.max_frames, args.max_side,
                    args.start, args.end or None)
        total += n
        print(f"{video.name}: {n} frames")
    print(f"Wrote {total} frames to {out_dir}")
    print("Now label them with LabelImg/CVAT as class 0 cricket_bat. See README.md.")


if __name__ == "__main__":
    main()

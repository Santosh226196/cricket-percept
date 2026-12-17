#!/usr/bin/env python
"""Stitch held-out shot clips into one continuous cricket video.

Every clip in the shot dataset is one to three seconds long, which is too short
to exercise the pipeline: delivery segmentation, tracking continuity and the
analytics all need a video with several deliveries in it. This concatenates
clips from the **test** split into a single reel and writes a sidecar JSON
recording which shot occupies which frame range.

That sidecar is the point. It makes the reel the one piece of real cricket
footage in the project whose shot labels are known, so the end-to-end run can be
scored rather than merely eyeballed:

    python scripts/make_demo_reel.py --clips 12 --output data/samples/reel.mp4
    python scripts/run_pipeline.py --video data/samples/reel.mp4

The clips come from the test split only, so a shot classifier trained on this
dataset has never seen any of them.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cricketvision.config import load_config  # noqa: E402
from cricketvision.constants import PROJECT_ROOT  # noqa: E402
from cricketvision.logging_utils import get_logger, setup_logging  # noqa: E402

log = get_logger(__name__)


def _select(rows: list[dict], n_clips: int, split: str, seed: int) -> list[dict]:
    """Pick ``n_clips`` from ``split``, spreading them over the shot classes.

    A reel of ten cover drives would not tell us whether the classifier can
    separate shots, so classes are sampled round-robin rather than uniformly.
    """
    by_class: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["split"] == split:
            by_class[row["label"]].append(row)

    rng = random.Random(seed)
    for clips in by_class.values():
        rng.shuffle(clips)

    selected: list[dict] = []
    classes = sorted(by_class)
    while len(selected) < n_clips and any(by_class[c] for c in classes):
        for name in classes:
            if len(selected) >= n_clips:
                break
            if by_class[name]:
                selected.append(by_class[name].pop())
    rng.shuffle(selected)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a labelled demo reel from shot clips")
    parser.add_argument("--index", default=None, help="shot index CSV (default: from shots.yaml)")
    parser.add_argument("--clips", type=int, default=12, help="how many clips to concatenate")
    parser.add_argument("--split", default="test", help="which split to draw from")
    parser.add_argument("--output", default="data/samples/demo_reel.mp4")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_logging()

    index = Path(args.index) if args.index else None
    if index is None:
        cfg = load_config("shots")
        index = PROJECT_ROOT / str(cfg.get("dataset.index", "datasets/shots/index.csv"))
    if not index.exists():
        log.error(
            "Shot index not found at %s. Build it first:\n"
            "  python scripts/prepare_shot_dataset.py", index,
        )
        return 1

    with index.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    selected = _select(rows, args.clips, args.split, args.seed)
    if not selected:
        log.error("No clips in split %r", args.split)
        return 1

    output = Path(args.output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        # avc1, not OpenCV's default mp4v: the reel is served to a browser by
        # the dashboard, and mp4v (MPEG-4 Part 2) does not decode there.
        str(output), cv2.VideoWriter_fourcc(*"avc1"), args.fps, (args.width, args.height)
    )
    if not writer.isOpened():
        log.error("Could not open %s for writing", output)
        return 1

    segments: list[dict] = []
    frame_index = 0
    try:
        for order, row in enumerate(selected):
            capture = cv2.VideoCapture(row["path"])
            if not capture.isOpened():
                log.warning("Skipping unreadable clip %s", row["path"])
                continue
            start = frame_index
            written = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if (frame.shape[1], frame.shape[0]) != (args.width, args.height):
                    frame = cv2.resize(frame, (args.width, args.height))
                writer.write(frame)
                frame_index += 1
                written += 1
            capture.release()
            if written == 0:
                continue
            segments.append({
                "order": order,
                "source": Path(row["path"]).name,
                "shot_type": row["label"],
                "start_frame": start,
                "end_frame": frame_index - 1,
                "start_time": round(start / args.fps, 3),
                "end_time": round((frame_index - 1) / args.fps, 3),
                "n_frames": written,
            })
    finally:
        writer.release()

    if not segments:
        log.error("No clips could be read; nothing written")
        return 1

    sidecar = output.with_suffix(".labels.json")
    sidecar.write_text(
        json.dumps(
            {
                "video": output.name,
                "fps": args.fps,
                "width": args.width,
                "height": args.height,
                "total_frames": frame_index,
                "duration_s": round(frame_index / args.fps, 2),
                "split": args.split,
                "note": (
                    "Ground-truth shot labels come from the source dataset, so they "
                    "are only as good as its annotation. Frame ranges are exact."
                ),
                "segments": segments,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    counts: dict[str, int] = defaultdict(int)
    for segment in segments:
        counts[segment["shot_type"]] += 1

    print("=" * 78)
    print(f"Demo reel: {len(segments)} clips, {frame_index} frames "
          f"({frame_index / args.fps:.1f} s) from the {args.split} split")
    print("=" * 78)
    for name in sorted(counts):
        print(f"  {name:<14}{counts[name]}")
    print(f"\n  video  -> {output}")
    print(f"  labels -> {sidecar}")
    print(f"\nNext:\n  python scripts/run_pipeline.py --video {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

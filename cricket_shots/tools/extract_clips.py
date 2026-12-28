#!/usr/bin/env python3
"""Cut annotated clips and cache normalised keypoint sequences as .npy files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    from cricket_shots.src.data.labels import LabelRegistry
    from cricket_shots.src.features.keypoints import build_features
    from cricket_shots.src.pose.factory import create_pose_backend
    from cricket_shots.src.utils import config_path, read_jsonl
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from cricket_shots.src.data.labels import LabelRegistry
    from cricket_shots.src.features.keypoints import build_features
    from cricket_shots.src.pose.factory import create_pose_backend
    from cricket_shots.src.utils import config_path, read_jsonl


def main(argv: list[str] | None = None) -> int:
    """Extract pose features for every labelled annotation row."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, help="JSONL from tools/annotate.py")
    parser.add_argument("--features-dir", default="data/features")
    parser.add_argument("--labels", default=str(config_path("labels.yaml")))
    parser.add_argument("--pose", default="auto")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--max-frames", type=int, default=120)
    args = parser.parse_args(argv)

    import cv2

    registry = LabelRegistry.from_yaml(args.labels)
    pose = create_pose_backend(args.pose)
    root = Path(args.features_dir)
    written = 0
    for row in read_jsonl(args.annotations):
        label_name = row.get("label") or row.get("shot") or ""
        info = registry.resolve(str(label_name))
        if info is None:
            print(f"Skipping unknown label {label_name!r}")
            continue
        cap = cv2.VideoCapture(str(row["video"]))
        if not cap.isOpened():
            continue
        start = int(row.get("start_frame", float(row.get("start_s", 0)) * args.fps))
        end = int(row.get("end_frame", float(row.get("end_s", 0)) * args.fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start))
        poses = []
        for index in range(start, end + 1):
            ok, frame = cap.read()
            if not ok:
                break
            inferred = pose.infer(frame)
            if inferred is not None:
                inferred.frame_index = index
                poses.append(inferred)
        cap.release()
        if len(poses) < 2:
            continue
        features = build_features(poses, row.get("handedness", "right"), row.get("foot", "unknown"), None, args.fps)
        matrix = features.to_matrix(args.max_frames)
        out_dir = root / info.id
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{Path(row['video']).stem}_{start}_{end}"
        np.save(out_dir / f"{stem}.npy", matrix)
        (out_dir / f"{stem}.json").write_text(json.dumps({
            "group": row.get("group") or row.get("batter_id") or Path(row["video"]).stem,
            "video": row["video"], "start_s": row.get("start_s", start / args.fps),
            "end_s": row.get("end_s", end / args.fps),
            "handedness": row.get("handedness", "right"),
        }), encoding="utf-8")
        written += 1
    pose.close()
    print(f"Wrote {written} feature clips to {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

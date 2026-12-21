#!/usr/bin/env python3
"""Validate YOLO labels and split images/labels into train and val."""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_label(path: Path):
    """Return list of (class_id, xc, yc, w, h); raise ValueError on bad lines."""
    boxes = []
    if not path.exists():
        return boxes
    for lineno, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path.name}:{lineno}: expected 5 numbers, got {len(parts)}")
        try:
            cls = int(float(parts[0]))
            xc, yc, w, h = [float(v) for v in parts[1:]]
        except ValueError:
            raise ValueError(f"{path.name}:{lineno}: not a number")
        if cls != 0:
            raise ValueError(f"{path.name}:{lineno}: class {cls} is not 0 (cricket_bat)")
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            raise ValueError(f"{path.name}:{lineno}: box out of range (use YOLO 0-1 coords)")
        if w < 0.002 or h < 0.002:
            raise ValueError(f"{path.name}:{lineno}: box is too small to be a bat")
        boxes.append((cls, xc, yc, w, h))
    return boxes


def main():
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(root), help="Dataset root folder.")
    ap.add_argument("--val", type=float, default=0.2, help="Validation share (0-1).")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--min-val", type=int, default=1)
    args = ap.parse_args()
    root = Path(args.root)
    img_all, lbl_all = root / "images" / "all", root / "labels" / "all"
    images = sorted(p for p in img_all.iterdir() if p.suffix.lower() in IMAGE_EXT) if img_all.exists() else []
    if not images:
        raise SystemExit(f"No images in {img_all}. Run extract_frames.py first.")

    positives, negatives, total_boxes = [], [], 0
    errors = []
    for img in images:
        label = lbl_all / f"{img.stem}.txt"
        try:
            boxes = read_label(label)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if boxes:
            positives.append(img)
            total_boxes += len(boxes)
        else:
            negatives.append(img)
    if errors:
        print("Fix these label errors first:")
        for error in errors:
            print("  " + error)
        raise SystemExit(1)
    if not positives:
        raise SystemExit("No labeled bats found. Put YOLO .txt labels in labels/all first.")
    print(f"Found {len(images)} images: {len(positives)} with bat, "
          f"{len(negatives)} negative, {total_boxes} bat boxes.")
    if len(positives) < 50:
        print(f"WARNING: only {len(positives)} positive images. 150-500 is recommended.")
    if not negatives:
        print("WARNING: no negative images. Add 20-30% frames without a bat.")

    rng = random.Random(args.seed)
    rng.shuffle(images)
    n_val = max(args.min_val, int(round(len(images) * args.val)))
    n_val = min(n_val, max(1, len(images) - 2))
    val = set(images[:n_val])
    # Keep at least one negative in val when negatives exist.
    if negatives and not any(p in val for p in negatives) and len(val) > 1:
        swap_out = next((p for p in val if p in positives), None)
        if swap_out is not None:
            val.discard(swap_out)
            val.add(negatives[0])

    for split in ("train", "val"):
        for sub in (root / "images" / split, root / "labels" / split):
            if sub.exists():
                shutil.rmtree(sub)
            sub.mkdir(parents=True)
    counts = {"train": [0, 0], "val": [0, 0]}
    for img in images:
        split = "val" if img in val else "train"
        label = lbl_all / f"{img.stem}.txt"
        shutil.copy2(img, root / "images" / split / img.name)
        dst_label = root / "labels" / split / f"{img.stem}.txt"
        if label.exists():
            shutil.copy2(label, dst_label)
        else:
            dst_label.write_text("")
        has_bat = label.exists() and label.stat().st_size > 0
        counts[split][0 if has_bat else 1] += 1
    for split in ("train", "val"):
        pos, neg = counts[split]
        print(f"{split}: {pos + neg} images ({pos} with bat, {neg} negative)")
    print("Ready: cricket_bat.yaml -> train_bat.py")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Propose bat boxes with YOLO-World + pose wrists for faster labeling.

Writes proposals to labels/proposed and annotated previews to previews. These
are NOT verified labels: review every image in LabelImg, then copy the corrected
files to labels/all and run prepare_dataset.py.

The model sees a crop around each person (upscaled), because a far bat is too
small in a whole frame. A proposal is kept only when it is elongated and close
to a wrist keypoint (or overlaps a keypoint-free person box at higher conf).
"""
from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

import cv2

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def nearest_box_distance(box, points):
    if not points:
        return None
    x1, y1, x2, y2 = box
    best = None
    for px, py in points:
        dx = max(x1 - px, 0.0, px - x2)
        dy = max(y1 - py, 0.0, py - y2)
        d = math.hypot(dx, dy)
        best = d if best is None else min(best, d)
    return best


def propose_for_image(img, pose_model, world_model, conf, wrist_max, imgsz):
    h, w = img.shape[:2]
    pose = pose_model.predict(img, conf=0.15, imgsz=960, verbose=False)[0]
    pboxes = pose.boxes.xyxy.tolist() if pose.boxes is not None else []
    kps_all = (pose.keypoints.data.tolist()
               if getattr(pose, "keypoints", None) is not None and pose.keypoints.data is not None
               else [])
    accepted = []
    for pi, pb in enumerate(pboxes):
        x1, y1, x2, y2 = [float(v) for v in pb]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        if bh < 30:
            continue
        cx0 = int(max(0, x1 - 1.1 * bw))
        cy0 = int(max(0, y1 - 0.55 * bh))
        cx1 = int(min(w, x2 + 1.1 * bw))
        cy1 = int(min(h, y2 + 0.25 * bh))
        if cx1 - cx0 < 24 or cy1 - cy0 < 24:
            continue
        crop = img[cy0:cy1, cx0:cx1]
        res = world_model.predict(crop, conf=conf, imgsz=imgsz, iou=0.5, verbose=False)[0]
        rb = res.boxes
        if rb is None or len(rb) == 0:
            continue
        wrists = [(float(k[0]), float(k[1])) for k in (kps_all[pi][9:11] if pi < len(kps_all) else [])
                  if len(k) >= 3 and float(k[2]) >= 0.25]
        best = None
        for xy, score in zip(rb.xyxy.tolist(), rb.conf.tolist()):
            bx = [xy[0] + cx0, xy[1] + cy0, xy[2] + cx0, xy[3] + cy0]
            bwi, bhi = bx[2] - bx[0], bx[3] - bx[1]
            if max(bwi, bhi) < 14 or min(bwi, bhi) < 4:
                continue
            if max(bwi, bhi) / max(1.0, min(bwi, bhi)) < 1.5:
                continue
            if wrists:
                dist = nearest_box_distance(bx, wrists)
                if dist is None or dist > max(8.0, wrist_max * bh):
                    continue
            else:
                # No wrist keypoints: only accept a confident box that sits
                # mostly inside the person's expanded body area.
                if float(score) < 0.12:
                    continue
                box_area = max(1.0, bwi * bhi)
                ix1, iy1 = max(bx[0], x1), max(bx[1], y1)
                ix2, iy2 = min(bx[2], x2), min(bx[3], y2)
                inside = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1) / box_area
                if inside < 0.25:
                    continue
            if best is None or float(score) > best[1]:
                best = (bx, float(score), pi)
        if best is not None:
            accepted.append(best)
    # One bat per person, remove near-duplicate boxes from overlapping crops.
    accepted.sort(key=lambda item: -item[1])
    kept = []
    for bx, score, pi in accepted:
        if any(item[2] == pi for item in kept):
            continue
        if any(_iou(bx, item[0]) > 0.4 for item in kept):
            continue
        kept.append((bx, score, pi))
    return kept, pboxes


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def main():
    root = Path(__file__).resolve().parent
    service = root.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", default=str(root / "images" / "all"))
    ap.add_argument("--out-labels", default=str(root / "labels" / "proposed"))
    ap.add_argument("--out-preview", default=str(root / "previews"))
    ap.add_argument("--world-weights", default=str(service / "models" / "yolov8s-worldv2.pt"))
    ap.add_argument("--pose-weights", default=str(service / "models" / "yolo11n-pose.pt"))
    ap.add_argument("--conf", type=float, default=0.04)
    ap.add_argument("--wrist-max", type=float, default=0.22,
                    help="Max wrist-to-bat distance as a share of person height.")
    ap.add_argument("--imgsz", type=int, default=960)
    args = ap.parse_args()

    world_path = Path(args.world_weights)
    if not world_path.exists():
        raise SystemExit(
            f"World weights missing: {world_path}\n"
            "Download: python -c \"from ultralytics import YOLO; YOLO('yolov8s-worldv2.pt')\"")
    from ultralytics import YOLO
    world = YOLO(str(world_path))
    world.set_classes(["cricket bat", "baseball bat"])
    pose = YOLO(args.pose_weights)
    images = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not images:
        raise SystemExit(f"No images in {args.images}")
    out_labels, out_preview = Path(args.out_labels), Path(args.out_preview)
    out_labels.mkdir(parents=True, exist_ok=True)
    out_preview.mkdir(parents=True, exist_ok=True)

    positives = total_boxes = 0
    for index, path in enumerate(images, 1):
        img = cv2.imread(str(path))
        if img is None:
            continue
        h, w = img.shape[:2]
        kept, pboxes = propose_for_image(img, pose, world, args.conf, args.wrist_max, args.imgsz)
        lines = []
        canvas = img.copy()
        for bx, score, _pi in kept:
            x1, y1 = max(0.0, bx[0]), max(0.0, bx[1])
            x2, y2 = min(float(w), bx[2]), min(float(h), bx[3])
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            lines.append(f"0 {((x1 + x2) / 2) / w:.6f} {((y1 + y2) / 2) / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (60, 255, 60), 2)
            cv2.putText(canvas, f"proposal {score:.2f}", (int(x1), max(12, int(y1) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 255, 60), 1)
        for pb in pboxes:
            cv2.rectangle(canvas, (int(pb[0]), int(pb[1])), (int(pb[2]), int(pb[3])), (255, 140, 40), 1)
        (out_labels / f"{path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        scale = min(1.0, 1000.0 / max(h, w))
        if scale < 1.0:
            canvas = cv2.resize(canvas, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_preview / f"{path.stem}.jpg"), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if lines:
            positives += 1
            total_boxes += len(lines)
        if index % 20 == 0 or index == len(images):
            print(f"{index}/{len(images)} images, {positives} with proposal, {total_boxes} boxes")
    print("\nProposals are NOT verified labels.")
    print(f"  labels:  {out_labels}")
    print(f"  preview: {out_preview}")
    print("Next: review in LabelImg, fix boxes, then copy corrected .txt files")
    print("to labels/all (or copy all proposals first, then fix) and run prepare_dataset.py.")


if __name__ == "__main__":
    main()

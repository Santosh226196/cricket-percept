# Cricket bat dataset and labeling guide

This folder prepares a small, high-quality dataset for the fine-tuned bat
detector (`service/models/cricket-bat-yolov8.pt`). One class only:

- `0`: `cricket_bat` — a bat held by a player (including a tennis-racket bat if
  your clips use one).

Stumps, ball, pads, gloves, arms, shadows and stumps are **not** labeled.

## 1. Extract candidate frames (already done for the test clips)

```bash
cd service
.venv/bin/python dataset/extract_frames.py \
  --videos /Users/mac/Desktop/test-video \
  --interval 0.5 --max-frames 24 --max-side 1600
```

Frames land in `service/dataset/images/all/` with names like
`IMG_3339_000.50s.jpg`. One frame per 0.5 s is enough; do not label near
duplicate frames.

## 2. Label frames

Use LabelImg (best for YOLO TXT), CVAT, or Roboflow. Export **YOLO TXT** with
one `.txt` file per image in `service/dataset/labels/all/` (same base name).

Rules:

1. Draw one tight box around the **whole bat**: handle, tape and blade.
2. Zoom in on the far batsman. Label the small far bat too; it is the target.
3. Label each bat once per image. Do not add a second box for a shadow.
4. Do not label bats that are only a tiny blur (< 8 px in the saved image) or
   hidden behind a body. A bat seen through a net or blurred by motion is OK if
   you can point to its handle and blade.
5. Do not label bowler arms, stumps, pads, cones, chairs, signs or background
   wood. These are false positives we want the model to reject.
6. Keep **20–30% negative images** (no bat) in the set. Frames where the bowler
   has a raised arm and frames with stumps are the most useful negatives.
7. Label **150–500 images** total, from different videos and angles. 200–300 is
   a good target for a first model. Check every image at least once.

LabelImg shortcut notes: `W` = create box, `D` = next image, `A` = previous,
`Ctrl+S` = save, `Ctrl+R` = change save dir to `service/dataset/labels/all`.
Pick "YOLO" format in the left panel.

## 2a. Optional auto proposals (already run)

`prelabel.py` uses YOLO-World (`service/models/yolov8s-worldv2.pt`) plus pose
wrists to propose boxes. Its output is **not** verified ground truth:

- `labels/proposed/*.txt` — 199 files; 117 images have a proposed box, 82 are
  empty (some empty images have a bat that the model missed, and some
  proposals may be wrong, e.g. stumps).
- `previews/*.jpg` — annotated images (green = proposal, blue = person).
- `previews/_sheet_pos_a.jpg`, `_sheet_pos_b.jpg`, `_sheet_neg.jpg` — quick
  overview sheets.

To use the proposals as a starting point:

```bash
cd service/dataset
mkdir -p labels/all && cp labels/proposed/*.txt labels/all/
```

Then open `images/all` in LabelImg with save dir `labels/all`. Check every
image: move or resize wrong boxes, delete false boxes (stumps, legs, arms),
and add boxes where the proposal is missing. Do not train without this review.

To regenerate proposals:

```bash
cd service/dataset
../.venv/bin/python prelabel.py
```

This helper needs the `clip` package (Ultralytics installs it automatically on
first use) and `service/models/yolov8s-worldv2.pt`. If it is missing, download
it with:

```bash
cd service/dataset
../.venv/bin/python -c "from ultralytics import YOLO; YOLO('yolov8s-worldv2.pt')"
mv yolov8s-worldv2.pt ../models/
```

## 3. Prepare the split

```bash
cd service/dataset
../.venv/bin/python prepare_dataset.py --val 0.2 --seed 7
```

This checks every label (class 0, 5 numbers, coordinates in 0–1), copies the
images and labels, and makes `images/train`, `images/val`, `labels/train`,
`labels/val`. It prints counts of positive images, negative images and boxes.
Fix any error it reports before training.

## 4. Train

```bash
cd service/dataset
../.venv/bin/python train_bat.py --model yolo11n.pt --epochs 100 \
  --imgsz 1280 --batch 8 --device mps --install
```

- `--device mps` uses Apple Silicon GPU; use `cpu` on other Macs (slower),
  `cuda:0` on NVIDIA.
- The first run downloads `yolo11n.pt` if it is not in the Ultralytics cache.
- `--install` copies the best weights to `service/models/cricket-bat-yolov8.pt`.
  The overlay finds that file automatically, or set `BAT_MODEL=/path/to/best.pt`.
- Training images are 1280–1600 px long side; bat targets are small. Keep
  `--imgsz 1280` or higher. Do not train at 640.

## 5. Evaluate

```bash
cd service/dataset
../.venv/bin/python eval_bat.py --weights ../models/cricket-bat-yolov8.pt \
  --data cricket_bat.yaml --imgsz 1280
```

This prints validation precision, recall, mAP50 and mAP50-95. Add
`--videos /Users/mac/Desktop/test-video` to count frames with a bat detected on
the real clips (striker-end crop, `conf 0.25`).

Target: mAP50 ≥ 0.85 on the val split, and the far batsman's bat found in most
frames where it is visible. Watch for false bats on the bowler (raised arm) and
stumps.

## 6. Runtime checks

When the model is installed:

- `vision.info()["batModel"]["available"]` is `true`.
- `VISION_BAT_CONF` (default 0.25), `VISION_BAT_IMGSZ` (960),
  `VISION_BAT_IOU` (0.5) tune detection.
- `VISION_HOLD_CONF` (0.55) and `VISION_HOLD_FRAMES` (5) control the
  bat-holding lock: the Batsman is the tracked person who holds a detected bat
  for 5 frames in a row (or every frame of a shorter clip).
- Turn on the Debug layer in the overlay to see each candidate's track id,
  holding score, hold run and reason.

## Layout

```
dataset/
  README.md              this guide
  cricket_bat.yaml       dataset YAML (single class)
  extract_frames.py      extract frames from video files
  prepare_dataset.py     validate labels and make train/val split
  train_bat.py           train YOLO and optionally install weights
  eval_bat.py            validation metrics + optional video scan
  images/all/            extracted frames (your local data)
  labels/all/            your YOLO labels
  images/train|val/      made by prepare_dataset.py
  labels/train|val/      made by prepare_dataset.py
```

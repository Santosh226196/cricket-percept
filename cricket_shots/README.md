# cricket_shots

Cricket batting shot detection and classification from video. The pipeline is
offline-first, works on broadcast/nets/phone footage, and starts with an
interpretable rule-based baseline so it produces useful output before any
labelled training data exists.

## Scope and assumptions

- Single camera input. Broadcast, nets and phone footage are supported in
  principle; camera angle is inferred heuristically and can be overridden.
- CPU-first. PyTorch uses CUDA automatically when available.
- No labelled dataset is required for the baseline. Training and active
  learning tools are included for when labels become available.
- Handedness is canonicalised: left-handed batters are mirrored to a
  right-handed frame and the original handedness is stored as a feature.
- All confidences from the rule-based stage are **heuristic scores**, not
  calibrated probabilities.

## Quick start

From the repository root:

```bash
# 1. Install optional dependencies (Ultralytics/MediaPipe/Torch/etc.)
make -C cricket_shots install

# 2. See every label merge and near-synonym decision
make -C cricket_shots labels

# 3. End-to-end synthetic smoke test (no video or model download)
make -C cricket_shots smoke

# 4. Detect shots in one video
python3 cricket_shots/detect.py --video clip.mp4 --out out/clip --save-video --save-json

# 5. Realtime webcam (sliding window; q to quit)
python3 cricket_shots/detect.py --webcam 0 --realtime
```

If you already have a pose model, choose the backend explicitly:

```bash
python3 cricket_shots/detect.py --video clip.mp4 --pose yolo --model yolo11n-pose.pt
```

## Runnable stages

1. **Pose extraction** — `src/pose/` has a `PoseBackend` interface with
   MediaPipe and Ultralytics YOLO-pose implementations. `auto` picks the first
   installed backend.
2. **Batter detection** — `src/detect/person.py` scores person boxes by bat
   visibility, crease-band proximity and swing activity. A pose-based bat
   detector is used when no bat class is available from the object detector.
3. **Segmentation** — `src/segment/shot.py` detects backlift-to-follow-through
   windows from wrist/bat energy peaks and reports start/end timestamps.
4. **Rule baseline** — `src/models/rule_based.py` classifies families and fine
   shots from stride, bat path, rotation and energy. Low-confidence results
   report the family plus a ranked list.
5. **Learned classifier** — `src/models/temporal.py` is a lightweight
   BiLSTM + attention model with separate family and specific-shot heads.
6. **Realtime** — `src/infer/realtime.py` runs a sliding-window version of the
   same features and rules.

## Taxonomy

`configs/labels.yaml` contains **74 canonical classes** covering all **80**
original taxonomy entries. Exact duplicates and near-synonyms are recorded, not
silently dropped:

```bash
python3 cricket_shots/tools/report_label_merges.py
python3 cricket_shots/tools/report_label_merges.py --check "Reverse Sweep" "Dilscoop"
```

Exact merges: Forward Defence (#8/#71), Back-Foot Defence (#15/#72), Lofted
Cover Drive (#10/#47), Slog Sweep (#41/#51). Near-synonyms are individually
flagged with a `merge` or `keep` decision in the YAML and printed by the tool.

## Output

`detect.py` writes:

- `out/<clip>/shots.jsonl` — one row per shot:
  `video, shot_id, start_s, end_s, family, shot, confidence, handedness, foot, top3`
- `out/<clip>/shots.csv` — flattened version for spreadsheets
- `out/<clip>/annotated.mp4` — batter box, pose, inferred bat and shot label

Example row:

```json
{"video":"clip.mp4","shot_id":"cover_drive","start_s":1.2,"end_s":2.1,
 "family":"FRONT-FOOT","shot":"Cover Drive","confidence":0.72,
 "handedness":"right","foot":"front"}
```

## Labelling and training

```bash
# Mark start/end frames in OpenCV: s=start, e=end, up/down=label, enter=save, q=quit
python3 cricket_shots/tools/annotate.py --video clip.mp4 --out labels.jsonl

# Cache pose features for the labelled windows
python3 cricket_shots/tools/extract_clips.py --annotations labels.jsonl --features-dir cricket_shots/data/features

# Train from folder-per-class .npy features (grouped by video/batter)
python3 cricket_shots/train.py --config cricket_shots/configs/train.yaml
```

`train.py --smoke` trains and evaluates on tiny synthetic data. Metrics printed
by the tool are produced by actually running evaluation; this project does not
ship claimed accuracy numbers.

Config files:

- `configs/labels.yaml` — canonical classes, aliases, merge report
- `configs/train.yaml` — model, augmentations, loss, grouped splits, outputs
- `configs/infer.yaml` — detection weights, segmentation, classifier mode

## Supported data import

`FolderPerClassDataset` loads `data/features/<canonical-or-alias>/*.npy`
with optional `.json` sidecars containing `group`, `video`, `start_s` and
`end_s`. This covers generic folder-per-class exports such as CricShot10-style
datasets after keypoint extraction.

Weak-label bootstrap: run detection on unlabelled video, keep clips where the
top confidence is below `classify.reject_threshold`, and send those rows to
`tools/annotate.py` for review.

## Augmentation and imbalance

- Horizontal flip is applied only when handedness is canonicalised.
- Keypoint jitter, time warp, random temporal crop, small rotations and scale
  changes are in `src/data/augmentation.py`.
- Training uses inverse-frequency class weights, focal loss and an optional
  balanced sampler. Rare classes fall back to family-level predictions when
  fine-level confidence is low.

## Evaluation

Reports include per-class precision/recall/F1, macro-F1, top-1/top-3 accuracy,
family accuracy, a confusion-matrix PNG and temporal IoU for segmentation.
Look-alike pairs explicitly reported: Pull vs Hook, Cover Drive vs Square
Drive, Flick vs Leg Glance and Block vs Defence.

## Honest limitations

A single 2D camera cannot reliably separate some fine labels:

- Flick vs Leg Glance
- Block vs Dead-Bat Defence vs Soft-Hands Defence
- Check Drive vs Check Shot
- Cover Drive vs Off Drive from some side-on angles

In these cases the system reports the family-level label plus a ranked list
instead of forcing a wrong specific shot. Broadcast camera motion, partial
occlusion and low frame rates reduce batter-selection quality. The rule-based
confidence is not calibrated; treat it as a ranking signal only. Learned model
metrics must come from your own labelled evaluation.

## Existing app integration

The running React/FastAPI app keeps its own models and endpoints. This scaffold
does not replace them. The following small changes were made alongside it:

- `service/players.py` now falls back to the bundled `yolo11n-pose.pt` weights
  as a person detector when `yolo11n.pt` is absent, and reports a selection
  confidence/margin so a bowler/fielder pick is visible instead of silent.
- `service/clip.py` converts batter-hint boxes from source to working pixels
  before using them as ball corridors, and only uses an early hint when the
  camera end is known.
- `service/metrics.py` adds a coarse `shotTypeLabel` to the live 2-D estimate.
- `web/src/lib/shotFusion.js` exposes `measuredShotType`: a finer, explicitly
  heuristic shot name from measured ball flight. It sits beside the ten-class
  model result; it is not presented as a trained model output.

## Tests

```bash
make -C cricket_shots test
```

Tests cover label resolution (all 80 source names), merge reporting, angles,
normalisation/mirroring, smoothing, segmentation, rule-based classification,
synthetic inference and a synthetic train/evaluate loop.

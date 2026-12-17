# 🏏 CricketVision AI

> **Ported into `cricket-percept` (isolated copy).** This directory is a full source/config/docs/tests/frontend port of the original `Cricket-Vision-AI` project so the complete platform remains available locally without overwriting the main React/Python app. Generated artifacts (`node_modules/`, `.next/`, `outputs/`, `*.pt`, databases), local `.env` files and virtualenvs are intentionally not copied.

### Run locally (from this port directory)

```bash
cd ports/Cricket-Vision-AI
python3.12 -m venv .venv                 # project pins Python 3.12
source .venv/bin/activate
pip install -r requirements.local.txt     # macOS-compatible numpy pin; requirements.txt preserves the original pins
pip install -e .

# pipeline CLI
cricketvision --help

# REST API + worker + dashboard are documented below; see docker-compose.yml
```

If Python 3.12 is unavailable, the full source still runs under a compatible environment with the pinned dependencies from `requirements.txt`. The main `cricket-percept` service already exposes the integrated `/predict-shot` bridge and browser UI.

**End-to-end computer vision, deep learning and analytics platform for cricket video.**

CricketVision AI turns an ordinary cricket video into a structured, queryable dataset:
it detects and tracks the players and the ball, reconstructs the ball's flight path,
reads batting pose, classifies shots, infers cricket events, and rolls all of it up
into per-delivery analytics behind a REST API and a web dashboard.

```
Cricket video → detection → tracking → ball trajectory → pose → shot classification
              → event detection → delivery table → analytics → dashboard
```

![The pipeline running on broadcast footage](docs/assets/demo.gif)

*Six seconds of `outputs/demo_reel/demo_reel_analysed.mp4`: boxes and roles from
the trained detector, the ball's trail with reconstructed points hollow, pose
skeletons on the batsman, and events as they fire. Regenerate every figure in
this README with `python scripts/build_docs_assets.py`.*

---

## Contents

- [What it does](#what-it-does)
- [Results](#results)
- [The design principle](#the-design-principle)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Datasets](#datasets)
- [Training](#training)
- [Evaluation](#evaluation)
- [Running the pipeline](#running-the-pipeline)
- [Camera calibration](#camera-calibration)
- [API](#api)
- [Dashboard](#dashboard)
- [Docker](#docker)
- [Project layout](#project-layout)
- [Testing](#testing)
- [Limitations](#limitations)
- [Ethics and privacy](#ethics-and-privacy)
- [Roadmap](#roadmap)
- [License](#license)

---

## What it does

| Stage | What it produces |
| --- | --- |
| **Detection** | Ball, batsman, bowler, fielder, wicket, wicket-keeper, umpire (YOLO) |
| **Tracking** | Persistent IDs across frames (ByteTrack / BoT-SORT), then geometric role assignment |
| **Ball tracking** | Its own detection pass, then trajectory reconstruction with Kalman filtering, gap interpolation and bounce detection |
| **Speed** | Release / mean / max speed — px/s uncalibrated, km/h with a pitch homography |
| **Pose** | COCO-17 keypoints, joint angles, batting technique features |
| **Shot classification** | 10 cricket shots from a video action-recognition model (R(2+1)D-18) — **89.2%** on its own test split, **58.3%** end to end on unsegmented footage |
| **Events** | `delivery_start`, `ball_bounce`, `bat_contact`, `shot`, `fielding_event`, `boundary` — each with a confidence |
| **Analytics** | Shot distribution and effectiveness, pitch map, movement, heat map, statistical tests, outcome model |
| **Delivery table** | One row per delivery: the structured dataset everything else is computed from |

---

## Results

Measured, not estimated. Every number here has a `docs/experiments.md` section
saying how it was produced and what it excludes.

### The models

| | Metric | Result |
| --- | --- | --- |
| **Detector** (E4, YOLO11m at 832 px, 7 classes) | test mAP50 / mAP50-95 | **0.923 / 0.701** |
| | test ball mAP50 / mAP50-95 | 0.861 / 0.492 |
| **Shot classifier** (R(2+1)D-18, 10 classes) | test accuracy / macro-F1 | **0.892 / 0.891** |

### The system

On `data/samples/demo_reel.mp4` — 30 s of real broadcast cricket stitched from
12 held-out clips with ground-truth shot labels, 15 scenes, nothing in it seen
during training:

| | |
| --- | --- |
| Ball detections found → used | 538 → 294 |
| Ball trajectories reconstructed | **15**, at **84.6%** observed rather than interpolated |
| Bounces detected | 8 |
| **Deliveries inferred** | **14** for 12 real ones — **12/12 found**, none spanning a scene cut |
| Bat contacts detected | **9**, every one inside a labelled shot, covering 7 of the 12 |
| Events inferred | 34 |
| Tracks (after the minimum-length filter) | 67 from 98 raw, no track crossing a scene cut |
| Shot windows | 19 — 8 centred on a detected contact, 11 swept |
| **Shot accuracy over all labelled shots** | **58.3%** (7/12) |
| Shot accuracy over proposed windows | 58.8% (10/17) |
| False positive shots · missed shots | 0 · 0 |
| Runtime, every stage enabled | 32.4 s for 30.5 s of video — **0.94x realtime** |

**Read the 58.3% rather than the 89.2%.** The classifier's own test split gives
it one pre-trimmed clip per shot; the pipeline has to find the window itself
from automatic segmentation. The difference between the two numbers is the cost of
automatic temporal segmentation, and it is what the system actually does.

**And read it as 7 shots out of 12, not as a percentage.** The 95% interval on
7/12 runs from 32% to 81%. This number was 8/12 across three earlier
configurations and moved by one shot when the tracker thresholds were corrected;
a 12-shot reel cannot resolve differences of that size, which is itself a result
and is worked through in
[`docs/experiments.md`](docs/experiments.md).

### The figures behind those numbers

![Detections on held-out frames](docs/assets/detections.jpg)

*Four test-split frames the detector never saw during training. Note the ball
detections at 0.45, 0.48 and 0.79 — six pixels across, and the class every
downstream stage depends on. Three of the four frames have one; the fourth is
what a missed ball looks like.*

| Detector, test split | Shot classifier, test split |
| --- | --- |
| ![Detector confusion matrix](docs/assets/detector_confusion.png) | ![Shot classifier confusion matrix](docs/assets/shots_confusion.png) |
| Seven classes. The ball's errors are almost all *background* — missed, not confused with something else. | Ten shots. The confusions are geometrically adjacent pairs: hook→pull, square cut→cover. |

| Detector training | Shot classifier training |
| --- | --- |
| ![Detector training curves](docs/assets/detector_training.png) | ![Shot classifier training curves](docs/assets/shots_training.png) |

| Ball trajectories on the reel | Shot distribution |
| --- | --- |
| ![Reconstructed ball trajectories](docs/assets/ball_trajectories.png) | ![Shot distribution](docs/assets/shot_distribution.png) |

The dataset's own two figures — class balance and object sizes — are in
[`docs/experiments.md`](docs/experiments.md), where the 6.2 px median ball box
that governs everything downstream is explained.

### What is measured and what is not

Validated: the detector and shot classifier against held-out splits; the pitch
homography against a held-out pitch marking (**−0.2%**); the end-to-end shot
accuracy against hand labels.

Also validated, without any new labelling: **delivery segmentation**. Each clip
in the reel is one delivery, so its frame ranges are delivery boundaries — the
event chain finds all 12 of them, and none of its 14 proposed windows spans a
scene cut. That result is unchanged by the ByteTrack rewiring that moved the
tracking and shot numbers — the ball's trajectory pass never went through the
player tracker.

Not validated: speed in km/h (needs a speed-gun reference — and on the one
calibrated clip here the ground-plane projection was implausible enough that
the system refuses to publish a km/h figure at all), the technique score (needs
expert assessment), and bounce *frames* (the reel says which clip a frame
belongs to, not when the ball pitched).

---

## The design principle

Most of the engineering in this project is not about squeezing out accuracy. It is
about **never presenting an inference as a measurement**. Three rules run through
every layer, from the dataclasses to the dashboard:

**1. Runs are never inferred from video.**
The system does not read scoreboards, and guessing runs from ball trajectory would
produce a plausible-looking scorecard that is fiction. So `Delivery.runs` is
nullable, run-dependent metrics (strike rate, shot effectiveness, economy) are
`None` until a human supplies runs through `PATCH /api/videos/{id}/deliveries/{n}`,
and every such metric reports the coverage it was computed from. The dashboard
renders those as `—` with an explanation, never as `0`.

**2. A pixel is not a metre.**
Without a camera calibration, a speed is an image-plane estimate: the same pixel
displacement means a different real distance depending on the object's depth. Every
physical quantity is wrapped in an `Estimate` that carries its unit and a
`calibrated` flag, so a number cannot reach the UI without the information needed to
caveat it. Line and length classification simply does not appear without a
homography, because "good length" is a distance in metres.

**3. A reconstruction is not an observation.**
When the ball disappears behind the batsman, its path is interpolated — and each
such point is flagged `interpolated`, drawn hollow in the overlay, and counted in a
`detection_rate` that is displayed as prominently as the trajectory itself. A path
that is 40% invented looks exactly as smooth as one fully observed; only the metric
distinguishes them.

The same instinct covers the rest: the technique score announces itself as an
unvalidated prototype, events carry per-event confidence, a missing shot classifier
skips the stage rather than emitting guessed labels, and every analysis records which
models actually produced it.

---

## Architecture

```
                          USER
                            │
                            ▼
                   Next.js dashboard
                            │  /api  (same-origin rewrite)
                            ▼
                        FastAPI
             ┌──────────────┼──────────────┐
             ▼              ▼              ▼
       Job queue      Analytics       PostgreSQL
    (thread or Celery)   engine        / SQLite
             │
             ▼
     CricketPipeline  ── two passes over the video ──
             │
      ┌──────┼──────┬─────────┬──────────┐
      ▼      ▼      ▼         ▼          ▼
    YOLO  ByteTrack Ball    YOLO-Pose  Shot
   detect   track  Kalman   keypoints  classifier
      │      │      │         │          │
      └──────┴──────┴────┬────┴──────────┘
                         ▼
                  Event detection
                         ▼
                   Delivery table
                         ▼
              Analytics + charts + CSV
```

**Two passes, deliberately.** Pass one detects and tracks frame by frame and decides
nothing that needs global context. Between the passes, the stages that genuinely
require the whole video run once — role assignment (who is the batsman is a property
of the delivery, not of frame 37), trajectory reconstruction, event inference. Pass
two re-decodes and draws overlays, now able to render what was only knowable after
seeing the whole clip. A single-pass design would draw "person #4" and then discover
on the last frame that #4 was the batsman all along.

---

## Installation

**Python 3.12 is required**, not merely supported. `requirements.txt` pins all
44 dependencies to the exact versions every number in this README was measured
with, and one of them (`scipy==1.18.1`) declares `Requires-Python >=3.12`. On
3.11 the install fails outright at that line.

**Target hardware:** NVIDIA RTX 3080 Ti (12 GB), Ryzen 7 7700, 16 GB DDR5.
Anything with ≥8 GB VRAM will train comfortably; the pipeline runs on CPU too, about
an order of magnitude slower.

```bash
git clone <your-fork> cricketvision-ai
cd cricketvision-ai

python3.12 -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux:    source .venv/bin/activate

# PyTorch is pinned and comes from the CUDA index, so you get the GPU wheels and
# the same version the results were measured with rather than whatever is newest.
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .

cp .env.example .env        # edit if you want Postgres instead of SQLite
```

Verify the environment:

```bash
cricketvision verify             # GPU, CUDA and package versions
python scripts/check_pins.py     # fails if any installed version has drifted
```

Expected:

```
True
NVIDIA GeForce RTX 3080 Ti

44 pinned requirements + 2 installed from the CUDA index
Every pin matches what is installed.
```

`make env` does all of the above in one step on a machine with `make`.

### Frontend

```bash
cd frontend
npm install
npm run dev            # http://localhost:3000
```

---

## Quick start

**It works before you have trained anything.** With no custom weights, the detector
falls back to pretrained COCO weights remapped into the cricket ontology, roles are
assigned geometrically, and every other stage runs normally. Ball detection will be
poor — a cricket ball is far smaller and faster than anything COCO was trained on —
but the whole pipeline is demonstrable from a fresh clone.

```bash
# Terminal 1 — API
cricketvision api --reload

# Terminal 2 — dashboard
cd frontend && npm run dev
```

Open <http://localhost:3000>, drop in a cricket video, and analysis starts
automatically. Or from the command line:

```bash
cricketvision pipeline --video match.mp4 --max-frames 900
```

`cricketvision info` prints which models are present and what this install can do.

---

## Datasets

Three public datasets, unified behind one ontology.

| Purpose | Source | Size | Classes |
| --- | --- | --- | --- |
| Detection (primary) | [FAST NUCES Cricket Player Detection](https://universe.roboflow.com/fast-nuces-secgb/cricket-player-detection-j9qnk) | ~3,113 images | ball, batsman, bowler, scorecard |
| Detection (secondary) | [Cricket object detection](https://universe.roboflow.com/mai-ldivt/cricket-r97s2) | ~297 images | + fielder, umpire, wicket, wicket-keeper |
| Shot classification | [rokmr/cricket-shot](https://huggingface.co/datasets/rokmr/cricket-shot) | ~1,750 clips | 10 shot types |

**Unified detection ontology** (spec §8):

```
0 ball    1 batsman   2 bowler   3 fielder   4 wicket   5 wicket_keeper   6 umpire
```

The datasets are **not** merged blindly. Class names are normalised through an alias
table (`configs/detection.yaml`), `scorecard` is dropped rather than folded into
another class, unmappable classes fail loudly instead of keeping their source id, and
filenames are namespaced by source so two datasets containing `img_0.jpg` do not
overwrite each other.

```bash
export ROBOFLOW_API_KEY=...          # free key from app.roboflow.com/settings/api
cricketvision download --all
cricketvision data                   # validate → normalise → split → visualise
cricketvision shots-data             # index the shot clips

# E1 and E2 are declared as "primary dataset only", so that variant is a
# separate build rather than a label on the same data.
cricketvision data --sources fast_nuces --output datasets/cricket_primary
```

The build validates annotations (out-of-range boxes, bad class ids, corrupt images,
duplicates), splits 70/20/10 **grouped by perceptual hash** so near-duplicate frames
cannot straddle the train/test boundary, stratifies by rarest class, and writes
statistics plus annotated sample grids for visual inspection.

---

## Training

### Detector

Experiments are declared in `configs/training.yaml` rather than passed as flags, so a
result can be reproduced from the repo alone.

```bash
cricketvision detect-train --list              # show the experiment table
cricketvision detect-train --experiment E1     # baseline
cricketvision detect-train --all               # every experiment in order
```

| ID | Model | Image size | Batch | Augmentation | Dataset |
| --- | --- | --- | --- | --- | --- |
| E1 | YOLO11s | 640 | 16 | basic | primary |
| E2 | YOLO11s | 640 | 16 | advanced | primary |
| E3 | YOLO11m | 640 | 12 | advanced | merged |
| E4 | YOLO11m | 832 | 8 | advanced | merged |
| E5 | YOLO11l | 640 | 6 | advanced | merged |

Batch shrinks as the image or the model grows because 12 GB will not hold it
otherwise, so E4 and E5 each carry a second change alongside the one they test.
Gradients accumulate to a nominal batch of 64 in every run, which makes the
confound small — but it is declared rather than claimed away.

Augmentation is chosen for cricket: horizontal flip, small rotations, scale, HSV,
blur and JPEG compression are realistic; vertical flip is not, and is off.

E1 → E2 isolates augmentation and the advanced preset came out **worse** — the
ball lost 9.5% of its mAP. The likely cause is `erasing`, which is meant to
simulate occlusion but simply deletes a 6-pixel ball while leaving its label
behind. Written up in `docs/experiments.md`; recorded rather than quietly
dropped, because a negative result from a pre-registered comparison is a
result.

### Shot classifier

```bash
cricketvision shots-train --arch r2plus1d --epochs 30
```

Architectures: `cnn_lstm` (CNN + LSTM baseline), `r3d18`, `r2plus1d`,
`timesformer_lite`. Clip geometry is stored in the checkpoint and read back at
inference, so a model trained at 16×112 cannot be run at the wrong clip length.

Clip size follows the architecture: the 3D ResNets are Kinetics-400 pretrained at
112 px and the 2D-encoder architectures wrap an ImageNet backbone that wants 224,
so `dataset.imgsz` is left unset and resolved per architecture. Setting it
explicitly still works and logs which architecture it disagrees with.

### A labelled reel to test against

The shot clips are one to three seconds each — too short to exercise delivery
segmentation or tracking continuity. `demo-reel` concatenates clips from the
**test** split into one video and writes a sidecar recording which shot occupies
which frame range, so an end-to-end run can be scored rather than eyeballed.

```bash
cricketvision demo-reel --clips 12          # -> data/samples/demo_reel.mp4
                                            #    data/samples/demo_reel.labels.json
```

---

## Evaluation

```bash
# Score an experiment on the dataset variant it was trained for.
cricketvision detect-eval --experiment E4 --split test --errors --benchmark
```

`--experiment` matters: E1 and E2 train on the primary dataset, which has only
ball, batsman and bowler. Evaluating them against the merged test split would
measure them on four classes they were never shown, and the average would drop
for a reason that has nothing to do with the model.

It also decides where the results are written — `outputs/detection/<experiment>/`
— so scoring one model does not overwrite the confusion matrix and PR curve of
another, and the size everything is measured at: **960 px, what the pipeline
runs the detector at**, whatever the model was trained at. Accuracy and
throughput from one command therefore describe one configuration. `--imgsz`
overrides both together.

Reports precision, recall, mAP@50, mAP@50-95, per-class breakdowns, FPS and
latency — plus an **error analysis** that buckets failures by condition (motion
blur, small objects, crowding, low light) rather than only reporting an average.
The test split stays unseen throughout.

Validation split, best checkpoint, RTX 3080 Ti:

| Experiment | Model | imgsz | Classes | mAP50 | mAP50-95 | Precision | Recall | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | YOLO11s | 640 | 3 | 0.931 | 0.672 | 0.940 | 0.875 | 335 |
| E2 | YOLO11s | 640 | 3 | 0.918 | 0.632 | 0.940 | 0.864 | 366 |
| E3 | YOLO11m | 640 | **7** | 0.921 | 0.671 | 0.933 | 0.876 | 208 |
| E4 | YOLO11m | 832 | **7** | **0.930** | **0.711** | 0.917 | 0.893 | 144 |
| E5 | YOLO11l | 640 | 7 | 0.915 | 0.658 | 0.916 | 0.866 | 188 |

The FPS column is Ultralytics' validation loop at each experiment's *own*
training size, so it is not comparable across rows.

Held-out test split, run once at the end:

| Experiment | Dataset | mAP50 | mAP50-95 | ball mAP50 | ball mAP50-95 |
| --- | --- | --- | --- | --- | --- |
| E1 | primary (3 classes) | **0.940** | 0.682 | 0.877 | 0.491 |
| E2 | primary (3 classes) | 0.940 | 0.667 | 0.877 | 0.493 |
| E3 | merged (7 classes) | 0.916 | 0.680 | 0.856 | 0.466 |
| E4 | merged (7 classes) | 0.923 | **0.701** | 0.861 | **0.492** |
| E5 | merged (7 classes) | 0.911 | 0.660 | 0.848 | 0.474 |

Every model is scored at **960 px**, the size the pipeline runs the detector at,
whatever it was trained at, and all five rows come from one consecutive sweep.
E1 and E2 are on a different test split from E3–E5, so the two groups are not
comparable with each other.

**E4 is the promoted detector** (`models/detector/best.pt`). It beats E3 on
every headline metric at identical inference cost — both are YOLO11m at 960 px,
~9.4 ms/frame — and it earns the promotion downstream, where the ball motion
gate rejects 121 detections instead of 256 and delivery recall goes from 11/12
to 12/12.

**E5 was the control, and it did not displace E4.** It grows the model to
YOLO11l while holding the resolution at 640, to test whether E4's gain came from
capacity rather than pixels. It came out behind E3 on the aggregate on both
splits and on most individual classes — six of seven on validation, five of
seven on test — with the worst ball precision of the three at the operating
point and *more* very-small-object failures than either. Capacity was not the
constraint.

**E4 is also the experiment where a headline claim in this README had to be
retracted.** It used to say that at the pipeline's operating point E4 cut the
ball's missed detections 39% and its false ones 58% against E3. Re-measuring all
five experiments at one resolved image size showed that the E3 column in that
comparison had been produced at 640 px while E4's was at 960 — the gap was the
evaluation, not the model. Scored identically, **E3 and E4 miss exactly the same
balls**; E4's real advantage is 30% fewer false ones (16 against 23). The
retraction, the confirmation that reproduces the old numbers by supplying the
old image size, and the more interesting finding underneath it — that inferring
at 960 rather than 640 cuts E3's missed balls 37% with no retraining at all —
are all in [`docs/experiments.md`](docs/experiments.md).

Per-class matters more than the average here, because the ball is both the
hardest class and the one every downstream stage depends on — and it splits its
two metrics. E4 finds the ball **0.861** of the time at IoU 0.5 but scores
**0.492** averaged over IoU 0.5–0.95: it knows where the ball is, it just cannot
put a tight box around six pixels. Ball tracking needs a centre rather than a
precise extent, so the first number is the one that governs whether the
downstream stages work.

A dash in the per-class table of `docs/experiments.md` means the class had no
instances in that experiment's split and was never measured — not that it scored
zero.

> **The E1 → E2 augmentation result did not replicate on the test split.** The
> 9.5% ball penalty measured on validation shrinks to nothing on test, and
> reverses sign. Written up honestly in
> [`docs/experiments.md`](docs/experiments.md) rather than quietly dropped.

---

## Running the pipeline

```bash
cricketvision pipeline --video match.mp4 \
    --frame-skip 1 --calibration models/calibration.json
```

Writes to `outputs/<video>/`:

| File | Contents |
| --- | --- |
| `analysis.json` | Everything, including per-frame track and ball points |
| `summary.json` | The same result without the per-frame arrays |
| `deliveries.csv` | The delivery table — the analytical unit |
| `tracks.csv`, `ball.csv` | Flat per-frame exports |
| `charts/*.png` | Shot distribution, effectiveness, trajectories, pitch map, movement, speed |
| `annotated.mp4` | The video with boxes, ball trail, pose and HUD |

Every stage is individually skippable (`--no-pose`, `--no-shots`, `--no-events`) and
degrades to a documented no-op when its model is missing, recording what it actually
did in the result's `stages` block.

---

## Camera calibration

Without calibration, speed is `px/s` and distance is `px`. A pitch homography
converts both to physical units and unlocks the pitch map's line and length.

```bash
cricketvision calibrate --video match.mp4 --frame 120 --output models/calibration.json
```

Click at least four known pitch landmarks (crease corners, stumps). The calibration
records its own reprojection error and confidence, and warns when the residual is
high. One caveat is baked into the output's notes: the homography maps the **ground
plane**, so a ball in flight is projected as though it were rolling along the pitch —
a good approximation after the bounce, an over-estimate for a ball high in the air.

---

## API

FastAPI, with interactive docs at <http://localhost:8000/docs>.

```
POST   /api/videos/upload                          Upload a video
POST   /api/videos/{id}/analyze                    Queue analysis  → 202
GET    /api/videos/{id}/status                     Poll progress
WS     /ws/jobs/{job_id}                           Live progress
GET    /api/videos/{id}/detections                 Per-frame boxes
GET    /api/videos/{id}/tracking                   Tracks + movement
GET    /api/videos/{id}/ball                       Ball trajectories
GET    /api/videos/{id}/shots                      Classified shots
GET    /api/videos/{id}/events                     Inferred events
GET    /api/videos/{id}/deliveries                 The delivery table
PATCH  /api/videos/{id}/deliveries/{n}             Supply runs / correct a shot
GET    /api/videos/{id}/analytics                  Full analytics payload
GET    /api/videos/{id}/stream                     Source or annotated video
GET    /api/players/{id}/statistics                Cross-video player stats
POST   /api/players/compare                        Side-by-side comparison
GET    /api/health, /api/capabilities              What this deployment can do
```

`/api/capabilities` is worth calling first: it reports which stages have trained
models, whether the detector is on fallback weights, and whether physical units are
available — so a client can explain an empty chart instead of just showing one.

Analysis never blocks a request. Jobs run on a single background worker by design:
with one GPU, running two analyses concurrently thrashes VRAM and finishes both
later than running them in sequence. Setting `CV_CELERY_BROKER_URL` switches to
Celery + Redis for a worker on another machine.

---

## Dashboard

Next.js 15 + React 19 + Tailwind + Recharts.

![The batting tab of the dashboard, rendering a real analysed reel](docs/assets/dashboard/video-batting-desktop.png)

*The Batting tab on `demo_reel.mp4`. Every number here came out of the pipeline;
the columns that need ball-by-ball run data say so instead of guessing.*

- **Video** — the footage with live overlays drawn from the JSON (toggleable layers,
  per-frame confidences, hollow markers for reconstructed ball positions), or the
  rendered output file. A shot strip below the player jumps between classified shots,
  with opacity showing classifier confidence.
- **Batting** — shot distribution, the effectiveness table, the shot timeline and the
  technique radar. Run-dependent columns show `—` with the reason until you score.
- **Bowling** — speed per delivery, the pitch map, line and length distributions.
- **Ball tracking** — every trajectory with its detection rate, drawn observation by
  observation.
- **Player tracking** — roles with confidence, movement paths, occupancy heat map,
  field placement.
- **Deliveries** — the delivery table, and the one place runs enter the system.
- **Reports** — exploratory statistics, hypothesis tests, generated charts, CSV
  downloads, and a provenance block naming the models that produced the result.

---

## Docker

```bash
docker compose up --build                 # API + Postgres + dashboard
docker compose --profile celery up        # ... plus Redis and a separate GPU worker
```

Dashboard on `:3000`, API on `:8000`, Postgres on `:5432`.

GPU access needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
Without it, drop the `deploy.resources` blocks and everything still runs on CPU.

**Deploying anywhere other than localhost.** The dashboard's two API addresses are
baked in at **build** time, not read at runtime, so changing them needs a rebuild:

- `API_PROXY_URL` (build arg, default `http://api:8000`) is where the Next *server*
  forwards `/api`. Next evaluates `rewrites()` during `next build` and freezes the
  result into `.next/routes-manifest.json`, so setting it on a running container
  does nothing.
- `CV_PUBLIC_API_URL` (default `http://localhost:8000`) becomes
  `NEXT_PUBLIC_API_URL`, which the *browser* resolves for the job WebSocket —
  rewrites proxy HTTP but not the upgrade. It must be an address the browser can
  reach, so it can never be the compose service name.

Serving the dashboard from `http://box.local:3000` therefore means
`CV_PUBLIC_API_URL=http://box.local:8000 docker compose up --build`. If that
WebSocket cannot connect the progress bar falls back to polling, so it degrades
quietly rather than breaking.

---

## Project layout

```
cricketvision-ai/
├── configs/          detection.yaml  training.yaml  inference.yaml  shots.yaml
├── src/cricketvision/
│   ├── data/         download, validate, merge, split, stats, visualise
│   ├── detection/    train, predict, evaluate (+ error analysis)
│   ├── tracking/     tracker, trajectory smoothing, geometric role assignment
│   ├── ball/         Kalman tracker, speed, bounce detection, pitch calibration
│   ├── pose/         estimator, biomechanics, technique score
│   ├── shots/        dataset, models, train, predict
│   ├── events/       cricket event inference and delivery segmentation
│   ├── analytics/    batting, bowling, movement, statistics, comparison, outcome model
│   ├── viz/          charts and video overlays
│   ├── pipeline/     the two-pass end-to-end pipeline
│   └── schema.py     the shared data contract, including `Estimate`
├── api/              FastAPI app, SQLAlchemy models, background jobs
├── frontend/         Next.js dashboard
├── scripts/          one CLI entry point per phase
├── notebooks/        dataset, detection, tracking and shot analysis
├── tests/            656 Python tests (+75 frontend)
└── docs/             architecture, API reference, limitations, experiment log
```

### Further reading

| Document | Contents |
| --- | --- |
| [`docs/STATUS.md`](docs/STATUS.md) | What is built, what is unproven, what is left — and every bug found while building it |
| [`docs/architecture.md`](docs/architecture.md) | How the pieces fit together, and why the pipeline makes two passes |
| [`docs/api.md`](docs/api.md) | Endpoint reference and how to read the responses |
| [`docs/limitations.md`](docs/limitations.md) | Every limitation, and what the code does about each one |
| [`docs/experiments.md`](docs/experiments.md) | The experiment protocol and result tables |
| [`notebooks/`](notebooks/) | Dataset, detection, tracking and shot analysis |

---

## Testing

```bash
make test                    # Python + frontend
pytest                       # Python only
pytest -m "not slow"         # skip anything needing real weights
ruff check src api scripts tests

cd frontend && npm test      # dashboard component tests
cd frontend && npx tsc --noEmit
```

The Python suite covers the ontology and data pipeline, tracking and role assignment,
ball reconstruction and calibration geometry, pose biomechanics, event inference, the
full analytics layer, chart rendering, the API surface and the CLI. A good share of it
exists to pin the honesty guarantees: that runs stay `None`, that an uncalibrated
speed keeps its `px/s` unit, that an interpolated ball point stays flagged, and that
a missing shot classifier produces no predictions rather than guessed ones.

The frontend suite (Vitest + Testing Library) covers the same guarantees at the point
they reach the screen, because the API can be right and the panel still wrong: that a
run-dependent metric renders a dash and its reason rather than a zero, that a pixel
speed never appears in physical units, and that an empty panel explains itself.

One of those tests mounts the whole video page against `tests/fixtures/` — the
ten API responses captured from a real analysis of the demo reel — and walks all
seven tabs. Panel-level tests use hand-written props, which is where a panel's
own logic lives but not where shape mismatches between the API and the UI show
up.

What jsdom cannot check is appearance. It has no layout engine — every element is
0×0, nothing wraps and nothing overflows — so a correct number in an unreadable
column passes the whole suite. That gap is covered separately, by a browser:

```bash
# with the API on :8000 and the dashboard on :3000
make screenshots             # python scripts/screenshot_dashboard.py
```

It drives headless Chromium through all five routes at two viewport widths — the
video page once per tab, eleven pages each at 1440 px and 390 px — and fails on a
console error, a horizontally scrolling document, a chart laid out with zero area,
or any visible element past the right edge. The PNGs in
[`docs/assets/dashboard/`](docs/assets/dashboard/) are what it captured on the way
through. It found two things this suite could not: every chart in the Reports tab
was a 404 (an image jsdom never fetches), and the Bowling tab's speed chart was
being stretched to the pitch map's height with 600 px of nothing under it.

---

## Limitations

Stated plainly, because a sports analytics tool that hides these is worse than none.

- **Single camera.** Depth is inferred, never measured. True 3D positions are not
  recoverable from one view.
- **Edited footage** is cut at every shot boundary rather than tracked through: a
  player who leaves and re-enters across a cut is two tracks, not one. Carrying
  identities across cuts would be person re-identification, which this project
  avoids on privacy grounds.
- **Speed without calibration** is image-plane only, and not comparable between
  objects at different depths. *With* calibration it is still a ground-plane
  projection of a ball that is in the air, which over-states speed; past
  200 km/h the system treats its own answer as evidence the assumption broke
  and reports px/s instead of publishing a number it does not believe.
- **Occlusion.** The ball vanishes behind the batsman and the bowler's body; those
  segments are reconstructed and flagged, not observed.
- **Ball detection is the hard part.** Small, fast, motion-blurred, sometimes the
  same colour as the background — a 6.2 px median box in this project's own
  training data. It is also why the ball is detected in a pass of its own: a
  general-purpose tracker associates by frame-to-frame overlap, which a ball
  crossing 100 px per frame never has.
- **Similar shots.** A pull and a hook differ mainly in ball height at contact —
  exactly what a single camera resolves worst.
- **Dataset bias.** Public training data does not represent every ground, uniform,
  light condition or camera angle; amateur footage least of all.
- **The technique score is a prototype.** Its thresholds are general coaching
  guidance, not validated against expert assessment. Use it to track one player over
  time, not to rank players.
- **Boundaries are candidates only.** Whether a ball reached the rope is usually not
  observable from the frame.

---

## Ethics and privacy

This is a sports analytics tool, not surveillance.

- No facial recognition, and no automatic person re-identification across videos —
  linking a track to a named player is a deliberate manual step.
- Public datasets are used under their own licences.
- Do not publish footage of identifiable people without their permission.
- Nothing here supports medical or professional-grade conclusions.
- AI estimates are labelled as estimates throughout, in the API and in the UI.

---

## Roadmap

- Bat detection, for bat angle, swing path and bat–ball proximity
- Multi-camera fusion for genuine 3D ball tracking
- Temporal action *localisation*, so shot windows are found rather than proposed
- Automatic pitch-landmark detection to remove the manual calibration step
- Longitudinal player dashboards across a season

---

## License

MIT — see [LICENSE](LICENSE).

Dataset licences are the datasets' own; check each source before redistributing.

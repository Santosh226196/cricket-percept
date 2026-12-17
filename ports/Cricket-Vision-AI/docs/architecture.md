# Architecture

How the pieces fit together, and why they are arranged this way.

---

## 1. The shape of the system

```
 Browser ──► Next.js ──► FastAPI ──► job queue ──► CricketPipeline ──► GPU
                            │                            │
                            ▼                            ▼
                     PostgreSQL / SQLite          outputs/<video>/
                     (queryable results)          (artefacts on disk)
```

Four processes at most: the dashboard, the API, a worker (in-process by default),
and a database. Everything else is a library.

---

## 2. The data contract

Every stage consumes and produces the dataclasses in `src/cricketvision/schema.py`.
The JSON written to disk, the rows written to Postgres and the payloads served by the
API all describe the same objects, so a change to the contract is one diff rather
than five drifting dictionaries.

The type that matters most is `Estimate`:

```python
@dataclass(slots=True)
class Estimate:
    value: float
    unit: str
    calibrated: bool = False
    confidence: float = 1.0
    note: str = ""
```

A physical quantity cannot leave the analytics layer without its unit and a flag
saying whether that unit means what it says. This is structural, not a convention: to
render a speed in the dashboard you must hold an `Estimate`, and holding one means
you also hold everything needed to caveat it.

Coordinates are always **pixels in the original video frame**, origin top-left. Any
conversion to metres goes through a `PitchCalibration` and is marked as such.

---

## 3. Two passes over the video

`CricketPipeline.analyse()` decodes the video twice. That is a deliberate cost.

**Pass one** runs detection and tracking frame by frame and accumulates raw
observations. Nothing that requires global context is decided here.

**Between the passes**, the stages that genuinely need the whole video run once:

- **Role assignment.** Who the batsman is, is a property of the delivery, not of
  frame 37. It is decided from each track's geometry over its whole life.
- **Ball trajectory reconstruction.** Gaps can only be filled once both sides of the
  gap are known.
- **Bounce detection**, which needs the trajectory.
- **Event inference and delivery segmentation**, which need the events either side.

**Pass two** re-decodes and draws overlays, now able to render what was only knowable
after seeing the whole clip — the batsman's label, the reconstructed path, the
classified shot.

A single-pass design would draw "person #4" for two minutes and then discover on the
last frame that #4 was the batsman all along.

---

## 4. Stage-by-stage

### Detection (`detection/predict.py`)

Ultralytics YOLO over the unified 7-class ontology. When no trained weights exist,
it loads pretrained COCO weights and remaps `person → fielder`, `sports ball → ball`,
setting `is_fallback = True`. Downstream code reads that flag: with a real cricket
detector the model's class is authoritative and role assignment only fills gaps;
with the fallback, geometry decides every role.

### Shot boundaries (`pipeline/cuts.py`)

Runs before tracking, because everything tracking concludes depends on it.

Real footage is edited, and a track ID carried across a cut attaches one
identity to two different people. Each detected boundary resets the tracker,
starts a fresh ID namespace (`TrackIdRemapper`, since the tracker itself
restarts from 1 and would otherwise merge the new shot's first player into the
old shot's first player), and splits any ball trajectory rather than bridging
it.

It runs on every decoded frame, ahead of `--frame-skip`: the check is a
downscaled histogram and costs almost nothing, while comparing frames ten apart
would make every fast pan look like a cut. A boundary on a skipped frame is
carried forward and applied at the next processed one.

Detection compares consecutive frames' hue/saturation histograms, not their
pixels. A pan or a sprinting fielder changes most pixels while leaving the
colour distribution intact; a cut changes the distribution outright. Value is
excluded from the histogram because exposure drifts within a single shot. A
guard window suppresses the repeat triggers a dissolve would otherwise produce.

Role assignment consumes the same boundaries. Exclusive roles are exclusive
*within a scene*, so `assign_roles_per_shot` partitions the tracks by shot and
scores each independently; assigning once over the whole video would ration one
batsman label across every batsman in it.

So do shot-classification windows. The classifier is handed a fixed-length clip
and asked which shot it contains; a clip that jumps to another match half way
through contains two, and the model still returns one confident label. Windows
are clamped to the scene holding their contact frame, and dropped when too
little of that scene remains to classify.

### Tracking (`tracking/`)

ByteTrack or BoT-SORT via Ultralytics, accumulated into `Track` objects. Tracks
shorter than a threshold are discarded — a two-frame flicker is detector noise, and
keeping it would put phantom fielders in the movement analytics.

**Role assignment** (`tracking/roles.py`) is the interesting part. Each person track
is scored against four exclusive roles from geometric features:

| Role | Signal |
| --- | --- |
| Bowler | Long, fast run-up along the pitch axis |
| Keeper | Crouched (wide aspect ratio), static, right behind the stumps |
| Batsman | At the stumps and nearest the ball, but not the keeper's stillness |
| Umpire | Static, near the stumps, conspicuously far from the ball |

The pitch axis itself is estimated as the principal direction of all player motion,
using a doubled-angle mean so a bowler running "down" and a batsman running "up"
reinforce the same axis instead of cancelling. Unmatched players default to
`fielder`. Every assignment carries a confidence, and the dashboard marks a
low-confidence role as uncertain rather than stating it.

### Ball tracking (`ball/`)

Treated as a separate problem from player tracking — including at the detection
step — because the ball is small, fast, motion-blurred, frequently occluded and
sometimes the same colour as the background.

```
ball-only YOLO pass → candidate scoring → constant-acceleration Kalman filter
   → trajectory segmentation → gap interpolation → Savitzky-Golay smoothing
```

**Why the first box says "ball-only pass" and not "the detections from the
tracked pass".** Ultralytics' `track()` returns only the boxes ByteTrack
associated into a track, and association is by overlap between consecutive
frames. A 6-pixel ball crossing ~100 px per frame has none — its box in frame
*n* does not touch its box in frame *n+1* — so routing ball detections through
`track()` screens them with the one algorithm that cannot follow a cricket ball,
before the tracker written for the problem sees them. Measured on `cover_0006`,
78 detections became 25; on the demo reel, 551 became 126.

So `CricketDetector.detect_ball_frame` runs a second, untracked forward pass
restricted to the ball class, at the ball's own confidence, and the pipeline
treats that pass as authoritative for the ball while keeping ByteTrack's output
for people. It runs on a *second model instance*, which is a correctness
requirement rather than a spare copy: an Ultralytics model caches one predictor
across calls and `track()` registers ByteTrack's callbacks on it, so
interleaving `predict()` on the shared instance drives the tracker with frames
it was never meant to see. With a separate instance, player tracking is
bit-for-bit unchanged.

Candidates are scored against the filter's prediction rather than taken greedily, so
a spurious detection across the frame does not capture the track. Gaps shorter than a
configured maximum are filled; longer ones split the trajectory, because inventing a
path across fifty frames is not reconstruction, it is fabrication. Every filled point
is marked `interpolated`, and `detection_rate` reports what fraction of the path was
genuinely observed.

The tracker keeps an **account of where its detections went** — how many were
accepted, how many the motion model rejected as too far from its prediction, how many
runs of consecutive frames they formed, and how many of those were shorter than a
delivery. This is what makes an empty result readable. "Zero trajectories from 78 ball
detections" cannot be acted on; "78 found, 61 accepted, forming 22 runs, none of them
five frames long" says the detector is finding the ball intermittently and no tracker
change will help, while "61 of 78 rejected by the gate" says the opposite. The counts
travel in `job.stages.ball` — along with `detection_pass`, which separates what
the tracker kept from what the ball's own pass recovered — and the dashboard
renders them whether the result is empty or not.

**Speed** (`ball/speed.py`) is computed from frame-to-frame displacement, with
outlier rejection. The trimming is MAD-based rather than a fixed quantile: one
mis-associated detection produces *two* absurd speeds — the jump out to the bad point
and the jump back — so trimming a fixed 5% of a 30-sample trajectory leaves one of
them behind, and one is enough to multiply the mean by ten. The cut itself lives
in `robust.py`, shared with the players' motion profile, which has the same
failure mode for the same reason.

Two further things about speed are structural rather than incidental:

*Release speed is located, not assumed.* A trajectory does not begin at the
moment of release — the tracker picks the ball up wherever it first becomes
visible, which for a front-on camera is in the bowler's hand during the delivery
stride. Averaging the first few steps therefore measures a ball being carried:
2.9 km/h on `cover_0006`. The release phase is found as the fastest sustained
window instead, since a ball is fastest when it leaves the hand and sheds speed
through the air and again at the bounce.

*A calibrated speed can be refused.* A homography maps the ground plane, so an
airborne ball projects as though it were rolling and reads as having travelled
further than it did — unboundedly so near the far end of the pitch, where a
pixel spans metres. Above 200 km/h the result is treated as evidence the
ground-plane assumption broke rather than as a measurement: no km/h figure is
published for that trajectory, the px/s figure stands with its own unit, and
`calibration_rejected` records the number that triggered it. Line and length
remain calibrated in the same run, because a bounce really is on the ground.

**Bounce detection** looks for a sign change in vertical velocity with a minimum
descent before it, so a full toss is not given a phantom bounce.

### Pose (`pose/`)

YOLO-Pose or MediaPipe, producing COCO-17 keypoints for the batsman's track.
`biomechanics.py` derives front-elbow, front-knee, trunk-lean and shoulder–hip
separation angles, plus head-over-front-foot balance. Handedness is inferred from
stance and returns `"unknown"` when the wrists are not visible — guessing would
silently swap "front" and "back" on every limb.

The **technique score** combines those into a 0–100 breakdown. It is presented
everywhere as an unvalidated prototype: its thresholds are general coaching guidance,
never checked against expert assessment, and derived from one uncalibrated camera.

### Shot classification (`shots/`)

A cricket shot is an action over time, so a frame classifier will not do. Windows are
proposed around bat-contact events (falling back to a sliding window when events are
disabled), placed asymmetrically — more frames before contact than after, since the
backlift and downswing carry most of what separates a pull from a hook.

Architectures: CNN+LSTM baseline, R3D-18, R(2+1)D, and a lightweight TimeSformer.
Clip geometry lives in the checkpoint and is read back at inference, so a model
trained at 16×112 cannot be run at the wrong clip length.

Clip *size* is a property of the architecture, not a free parameter: the 3D ResNets
are Kinetics-400 pretrained at 112 px and the two 2D-encoder architectures wrap an
ImageNet backbone that expects 224. A single shared `dataset.imgsz` cannot be right
for both, so it is left unset and resolved per architecture — setting it explicitly
still works and logs which architecture it disagrees with.

**There is no pretrained cricket-shot model to fall back on.** When no checkpoint
exists the stage is skipped and says so, rather than emitting labels from random
weights.

### Events (`events/detector.py`)

Kinematic rules over the ball trajectory and player tracks:

| Event | Detected from |
| --- | --- |
| `delivery_start` | Speed crossing a release threshold with genuinely slower preceding frames; corroborated by proximity to the bowler. On broadcast footage this branch does not fire — see `docs/limitations.md` — and the event falls back to the trajectory's first frame at confidence 0.30 |
| `ball_bounce` | Marked during the ball stage from vertical-velocity sign changes |
| `bat_contact` | The ball reaching the batsman's **bounding box** *and* either deflecting sharply or being stopped dead |
| `fielding_event` | Ball decelerating near a fielder |
| `boundary` | Ball leaving the frame at speed — a *candidate* only, since whether it reached the rope is not observable |

Each carries a confidence, because a single camera cannot resolve all of them.
Duplicates within a few frames are suppressed.

Three details of `bat_contact` are load-bearing, and each of them was the
difference between the event firing and not:

- **The batsman is resolved per trajectory**, from the tracks overlapping it,
  as roles are everywhere else. One batsman for the whole video means one
  person's frames, and on edited footage that is a few percent of them — the
  event fired nowhere at all.
- **Proximity is to the box, not to its centre**, and the reach scales with the
  batsman's own box height. A track's position is the middle of the player and
  the bat is most of a body-height from it, so a centre-distance threshold below
  the batsman's half-height cannot fire regardless of the footage.
- **A bounce is not a contact.** Pitching reverses the ball's direction, and a
  delivery pitching near the batsman's feet is inside their box, so a bounce
  satisfies both tests. Frames the ball stage already called a bounce are
  excluded. So is the ball merely gaining speed: a bat changes its direction.

`build_deliveries()` groups events into `Delivery` rows: one per `delivery_start`,
collecting the bounce, contact and trajectory that fall inside it. Deliveries leave
this stage with `runs = None`, always.

### Analytics (`analytics/`)

Turns the delivery table into statistics. Split by what each metric needs:

- **Needs nothing extra:** shot distribution, shot counts, timing, transitions,
  movement, detection rates.
- **Needs calibration:** speeds in km/h, distances in metres, line and length.
- **Needs human-supplied runs:** strike rate, shot effectiveness, boundary and dot
  percentages, economy, the outcome model.

Metrics in the second and third groups are `None` when their prerequisite is absent,
and report the coverage they were computed from when partially available.

The second group has a subtlety worth stating: *needs calibration* is not the
same as *has calibration*. A run can hold a valid homography and still be unable
to state a speed in km/h — see `ball/speed.py` above — so the bowling summary
reports `speed_calibrated` separately from `calibrated`, and every reader,
including the dashboard, keys the unit off the individual `Estimate` rather than
off the payload. The one time that distinction was collapsed, a px/s figure was
published as 2,735.8 km/h.

`rows.py` is the one place a delivery row is read. Those rows arrive from the
pipeline, where a missing value is `None`, and from every notebook, where a
round trip through pandas makes it `float("nan")` — and NaN is truthy, is
unorderable against strings, and averages into any mean it reaches without
raising. Reading through one module means "missing" means missing whichever
library produced the row.

`statistics.py` runs exploratory analysis and hypothesis tests — "does ball speed
affect shot selection?", "which shots produce the most boundaries?" — and returns an
explicit *insufficient data* result rather than a p-value computed from four rows.

`outcome_model.py` fits XGBoost (or a scikit-learn fallback) to predict a delivery's
outcome, and reports cross-validated accuracy **against a majority-class baseline**.
A model that cannot beat "always predict the most common outcome" has learned
nothing, and the report exposes that comparison rather than a bare accuracy figure.

---

## 5. API and jobs

FastAPI, SQLAlchemy, and one background worker.

**Why one worker.** There is one GPU. Two concurrent analyses thrash VRAM and finish
both later than running them in sequence, so the queue makes that serialisation
explicit rather than accidental. Setting `CV_CELERY_BROKER_URL` swaps the in-process
thread for Celery, which matters when the worker moves to another machine.

**Storage split.** Per-frame data is summarised in the database, not stored
row-per-frame: a three-minute video at 30 fps with eight tracked players is ~43,000
track points, and writing one row each makes the database large and slow for no
analytical gain. Tracks keep a summary plus a compact path blob; full detail stays in
`analysis.json` on disk. `deliveries` is the exception — it is the table anyone will
actually query, join and aggregate, so it gets proper columns and indexes.

**Progress.** Every stage change writes to the database and notifies WebSocket
subscribers, so the dashboard shows "Reconstructing ball path — 62%" rather than an
indeterminate spinner through a multi-minute run.

---

## 6. Frontend

Next.js App Router. `next.config.mjs` rewrites `/api/*` onto FastAPI so the browser
sees a single origin — no CORS preflight, and the same build works in dev, in Docker
and behind a proxy.

The overlay canvas draws from the JSON rather than using the rendered output video.
The rendered file is the right thing for sharing a clip; the canvas exists so the
viewer can toggle layers, read per-frame confidences, and distinguish a reconstructed
ball position from an observed one — none of which survives being baked into pixels.

Progress uses the WebSocket **and** a slow poll. The poll is not redundant: a proxy
that drops WebSocket upgrades would otherwise leave the bar frozen at 40% for
minutes with no indication anything is still happening.

---

## 7. Configuration

Four YAML files under `configs/`, accessed through a small wrapper supporting dotted
lookup with defaults (`cfg.get("ball.kalman.process_noise", 12.0)`). Relative paths
always resolve against the project root, never the working directory, so `make api`
and `python scripts/run_pipeline.py` agree about where `models/` is.

Environment variables (`CV_*`) overlay the config at load time, which is how the
Docker image is configured without rebuilding.

`training.yaml` declares **dataset variants** rather than one dataset path, because
the experiment table claims E1/E2 train on the primary dataset alone and E3–E5 on the
merged pool. A `dataset_variant` recorded as metadata while every run read the same
YAML would make that claim false, so the variant selects the file.

| File | Governs |
| --- | --- |
| `detection.yaml` | Class ontology, aliases, colours, minimum box areas |
| `training.yaml` | Dataset variants, hyperparameter defaults, the experiment table |
| `inference.yaml` | Every pipeline stage's settings |
| `shots.yaml` | Shot classifier architecture, clip geometry, augmentation |

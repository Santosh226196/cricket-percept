# Project status

**As of 10 September 2026.**

What is built and verified, what is built but unproven, and what remains.

This project was written against a written specification, and the `spec §N`
references throughout the code and docs point at its numbered sections. The
specification itself is not published here — it is the brief, not the work — but
every requirement it set is either implemented and measured below or listed as
deliberately out of scope.

---

## The one-line summary

**Every phase of the spec is implemented and verified end to end on real
cricket footage, with both models trained.** A video uploaded through the API
comes back as detections, tracks, ball trajectories, pose, classified shots,
events, deliveries and analytics, and the dashboard renders all of it.

**All five training experiments are complete**, including E5, the control that
explains why E4 is better — it turned out to explain it by ruling out the
alternative and by exposing a measurement error in the original E4 write-up,
both of which are documented in `docs/experiments.md`.

What is left needs something this project does not have: a broadcast speed gun,
a qualified coach, and a longer labelled reel.

---

## Scale

| | |
| --- | --- |
| Python (`src/` + `api/`) | ~15,000 lines |
| Python tests | **656**, all passing |
| Frontend (TypeScript/TSX/CSS) | ~5,400 lines |
| Frontend tests | **75**, all passing |
| Notebooks | 4, all executed with current outputs |
| Docs | 5 (incl. this one) |
| Lint | `ruff` clean across `src api scripts tests`; `tsc --noEmit` clean |

---

## Phase-by-phase

Against the plan in spec §47.

| Phase | Status | Notes |
| --- | --- | --- |
| 1 — Environment | ✅ Done | RTX 3080 Ti, CUDA 12.1, torch 2.5.1, Python 3.12 |
| 2 — Dataset preparation | ✅ Done | 1,782 images / 7,093 boxes, no split leakage. Both variants built |
| 3 — Train detector | ✅ Done, all 5 experiments | **E4 promoted**: test mAP50 0.923 / mAP50-95 0.701 across all 7 classes; E5 ran and did not displace it |
| 4 — Video inference | ✅ Done & verified | Real broadcast footage, 0.94x realtime with every stage on |
| 5 — Multi-object tracking | ✅ Done & verified | ByteTrack + per-shot geometric role assignment |
| 6 — Ball tracking | ✅ Done & verified | 15 trajectories at 84.6% observed on the reel |
| 7 — Pose estimation | ✅ Done & verified | 717 pose frames on the reel; per-delivery angles reach the delivery table |
| 8 — Shot classification | ✅ Done & verified | R(2+1)D-18: **89.2% test accuracy**, **58.3% end to end** (7/12) on the reel |
| 9 — Event detection | ✅ Done & verified | 34 events on the reel: 14 delivery starts, 8 bounces, **9 bat contacts**, 2 fielding, 1 boundary |
| 10 — Analytics | ✅ Done & verified | Verified through the live API and the dashboard |
| 11 — Backend | ✅ Done & verified | FastAPI + SQLAlchemy + background worker; full upload→analyse→serve run |
| 12 — Frontend | ✅ Done & verified | All seven tabs mounted against real payloads, and laid out in a real browser at two widths; production build clean |
| 13 — Docker | ✅ Done & verified | Both images rebuilt from the pinned requirements on Python 3.12; 3 containers healthy, GPU visible in-container, `check_pins.py` green inside the image |

---

## What is done and verified

**Both models are trained.** The promoted detector (E4, YOLO11m trained at
832 px, seven classes) scores **mAP50 0.923 / mAP50-95 0.701** on the test
split, run once at the end, at 960 px — the size the pipeline runs it at. The
shot classifier (R(2+1)D-18) scores **0.892 accuracy / 0.891 macro-F1** on its
held-out split. Per-class results, including the ball's telling
0.861 mAP50 against 0.492 mAP50-95, are in `docs/experiments.md`.

**E4 is the experiment where a published claim had to be retracted.** This file
used to say that the error analysis, counted at the threshold the pipeline runs
at, showed E4 cutting the ball's missed detections 39% (38 → 23) and its false
ones 58% (19 → 8) against E3. Re-measuring all five experiments in one sweep at
one resolved image size showed that comparison was E3 at 640 px against E4 at
960 px. **Scored identically, E3 and E4 miss exactly the same balls** — 114 true
positives and 21 false negatives each at the operating point. E4's real
advantage is precision: 16 false balls against 23, a 30% reduction, and 15%
fewer very-small-object failures rather than 44%.

Re-running E3's error analysis at 640 px reproduces the retracted numbers to the
unit, which confirms the diagnosis instead of inferring it — and exposes a
larger effect nobody was measuring: **inferring at 960 rather than 640 cuts E3's
missed balls 37% with no retraining at all.** The ball is resolution-limited, at
inference time more than at training time.

**E5 settled what E4 could not.** YOLO11l at 640 px — E3's resolution, more
capacity — came out behind E3 on the aggregate on both splits, on six of seven
classes on validation and five of seven on test, with the worst ball precision
of the three at the operating point and *more* very-small-object failures.
Capacity was not the constraint, so E4 keeps the promotion, on a smaller and
better-measured margin than it was first given. The full retraction, with both readings, is in
`docs/experiments.md`.

**The end-to-end shot number is measured, and it is lower than the model's own
score.** 89.2% is accuracy given a correct temporal window; in the pipeline
that window has to be found automatically. Scored against the reel's ground truth,
the full system gets **58.3% over all labelled shots** (58.8% over the windows
it proposed), with no false positives and no missed segments. The gap is the
cost of automatic segmentation and it is reported as the headline, because it
is what the system actually does.

**That number was 66.7% across three upstream configurations and then moved.**
E3 with blind sweeping, E3 with contact-driven windows, and E4 with both all
returned exactly 8 of 12. Wiring the ByteTrack thresholds the config had only
claimed to set — the fourth configuration — returns 7 of 12. The chain is
visible in the artefacts: longer track persistence changes where bat contacts
are seen (7 → 9), which changes the windows the classifier is handed (18 → 19),
which flips one shot.

**Read that as one shot, not as eight percentage points.** The 95% interval on
7/12 runs from 32% to 81% and contains 8/12 comfortably. The real finding is
that **a 12-shot reel cannot resolve differences of this size**, and it has now
been asked to four times — so the next worthwhile measurement is a longer
labelled reel, not another upstream change.

**The ball tracker gets the detections now.** Ultralytics' `track()` returns
only boxes ByteTrack associated into a track, and a 6-pixel ball crossing
~100 px per frame has no overlap to associate on — so ball detections were
being screened by the one algorithm that cannot follow a cricket ball, before
the dedicated ball tracker saw them. The ball has its own untracked pass now.
On the reel: 126 detections became 551, and 7 trajectories became 16. With E4
promoted the same stage now accepts **294 of 538** detections where E3 accepted
224 of 551 — the motion gate rejects 121 instead of 256 — for a detection rate
of **84.6%** and **12 of 12** real deliveries found.

**The pipeline runs at 0.94x realtime** with detection, tracking, ball, pose,
shots, events, analytics and the annotated video all enabled — 32.4 s for a
30.5 s reel. The previous figure was eight times worse, and the difference was
not a model: Ultralytics 8.4 re-resolves the deprecated `half=` argument on
every call, at ~88 ms per frame against ~11 ms of inference.

**The dataset is built and analysed.** 1,782 images, 7,093 boxes, split
1,236 / 364 / 182 with **zero images in more than one split**. The finding that
governs everything downstream: the ball's median box is **6.2 px** at 640 and
99.8% of ball boxes are small objects.

**A camera is calibrated, and the calibration is validated.** The homography for
`cover_0006.avi` was fitted to the four popping-crease intersections and checked
against the ODI wide guide marks — 1.78 m apart and **held out of the fit**. It
measures them at **1.776 m (−0.2%)** at the near end.

**The dashboard has been seen with real data.** The demo reel was uploaded
through the API, analysed by the worker, and all seven tabs of the video page
render against the resulting payloads — pinned by `frontend/tests/videoPage.test.tsx`,
which mounts the page whole against the ten captured API responses.

**The honesty guarantees hold end to end**, and are pinned on both sides: 656
Python tests and 75 frontend tests.

**Delivery segmentation is measured, not just observed.** Each source clip in
the reel is exactly one delivery, so its sidecar's frame ranges *are* delivery
boundaries — the event chain can be scored without any new labelling. It finds
**all 12 of the real deliveries (100%)**, spends 14 windows doing it (2
deliveries split in two), and — the one exactly-scoreable property here —
**none of the 14 spans a scene cut**, which would mean describing two unrelated
broadcasts as a single delivery. Boundary offsets are +7.2 frames at the start
and −6.8 at the end, i.e. every proposed delivery begins inside the clip that
contains it. A clip boundary is a trim point, not a release frame, so those are
alignment figures rather than timing errors; the shape and the sign are what
they establish. Over-splitting, not detection, is the lever on end-to-end shot
accuracy.

**The dashboard has now been seen by a browser, not just by jsdom.**
`scripts/screenshot_dashboard.py` drives headless Chromium through all five
routes at 1440 px and 390 px — the video page once per tab, 22 route-viewport
combinations — and fails on a console error, a horizontally scrolling document,
a chart laid out with zero area, or a visible element past the right edge. All
22 are clean, and the PNGs are in `docs/assets/dashboard/`. It found three
defects on its first run that no jsdom test could have (numbers 29-31 below).

---

## What is built but unproven

| Area | Why it is unproven | How to prove it |
| --- | --- | --- |
| **Speed in km/h** | The calibration *geometry* is validated to −0.2%. The km/h it produces has no external reference — and on the one calibrated clip the ground-plane projection was implausible enough to be refused outright (see below) | Compare against a broadcast speed-gun overlay |
| **Technique score** | The pose under it is verified on real batting, but the score's thresholds are general coaching guidance, never compared with an expert assessment | Collect expert assessments; unvalidated by design until then |
| **Bounce detection** | 8 bounces found on the reel; the sidecar says which clip a frame belongs to, not when the ball pitched, so there is nothing to score against | Hand-label bounce frames |
| **Role assignment** | Geometric, with confidences; 7 of 67 assignments below 0.45 and flagged | Hand-label roles on the reel |

### The speed refusal is a finding, not a gap

On `cover_0006` the reconstructed trajectory projects onto the ground plane at
**9,849 km/h**. That is not a noisy estimate of a fast delivery — it is
evidence that a ground-plane homography cannot describe a ball in the air near
the far end of the pitch, where a pixel spans metres. The system now refuses to
publish a km/h figure above 200 km/h, keeps the px/s figure with the unit that
belongs to it, and records why. Line and length remain calibrated in the same
run, because a bounce really is on the ground.

---

## What is left

### 1. The specification is fully executed

**E5 is trained**, and with it every experiment in spec §14 has been run. It was
stopped at epoch 59 by a deliberate shutdown, resumed from `last.pt` and
finished at epoch 100; its best epoch was 89. It did not displace E4 and was
never promoted — the decision and the numbers are in `docs/experiments.md`.

**Both queued measurement passes have run.**

1. **Every experiment re-scored on the test split** at one resolved image size,
   with error analysis at the real operating point and the FPS benchmark, in a
   single consecutive sweep with nothing else on the GPU. This settled the two
   things the docs had wrong. The FPS column was indeed being measured at 640
   beside mAP at 960 — but the honest 960 figures came out *higher*, not lower,
   because at batch 1 the measurement is dominated by fixed per-call overhead
   and the run-to-run spread is about the size of the resolution effect. And the
   error analysis, regenerated at the operating point for the first time,
   **retracted the central claim of the E4 write-up**: E3 and E4 miss identical
   numbers of balls, and the 39%/58% improvement previously published came from
   comparing E3 at 640 px with E4 at 960 px.
2. **The reel re-measured** against the ByteTrack thresholds `9ec706a` wired.
   Every run now records its resolved thresholds under
   `stages.tracking.tracker`. Holding the detector at E4 so the tracker is the
   only change: **raw tracks fell 31%, 143 → 98**, fragmentation events 70 → 53,
   mean track length 23.4 → 24.8, continuity 0.940 → 0.945, and 67 tracks
   survived the length filter rather than 74. Bat contacts went 7 → 9, shot
   windows 18 → 19, and end-to-end shot accuracy moved by one shot, 8/12 → 7/12.
   **Delivery segmentation came through unchanged to the frame** — 14 proposed,
   12/12 found, 2 split, zero spanning a cut, offsets +7.2 and −6.8 — because
   the ball's trajectory pass never went through ByteTrack.

Everything downstream of those passes has been regenerated from them: the
notebooks, the README figures, the annotated reel, the database the dashboard
reads, and the dashboard screenshots.

### 2. The two validations that need external evidence

A broadcast speed-gun overlay for km/h, and expert coaching assessments for the
technique score. Both are recorded as unvalidated rather than quietly presented
as working.

### 3. The measurement that would actually advance the project

**A longer labelled reel.** End-to-end shot accuracy has now been measured on
four upstream configurations and the answer has been 8/12 three times and 7/12
once. The 95% interval on either is roughly 32–86%, so the reel cannot tell
those configurations apart, and no further upstream change can be evaluated
until it can. This is a labelling job, not a modelling one, and it is the single
highest-value thing left that this machine could do.

Hand-labelling bounce frames on the same reel would close the other open
measurement — 8 bounces are detected and there is still nothing to score them
against.

### 4. Optional / research

None of these are needed for the project to be complete.

- **Bat detection** (spec §31) — needs custom annotation; explicitly not MVP
- **Shot recommendation** (§54) — model code exists, needs data to be meaningful
- **MLflow tracking** (§51) — wired but disabled (`tracking.mlflow.enabled: false`).
  CSV is always written and is the record the experiment tables come from.
  TensorBoard was advertised and produced nothing until it was wired: the
  config key was read by no code, because Ultralytics takes that decision
  from its own global settings. W&B is not wired at all
- **Multi-camera 3D** — genuine research, well beyond the spec

---

## Known gaps in what exists

- **No auth.** The `users` table exists; nothing uses it. Fine for a single-user
  local tool, not for a deployment.
- **A job whose worker dies stays `RUNNING` forever.** Nothing reconciles job
  state against whether the process that owns it still exists, so a session
  killed mid-analysis leaves a video pinned at `PROCESSING` with a progress bar
  that never moves. One such orphan from a crashed run on 9 September sat in the
  database for a day and appeared in the published dashboard screenshots before
  it was noticed; it was removed through the API's own delete endpoint. The
  reconciler is not written. In-process analysis makes this rarer than it would
  be with the Celery worker, and Celery makes it worse, not better.
- **The detections endpoint caps at 50,000 rows.** The response says
  `truncated: true`, so it is visible rather than silent, but it is a cap.
- **`workers: 2`** in `configs/training.yaml` and `num_workers: 0` in
  `configs/shots.yaml` are concessions to 16 GB of RAM on Windows, not
  performance choices. Both are measured in the comments.
- **The ball's detection pass costs a second forward pass per frame.** It is
  worth it — see the table above — but it is a real cost and can be turned off
  with `ball.detection_pass: false`.
- **`jupyter nbconvert` is blocked** by this machine's Application Control
  policy, and exits 0 while doing nothing. Notebooks are executed through
  nbclient instead.
- **Five ByteTrack thresholds in `configs/inference.yaml` were never applied,
  and wiring them changed the published numbers.** `tracker: bytetrack` selects
  a stock Ultralytics tracker YAML, and ByteTrack reads its association
  thresholds from that file — so `track_buffer: 45`, with a comment explaining
  it as 1.5 s of occlusion tolerance, did nothing at all. `9ec706a` generates a
  tracker YAML at run time and records the resolved values under
  `stages.tracking.tracker` in every analysis. Everything has since been
  re-measured against it, holding the detector fixed so the tracker is the only
  change: raw tracks 143 → 98, fragmentation 70 → 53, continuity 0.940 → 0.945,
  end-to-end shot accuracy 8/12 → 7/12, delivery segmentation unchanged. The
  follow-up is closed.
- **A second test asserted the project stays unfinished, and it caught itself.**
  `test_an_untrained_experiment_says_how_to_train_it` named E5 as the experiment
  with no weights, so it passed only until someone trained E5 — which happened
  three epochs into this session's last run, and it failed for the best possible
  reason. The same trap as number 22. It now constructs the condition rather
  than depending on which experiments happen to be untrained.
- **Version pinning was added after a rebuild silently changed a library.**
  `requirements.txt` used `>=` throughout, and a Docker rebuild picked up
  Ultralytics 8.4.145 against the 8.4.140 every number here was measured with.
  `f40ef77` pinned all 44 requirements to the measured versions and
  `scripts/check_pins.py` fails if the installed set drifts. The one place a
  bump would still bite is guarded anyway: `ultralytics_compat.py` detects
  whether `quantize` exists rather than assuming a version. A fully reproducible
  build would still want a hash-locked file rather than pinned versions.

---

## Bugs found and fixed during the build

Recorded because they are the kind that hide well. The first sixteen are from
earlier sessions; the rest are from running the finished system on real footage
and reading its output rather than its logs.

1. **`analyse_trajectory()` omitted `points`** — the ball-trajectory chart
   rendered empty.
2. **Speed outlier trimming was too weak.** One mis-associated detection
   produces *two* absurd speeds, so a fixed 95th-percentile trim left one
   behind. Now MAD-based.
3. **Scoring unlocked nothing.** The analytics record was never refreshed.
4. **`cricketvision api` crashed from any directory.**
5. **`cp .env.example .env` made the server hang** — the template activated
   PostgreSQL while the code promised SQLite worked with zero setup.
6. **`evaluate.py` had no `main()`.**
7. **`dataset_variant` was recorded but never read** — every experiment trained
   on the same dataset YAML.
8. **Training artefacts landed outside the project** (Ultralytics' global
   `runs_dir`).
9. **Per-class mAP was fabricated for unmeasured classes.** Ultralytics
   initialises `box.maps` to `zeros(nc) + box.map`, so classes with no
   validation instances came back carrying the dataset mean.
10. **The pitch calibration put the popping creases on the stump lines**,
    inflating every distance and speed by 14% — silently, because the
    homography still fit perfectly.
11. **The shot classifier's clip size contradicted its pretraining** (224 px
    against Kinetics models pretrained at 112).
12. **A resumed training run overwrote its own hyper-parameters.**
13. **`notebooks/03` imported a module that does not exist.**
14. **`--output outputs/` made every pipeline run overwrite the last.**
15. **Tracks were carried across scene cuts** — one identity attached to twelve
    different people. The single largest correctness bug found.
16. **Roles were rationed across a whole edited video** — thirteen real batsmen
    labelled fielders.
17. **`benchmark_fps` reported 10 FPS for a model running at 9 ms.** The
    deprecated `half=` flag is re-resolved on every `predict` call. The
    benchmark was where it was noticed; every frame of every pipeline run was
    paying it.
18. **The dockerised dashboard was completely non-functional** while all three
    containers reported healthy — one env var served two purposes resolved by
    different machines, and `rewrites()` is frozen into the build.
19. **Shot training aborted with `num_workers > 0`** — a CUDA abort whose real
    cause was a numpy allocation failure inside a worker.
20. **Notebooks 02 and 04 had never been executed and were broken.**
21. **`docs/api.md` was missing six endpoints the server serves.**
22. **A test asserted the project stays unfinished** — it required
    `is_fallback is True`, which held only while nothing had been trained.
23. **Release speed was measured from the ball in the bowler's hand.** The
    trajectory does not begin at release; averaging its first few steps gave
    **2.9 km/h** on `cover_0006`.
24. **"Distance covered" counted identity swaps as running.** Six bad steps put
    one player at 103 m in 2.5 seconds.
25. **A px/s number was published as km/h.** When the plausibility guard refused
    a trajectory's projection, the bowling summary fell back to the image-plane
    figure while still labelling the unit from whether a calibration *existed* —
    reporting a mean bowling speed of **2,735.8 km/h** with `calibrated: true`.
26. **The ball tracker was fed the leftovers of ByteTrack's association** — the
    one algorithm that cannot follow a cricket ball. 78 detections became 25.
27. **A NaN is truthy.** Rows round-tripped through pandas carry `float("nan")`
    for a missing value, which passed every `if row["shot_type"]` guard, entered
    the frequency table as a shot named "nan", and crashed `sorted()`. As a
    number of runs it would have averaged into every mean without raising.
28. **Notebook 02 read `class_name` from cases that carry `class`.**
29. **Every chart in the Reports tab was a 404.** The artefact route's `{name}`
    stops at the first slash and the charts live under `charts/`; encoding the
    slash does not help, because uvicorn unquotes the path before Starlette
    routes it. Five broken images in the browser, and no test could see it —
    jsdom does not fetch images.
30. **The uncalibrated pitch map published its caveat cut off mid-sentence** —
    "Supply a pitch homography for a t". `fig.text` is invisible to
    `tight_layout`, so all five chart caveats were drawn over the x-axis label
    and anything wider than the figure ran off the edge. On charts whose whole
    purpose is to say what they do not show, the truncated half was the point.
31. **The Bowling tab drew a bordered card around 600 px of nothing.** The pitch
    map is a 1:2.6 strip, and a stretched grid row sized the speed chart's card
    to match it.
32. **The README's training curves were about to become the wrong experiment's.**
    Promotion copied `best.pt` and recorded nothing, so the figure builder
    inferred the promoted run from mtime — correct only while every run is
    promoted, and E4 runs `--no-promote` by design. E4 finishing would have put
    its curves under E3's numbers. Promotion now writes a provenance record with
    a digest.
33. **`bat_contact` had never fired, anywhere.** Not rarely — zero times, on
    twelve deliveries where the batsman hits the ball every time. `detect()`
    resolved one batsman for the whole video (the reel has 28 batsman tracks),
    so contact could not be evaluated on any frame but that one person's; and
    proximity was measured to the box *centre* while contact happens at the
    bat, so the 90 px threshold was smaller than the batsman's own half-height.
    Either alone was fatal, and that is measurable: `cover_0006` is a single
    continuous clip with exactly **one** batsman track, so the first cause does
    not apply to it — and it still produced no contact. It now produces one, at
    frame 18, on a 178.8-degree reversal with the ball's speed dropping to
    0.58x, which is a ball being hit straight back.
34. **A bounce passes every bat-contact test.** Pitching reverses the ball's
    direction, and a delivery pitching near the batsman's feet is inside their
    box. Four of the first nine contacts sat on a bounce, three on the same
    frame. So did the ball merely gaining speed with no deflection — which is a
    tracker bridging an occlusion, not a bat.
35. **The dashboard called an un-runnable hypothesis test "not significant".**
    The panel read `available` and `reason`; the API sends `valid` and
    `conclusion`, and did not send `significant` at all. So every test rendered
    as a null result — a statistical claim about a video with no measured
    speeds and no runs in it.
36. **The batting technique score was computed partly on the bowler.** Pose runs
    on both, and the score aggregated all of it: 228 of 645 pose frames, 35% of
    the evidence. Three of the delivery table's columns
    (`front_elbow_angle`, `front_knee_angle`, `trunk_lean`) were blank on every
    row of every run at the same time, because the pipeline passed
    `build_delivery_table` an empty dict while the pose data sat in the same
    result object.
37. **The annotated video drew one match's ball into another's.** The ball trail
    was a single running list that no cut reset, and every bounce ever detected
    was redrawn on every later frame — five pitch marks from unrelated matches
    on one frame, one of them on the umpire's leg. The tracker had been fixed
    to stop bridging cuts; the overlay had not.
38. **The evaluation measured accuracy and throughput at different image sizes.**
    `--experiment` resolved the weights and the dataset variant — the docstring
    explains why scoring a model on classes it never saw is "a quiet way to
    publish a wrong number" — but not the image size. Validation used the
    inference config's 960 while the benchmark in the same command used a
    hard-coded 640, so every published row carried a mAP from one configuration
    beside an FPS from another, and the FPS overstated the speed a video
    actually processes at. Found while checking that E4, the *resolution*
    experiment, would be scored correctly.
39. **Every experiment's evaluation overwrote the last one's figures.** All
    results went to one shared `outputs/detection/<split>/`, which is where
    `build_docs_assets.py` takes the README's confusion matrix and PR curve for
    the *promoted* detector. A control is scored precisely to be compared
    against the promoted model, so the act of comparing would have replaced the
    promoted model's figures with the control's, under a caption naming the
    promoted one. The same fault as number 32, one artefact downstream.
40. **There was no way to promote a control experiment.** The recommended
    workflow trains one with `--no-promote`; promotion existed only as a side
    effect of training, so acting on the result meant retraining for hours or
    copying `best.pt` by hand — and the hand copy loses the provenance record
    that decides which run the README shows.
41. **Number 38 was only fixed in the CLI, and the notebook still had it.**
    `main()` resolves one image size for a whole invocation, but
    `error_analysis()` and `benchmark_fps()` each kept a hard-coded
    `imgsz=640` in their signatures — so every caller that did not go through
    the CLI silently got 640. `notebooks/02_detection_analysis.ipynb` is such a
    caller: it evaluated the promoted weights at 960 in one cell and
    error-analysed the same weights at 640 in the next, publishing "63
    very-small-object failures, 47% of all failures" beside metrics from a
    different configuration. The correct figures are 35 and 32%. This is the
    source of the contradiction `tests/test_detection_eval.py` was written to
    investigate — two committed error analyses of the same weights reporting the
    ball at F1 0.878 and F1 0.756 — which the provenance fields exposed but did
    not explain. Both defaults now resolve from `detection.imgsz`, and
    `TestImageSizeDefaults` fails if either is pinned to a literal again.
42. **Pinning the requirements made the Docker image unbuildable.** Number 44
    below fixed unpinned dependencies by pinning all 44 to the versions every
    published measurement was taken with. Those versions come from a Python
    3.12.10 environment, and the image installed Python 3.11 — so `scipy==1.18.1`
    (`Requires-Python >=3.12`) could not be resolved and the build failed
    outright at the dependency layer. Nobody noticed because the image was not
    rebuilt after the pinning commit. The image now installs Python 3.12 from
    deadsnakes, which is the interpreter the numbers were measured on; loosening
    the pin instead would have shipped an image running different libraries from
    the published results, which is what the pinning existed to prevent.
43. **The dashboard's video player never played anything.** The pipeline wrote
    its annotated output with OpenCV's default `mp4v` fourcc — MPEG-4 Part 2 —
    which no current browser decodes. `<video>` reported
    `MEDIA_ERR_SRC_NOT_SUPPORTED`, and because a failed decode still occupies
    its box at full size, the page laid out perfectly and showed a black
    rectangle. Watching the footage with the overlays on it is the dashboard's
    single most visible feature, and it had never worked in a browser.

    Nothing could have caught it. Unit tests never decode video; the API served
    the file correctly with ranges and the right content type; and the
    screenshot pass, which exists precisely to catch what jsdom cannot, passed
    22/22 because the element it photographs is the right size whether or not
    anything decodes inside it. It was found by a person opening the page.

    The pipeline now prefers `avc1`, probes the codec rather than trusting
    `VideoWriter.isOpened()` — which returns True for backends that then write
    nothing — falls back through `H264` to `mp4v`, and records what it actually
    wrote under `stages.render.codec`. `scripts/make_demo_reel.py` writes H.264
    too. The stream endpoint also served `Content-Disposition: attachment`,
    which asks a browser to download rather than play; it is `inline` now.
    Verified in a real Chromium: `readyState` 4, 1280x720, no error.

    The uploaded *source* file can still be undecodable — the demo reel itself
    is `FMP4`, and re-encoding it would change every measurement in this
    document — so the player now names the codec and explains why it cannot
    play it rather than showing a black box.
44. **Nothing was version-pinned.** `requirements.txt` used `>=` throughout, and
    a rebuild silently picked up Ultralytics 8.4.145 against the 8.4.140 every
    number was measured with. All 44 are pinned and `scripts/check_pins.py`
    fails if the installed set drifts — including inside the image, where it
    runs as a build step.

---

## Success criteria (spec §62)

### Required — all met

Detect batsman ✅ · bowler ✅ · ball ✅ · fielders ✅ · process video ✅ ·
track players ✅ · track ball ✅ · ball trajectory ✅ · structured output ✅ ·
display results ✅

*Trained detector (E4): test mAP50 **0.923** / mAP50-95 **0.701** across seven
classes. Every spec §32 event type now fires on real footage, including
`bat_contact`, which had never fired before this session.*

### Advanced — all met

Pose ✅ · shot classification ✅ (trained, 89.2% test / 58.3% end to end) ·
event detection ✅ · player analytics ✅ · shot analytics ✅ ·
bowling analytics ✅ · dashboard ✅ · REST API ✅ · Docker ✅ (built and run)

### Research — implemented

Camera calibration ✅ (geometrically validated to −0.2%) ·
speed estimation ✅ (px/s always; km/h where the ground plane supports it) ·
technique scoring ✅ (prototype, unvalidated by design) ·
outcome prediction ✅ · player comparison ✅ ·
bat detection ❌ (explicitly out of MVP scope)

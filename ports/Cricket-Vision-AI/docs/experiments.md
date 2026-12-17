# Experiment log

Spec sections 14, 15, 16 and 51: controlled experiments, honest metrics, and a
written record of what failed as well as what worked.

The tables here were committed empty and filled in as the runs finished. The
point of committing an empty table is that the *protocol* is fixed before the
numbers arrive, so a favourable result cannot be produced by quietly changing
what was measured.

**All five experiments are complete.** E1–E5 are trained, scored on validation
and on the held-out test split, and error-analysed at the operating point the
pipeline runs them at — the whole set re-measured in one consecutive sweep so
that no two rows come from different configurations. Where an earlier version of
this document reported a number that sweep contradicts, the old number is shown
and retracted rather than removed; there are two such retractions, both in the
E4 section.

---

## Protocol

- **The test split is never touched during training or model selection.** All tuning
  decisions are made on validation; test is run once, at the end.
- **Each model is scored on the dataset variant it was trained for**
  (`detect-eval --experiment E1`). E1 and E2 see three classes; scoring them on
  the merged split would measure them on four they were never shown.
- **One variable per experiment.** E1→E2 changes augmentation only; E2→E3 changes the
  model and the dataset, so it is not a clean isolation and is labelled as such.
- **Fixed seed (42)** across dataset splitting and training.
- **Every model is scored at the resolution the pipeline runs it at**, 960 px
  (`detection.imgsz`), whatever it was trained at. That is the question worth
  answering — how good is this detector as deployed — and it keeps the column
  comparable across experiments that train at different sizes. It also means
  E4's "832" is a *training* resolution, not the one its row was measured at.
  The image size is recorded in `outputs/detection/<experiment>/<split>/metrics.json`
  alongside every number it produced — one directory per experiment, so scoring
  a control does not overwrite the figures of the model it is being compared to.
- **Same hardware** for every FPS measurement: RTX 3080 Ti, 12 GB, no other GPU
  load. Two different throughput numbers are reported and they are never mixed:
  the validation table's FPS comes from Ultralytics' validation loop over
  batched images already resized to *that experiment's own* training size —
  so it is not comparable across rows that train at different sizes, and E4's
  is at 832 where E1-E3's are at 640; the test table's comes from
  `benchmark_fps`, which times a single 1080p frame end to end including
  letterbox preprocessing and NMS. The second is the one that predicts how fast
  a video will actually process.

---

## The dataset the detector is trained on

Built by `cricketvision data` from the two Roboflow sources, remapped onto the
seven-class ontology. Analysed in `notebooks/01_dataset_analysis.ipynb`.

| | Images | Boxes |
| --- | --- | --- |
| train | 1,236 | 4,935 |
| val | 364 | 1,442 |
| test | 182 | 716 |
| **total** | **1,782** | **7,093** |

Class balance, train split:

| Class | Boxes | Images | Median box side @640 | Small-object share |
| --- | --- | --- | --- | --- |
| ball | 922 | 921 | 6.2 px | **99.8%** |
| batsman | 2,330 | 1,179 | 54.7 px | 39.4% |
| bowler | 1,093 | 1,093 | 74.5 px | 10.0% |
| fielder | 174 | 111 | 52.7 px | 49.6% |
| wicket | 159 | 136 | 20.9 px | **95.5%** |
| wicket_keeper | 128 | 127 | 54.7 px | 47.8% |
| umpire | 129 | 126 | 76.2 px | 28.4% |

![Class balance](assets/dataset_classes.png)

![Object sizes](assets/dataset_object_sizes.png)

**Two findings decided how to read the results below.**

*The ball is a resolution problem before it is a modelling problem.* Its median
box is **6.2 px** across at 640, and 99.8% of ball boxes are small objects by the
COCO definition. A 6-pixel object survives three stride-2 downsamples as
sub-pixel evidence, so the ceiling on ball mAP at 640 is set by the input size,
not the backbone. That is the hypothesis E4 exists to test, and it is why E5
(more capacity at the same resolution) is the control for it.

*The class imbalance is 18.2:1* between batsman and wicket_keeper, and the four
classes contributed only by the smaller 7-class source (fielder, wicket,
wicket_keeper, umpire) have 111–136 images each. Their per-class scores are
therefore measured on a few dozen test boxes and should be read as indicative.

*No split leakage.* 1,682 unique images by content hash, and **0 images appear in
more than one split** — near-duplicate frames from the same clip are grouped and
kept together by `split_pool`, which matters because consecutive broadcast frames
are nearly identical and would otherwise leak the test set into training.

---

## Detection experiments

Declared in `configs/training.yaml`; run with
`cricketvision detect-train --experiment E2`.

| ID | Model | imgsz | Batch | Augmentation | Dataset | Isolates |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | YOLO11s | 640 | 16 | basic | primary | baseline |
| E2 | YOLO11s | 640 | 16 | advanced | primary | augmentation |
| E3 | YOLO11m | 640 | 12 | advanced | merged | capacity + data |
| E4 | YOLO11m | 832 | 8 | advanced | merged | input resolution (+ batch) |
| E5 | YOLO11l | 640 | 6 | advanced | merged | capacity (+ batch) |

E5 originally declared 120 epochs against everything else's 100. That was
changed to 100 before it ran: E5 exists to isolate capacity from resolution, and
a 20% longer schedule is a third variable in a comparison that already carries a
forced batch change. E4 was essentially converged by epoch 100, so nothing is
lost by matching.

**Batch size is not free to hold constant, so it is declared rather than
claimed away.** 12 GB of VRAM will not fit a batch of 12 at 832 px or a large
model at 640, so E4 and E5 each carry a batch change alongside the variable
they exist to test. The confound is real but small: Ultralytics accumulates
gradients to a nominal batch of **64** (`nbs`) in every one of these runs, so
the optimiser sees the same effective batch and what actually differs is
BatchNorm's statistics batch and the accumulation granularity. It is stated
here rather than left for a reader to find in `configs/training.yaml`, on the
same principle that has E2→E3 labelled as two changes rather than one.

### Results

Validation split, best checkpoint. RTX 3080 Ti, batch 1 for the timing.

| ID | mAP50 | mAP50-95 | Precision | Recall | FPS | Latency (ms) | Train time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 0.9308 | 0.6718 | 0.9401 | 0.8749 | 335 | 3.0 | 74 min |
| E2 | 0.9181 | 0.6320 | 0.9401 | 0.8642 | 366 | 2.7 | 68 min |
| E3 | 0.9207 | 0.6705 | 0.9332 | 0.8762 | 208 | 3.9 | 151 min |
| E4 | **0.9298** | **0.7109** | 0.9171 | 0.8925 | 144 | 6.9 | 247 min |
| E5 | 0.9152 | 0.6583 | 0.9162 | 0.8660 | 188 | 5.3 | 74 min* |

\* **E5's 74 minutes covers only the 41 epochs after its resume.** It was
stopped at epoch 59 when the machine was shut down and continued from `last.pt`;
end to end it took about 185 minutes at ~110 s/epoch, between E3's 151 and E4's
247. Its best epoch was 89. It is marked `resumed` in `experiments.csv`.

**E1 was interrupted and resumed.** The run was OOM-killed at epoch 87 of 100
and continued from its last checkpoint (see *Reproducing this on 16 GB* below).
Its best epoch was 66, and the 21 epochs between 66 and the kill produced no
improvement, so nothing was lost — but the run is marked `resumed` in
`experiments.csv` rather than presented as an uninterrupted one.

### Per-class mAP50-95

The average hides the class that matters most. The ball is the smallest, fastest and
most-occluded object, and it will be the worst class in every run — record it
separately rather than letting a strong `batsman` score carry the mean.

These are **mAP50-95**, the same metric as the fourth column above, taken from
each run's `per_class_map50_95` in `experiments.csv` — not mAP50. Per-class
mAP50 for the *test* split is in the table further down, written by
`detect-eval`.

A dash means the class has **no instances in that experiment's validation
split** and was therefore never measured — not that it scored zero. E1 and E2
train on the primary dataset, which only contains ball, batsman and bowler.

(Ultralytics fills its `maps` array with the dataset mean for unmeasured
classes, so reading it verbatim would have reported a fielder, wicket, keeper
and umpire score for E1 identical to its overall average. That is now filtered
out; see `tests/test_detection_train.py`.)

| ID | ball | batsman | bowler | fielder | wicket | wicket_keeper | umpire |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 0.432 | 0.753 | 0.831 | — | — | — | — |
| E2 | 0.391 | 0.724 | 0.781 | — | — | — | — |
| E3 | 0.373 | 0.706 | 0.767 | 0.726 | 0.501 | 0.802 | 0.820 |
| E4 | **0.462** | 0.725 | 0.795 | 0.752 | 0.519 | 0.847 | 0.877 |
| E5 | 0.394 | 0.692 | 0.763 | 0.687 | 0.469 | 0.795 | 0.808 |

### E3: seven classes at the same cost as three

E3 is the first model trained on the merged dataset, so it is the first that can
see a fielder, a wicket, a keeper or an umpire at all. It is also the model
promoted to `models/detector/best.pt`.

Read against E1 it looks like a wash — 0.9207 vs 0.9308 mAP50, 0.6705 vs 0.6718
mAP50-95 — but those averages are taken over different label sets. E1 is scored
on three classes; E3 on seven, four of which it has only ~130 training images
each of. Holding mAP50-95 level while more than doubling the number of classes
is the result, and it is why E3 is the promoted detector despite E1's marginally
higher headline.

It is not free: E3 is YOLO11m against E1's YOLO11s, so validation throughput
falls from 335 to 208 FPS and inference from 2.2 to 3.9 ms per image. Both are
far above the 30 FPS a video needs.

**E3 was resumed.** It was interrupted at epoch 10 when the machine was shut
down, and continued from `last.pt`. The 151 minutes above covers the 90 epochs
that followed, not the full 100. It is marked `resumed` in `experiments.csv`
rather than presented as an uninterrupted run.

---

## Test split

Run once, at the end, after every tuning decision had already been made on
validation. Each model is scored on **its own dataset variant** — E1 and E2 on
the primary split (three classes), E3 on the merged one (seven).

| ID | Dataset | mAP50 | mAP50-95 | Precision | Recall | FPS (end-to-end) |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | primary | **0.9398** | 0.6821 | 0.9512 | 0.9070 | 123 |
| E2 | primary | 0.9396 | 0.6673 | 0.9521 | 0.9072 | 119 |
| E3 | merged | 0.9163 | 0.6801 | 0.9384 | 0.8555 | 104 |
| E4 | merged | 0.9232 | **0.7014** | 0.9372 | 0.8765 | 109 |
| E5 | merged | 0.9106 | 0.6599 | 0.8951 | 0.8656 | 68 |

E1 and E2 are on the primary split and E3, E4 and E5 on the merged one, so the
two groups are not comparable with each other — only within each group. **E4 is
the promoted detector**, and E5 does not displace it: it is behind on every
column, including the one it was built to move.

All five rows above were measured in a single sweep, on the same day, with one
resolved image size (960 px) and one GPU, with nothing else running. That
matters for the FPS column and is why it differs from what this table said
before.

The FPS column here is **not** the one in the validation table. This is
end-to-end single-frame latency — a 1080p frame in, boxes out, including
letterbox preprocessing and NMS — measured by `benchmark_fps`. The validation
table's figure comes from Ultralytics' own validation loop over batched,
images already resized to the experiment's own training size, which is why it
is two to three times higher. Both are real; neither is presented as the other.

> **These FPS figures replace ones measured at 640 px beside mAP measured at
> 960.** One command printed both and each picked its own image size, so the row
> described two configurations rather than one — and the throughput, whose whole
> purpose is to predict how fast a video processes, was measured at a size the
> pipeline never uses. `f586d28` made one resolved size govern the whole
> invocation and the sweep above re-ran every experiment under it.
>
> **They came out higher, not lower, which was the opposite of the expectation
> and is itself the useful result.** 640 → 960 is 2.25x the pixels, so the
> prediction was that honest 960 px numbers would fall. They rose 8–15% instead.
> The reason is in *What image size costs* at the end of this document: at batch
> 1 a frame is dominated by fixed per-call overhead — preprocess, NMS, the
> Python round trip — and the GPU is idle for most of it, so 640 and 960 cost
> almost the same. What the old figures actually carried was run-to-run
> variance and a colder GPU, not a resolution advantage. The mAP figures are
> unaffected: they were already at 960.

Per-class on the test split, mAP50 / mAP50-95:

| Class | E1 | E2 | E3 | E4 | E5 | E3 → E4 |
| --- | --- | --- | --- | --- | --- | --- |
| ball | 0.877 / 0.490 | 0.877 / 0.493 | 0.856 / 0.466 | 0.861 / **0.492** | 0.848 / 0.474 | **+5.5%** |
| batsman | 0.956 / 0.749 | 0.957 / 0.741 | 0.953 / 0.729 | 0.973 / 0.755 | 0.962 / 0.717 | +3.5% |
| bowler | 0.987 / 0.807 | 0.985 / 0.768 | 0.971 / 0.766 | 0.966 / 0.801 | 0.967 / 0.737 | +4.5% |
| fielder | — | — | 0.980 / 0.783 | 0.986 / 0.818 | 0.933 / 0.713 | +4.5% |
| wicket | — | — | 0.759 / 0.430 | 0.735 / 0.418 | 0.746 / 0.409 | **−2.8%** |
| wicket_keeper | — | — | 0.958 / 0.793 | 0.980 / 0.816 | 0.970 / 0.793 | +3.0% |
| umpire | — | — | 0.937 / 0.794 | 0.963 / 0.811 | 0.949 / 0.776 | +2.1% |

**E5 is behind E3 on five of the seven classes by mAP50-95 here, and on six of
seven on validation.** Its one gain on this split is the ball, +1.7% relative on
mAP50-95 — which does not survive into mAP50, where the ball goes the other way
(0.848 against 0.856), or into the operating point, where E5 has the worst ball
precision of the three. A larger model at the same resolution did not buy what a
larger resolution bought. That is the control's answer, and the section below is
where it lands.

The `E3 → E4` column is the relative change in mAP50-95, and it is the reason
this experiment does not say what it was designed to find out.

**The ball splits its two metrics, and that row is the whole project in
miniature.** E3 finds the ball 0.856 of the time at IoU 0.5, but scores 0.466
averaged over IoU 0.5-0.95. The detector knows where the ball is; it cannot put
a tight box around six pixels. Ball *tracking* needs a centre, not a precise
extent, so mAP50 is the number that governs whether the downstream stages work
— and it is far more usable than the headline average suggests. `wicket`
behaves the same way, 0.759 / 0.430, for the same reason: at 20.9 px it is the
second-smallest class.

### E4: mAP said one thing, the error analysis said another — and the error analysis was measured wrong

E4 exists to test one claim, stated before it was run: the ball's median box is
**6.2 px** at 640 and 99.8% of ball boxes are small objects, so ball accuracy is
resolution-limited before the model is chosen — and if that is the binding
constraint, training at 832 px should move **the ball and little else**.

E4 is a better detector. Test mAP50-95 rises 0.6801 → **0.7014**, and it costs
nothing at inference: both models are YOLO11m scored at 960 px, ~9.4 ms/frame
either way. It is the promoted detector on that basis, and E5 has not displaced
it.

**On the aggregate metric, the hypothesis looks unsupported.** The per-class
column shows the gain spread across every class at +2.1% to +5.5% relative — the
ball's +5.5% is the largest, but a resolution bottleneck releasing does not look
like a uniform lift across umpires and keepers, objects hundreds of pixels
across that 640 px was never limiting. `wicket`, the second-smallest class, got
*worse* (−2.8%). And the ball's mAP50 barely moved, 0.856 → 0.861, while its
mAP50-95 rose 5.5%.

**This section used to say the error analysis contradicted that, decisively and
in the hypothesis's favour. It does not. That table was comparing two different
image sizes.**

#### What the previous version claimed

It reported the ball at conf 0.25, E3 against E4: false negatives 38 → 23
(−39%), false positives 19 → 8 (−58%), F1 0.773 → 0.878, and `very_small_object`
failures 62 → 35 (−44%). It described those as the error analysis measuring
"what actually happens at the threshold the system runs at".

Two things were wrong with it, and they pull in opposite directions.

1. **The E3 and E4 columns were not measured at the same image size.** One
   command printed metrics, timings and the error analysis, and each stage
   picked its own — so E3's column came from inference at 640 and E4's from 960.
   Essentially all of the reported gap is that difference. `f586d28` made one
   resolved size govern the whole invocation; the numbers below come from a
   single sweep re-running all five experiments under it.
2. **`conf 0.25` was not the threshold the system runs at.** The pipeline gives
   the ball **0.12** and players 0.35 (`detection.class_conf`), so the class the
   entire argument was about was scored at twice the confidence it is really
   given. `02c4b5d` added a per-class summary at the real operating point, and
   that — not the flat threshold — is the first table below.

#### The measurement, redone

Test split, IoU 0.5, every model at 960 px, ball at **conf 0.12** — the
threshold the pipeline actually gives it:

| Ball, at the operating point | E3 | E4 | E5 |
| --- | --- | --- | --- |
| True positives | 114 | 114 | 114 |
| False positives | 23 | **16** | 30 |
| False negatives | 21 | 21 | 21 |
| Recall | 0.844 | 0.844 | 0.844 |
| Precision | 0.832 | **0.877** | 0.792 |
| F1 | 0.838 | **0.860** | 0.817 |

And at the flat `conf 0.25` the old table used, so the two are comparable:

| Ball, flat conf 0.25 | E3 | E4 | E5 |
| --- | --- | --- | --- |
| True positives | 111 | 112 | 109 |
| False positives | 7 | 8 | 14 |
| False negatives | 24 | 23 | 26 |
| F1 | 0.8775 | 0.8784 | 0.8450 |

**E3 and E4 find the same balls.** Identical true positives and identical false
negatives at the operating point, and within one at the flat threshold. The 39%
drop in missed balls does not exist. What E4 has is **30% fewer false ones** at
the operating point — 16 against 23 — which is a real and reproducible
advantage, just a different and much smaller one than was published.

The same correction applies to the condition buckets. Across all classes,
`very_small_object` failures are **41 for E3 and 35 for E4** — a 15% drop, not
44% — and `small_object` moves the wrong way, 28 → 29.

#### The 640-vs-960 artefact, confirmed rather than assumed

Re-running E3's error analysis at 640 px reproduces the retracted column
exactly: **97 tp, 19 fp, 38 fn, F1 0.7729, and 62 `very_small_object`
failures.** The diagnosis is not an inference from the discrepancy — the old
numbers are recoverable by supplying the old image size, and nothing else
changed.

```bash
python -m cricketvision.detection.evaluate --experiment E3 --split test --errors --imgsz 640
```

**That comparison is worth keeping for its own sake, because it is the
resolution hypothesis appearing somewhere nobody was looking.** The same E3
weights, the same test images, the same threshold, two inference sizes:

| E3, unchanged weights | at 640 px | at 960 px |
| --- | --- | --- |
| Ball F1 (flat 0.25) | 0.7729 | **0.8775** |
| Ball false negatives | 38 | **24** |
| `very_small_object` failures | 62 | **41** |

Inferring at 960 rather than 640 buys E3 a **37% drop in missed balls** with no
retraining at all — a larger effect than any training-time change measured in
this document. The ball really is resolution-limited. It is limited by the
resolution it is *inferred* at, which is nearly free at batch 1 (see *What image
size costs*), rather than the one it is trained at, which cost 96 minutes of
extra GPU time.

#### The E5 control, which is what settles it

E5 is YOLO11l at 640: E3's resolution, more capacity. If capacity rather than
pixels were doing the work, E5 should show E4's improvement.

**It shows the opposite.** E5 is behind E3 on the aggregate on both splits and
on most individual classes — six of seven on validation, five of seven on test.
It has the worst ball precision of the three at the operating point (0.792,
against E3's 0.832 and E4's 0.877), and its `very_small_object` failures go *up*
— 41 → **44**, where E4's went down to 35. A model with roughly 2.3x E3's
parameters, given the same 640 px, recovered none of what 832 px recovered and
lost ground elsewhere.

Its one flattering number is worth naming, because it is the closest thing to a
counter-example here: **E5's ball mAP50-95 on test is 0.474, above E3's 0.466
and just below E4's 0.492.** Capacity does buy a slightly tighter box around the
ball. It does not buy finding one — E5's ball mAP50 is the lowest of the three,
and at the operating point it produces 30 false balls against E4's 16. Tighter
boxes around the balls it finds is precisely the thing ball tracking does not
need.

So the two candidate explanations separate cleanly:

- **Capacity is not it.** E5 tested that directly and failed in the direction
  that mattered.
- **Pixels are it** — but they are worth much less at training time than this
  document claimed, and much more at inference time than it noticed.

#### The honest conclusion

Training at 832 px produces a modestly better ball detector: the same recall as
E3 with 30% fewer false positives at the operating point, and 15% fewer
very-small-object failures. It also lifts every other class, which a pure
resolution effect would not, so E4 is not only a small-object fix. The large
effect this section previously attributed to *training* resolution belongs
instead to *inference* resolution, and both models were already getting it,
because the pipeline runs at 960 regardless.

That reframing costs the section its headline, and it is why the downstream
table below is now the strongest evidence for promoting E4 rather than a
corroboration of it. The retracted numbers are shown rather than deleted: a
measurement that was wrong for a locatable reason is worth more than one that
was quietly replaced.

Two caveats remain:

1. **E4 changes two things**, image size *and* batch (12 → 8, forced by VRAM).
   The confound is small — every run accumulates to a nominal batch of 64 — but
   it is not zero. E5 carries the same kind of change (12 → 6).
2. **The downstream table below is not affected by the image-size artefact**,
   because the pipeline has always run every detector at 960. It is affected by
   the tracker change; see *Delivery segmentation on the reel*.

### What E4 did do, downstream

The detector's job here is to feed a tracker, and that is where E4 earns its
promotion far more clearly than the mAP table shows. On the demo reel, with
identical pipeline code:

| | E3 | E4 |
| --- | --- | --- |
| Raw ball detections | 551 | 538 |
| **Accepted by the motion model** | 224 | **294** |
| **Rejected by the gate** | 256 | **121** |
| Detection rate | 80.5% | **84.6%** |
| Runs too short to use | 6 | **3** |
| **Deliveries found** (of 12 real) | 11 | **12** |
| Deliveries proposed | 16 | **14** |

E4 finds *fewer* ball boxes and gets *more* usable trajectory out of them: the
motion gate rejects less than half as many. That is the difference between a
detector that fires on the ball and one that fires on the ball consistently
enough to reconstruct a flight, and it is why delivery detection goes from
11/12 to **12/12**.

---

### The E1 → E2 augmentation result does not replicate on test

This is the uncomfortable one. It is recorded because the protocol said the test
split would be run once and reported — not run once and reported if it agreed.

| | mAP50 | mAP50-95 | ball mAP50-95 |
| --- | --- | --- | --- |
| E1 → E2 on **validation** | −1.4% | **−5.9%** | **−9.5%** |
| E1 → E2 on **test** | −0.02% | −2.2% | **+0.6%** |

On validation, advanced augmentation cost the ball 9.5% of its mAP, and that was
written up above as a clear negative result with a mechanism attached. On the
held-out test split the overall gap shrinks to a fifth of its size and the ball
difference **reverses sign** — E2 is very slightly ahead.

The mechanism argued above (a 6 px ball erased by `erasing: 0.4` leaves its
label behind, so the augmentation is really label noise) is still plausible, and
E1 is still ahead on the aggregate. But a difference that does not survive a
change of split is not a difference worth having a theory about. The honest
summary is that **this experiment did not separate the two augmentation
presets**: much of the validation gap was split noise, and the test split has
only 136 ball instances — too few to resolve a few points of mAP either way.
Choosing between these presets needs either far more ball annotations or
repeated runs across several seeds.

The earlier section is left standing as written rather than quietly edited,
because the point of fixing the protocol in advance is that the first reading
has to survive contact with the second.

---

### Reproducing this on 16 GB

Worth recording because it cost an hour and is not obvious. On Windows a
PyTorch dataloader worker is a **spawned** process that re-imports torch, so it
costs roughly 430 MB of resident memory before it has decoded a single image.
Ultralytics builds a train loader and a val loader, so `workers: 8` meant
somewhere north of sixteen such processes. Together with the API and the
dashboard dev server that was enough to have the training run killed by the OS
at epoch 87.

`workers` is now **2**, which keeps the whole sweep under about 3 GB of host
RAM, and `train_detector.py --resume` continues an interrupted run from its
`last.pt` rather than starting the hour again. On Linux, where `fork` shares the
parent's pages, the original 8 is fine.

### E1 → E2: advanced augmentation made it worse

The cleanest comparison in the table, and a negative result. E1 and E2 differ in
exactly one thing — the augmentation preset — and every metric moved the wrong
way:

| | mAP50 | mAP50-95 | ball | batsman | bowler |
| --- | --- | --- | --- | --- | --- |
| E1 basic | 0.9308 | 0.6718 | 0.432 | 0.753 | 0.831 |
| E2 advanced | 0.9181 | 0.6320 | 0.391 | 0.724 | 0.781 |
| change | −1.4% | **−5.9%** | **−9.5%** | −3.9% | −6.0% |

**The ball lost the most, and that points at the cause.** The advanced preset
adds `erasing: 0.4`, `mixup: 0.1`, `copy_paste: 0.1` and widens `scale` from 0.4
to 0.6. Random erasing is in there to simulate the ball disappearing behind the
batsman — but the ball's median box is **6.2 px across**, so an erased patch
does not occlude it, it deletes it while its label stays behind. That is not
augmentation, it is label noise, and it is concentrated on precisely the class
that can least afford it. Widening the scale jitter compounds it: a 6 px object
scaled down by 0.6 is under 4 px.

The honest reading is *not* "augmentation does not help". It is that this
preset, tuned for objects of ordinary size, is wrong for an object this small,
and the experiment was worth running to find that out. Anyone repeating it
should try the advanced preset with `erasing: 0.0` and `scale: 0.4` before
concluding anything about mixup or copy-paste.

E3–E5 keep the advanced preset because that is what the pre-registered protocol
says, and changing it now to chase E1's number would be fitting the protocol to
the result. The comparison E3 makes against E2 is still clean.

### Notes

What the numbers above do not show.

**The averages are carried by two classes.** `batsman` and `bowler` account for
479 of E4's 660 true positives on the merged test split, so overall mAP is
substantially a batsman-and-bowler score. `fielder`, `wicket_keeper` and
`umpire` have around 20 test instances each — a single box changes their recall
by five points, and their headline mAP50-95 of 0.71–0.82 should be read with
that in mind. This is why every table here reports per-class figures beside the
average, and why `ball` is discussed separately throughout.

**No validation loss diverged in any of the five runs.** All five ran a cosine
schedule (`cos_lr: true`) with `patience: 30`, and only E1 came close to
triggering it — its best epoch was 66 and the 21 epochs before it was OOM-killed
at 87 produced nothing. The others peak late, which is what a cosine schedule
should do: **E2 at epoch 100, E3 at 99, E4 at 94, E5 at 89.** E4 being converged
by 94 of 100 is what made shortening E5 from 120 epochs to 100 safe.

**The gain in E3 did not come from an over-represented class.** E3 is the first
merged-dataset model, and the four classes it adds are the four rarest; its
mAP50-95 holds level with E1's while scoring more than twice as many classes,
which is the opposite of a class-balance artefact.

### What was tried and did not work

- **Advanced augmentation (E2).** Mosaic, mixup and stronger colour jitter cost
  E1 4.0 points of validation mAP50-95 and did not recover on test. Documented
  above rather than dropped.
- **A larger model at the same resolution (E5).** The control for E4. It is
  behind E3 on the aggregate on both splits, on six of seven classes on
  validation and five of seven on test, and has the worst ball precision of the
  three at the operating point. Capacity was not the constraint.
- **Trusting one command's output as one configuration.** The FPS and error
  analysis in earlier versions of this document were each measured at whatever
  image size their own stage defaulted to, which put E3 at 640 beside E4 at 960
  and produced a large fictitious improvement. Fixed in `f586d28`; the
  retraction is in the E4 section.
- **Reading the error analysis at `conf 0.25`.** The pipeline gives the ball
  0.12. Scoring the ball at twice its real threshold flattered precision and
  hid the one advantage E4 actually has.
- **Assuming a tracker's stock defaults are what the config says.** Ultralytics
  8.4 redefined four of ByteTrack's five thresholds, so every tracking number
  published before `9ec706a` was produced by a tracker the config did not
  describe. Every run now records its resolved thresholds in
  `stages.tracking.tracker`.
- **Reading a 12-shot reel as though it could resolve small differences.** It
  cannot; see *End-to-end shot accuracy on the reel*.

---

## Error analysis

`cricketvision detect-eval --split test --errors` buckets failures by condition
rather than reporting a single average. Every failing prediction on the test
split is recorded with the class, the confidence and an automatically assigned
set of conditions; 40 of them are also written out as annotated crops under
`outputs/detection/<E>/error_analysis/cases/`.

`notebooks/02_detection_analysis.ipynb` reproduces the promoted detector's
column of the first table below, cell by cell, from the same function — it is
the same measurement, not a second one. Until this session it did not: the
notebook calls `error_analysis()` directly, and that function's signature pinned
`imgsz=640` while the notebook's own metrics cell ran at 960, so the notebook
published 63 very-small-object failures where the CLI published 35. Both
defaults now resolve from `detection.imgsz`. It is the same defect as the one
retracted in the E4 section, one caller further out.

The conditions are assigned geometrically and photometrically, not by hand, and
the thresholds are in `_classify_conditions` in `detection/evaluate.py`: object
size as a fraction of frame area, Laplacian variance below 60 for `motion_blur`,
mean crop intensity below 65 for `low_light`, eight or more objects in the frame
for `crowded_scene`, and any overlap with another box for `occlusion_overlap`. A
case can carry more than one, or none.

The three merged-dataset models, on the same 182 test images at 960 px. Counts
are failing cases, so **lower is better in every column**:

| Condition | E3 | **E4** | E5 |
| --- | --- | --- | --- |
| `very_small_object` (box < 0.05% of frame area) | 41 | **35** | 44 |
| `small_object` (0.05–0.2%) | 28 | 29 | 30 |
| `occlusion_overlap` | 8 | 5 | 7 |
| `low_light` | 3 | 4 | 2 |
| `crowded_scene` | 2 | 2 | 2 |
| `motion_blur` | 1 | 4 | 2 |
| No condition assigned | 47 | **38** | 54 |
| **Total failing cases** | 125 | **113** | 138 |

And the same three by class and kind:

| | E3 fn / fp | **E4 fn / fp** | E5 fn / fp |
| --- | --- | --- | --- |
| ball | 24 / 7 | **23 / 8** | 26 / 14 |
| batsman | 24 / 23 | **17 / 18** | 21 / 21 |
| bowler | 3 / 20 | **4 / 13** | 2 / 23 |
| wicket | 4 / 6 | **6 / 7** | 3 / 11 |
| fielder | 0 / 4 | **0 / 6** | 1 / 4 |
| wicket_keeper | 0 / 1 | **0 / 2** | 0 / 2 |
| umpire | 1 / 3 | **1 / 3** | 3 / 3 |

**The single most useful line in the whole error analysis is this one: every
ball the detector misses is a very-small-object failure.** 23 of E4's 23 missed
balls carry the `very_small_object` tag — 22 alone, one with `crowded_scene` —
and the same holds for E3 (24 of 24) and E5 (26 of 26). Not one missed ball is
attributed to motion blur, low light or occlusion. The ball is not lost because
it is moving fast or because a fielder is in front of it. It is lost because at
6.2 px there is not enough of it to find, and that is the constraint the whole
of the E4 section above is about.

The counterpart is that the ball is barely ever *confused* with anything: across
all three models there is exactly one `ball → batsman` misclassification and no
other. The ball's errors are misses and spurious detections, not identity
mistakes — the same pattern the confusion matrix in the README shows, where the
ball's errors go almost entirely to background.

**`bowler` false positives are the largest non-ball error, and they are a
labelling artefact as much as a model one.** E3 produces 20, E5 produces 23 and
E4 produces 13. Read alongside the misclassification counts below, most are the
model calling a distant white-clad figure a bowler on frames where the label set
calls them a fielder, or vice versa — the two classes are separated by role and
position rather than appearance.

Misclassifications — a box in the right place with the wrong class — are rare,
and there are five of them in total across 182 test images. Three recur in all
three models; the two that involve `fielder` are absent from E5, which produces
three misclassifications where E3 and E4 produce five:

| Confusion | E3 | E4 | E5 |
| --- | --- | --- | --- |
| `bowler → fielder` | 1 | 1 | — |
| `batsman → umpire` | 1 | 1 | 1 |
| `umpire → fielder` | 1 | 1 | — |
| `wicket_keeper → batsman` | 1 | 1 | 1 |
| `ball → batsman` | 1 | 1 | 1 |

**Checked against the failure modes predicted before any of this was measured:**

| Predicted | What happened |
| --- | --- |
| Ball missed entirely at release, when it is smallest and fastest | **Confirmed, and it is the dominant failure.** Every missed ball is a very-small-object case. |
| Ball detected on a bright background object | **Confirmed but minor.** 8 ball false positives for E4, and at the operating point the ball's conf 0.12 raises that to 16 — which is the cost of the low threshold and why E4's precision advantage over E3 matters. |
| Umpire classified as fielder | **Confirmed, once each in E3 and E4** (not in E5). Visually similar and geometrically ambiguous, exactly as predicted. |
| Wicket-keeper and batsman confused | **Confirmed, once in each of the three models.** |
| Identity switches when two fielders cross | **Confirmed, 5 within a scene on the reel** — see *Tracking*. Not visible in this table, which scores single frames. |

The one prediction that did *not* hold is the implicit one: that motion blur
would matter. It is tagged on 4 of E4's 113 failing cases and on none of its
missed balls. Broadcast footage is shot at shutter speeds that keep players
sharp, and the ball is lost to size before it is ever lost to blur.

---

## Shot classification

`cricketvision shots-train --arch r2plus1d`

| Architecture | Clip len | imgsz | Epochs | Val accuracy | Test accuracy | Test macro F1 | Params | Train time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cnn_lstm | 16 | 224 | — | — | — | — | — | — |
| r3d18 | 16 | 112 | — | — | — | — | — | — |
| **r2plus1d** | 16 | 112 | 40 | **0.9280** | **0.8920** | **0.8909** | 31.3 M | 122 min |
| timesformer_lite | 16 | 224 | — | — | — | — | — | — |

Best epoch 38 of 40, selected on validation macro-F1; the test split was run
once, at the end, on that checkpoint. The other three architectures are built
and trainable but were not run — GPU time went to the detector sweep.

### Per-class F1

Test split, 25 clips per class, so each F1 is measured on 25 instances.

| Shot | cnn_lstm | r3d18 | r2plus1d |
| --- | --- | --- | --- |
| Cover drive | — | — | 0.923 |
| Defence | — | — | 0.923 |
| Flick | — | — | 0.857 |
| Hook | — | — | 0.875 |
| Late cut | — | — | 0.939 |
| Lofted drive | — | — | 0.857 |
| Pull | — | — | 0.830 |
| Square cut | — | — | **0.783** |
| Straight drive | — | — | 0.960 |
| Sweep | — | — | **0.962** |

### The predicted confusions happened, and they are the only ones that did

The section below was written before the model was trained. It predicted
pull/hook and cover/straight confusion, on the grounds that those pairs differ
by ball height and bat-face angle respectively — what a single side-on camera
resolves worst. The confusion matrix, top pairs:

| Actual | Predicted | Count | Share of that class |
| --- | --- | --- | --- |
| hook | pull | 3 | 12% |
| lofted | pull | 2 | 8% |
| square_cut | cover | 2 | 8% |
| square_cut | sweep | 2 | 8% |
| cover | square_cut | 1 | 4% |
| defense | straight | 1 | 4% |

**hook → pull is the largest single confusion, exactly as predicted**, and
lofted → pull is the same failure: all three are cross-bat or vertical-bat
swings through the leg side separated mainly by contact height. `square_cut` is
the worst class (F1 0.783) and it loses in both directions — to `cover` on one
side and `sweep` on the other — which is what you would expect from a shot
defined by bat angle rather than by body shape.

What did *not* happen is indiscriminate error. The off-diagonal mass is
concentrated in a handful of geometrically adjacent pairs; `straight` (0.960)
and `sweep` (0.962) are near-perfect. That is the distinction the note below
asked for: this is not a model scoring 89% by being excellent at defence and
guessing between the drives.

**Caveat on where these clips come from.** The dataset is 1,750 clips already
trimmed to a single shot each, so this measures shot *recognition* given a
correct temporal window. In the pipeline the window has to be found automatically,
not from a human, and a misplaced window is a failure mode this number does not
capture. `cricketvision score-reel` measures the end-to-end version against the
labelled reel and is the honest figure for the full system.

**Expect confusion between pull/hook and cover/straight.** They differ by ball height
and bat face angle respectively — exactly what a single side-on camera resolves
worst. Report the confusion matrix, not just accuracy: a model that scores 70% by
being excellent at defence and guessing between the drives is not a 70% model for any
purpose that matters.

---

## Ball tracking

Not a standard benchmark, so define the metrics explicitly.

Measured on `data/samples/demo_reel.mp4` — 30 s of real broadcast cricket,
12 held-out clips, 763 frames — with the then-promoted **E3 detector** and the
ball's own detection pass. The fallback-detector column is the same footage
analysed before either existed, and is kept because the difference between the
two is the whole argument for both. **E4 is the promoted detector now**; its
column is in *What E4 did do, downstream* above, and the ball figures there
(538 raw, 294 accepted, 15 trajectories, 84.6% observed, 8 bounces) are
unchanged by the tracker rewiring, because the ball never went through
ByteTrack.

| Metric | Definition | COCO fallback | E3 + ball pass |
| --- | --- | --- | --- |
| Raw ball detections | Frames the detector found a ball in | 78 / 763 | **551 / 763** |
| Accepted by the motion model | Consistent with the ball's flight | 51 | 224 |
| Rejected by the gate | Too far from the prediction to be the ball | 25 | 256 |
| Runs formed | Groups of consecutive-enough detections | 14 | 22 |
| Runs too short | Fewer than 5 points, so not a delivery | 10 | 6 |
| **Trajectories** | Runs long enough to reconstruct | **4** | **16** |
| Detection rate | Observed points / total trajectory points | 59.5% | **80.5%** |
| Bounces detected | Sign changes in the vertical velocity | 0 | 7 |
| Bounce detection rate | Bounces found / bounces present (hand-labelled) | not hand-labelled | not hand-labelled |
| False trajectories | Reconstructed paths not corresponding to a delivery | not hand-labelled | not hand-labelled |

Read the top row before the bottom one in both columns. 4 trajectories from 78
detections is not a 4/4 result; neither is 16 from 551. What changed between the
columns is *how much evidence reached the tracker*, and it changed for two
separate reasons that happen to compound:

**The detector.** A model trained on cricket balls finds them; COCO's "sports
ball" does not, particularly at 6 px.

**The ball stopped being filtered by the player tracker.** This is the larger
and less obvious of the two. Ultralytics' `track()` returns only the boxes
ByteTrack associated into a track, and association is by overlap between
consecutive frames — which a 6-pixel ball crossing ~100 px per frame never has.
So every ball detection was being screened by the one algorithm that provably
cannot follow a cricket ball, before the dedicated ball tracker, with a motion
model built for exactly this, saw any of them. On `cover_0006` the detector
found 78 ball boxes and 25 survived. On the reel, 126 of 551 survived — the
ball's own pass recovered 425.

The gate rejecting 256 of 551 is not a regression from the fallback's 25 of 78.
Most ball detections in broadcast footage are isolated single frames belonging
to no coherent flight, and a larger pool of detections contains more of them;
what matters is that 22 runs formed where 14 did, and 16 survived where 4 did.

---

## Tracking

Same footage: 763 frames, 15 scenes. Three runs of the same pipeline, so the
columns isolate one change each: the **detector** between the first two, and the
**ByteTrack thresholds** between the last two. All three are recorded as
completed analysis jobs in the database, which is where these figures come from.

| Metric | E3, stock tracker | E4, stock tracker | **E4, declared thresholds** |
| --- | --- | --- | --- |
| Raw tracks | 159 | 143 | **98** |
| Tracks after the minimum-length filter | 61 | 74 | **67** |
| Mean track length | 22.7 frames | 23.4 frames | **24.8 frames** |
| Longest track | 67 frames | 73 frames | **73 frames** (no track crosses a cut) |
| Trajectory continuity | 0.932 | 0.940 | **0.945** |
| Fragmentation events | 86 | 70 | **53** |
| Scene cuts detected | 14, giving 15 scenes | 14 | **14, giving 15 scenes** |
| **Probable ID switches within a scene** | 4 | not measured | **5** |
| Hand-overs at a scene cut | 17 (expected: the tracker is reset at each) | not measured | **16** |
| Role assignments below 0.45 confidence | 4 of 61, and flagged as such | not measured | **7 of 67** |
| Role assignment accuracy vs. hand labels | not hand-labelled | not hand-labelled | not hand-labelled |

**The raw track count fell 31%, 143 → 98, and that is the tracker change's
headline.** A longer `track_buffer` (45 rather than the stock 30) keeps an
occluded player's identity alive across the gap instead of retiring the track
and issuing a new id when they reappear, so far fewer tracks are created.
Fragmentation events fall from 70 to 53, mean track length rises, and continuity
rises with them. Fewer survive the minimum-length filter — 67 against 74 — which
is the same fact seen from the other side: the fragments that used to be counted
separately are now one track each.

The two rows marked *not measured* are honest gaps rather than zeros. Identity
switches, cut hand-overs and role confidences are computed in
`notebooks/03_tracking_analysis.ipynb`, which reads the current
`outputs/demo_reel/analysis.json` — so the only stock-tracker values that
survive are the E3-era ones, two changes away from the last column. **Do not
read 4 → 5 identity switches as the tracker change's effect**; it spans a
detector change as well, and the isolated number was not captured before the
file was overwritten.

That caveat aside, the direction is what a longer buffer predicts on both sides:
a track held open through an occlusion is a track that can be handed to the
wrong player when two cross. Whatever the isolated figure is, more identity
switches is the cost this change was always going to carry, and 31% fewer
fragments is what it buys.

Distinguishing the two kinds of discontinuity is the point. A track ending
exactly where another begins is the signature of an identity switch *and* of a
deliberate reset at a cut, so counting them together reports the cut detector
working as a tracking failure — which is what the first version of
`notebooks/03` did.

Role assignment is the piece most worth checking by hand. It is geometric, and
the geometry assumes a roughly side-on or behind-the-arm camera — a
square-of-the-wicket angle will degrade it, and the confidences should reflect
that.

---

### End-to-end shot accuracy on the reel

The shot classifier scores **89.2%** on its own held-out test split, where every
clip is pre-trimmed to one shot. In the pipeline the window has to be found
without a human, and that is a different — harder, and more honest —
measurement:

| | Current | Previous three configurations |
| --- | --- | --- |
| Labelled shots in the reel | 12 | 12 |
| Predictions that overlapped a labelled shot | 17 | 17 |
| False positives (overlapped no labelled shot) | **0** | 0 |
| Missed segments (no prediction overlapped) | **0** | 0 |
| Accuracy over matched predictions | **58.8%** (10/17) | 64.7% (11/17) |
| **Accuracy over all labelled shots** | **58.3%** (7/12) | 66.7% (8/12) |

**66.7% held across three upstream configurations and then broke on the
fourth.** E3 with every window swept blindly, E3 with contact-driven windows,
and E4 with both all returned the same 8 of 12. Wiring the ByteTrack thresholds
`configs/inference.yaml` had always declared — the fourth configuration — moved
it to 7 of 12.

The causal chain is short and visible in the artefacts. A longer `track_buffer`
holds player tracks through occlusion, which changes where the event chain sees
a bat contact: **bat contacts go 7 → 9**, so windows built from events go 6 → 8
and total shot windows 18 → 19. One more window is proposed, the windows that
already existed shift, and one shot that had been landing on the right side of a
classifier boundary stops doing so.

**This is worth stating plainly: the change was an unambiguous improvement to
tracking and it made the end-to-end number worse.** Fragmented tracks fell by a
third, continuity rose, delivery segmentation held at 12/12 — and shot accuracy
fell 8.4 points. The two are not in conflict. The classifier is being handed
slightly different 16-frame windows, and at 89.2% single-clip accuracy it is
close enough to its own decision boundaries that a window shifting by a few
frames can flip a call. That is a statement about how thin the margin is on a
12-shot sample, not evidence that better tracking hurts.

**Do not read 66.7% → 58.3% as a regression of eight percentage points.** It is
one shot out of twelve. The 95% confidence interval on 7/12 runs from roughly
32% to 81%, and 8/12 sits inside it; so does 7/12 inside the interval for 8/12.
Both numbers are the same measurement to within the resolution the reel can
offer, which is the real finding — **a 12-shot reel cannot resolve differences
of this size**, and it has now been asked to four times.

The gap between 89.2% and 58.3% is the cost of automatic temporal segmentation
plus that sampling noise, and it is the honest number for the full system. The
confusions are the same ones the classifier makes on its own test split —
`straight → defense` (3 windows), `hook → pull`, `flick → straight`,
`late_cut → sweep`, `cover → square_cut` — rather than new ones introduced by
the windowing. `defense` (3/3) and `lofted` (2/2) are still called perfectly.

The second number is the one to quote. The first is computed only over windows
the pipeline proposed and rises as the system proposes fewer; the second counts
each labelled shot once, judged by the prediction covering it most, so a
delivery split into three windows still counts once.

**What this actually establishes is that the next measurement has to be a bigger
one.** More labelled reel is worth more than any further upstream change,
because the pipeline can no longer be told apart from itself at this sample
size. That is a different conclusion from "the ceiling is the classifier", which
is what the stable 66.7% was previously read as supporting, and it is better
supported: the classifier's 89.2% on pre-trimmed clips and the pipeline's
58–67% on found windows differ by far more than the interval above, so the
segmentation cost is real even though its exact size is not resolved here.

### Delivery segmentation on the reel

The step underneath that number, measured on its own. Each source clip in the
reel is exactly one delivery, so the sidecar's frame ranges *are* delivery
boundaries — this needs no labelling beyond what already exists, and it
separates "did the event chain find the delivery" from "did the classifier name
the shot".

| | E3, stock tracker | E4, stock tracker | **E4, declared thresholds** |
| --- | --- | --- | --- |
| Real deliveries (one per source clip) | 12 | 12 | 12 |
| Deliveries proposed | 16 | 14 | **14** |
| **Deliveries found** | 11 / 12 (91.7%) | 12 / 12 | **12 / 12 (100%)** |
| Missed | 1 (segment 4, a square cut) | none | **none** |
| Split across more than one window | 5 segments | 2 | **2** |
| **Windows spanning a scene cut** | **0** | **0** | **0** |
| Start boundary offset, mean | +8.5 frames (+0.34 s) | +7.2 frames | **+7.2 frames (+0.29 s)** |
| End boundary offset, mean | −4.5 frames (−0.18 s) | −6.8 frames | **−6.8 frames (−0.27 s)** |

The first two columns run identical pipeline code and differ only in the
promoted detector, so the delivery-recall gain from 11/12 to 12/12 is
attributable to E4.

**The third column is the same measurement after `9ec706a` wired the five
ByteTrack thresholds `configs/inference.yaml` had only claimed to set** — four
of which differed from what was actually running, because Ultralytics 8.4
redefined the stock defaults. Every published tracking number in this repository
predated that wiring and had to be re-measured against it.

**Delivery segmentation came through it unchanged, to the frame.** Same 14
proposed, same 12 found, same 2 split, same zero spanning a cut, and offsets
identical at +7.2 and −6.8. That is not a foregone conclusion — the same change
moved raw track count from 159 to 98 and end-to-end shot accuracy by a whole
shot — and it is the strongest evidence in this document that delivery
segmentation is driven by the ball's own trajectory pass rather than by player
tracking. The ball tracker has its own motion model and never saw ByteTrack's
thresholds; the deliveries inherit that independence.

**Read the offsets with their floor in mind.** A segment boundary is where the
source dataset trimmed the clip, not the frame the bowler released the ball, so
a perfectly timed delivery does not score zero — a clip opens before release and
closes after the shot. What the offsets establish is alignment and *sign*: every
proposed delivery begins inside the clip that contains it (+7.2 frames on
average) and ends at or before its end, which is the shape a correct
segmentation has. They are not errors against a true release frame, and this is
not a substitute for hand-labelling one.

**One number here is exact rather than approximate.** The reel's boundaries are
hard cuts between unrelated broadcasts, so a delivery window spanning one is
describing two different matches as a single delivery and is wrong with no
interpretation required. Zero of the 14 do, in all three columns. That is the
same guarantee the tracker has held since scene-cut handling was fixed, now
measured at the delivery level as well as the track level.

The cost side is where the work is: 14 windows for 12 deliveries, with 2
deliveries split in two, and 19 shot windows on top of those. Over-splitting is
what separates the accuracy-over-matched number from the
accuracy-over-all-shots number, and it is the largest lever on end-to-end shot
accuracy that is not the classifier. It is also, at 58.8% against 58.3%, a lever
that is currently doing almost nothing — the two numbers have converged as the
system has proposed fewer duplicate windows, which is what a shrinking
over-split should do.

Reproduce with:

```bash
python scripts/score_reel.py     --labels data/samples/demo_reel.labels.json     --analysis outputs/demo_reel/analysis.json
```

**What is still not measured**: bounce frames. The reel's sidecar says which
clip a frame belongs to, not when the ball pitched, so the 7 detected bounces
have nothing to be scored against.

---

## Speed validation

The only honest way to validate speed is against a known measurement.

| Source | Reported km/h | System km/h | Error | Notes |
| --- | --- | --- | --- | --- |
| Broadcast speed gun overlay | — | — | — | not yet done |

Without such a reference, speed is only comparable *within* one video, and the
calibrated km/h figures remain unvalidated even when they look plausible. Record that
rather than treating a reasonable-looking number as confirmation.

### What *has* been validated: the geometry underneath it

A speed in km/h is a pixel displacement multiplied by a scale the homography
supplies, so an error in the homography is an error in every speed. That scale
*can* be checked without a speed gun, by measuring a pitch marking the
calibration did not use.

`models/pitch_calibration_cover_0006.json` was fitted to the four
popping-crease/return-crease intersections in
`data/samples/cover_0006.points.json`. The ODI **wide guide marks** are 0.89 m
either side of middle stump — 1.78 m apart — and were held out of the fit:

| Held-out measurement | Expected | Measured | Error |
| --- | --- | --- | --- |
| Wide marks, bowler's (near) end | 1.78 m | 1.776 m | **−0.2%** |
| Wide marks, striker's (far) end | 1.78 m | 1.714 m | −3.7% |

The near end is the better check: it occupies more pixels, so reading its
landmarks off a 720p broadcast frame costs proportionally less. The far end's
−3.7% is consistent with a one-to-two-pixel error in clicking a blurred line
200 px long, and it bounds the accuracy of hand-placed landmarks at this
resolution.

This validates the *scale*, not the *speed*. A ball in flight is above the
plane the homography maps, so it still projects as though it were on the ground
and reads as further down the pitch than it is. That is a separate error, it is
in the direction of over-stating speed, and only a speed gun will size it.

### How large that error gets, measured

Large enough to be self-refuting, which is at least useful. On `cover_0006` —
the one calibrated clip — the reconstructed trajectory projects onto the ground
plane at **2,736 px/s → 9,849 km/h**. Not a noisy estimate of a fast delivery:
evidence that the ground-plane assumption does not hold for this trajectory,
which is a bowler's-end camera looking down the pitch, where a ball in the air
near the far end covers metres of apparent ground per pixel.

So the system refuses rather than publishes. Above 200 km/h — comfortably clear
of the fastest delivery ever bowled and of a ball off the bat — no km/h figure
is reported for that trajectory, the px/s figure stands in its place with the
unit that belongs to it, and the reason is recorded in the payload
(`calibration_rejected`) rather than left as a blank the reader will misread as
an uncalibrated camera. Line and length stay calibrated in the same run,
because a bounce really is on the ground plane.

What this does not do is fix the estimate. A single ground-plane homography
cannot recover the height of a ball in flight; the refusal marks the boundary
of what one camera and one plane can support, and everything inside that
boundary is still unvalidated against a speed gun.

---

## Shot-boundary detection

Measured on the demo reel, whose eleven stitch points are known exactly from its
sidecar. The other three boundaries were found by the detector and confirmed by
eye: they are genuine cuts *inside* the source broadcasts — a close-up cutting to
a wide shot, same match, same scorecard — so they are true positives, not errors.

| Metric | Value |
| --- | --- |
| Known stitch boundaries | 11 |
| Recall at ±2 frames | **11 / 11** |
| Additional cuts found | 3 (all verified genuine) |
| False positives | **0** |
| Median frame-to-frame histogram correlation | ~0.995 |
| Minimum (at a cut) | −0.037 |
| Frames compared | 762 |

The median is approximate to a hundredth: it is recovered from a 100-bin
histogram rather than by keeping a score for every frame, because a full match
is hundreds of thousands of frames and no decision here needs more resolution
than that.

The gap between 0.998 and −0.037 is why the threshold (0.6) is not delicate: a
continuous shot and a cut are not close together on this measure. What the
threshold really guards against is a camera pan, which is why the comparison is
over hue/saturation histograms rather than pixels — see `docs/limitations.md`.

---

## Runtime

Demo reel, 763 frames at 1280x720, RTX 3080 Ti, **E4** detector at 960 px with
every stage enabled — pose, shot classification, the ball's second detection
pass and the annotated video.

| Stage | Time per 1000 frames | Share |
| --- | --- | --- |
| Decode + detection + tracking + ball pass | 25.1 s | **59.1%** |
| Render, pose and shots (pass 2) | 16.1 s | 37.8% |
| Ball reconstruction | 1.2 s | 2.9% |
| Analytics, roles, events | 0.1 s | 0.2% |
| **Total** | **42.5 s** | 100% |

**32.4 s to analyse 30.5 s of video: 0.94x realtime**, everything on. An earlier
version of this table read 257 s per 1000 frames for detection alone, and the
difference is not a faster model — it is the same model, at the same image
size, no longer paying for a deprecated argument. Ultralytics 8.4 re-resolves
`half=` on every `predict` call, at ~88 ms per frame against ~11 ms of actual
inference. Passing `quantize=16` instead removed roughly eight times the
inference cost from every frame of every run. It was found in the FPS
benchmark, which reported 10 FPS for a model Ultralytics' own timer clocked at
9 ms — but the benchmark was only where it was *visible*.

Detection still dominates, and the second pass is now a real fraction rather
than a rounding error, because it is doing pose and shot classification on a
run where both models exist. Shot-boundary detection is a downscaled histogram
per frame and does not register in this table.

The two-pass design is why render is a separate row: pass one decodes and
detects, pass two decodes again only for the frames pose or shots actually
need. Skipping the annotated video removes that pass entirely.

### What image size costs

`benchmark_fps` measures a single 1080p frame end to end. At batch 1 the answer
barely moves with image size, and reading that alone would be a mistake. The
promoted E4 weights, batch 1 averaged over 8 runs of 100 frames and batch 16
over 5 runs of 10, with nothing else running on the machine:

| imgsz | batch 1 | batch 16 |
| --- | --- | --- |
| 640 | 8.71 ms ± 0.08 (115 FPS) | 2.50 ms ± 0.01 (401 FPS) |
| 832 | 9.41 ms ± 0.07 (106 FPS) | 4.25 ms ± 0.10 (235 FPS) |
| 960 | 9.47 ms ± 0.09 (106 FPS) | 4.90 ms ± 0.00 (204 FPS) |

At batch 1 a frame is dominated by fixed per-call overhead — preprocess,
letterbox, NMS, the Python round trip — and the GPU is idle for most of it, so
**2.25x the pixels costs 9%**. Batched, the same three sizes separate cleanly:
640 → 960 costs **1.96x** against 2.25x the pixels, close to proportional.
Video is processed frame by frame, so the batch-1 column is what this pipeline
pays and the batch-16 column is what resolution actually costs. E4 is spending
the second one.

**The batch-1 column has to be averaged to mean anything, and that is the whole
lesson of it.** An earlier attempt at this table, measured once per size on a
machine that was doing something else, put 832 px *slower* than 960 — which is
not a fact about the model, it is what happens when the quantity being measured
is smaller than the noise around it. The standard deviations above are what a
quiet machine looks like; a single reading on a busy one moves by more than the
entire 640-to-960 effect.

**This is also the table that explains the FPS caveat in the test-split section
above.** Those figures were re-measured at 960 having previously been taken at
640, and they went *up* rather than down. With a 9% resolution effect at batch 1
and measurement sessions that can differ by more than that, an 8–15% move
between them is noise with a small signal buried in it — which is why the sweep now measures all
five experiments consecutively under one resolved size, and why the batch-1
figures should be read as "around 100 FPS, comfortably above the 30 a video
needs" rather than compared with each other to the unit.

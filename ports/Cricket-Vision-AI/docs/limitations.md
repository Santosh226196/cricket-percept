# Limitations and how the system handles them

Spec section 57 asks for limitations to be documented rather than hidden. This
document goes further: for each limitation it states what the system actually does
about it, because a limitation that is merely written down but silently violated in
the output is worse than one that is enforced in code.

---

## Single camera

**The limit.** One view cannot recover true 3D positions. Depth is inferred from
apparent size and scene geometry, never measured.

**What the system does.** Every position is documented as image-plane pixels. The
pitch homography maps the *ground plane* only, and its output notes say so: a ball in
flight is projected as though it were rolling along the pitch, which is a reasonable
approximation after the bounce and an over-estimate for a ball high in the air.

---

## Speed without calibration

**The limit.** A pixel displacement corresponds to a different real distance
depending on how far the object is from the camera. Pixel velocity is not km/h.

**What the system does.** Speeds are returned as `Estimate(value, unit="px/s",
calibrated=False)`. The API never emits a km/h figure without a homography; the
dashboard renders uncalibrated values in a distinct colour with an "estimate" badge;
the bowling summary carries an explicit note. Line and length classification is
absent entirely rather than approximated, because "good length" is a distance in
metres and there is nothing to measure it against.

**How to remove it.** `cricketvision calibrate --video match.mp4`. The calibration
records its own reprojection error and warns when the residual is high.

**What a calibration still does not fix.** A homography maps the *ground plane*.
A ball in flight is above it, so it projects as though it lay on the ground and
reads as further down the pitch than it is — which over-states speed, by more the
higher the ball is. Calibration converts px/s into km/h honestly; it does not make
the km/h a measurement of the ball's true speed through the air.

**How large that over-statement gets, and what happens then.** On `cover_0006`,
the one calibrated clip here, the ground-plane projection of the reconstructed
trajectory implies **9,849 km/h**. The camera looks down the pitch from the
bowler's end, so a ball in the air near the far end covers metres of apparent
ground per pixel, and the projection stops being a noisy version of the answer.

Above 200 km/h — clear of the fastest delivery ever bowled, and of a ball off
the bat — the system publishes no km/h figure for that trajectory. The px/s
estimate takes its place, with the unit that belongs to it, and the payload
carries `calibration_rejected` with the number that triggered it: a bare
missing value would read as "the camera was not calibrated", which is a
different fact about the video. Line and length stay calibrated in the same
run, because a bounce really is on the ground plane.

This is a floor on wrongness, not a correction. Between "obviously impossible"
and "correct" lies a range of plausible-looking over-estimates that this check
cannot catch and only a speed gun can size.

**A caution about the landmarks.** The four popping-crease intersections are the
easiest points to identify, and they are *not* on the stump lines: a popping
crease is 1.22 m in front of its stumps, so the two creases are 17.68 m apart
rather than 20.12 m. Treating them as the stump lines fits perfectly, reports a
near-zero reprojection error, and inflates every distance and every speed by 14%.
`PITCH_LANDMARKS` places them correctly; the point of recording it here is that
this class of error is invisible in the calibration's own diagnostics, so the
only check is an independent measurement — see the held-out wide-mark validation
in `docs/experiments.md`.

---

## Occlusion

**The limit.** The ball disappears behind the batsman, the bowler's body and
fielders. Players overlap and swap identities.

**What the system does.** Short ball gaps are interpolated; every filled point is
flagged `interpolated: true`, drawn hollow in both the overlay and the trajectory
plot, and excluded from speed calculations. `detection_rate` reports the observed
fraction and is displayed as prominently as the trajectory itself, because a path
that is 40% reconstructed looks exactly as smooth as one fully observed. Gaps longer
than the configured maximum split the trajectory instead of being bridged.

---

## Ball detection is the hard case

**The limit.** A cricket ball is small, fast, motion-blurred, and sometimes the
same colour as the background or the sightscreen. In this project's own training
data its median box is **6.2 px** across at 640 and 99.8% of ball boxes are small
objects by the COCO definition, so at 640 the ceiling on ball accuracy is set by
the input resolution before the model is chosen at all.

**What the system does.** The ball gets its own detection confidence threshold,
its own detection *pass*, its own Kalman-filtered tracker, and candidate scoring
against a motion prediction rather than greedy nearest-neighbour matching. On
the fallback COCO detector this will usually fail — COCO's "sports ball" is a
football, not a cricket ball — and the capabilities endpoint reports that
plainly.

**Why the ball needs its own detection pass.** Ultralytics' `track()` returns
only the boxes ByteTrack associated into a track, and association is by overlap
between consecutive frames. A 6-pixel ball crossing ~100 px per frame has none:
its box in frame *n* does not touch its box in frame *n+1*. So for as long as
ball detections came out of the tracked pass, they were being screened by the
one algorithm that provably cannot follow a cricket ball — before reaching the
tracker written for exactly this problem, which associates against a motion
model instead of an overlap. Measured on `cover_0006`, 78 ball detections
became 25; on the demo reel, 551 became 126.

The ball now runs an untracked pass of its own, restricted to its class, at its
own threshold, and that pass is authoritative for the ball. Players still come
from ByteTrack, which is good at people. The cost is a second forward pass per
frame — about 11 ms here — and `ball.detection_pass: false` turns it off.

Whether or not a trajectory is reconstructed, the pipeline accounts for where
the detections went. `job.stages.ball` reports how many were
found, how many the motion model accepted, how many it rejected as too far from
its prediction, how many runs of consecutive frames they formed, and how many of
those were shorter than a delivery. That distinction is the whole diagnosis —
detections scattered one per scene are a detector problem no tracker can fix,
whereas detections rejected in bulk by the association gate mean the gate is
wrong — and the dashboard shows it on a successful run too, because "16
trajectories from 551 detections" deserves the same accounting as "none".

---

## Edited footage

**The limit.** Real cricket video is cut. A broadcast goes to a replay, to a
side-on angle, to the crowd and back; a highlights package is nothing but cuts.
Across a boundary the same track ID continues onto a different person in a
different place, and nothing downstream can tell.

This is not cosmetic. Before it was handled, a thirty-second reel of twelve
clips reported one player covering **48,100 px** — about thirty-eight frame
widths — because each cut contributed a jump. Role assignment was decided by
averaging twelve different people's positions, and the ball tracker, trying to
fit one continuous flight across fourteen scene changes, produced **no
trajectory at all** from 78 real ball detections.

**What the system does.** It detects shot boundaries and treats each as a hard
break: the tracker is reset, track IDs are renumbered so the two sides can never
share one, and ball trajectories are split rather than bridged. Cuts are
reported in `job.stages.scene_cuts`.

Detection compares consecutive frames' hue/saturation histograms rather than
their pixels, because a camera pan changes most pixels while leaving the colour
distribution intact — comparing pixels would call every pan a cut and reset the
tracker several times per delivery. On the twelve-clip reel it found all
fourteen real boundaries (the eleven stitch points plus three cuts inside the
source broadcasts) with no false positives, and the same footage went from 0 to
4 ball trajectories, 0 to 8 events and 0 to 4 deliveries.

Roles follow the same rule. They are exclusive *within a scene* — one batsman,
one bowler, one keeper — so an edited video is assigned shot by shot. Assigning
once over the whole video rations the exclusive roles across it: on the
fourteen-cut reel that gave **1 batsman, 1 bowler and 88 fielders**, because
thirteen real batsmen lost a greedy contest for a single label. Per shot it
gives 12 batsmen, 15 bowlers, 14 umpires and 13 keepers, which is what fifteen
independent cricket scenes should produce.

Cut detection runs on every decoded frame, before `--frame-skip` drops any. It
is a downscaled histogram and costs almost nothing, whereas comparing frames ten
apart would compare images a third of a second apart — by which point a fast pan
no longer resembles the frame before it and every pan becomes a cut. A boundary
landing on a skipped frame still breaks the trajectory and resets the tracker at
the next frame actually processed.

Shot-classification windows are clamped the same way. A clip that jumps scene
half way through contains two shots, and a video model asked to name the shot in
it returns one confident label — which nothing downstream could tell apart from
a real answer.

**What it still does not fix.** A player who leaves and re-enters across a cut
is two tracks, not one, and the system does not claim otherwise — re-identifying
people across cuts is person re-identification, which this project avoids on the
privacy grounds in spec §58.

---

## Similar-looking shots

**The limit.** A pull and a hook differ mainly in the ball's height at contact. A
cover drive and a straight drive differ by a small change in bat face angle. These
are exactly the distinctions a single side-on camera resolves worst.

**What the system does.** The classifier returns the full probability vector, not
just the argmax, and the dashboard shows the top-k breakdown. Confidence drives the
opacity of the shot strip, so a wall of shots is not read as a wall of certainty. Any
shot label can be corrected by hand, and a corrected label is marked as confirmed
ground truth rather than keeping a stale model confidence beside it.

---

## Shot classification needs its own window, and finding one costs accuracy

**The limit.** Unlike detection, there is no pretrained model for cricket shots
to fall back on, so without a trained checkpoint the stage has nothing to run.
And with one, the accuracy it reports on its own test split is not the accuracy
the pipeline achieves: every clip in that split is pre-trimmed to exactly one
shot, while in the pipeline the window has to be found automatically.

Finding one is harder than it sounds, and for most of this project's life it was
not being done the way the code appeared to do it. The window is meant to come
from a detected bat contact, and bat contact fired on *no* delivery in any run
until it was fixed — so every window was a sweep every `stride_frames`, which
lands two windows on most deliveries and asks the classifier to name the same
shot twice. Contact detection needs a reconstructed ball trajectory that reaches
the batsman, and on the demo reel it fires nine times across **seven of the
twelve** labelled shots — two shots draw two contacts each, and none of the nine
falls outside a labelled shot. The other five deliveries are still swept, per
scene, which is where the duplicate windows come from.

**What the system does.** Without weights the stage is skipped — it does not
load random weights and emit labels, because a fabricated "Cover Drive 34%" is
worse than no prediction. `/api/capabilities` reports
`shot_classification.available: false` with the reason, and the dashboard
explains the empty chart instead of just showing one.

With weights, both numbers are reported and the harder one leads.
`cricketvision score-reel` scores a run against the demo reel's ground-truth
labels and prints accuracy over all labelled shots, not only over the windows
the pipeline happened to propose — the latter rises as the system proposes
fewer, which makes it exactly the wrong number to optimise. On this reel the
trained classifier scores **89.2% on its own test split** and **58.3% end to
end** — 7 of 12. Both appear in `docs/experiments.md`, and the second is the one
quoted as the system's result.

**That second number is 7 shots out of 12 and should be read that way.** It was
8 of 12 across three earlier upstream configurations and moved by one shot when
the ByteTrack thresholds were corrected — a change that improved tracking on
every other measure. The 95% interval on 7/12 spans 32–81% and contains 8/12, so
the reel cannot distinguish the two. A twelve-shot reel is a real limit on what
this project can claim about end-to-end accuracy, and it is a sharper limit than
anything about the models.

---

## The release frame is not observable, so a delivery starts where the ball does

**The limit.** `delivery_start` is meant to fire on a release signature — the
ball nearly stationary in the bowler's hand, then accelerating away. On the demo
reel that branch fires on **none of the 14 deliveries**. The cause is not the
threshold; it is that the ball at release is the hardest instance of the hardest
class. It is six pixels across, against a moving arm, at the far end of the
pitch, and about a quarter of the first five points of a typical trajectory are
interpolated rather than observed. The code refuses to read a release out of an
invented point, for the same reason it flags interpolated points everywhere
else, so the frames that would carry the signature are exactly the ones it will
not use.

**What the system does.** It falls back to the first frame of the trajectory,
emits the event at confidence **0.30** rather than 0.55+, and records
`note: "Inferred from trajectory start; no clear release signature"` in the
event's own metadata. Every `delivery_start` on the reel carries that note. The
number is not dressed up as a detection.

This is also the explanation for the delivery boundary offsets in
`docs/experiments.md`: a delivery begins **+7.2 frames** into its clip on
average because that is where the ball first became detectable, not where the
bowler let go of it. Reading that as late detection rather than as a timing
error is the correct interpretation.

**Why it is not tuned away.** Relaxing the "genuinely slower" test until the
branch fires on this reel would make the confidence say 0.55 without making the
evidence any better, and would be fitted to twelve deliveries from one dataset.
An honest 0.30 with a stated reason is worth more than a tuned 0.55. Measuring
release timing properly needs footage where the ball is resolvable in the
bowler's hand — a higher-resolution or closer camera — not a different constant.

---

## Runs cannot be inferred

**The limit.** The system does not read scoreboards. Whether a shot went for four,
two or none is not reliably visible in the frames it analyses.

**What the system does.** `Delivery.runs` is nullable and *never* populated by the
vision pipeline. Every run-dependent metric — strike rate, average runs per shot,
boundary percentage, dot percentage, economy, the outcome model — is `None` until a
human supplies runs, and reports the coverage it was computed from when only some
deliveries are scored. The dashboard shows `—` with an explanation. Zero is never
substituted for unknown, because a zeroed strike rate is a fabricated scorecard.

Runs are supplied through `PATCH /api/videos/{id}/deliveries/{n}` or the Deliveries
tab.

---

## Boundaries are candidates

**The limit.** Whether a ball reached the rope is usually outside the frame.

**What the system does.** Emits a `boundary` event at low confidence with a note
stating it is a candidate only — the ball left the frame at speed, and nothing more
than that was observed.

---

## Dataset bias

**The limit.** The public training data does not represent every ground, uniform,
light condition or camera angle. Amateur footage, subcontinental grounds, night
matches and unusual angles are all under-represented relative to the broadcast-style
frames that dominate the sources.

**What the system does.** The evaluation includes an error analysis bucketed by
condition — motion blur, small objects, crowding, low light — rather than reporting a
single average that hides where the model fails. The dataset build writes per-class
statistics and annotated sample grids so imbalance is visible before training, and
warns on severe class imbalance.

**Note.** The pitch-side model of "the bowler runs down the pitch axis" assumes a
roughly side-on or behind-the-arm camera. A square-of-the-wicket camera will produce
worse role assignments, and their confidences will reflect that.

---

## The technique score is a prototype

**The limit.** Its thresholds are general coaching guidelines, not validated against
expert assessment, and are derived from a single uncalibrated camera.

**What the system does.** Returns `validated: false` in every payload, carries an
explicit note, and is labelled "unvalidated" wherever it is displayed. Its confidence
is gated by pose completeness, so a score computed from half-visible keypoints is not
presented as firmly as one from a clean view. The intended use is tracking one player
against their own past footage, not ranking players against each other.

---

## Cross-video player identity

**The limit.** Track IDs are per-video. Statistics cannot accumulate across videos
without knowing that track #3 here is the same person as track #7 there.

**What the system does.** Requires a human to link them. Matching people across
videos by appearance would be person re-identification, which this project avoids on
the privacy grounds set out in spec section 58. The manual link is a deliberate
design decision, not a missing feature.

**The same applies within one edited video.** Roles are assigned per scene, so a
highlights reel produces a batsman track per clip — 28 of them on the demo reel.
The batting summary still aggregates every classified shot under the single
highest-confidence batsman track and labels the panel with that track's id, so
on edited footage "Batsman #155, 18 shots" means the batting in this video, not
that one person's.

That is deliberate rather than unnoticed. Splitting the summary per track would
be correct for a highlights reel and worse for the case this system is built
for — a training video of one player, where every scene cut creates a new track
for the same human and a per-track split would report twelve batsmen who faced
one ball each. Aggregating is the right default; the label overstates it, and
linking tracks to a person is the manual step above.

---

## Statistical power

**The limit.** A single short clip yields a handful of deliveries. Any test run over
five rows is noise.

**What the system does.** The statistics layer returns an explicit *insufficient
data* result with the reason and the threshold it needs, instead of a p-value
computed from too few rows. The outcome model refuses to fit on small tables, and
when it does fit it reports cross-validated accuracy beside a majority-class
baseline — a model that cannot beat "always guess the most common outcome" has
learned nothing, and the report shows that rather than a flattering bare accuracy.

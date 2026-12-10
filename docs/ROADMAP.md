# Cricket Percept roadmap

Last updated: 8 December 2026.

This roadmap assumes the kit a player actually has: **one phone, a bat and a
ball**. No radar, no sensors, no second camera, no bowling machine. Any later
hardware support stays optional.

Each phase lists what to build, how to test it, and what "done" means. Tests
come in three kinds:

- **Unit**: automatic, run by `npm test` (web) or `unittest` (service).
- **Clip**: a recorded video with known answers, kept in a test set and
  re-run after every change.
- **Field**: done outdoors or in the nets with a tape measure and a friend.

---

## Where the project is today

| Area | State |
|---|---|
| Ball tracking (browser and Python) | Works on a fixed phone camera. Depth comes from ball size, so it is noisy past about 20 m. |
| Bowling: pace, line, length, swing | Works. Pace is projected to the crease. |
| Batting: direction, exit speed, launch, carry | Works when the post-contact flight is seen for about 5 or more frames. |
| Run prediction and shot projection | New: physics flight, bounce, roll and fielder intercept (`web/src/lib/runPredict.js`). Fielder levels are hand-tuned, not measured. |
| Run calculator (drag on the ground) | New. Works without any video. |
| Nets mode | New. Uses the first 0.5 s and stops at a net bounce-back. |
| Match centre, wagon wheel, pitch map, scorecard | Works. Data lives only in the browser (localStorage). |
| Bowling machine relay | Optional, `service/machines/`. Not needed for one-phone use. |
| Tests | 168 web tests, 47 Python tests, all passing. |

Biggest risks:

1. **No ground truth.** We have never compared predicted runs, carry or
   direction against real measured shots. The tests check the maths, not
   reality.
2. **Depth from one camera.** Distance and height come from how big the ball
   looks. Small errors there become large errors in carry.
3. **Hand-tuned fielders.** Reaction, speed and throw values are sensible
   guesses.
4. **Licensing.** Ultralytics YOLO is AGPL-3.0. Fine for personal use. A paid
   or closed product needs an Ultralytics licence or a different model.
5. **Data loss.** Clearing the browser deletes every session.

---

## Phase 0: Lock in what works

Build:
- Commit the current branch (`fix/missing-machines-module`) and merge it.
- Add a `docs/` folder (this file) and link it from the README.
- Add a short "How to film" card in the app: phone height, distance and which
  end to film from, for nets and for open ground.

Tests:
- Unit: the full suite passes (`cd web && npm test && npm run build`, then
  `python3 -m unittest discover -s service -p 'test_*.py'`).
- Smoke: start `run-all.sh`, record one ball on the phone, and see the
  projection card appear.

Done when: `main` builds cleanly and a new user can get a projection from one
recorded ball by following the README alone.

---

## Phase 1: Ground truth

The most important phase. Without measured results nothing else can be tuned.

Build:
- **Truth entry on each ball**: after a shot, type what really happened:
  where it landed (pace it out or use a tape), where it stopped, real runs,
  caught or not. Store it next to the prediction.
- **Accuracy page**: for every ball that has truth, show predicted vs real:
  direction error in degrees, carry error in metres, runs exact or off by
  one, and a simple chart over time.
- **Export**: download all balls plus truth as JSON or CSV, so they can feed
  the test set below.

Field test plan (one afternoon, two people):
1. Mark the striker's stumps. Put cones at 10, 20, 30 and 40 m on the
   straight, cover, mid-wicket and square lines.
2. Fix the phone on a tripod or a bag behind the bowler at chest height.
   Record 40 shots: 10 ground drives, 10 lofted drives, 10 pulls and cuts,
   10 big hits.
3. For each shot write down the landing cone (nearest 5 m), the stopping
   point and the side.
4. Repeat the same 40 in the nets with the phone behind the bowler.

Targets for the first version (to revise once the data is in):

| Measure | Target |
|---|---|
| Side correct (off or leg) | 95% of shots |
| Direction error | Within 15° on 80% of shots |
| Carry error, open ground | Within 5 m on 70% of shots |
| Runs exact | 60% exact, 90% within one run |
| Six or four called correctly | 85% of boundaries |

Unit and clip tests to add:
- **Golden clips**: save 20 of the field-test clips with their truth in
  `web/tests/clips/`. A test re-runs analysis and fails if any metric drops
  below the target above.
- **Truth round trip**: a ball saved with truth and exported then imported
  keeps the same truth and the same prediction.

Done when: 40 open-ground shots and 40 nets shots are logged with truth and
the accuracy page shows where the model is wrong.

---

## Phase 2: Accuracy from one phone

Fix whatever Phase 1 shows is worst. Likely candidates:

Build:
- **Pitch calibration with four taps** (**built**, `web/src/lib/stumpCalib.js`):
  tap the top and base of the middle stump at both ends once per tripod
  position. It measures zoom, distance, height, tilt, roll and offset from the
  pitch line. On simulated clips the median direction error fell from 9–18°
  to 3.5–5.5° and length error from up to 3.5 m to under 0.6 m. Next: check it
  on real filmed balls with truth (Phase 1), and add cones for open-ground
  carry.
- **Ball size from a reference**: hold the ball next to the stumps in the
  first frame so the app learns its pixel size at a known distance.
- **Frame rate check**: warn before recording if the phone is below 60 fps,
  and offer slow-motion recording (120 or 240 fps) when the phone has it.
- **Fit the fielder levels to real data**: use the truth from Phase 1 to tune
  reaction, running speed and throw for Street and Club, and keep the
  constants in one table with the date they were fitted.
- **Uncertainty on screen**: draw a cone around the projected line
  (for example "lands 32 to 41 m") instead of one exact line, and show
  "2 or 3 runs" when the model sits on the edge.

Tests:
- Unit: four-tap calibration on a synthetic camera gives the landing point
  within 0.5 m; a wrong or skewed tap order is refused.
- Unit: the uncertainty band always contains the single best guess, and
  widens as tracked frames drop.
- Clip: the golden clips improve, or at least do not get worse, on every
  metric. Record before and after numbers in the pull request.
- Field: repeat the Phase 1 afternoon with calibration on and compare.

Done when: carry error is within 5 m on 80% of open-ground shots and runs are
exact on 70%.

---

## Phase 3: A product people keep using

Build:
- **Installable phone app (PWA)**: works offline, opens straight into the
  camera, keeps clips on the phone. Analysis in the browser, so no laptop is
  needed. The Python service stays optional for better tracking.
- **Safe storage**: move sessions from localStorage to IndexedDB, with
  automatic export to a file, so a cleared browser does not lose a season.
- **Sessions and players**: name the batter, the bowler and the venue; filter
  the wagon wheel and accuracy by player and by date.
- **Share a shot**: export a short video with the projection line drawn over
  it, or a picture of the ground map, to send to a coach or a group chat.
- **Practice games**: "hit the gap" targets on the run calculator, a nets
  challenge (score 30 off 12 balls in the projection), streaks.
- **Coaching notes**: for each player, the zones where they score and where
  they get caught, using the shots that already exist.

Tests:
- Unit: IndexedDB save and load round trip; an old localStorage log migrates
  once and is not duplicated.
- Unit: share export draws the same line as the on-screen projection (same
  points within 1 px).
- Device: install on one Android and one iPhone; record, analyse and view
  with flight mode on.
- Usability: give the app to three players who have not seen it. Can they
  get a projection from their first ball without help? Note every place
  they get stuck.

Done when: a player can use it for a full nets session on the phone alone,
offline, and the data is still there the next time they open it.

---

## Phase 4: Learned models

Only start once there are at least 500 shots with truth.

Build:
- **Own ball detector**: label ball boxes from your own clips (nets, street,
  open ground, day and evening) and train a small model. Pick one whose
  licence fits the product (see the risks above), and export it to run in
  the browser (ONNX or TensorFlow.js).
- **Learned correction on top of physics**: keep the physics model, then
  learn a small correction for carry and runs from the truth data. Physics
  stays the explanation; the correction stays small and is shown.
- **Shot type from the batter's pose**: drive, pull, cut, sweep, defence from
  the pose model, so the wagon wheel and coaching notes can say which shots
  score.

Tests:
- Hold back 20% of the data, from sessions never used in training. Report
  results on that part only.
- The learned version must beat the plain physics version on the held-back
  data, or it does not ship.
- Detector: precision and recall on held-back frames, split by venue and
  light, with a lower bound for each.
- Speed: analysis of a 6 s clip stays under 10 s on a mid-range phone.

Done when: the learned model beats physics on held-back data and runs on the
phone.

---

## Phase 5: Production (when going public)

Build:
- Sign-in and cloud backup (optional, off by default; clips stay on the phone
  unless the player chooses to upload).
- Privacy: consent before filming other people, no face storage, easy delete
  of a player's data.
- Licences: replace or license AGPL parts; list every model and its licence
  in the app.
- Crash and error reporting without personal data.
- Continuous integration: unit tests, golden clips and the build on every
  pull request.

Tests:
- CI fails if any golden-clip metric drops more than 2 points.
- Delete-my-data really removes clips, shots and backups (check the storage
  afterwards).
- Load test the optional backup service with 100 players uploading at once.

---

## Test ideas by feature

Quick list to pick from when writing tests. Items marked **(has test)**
already exist.

### Run prediction (`runPredict.js`)
- Straight ground drive at club level with a medium exit speed is 1 or 2,
  never a dot or a four.
- A ball carrying over the rope is a SIX; one that bounces first and reaches
  it is a FOUR. **(has test)**
- Raising the fielder level never increases the runs for the same shot.
  **(has test for one shot; extend to a grid of shots)**
- Mirroring the shot to a left-hander gives the same runs on the other side.
  **(has test via `realcamera.test.js`)**
- A gentle lob straight to a fielder within catch height is CAUGHT?; the same
  lob 5 m to the side is not. **(the first half has a test)**
- A shorter rope (45 m street ground) never gives fewer runs than a 70 m one
  for the same shot.
- The same input twice gives exactly the same output. **(has test)**
- Extreme inputs (0 km/h, 250 km/h, 89° launch, negative launch) do not
  crash and give a sensible label.

### Nets mode (`pitch.js` `freeFlight`)
- A shot that hits the net and comes back is cut before the reversal.
  **(has test)**
- Nets mode never uses more than 0.5 s of flight. **(has test)**
- A ball that is still rising when the net stops it is projected as a lofted
  shot, not a ground shot.
- Two balls in one clip (a throw back from the fielder) do not join into one
  shot.

### Run calculator (`ShotProjection.jsx`)
- Dragging to a point outside the rope as *Big hit* shows SIX.
- Dragging on the off side for a right-hander lands on the off side of the
  map; same for a left-hander, mirrored.
- *Log this ball* adds one scorecard row with the shown runs and no power
  value.
- Changing *Where you play* or *Fielders* survives a page reload.

### Tracking and direction
- Same shot filmed from behind the bowler and from behind the batter gives
  the same side. **(has test via `realcamera.test.js`)**
- Phone held slightly tilted (5°) changes direction by less than 5°.
- Clip at 30 fps vs 60 fps of the same shot: the 30 fps one has a lower
  confidence, not a different side.
- A clip with no ball (practice swing) shows "No valid delivery".
  **(has test for static and sideways tracks)**

### Field tests you can run with a bat, ball and phone
- **Cone test**: hit to cones at known distances and compare carry.
- **Same shot, five times**: hit the same drive five times; the spread of
  predicted runs shows how stable the model is.
- **Run it for real**: two batters actually run each shot while a friend
  fields; compare real runs with the prediction.
- **Light test**: the same 10 shots at noon, at dusk and under lights.
- **Ball colour**: red, white and tennis ball; note where tracking drops.
- **Phone position**: chest height vs ground level vs on the sightscreen;
  pick the best and put it in the "How to film" card.

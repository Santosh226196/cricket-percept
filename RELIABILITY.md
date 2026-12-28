# Reliability contract

This project does **not** claim perfect accuracy on arbitrary video. There is no
ground-truth label source for uploaded clips, so any numeric “accuracy” figure
would be invented. The professional guarantee is different and stronger in
practice: **the system never presents weak evidence as a firm measurement**. It
holds, labels, or refuses when it cannot support a claim.

## Evidence levels

Every service result now carries a `quality` block:

| `status` | Meaning |
| --- | --- |
| `measured` | A ball track, a verified striker and a contact time were measured. |
| `held` | Evidence contradicted itself or a gate fired (far contact, short range, no batter-end person). No result is logged. |
| `unavailable` | The clip could not support an analysis, with an explicit reason. |
| `failed` | The engine did not return a usable result. |

`confidence` is `high`, `medium`, `low` or `none`. `evidence` and `limitations`
are explicit string lists. `accuracyClaim` is always `false`.

The same schema is attached to success, refusal, no-delivery and engine-failure
paths by a wrapper in `service/clip.py`. Callers branch on `quality.status`
instead of reverse-engineering each failure path.

## Model provenance

The shipped shot classifier is a **base** head: its probabilities are estimates
and are marked `estimate: true`, `verifiedOnThisCamera: false`. A custom head
trained on the operator's own clips is the only one treated as verified. The web
fusion layer keeps model labels separate from measured-ball heuristics and
never turns a model-only answer into a ground-truth claim.

## Central thresholds

`service/config.py` is the single source of truth for the operating points that
decide whether evidence is strong enough:

- `PERSON_CONF` (default `0.12`) — keeps the small far-end batter visible.
- `PERSON_HIRES_SIDE` (default `2400`) — the far batter is lost at the ball model's 1600 px pass.
- `CAMERA_END_BOUNDARY` (default `0.75`) — separates near bowler from far batter.
- `FLICKER_FLOOR` (default `0.15`) — rejects one-off person detections.
- `CONTACT_HINT_TOLERANCE` (default `0.09 s`) — how close a measured contact must be to a tracked frame.
- `MIN_BALL_POINTS` (default `4`).
- `LONG_RANGE_S` (default `4.2 s`) — a longer selection is ambiguous **only when
  tracking found several deliveries**. One coherent isolated flight is accepted
  as the delivery and labelled with the measured window; the system no longer
  says “No single delivery selected” while returning a candidate.

Changing one value here changes every caller; thresholds cannot drift between
the ball, person and batter passes.

## No invented scores or events

- A wicket detection by itself is **not** a delivery: with no ball track the
  service holds the clip instead of reporting a successful analysis.
- When carried-derived speed/carry is withdrawn, the run fields become
  `null`/unverified. A dot ball is a positive scorecard claim and is never
  invented from missing run evidence.
- A rebuilt 3D bowl flight needs a **measured** pace. There is no default speed.
- The umpire's view never changes the score. LBW needs pad or body contact, a tracked
  bounce and a projection; without them it says "Can't tell". Bowled needs the stumps
  seen to move or light up, not just a path heading for them. Caught is a chance only.
- A crease is always `detected`, `reconstructed`, `estimated` or `unavailable`, with a
  confidence and the evidence. An estimated line is drawn dashed.
- A held result shows no umpire call and no figure from its ball path. Only stumps seen to
  move, and the bat and body, which are read separately, can still be reported.
- A measurement that could not be made reads "Not measured", and is left out of averages.
- A measured bat contact at `t = 0` is kept as evidence rather than being
  mistaken for a missing value.

- Tactics stay empty until one full over of legal balls. After that they are rules of
  thumb from this match, and the page says they are not a trained prediction.
- When the browser leaves or cancels, the engine stops working on that clip and keeps no
  half-finished result.

## Release gate

`service/validate_corpus.py` runs the real clip folder (default
`~/Desktop/test-video`) and asserts the invariants:

1. every result carries the quality contract and makes no accuracy claim;
2. an `ok` result has a verified batter, at least four ball points, and cannot
   say the ball never reached the batter;
3. a batter-end refusal never names a batter;
4. a genuinely ambiguous long selection is never logged as one delivery;
5. speed/carry marked unavailable never carries a numeric value;
6. a model-only prediction is marked unverified;
7. a genuine engine diagnosis is never replaced by the browser fallback text;
8. the web replay never promotes a refused service result to a delivery.

Run it from `service/`:

```bash
python3 validate_corpus.py --out ../corpus_report.json
python3 validate_corpus.py IMG_3353 --replay-web
```

The report records evidence and failures, not accuracy. Exit status is `0` only
when every invariant passes.

## Known limits

- Camera-end, lighting, zoom and occlusion change detectability. The person
  pass uses source-resolution frames because the far batter disappears at the
  ball tracker's working resolution.
- Direction from a single phone camera is approximate when the depth cue is
  weak. The UI says so instead of sharpening the answer.
- Runs and carry are held when plausibility gates disagree; an `unverified`
  label is not a run/shot accuracy claim.
- The shot match percentage says how clearly the measurements separate one shot
  from the others. It is not an accuracy figure: no labelled clips back one.
- The colour path, the wicketkeeper rule and the bat-slope limit (34°) were set on
  clips of one net, one phone and right-handed batters, judged by eye. Other
  grounds and balls are untested. Left-handers were tested only on mirrored copies
  of the same clips, not on a real left-hander.
- The batter's hand is read from the stance: face, hands, shoulders and knees must
  all point the same way, at least three of the four. Otherwise the last hand is kept
  and the result says it was assumed. A hand picked by the user always wins.
- The quick search for deliveries in a long selection covers a yellow-green, red, pink or
  white ball filmed from behind the bowler. Other clips still need a start and end.
- The shot direction is read twice, from two halves of the ball-size readings. When
  they differ by more than 20° the direction is labelled approximate.
- In the 3D view, flight after the last tracked frame is calculated and roll is an
  estimate. The batter's body and bat are traced from the video in the plane facing
  the bowler; the body's depth is not measured. How far the bat leans towards or away from
  the camera is worked out from how short it looks: behind the hands before the ball, in
  front of them after it. Where the video hid the bat, its way in 3D is worked out between
  the frames that show it, and the orange band is faint there. An untraced batter is drawn standing still.
- The bat flow and the bat on the video show only frames in which the bat itself was
  found. On the test clips that is between 40 and 85 % of the frames around the hit: a
  bat pointing at the camera, behind the batter or blurred is left out. A single box can
  still be wrong for a frame, most often just before the hit when the bat looks short.
- Front foot or back foot needs a step of at least 0.4 m along the pitch, read from where
  the feet stand in the picture. Between 0.15 and 0.4 m it reads "Not measured".
- Ball speed is the speed at release: one flight (gravity and air drag) is run back from
  where the ball pitched, met the bat, or went past the batter. On made-up balls of 45 to
  120 km/h it came back within 6 %. No radar has checked it on a real one.
- A ball timed over less than a quarter of a second has a rough speed: it is marked ~ and
  left out of the speed graphs.
- Fielders come from the chosen setup, never from the video. Predicted runs depend on
  that setup and on the chosen ground size, and are an estimate, not a result.
- Delivery figures come from two fitted flights, down to the pitch and up to the bat, that
  meet where the ball pitched (`web/src/lib/bounceSeen.js`, `releasePace.js`). On made-up
  balls with known figures the length was within 0.25 m and the angles within a few degrees.
  Real videos have not been checked against a speed gun or a tape measure.
- A ball hit less than 0.15 s after it pitched has no speed, turn or angle off the pitch:
  too little of it was seen. They stay empty.
- When the video starts just before the bounce there is no release height, and the ball
  speed is rough. If only the way up was seen, the speed is worked out from it, taking
  58 % as kept at the bounce (31-73 % was measured in the test clips), and is marked rough.
- Swing is the bend in the flight only. A ball bowled across the pitch in a straight line
  has none. Lens distortion can add a few centimetres, so under 10 cm is called straight.
- Distances are counted from where the bat met the ball. Only the part "followed in the
  video" was seen (`shotResult.seen`); the rest is calculated from speed, direction and drag.
- When the video shows the ball land and touch the ground again, its speed and height off
  the ground come from those two places (`web/src/lib/groundSeen.js`). Otherwise the bounce
  is assumed: the losses were read from two tennis-ball clips on artificial turf (IMG_3341
  and IMG_3379), which disagree on what later bounces cost, so a value in between is used.
  Leather-ball bounce and rolling friction are typical values.
- No distance has been checked against a tape measure. A net, wall or catch after the last
  tracked frame is not known: the distance is what the ball would do on an open field.
- The batters' running and the throw in the 3D replay act out the score. They are not
  seen in the video.
- Grounded, aerial and mixed are worked out from launch angle and calculated carry.
  Shots near a limit are marked approximate.
- Exit speed comes from one flight (gravity and air drag) fitted to the ball's
  position and size together (`web/src/lib/flightFit.js`). A fit that is too short to
  pin the speed is not used. It has not been checked against a radar, and the camera
  is assumed to look straight down the pitch.
- A clip that lost its lens details (sent through a chat app, edited or re-saved) is
  read as filmed with a phone's main camera without zoom, and the result says so.
- Run chances cover direction and speed error (taken from that fit when there is one),
  misfields, dropped catches and how batters judge a quick single. Those rates, the
  fielders' speed and the outfield are typical values, not measured on this ground, and
  the field is the preset chosen in the app, not the real one.
- Match graphs only count logged balls. A ball without a measured direction, bounce or
  speed is left out of the graph that needs it. "At this rate" is plain arithmetic, not
  a forecast.
- Creases: the user's 15 test clips have no painted crease, so on real footage only
  `estimated` and `unavailable` have been seen. `detected` and `reconstructed` are tested
  on drawn scenes only.
- Umpire calls: none of those clips has an LBW, a bowled, a wide, a no-ball or a full
  toss. They gave no false "out", but the positive calls are tested on made-up balls only.
  Percentages say how sure the app is, not a tested accuracy.
- Full toss, waist-high no-ball and wide (off, leg, and a full toss gone wide) are therefore
  checked only on made-up balls sent through the whole analysis as pixels
  (`web/tests/deliveryCalls.test.js`, `service/test_ball_colour.py`). A missed full toss
  is called only when the ball was seen going past the batter.
- Stumps and trousers both make upright bars. Bars of clearly different colours are not
  taken for one wicket, and separate sets of frames have to agree on the place. When they
  do not, distances come from the batter and are marked rougher.
- The marks drawn on the video take their batter from the analysis when it is sure of one.
- Overstepping is judged only when the bowler's front foot and stumps are both in view,
  which a camera behind the stumps often misses.
- A red or pink ball is looked for only when no yellow-green delivery is found. It was
  checked on four of the test clips with the ball recoloured red, not on real red-ball
  footage. Bounce and contact came out at the same times, except one missed bounce.
- A white ball is looked for last, and has been checked on one real video only (720p, three
  balls): bounce and contact were within about a frame of what the eye sees. Things that
  stay white (lines, pads, sheets) are ignored, so a white ball against white can be lost.
- When only two to five frames of the shot are seen (the bowler's body hides the ball), the
  direction, speed and runs are always marked approximate: at least 15° and 15 % either way.
  With fewer than two, the ball counts as hit but the shot is "not measured", without runs.
- 1080p (the live camera in the page) measures less than 4K. The 16 test clips were
  shrunk to 1080p and compared: where the ball path was found, bounce and bat contact
  were within about 10 ms, but speeds, carry, direction and sometimes the shot name
  differed, because far stumps and a far ball are only a few pixels wide. One clip lost
  the ball completely. The phone's own camera app at 4K 60 is the better choice.
- Finding every ball of a long video was tested on a 94 s 4K video joined from six test clips:
  all 8 real balls were found and nothing else. The same feed through the browser's live
  camera found 3 of 3 in a 22 s stretch. A badly compressed copy lost a ball until the search
  also accepted balls that vanish at the bounce. No full six-ball over filmed in one go, and
  no real phone camera, was available to test with.
- A ball found is not always a ball measured. Those that are not are listed with the reason
  and left out of the score until the user enters the result.
- Field difficulty is an assumption about the fielders (places, speed, catching), not
  something seen in the video. Over a spread of shots on a 65 m ground the model expects
  about 1.4, 1.0 and 0.6 runs a ball for Low, Medium and High.
- Bat speed is an estimate with a wide range at 60 frames/s. It has not been checked
  against a sensor. On the 14 hits in the test clips it is never below the least speed the
  ball needed, which is a check on sense, not on accuracy.
- Body angles are as seen from the bowler's end. A limb pointing at the camera has no
  angle. They describe the movement; they are not medical or coaching advice.
- No system can guarantee perfect measurement on unseen footage. This design
  makes the failure modes explicit, consistent and testable, which is the
  professional way to approach that goal.

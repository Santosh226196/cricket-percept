# Detection audit: 2026-12-15

What was checked, what was broken, what was fixed, and what is still not
measured. Numbers below come from runs on this machine (Apple M1, 8 GB RAM,
CPU inference). None of the clips have ground-truth labels, so **no precision,
recall or speed-error figures exist yet**; see "Not measured".

## Pipeline (unchanged architecture)

```
upload / browser camera ──► web MatchCentre ──► POST /analyse-clip ──► service/clip.py ─┐
        │                         ▲                                                    │ pixel track,
        │ (service down or        │                                                    │ players, events,
        │  no track)              └──────── browser scan (web/src/lib/scanVideo.js) ◄──┘ warnings
        ▼
web/src/lib/clipAnalysis.js ─► delivery.js (bounce, contact, shot) ─► plausibility gate ─► log / hold

live camera (SOURCE=camera:0) ─► service/source.py ─► live_analysis.py ─► WebSocket ─► LiveTablet
```

Since this audit the live camera uses the same ball finder as uploads
(`clip.live_ball_track`).

## Bugs found and fixed

| # | Where | Bug | Effect | Fix |
|---|---|---|---|---|
| 1 | `service/detect.py` | Colour finder looked up `yellow`/`green`, which were never defined | `KeyError` on every clip, silently swallowed: **the colour+motion ball finder never ran**, only plain motion blobs | Colours defined (`tennis, red, yellow` default; `pink, green` opt-in via `BALL_COLOURS`); unknown names ignored; failures now logged |
| 2 | `service/clip.py` | Upscaled-corridor fallback read `players` before it was assigned | `UnboundLocalError` swallowed: **last-chance pass for small far balls never ran** | Uses the batter hint, mapped into crop coordinates |
| 3 | `service/clip.py` | Ball model ran on every frame; `_sampled_model_frames` / `BALL_SAMPLE_FPS` (documented, tested) had been removed | Slow uploads; 7 Python tests could not load | Model samples at `BALL_SAMPLE_FPS` (15), then runs on every frame across the flight it found |
| 4 | `service/clip.py` | Blob pass returned any colour track, however short | A short fleck (kit, shoe) could hide the real motion track | Colour wins ties; a clearly better motion track wins |
| 5 | `service/broadcast_video.py` | Cut to a flat graphic/colour card not detected (no edges to compare) | Tracks could join across a cut | Extra "card" rule: full colour change + no correlation |
| 6 | `web/src/lib/serverEngine.js` | When the service failed, the browser track was attached as an "alternative" and the error kept | **Browser fallback never produced a result** | Failed server → browser track is the result, server diagnostics kept |
| 7 | `web/src/lib/serverEngine.js` | `nocache=1` on every request | Server cache never used; repeat uploads recomputed | Cache used; `noCache` option to bypass |
| 8 | `web/src/lib/serverEngine.js` | Service not running reported as "engine did not return a valid result" | Looked like a detection failure | Says the service is not running and how to start it |
| 9 | `web/src/lib/delivery.js`, `clipAnalysis.js` | In batting mode a delivery that failed validation was re-read as a shot, including from the mirrored camera end | **Deliveries logged as "Straight drive" / "Defensive" with bat contact** | Shot salvage only when the ball is leaving the batter; height check (released high, only coming down = delivery) in all three places a track can become a shot |
| 10 | `web/src/components/MatchCentre.jsx` | Analysis/plausibility "held" flag ignored when deciding to log | Held results shown as "Status: ok" and **logged** | Any hold stops logging |
| 11 | `web/src/lib/clipAnalysis.js` | Camera label not updated when the batting fallback switched ends; physically impossible contact (bat at bowler's end) not corrected under a manual setting | Wrong end shown; shots mirrored | Label follows the end actually used; impossible contact overrides the setting with a warning |
| 12 | `web/src/lib/batterMotion.js` | Footwork measured over ±0.35 s and scaled against the clip-median box | 0.7 m stride read as 0.4 m; positions shifted ~0.35 m | Frames at contact; scale against the contact-time box |
| 13 | `service/source.py` | Live frames at 360 px; stale buffered frames at record start; camera failure silent | Ball 1–2 px; stale track start; "No ball found" with no reason | 640 px (`LIVE_WIDTH`), buffer flush, camera errors in `/health` and the call |
| 14 | `service/live_analysis.py` | Live used a separate, weaker tracker | No colour finder, flicker suppression or cut handling in live mode | Uses `clip.live_ball_track` |
| 15 | `service/metrics.py`, `LiveTablet.jsx`, `call.py` | Live km/h presented as measured, from an assumption that the frame spans 20.12 m | Fabricated-looking precision | Marked `status: estimated, calibrated: false` with the assumption; UI shows "≈ N km/h est.", voice says "about" |

| 16 | `service/players.py` | A "person" detected in 1 of 47 frames (a bicycle) could be picked as the batter, because the hit ball left the frame next to it | Batter box at the frame edge; shot read as "Glance / sweep" in the wrong direction (IMG_3205) | People seen in under 15% of frames are rejected as flickers while someone is seen consistently |
| 17 | `service/clip.py` | "Ball starts near the batter" margins in fixed pixels | ~3x too tight on 4K source: a real hit rejected as "swing only" | Margins scale with the batter box |
| 18 | `web/src/components/MatchCentre.jsx` | Every hold not caused by camera motion was labelled "Weak tracking" | Misleading reason (38 tracked points, "weak tracking") | Shows the check that actually failed |

`DETECTION_IMPROVEMENTS_SUMMARY.md` (older) claims changes that are **not in the
code**: `BALL_IMGSZ` 1280 (code: 960), motion thresholds 14/12 (code: 10),
diameter-consistency / length / smoothness track scoring (absent), flicker
`min_hits` 3 (code: 4). Treat that file as a wish list, not a description.

## Tests

| Suite | Before | After |
|---|---|---|
| Python `service/test_*.py` | 46 ran: 2 failed, 1 module (7 tests) failed to import | 62 ran, 62 pass (9 new in `test_detection_fixes.py`) |
| Web `web/tests/*.test.js` | 168: 9 failed | 173: 173 pass (4 new) |
| `vite build` | ok | ok |

New tests were checked to fail on the old code where that is the point
(colour pass `KeyError`; delivery logged as a shot).

## Real-footage sweep

`tests/video_sweep.py` on 13 clips from `~/Downloads/test-video`, three 3.2 s
windows each (33 windows), cricket-ball YOLOv8 + YOLO11n person model, CPU.

| | Before | After |
|---|---|---|
| Analysed (track validated) | 24 | 26 |
| Held | 4 | 2 |
| Held, swing only | 5 | 5 |
| Engine-confirmed bat contact | 3 | 5 |
| Crashes | 0 | 0 |
| Mean time per 3.2 s window | 23.7 s | 20.2 s |

Per window: "What a Delivery" went from 8–19 to 35–41 tracked points per window
(colour finder now running); two held windows (Feel shot 9.9 s, Open nets 13.4 s)
and one swing-only window (Vaibhav 4.5 s) became analysed. **One regression:**
WhatsApp 12.09.07 at 7.7–9.6 s went from analysed (22 points) to swing-only
(5 points); not yet investigated. Timings are approximate: the web app was
used during part of the "after" run.

"Analysed" means the engine's own checks passed. It does **not** mean the
result is right: that needs labelled footage.

## Not measured (needs labelled clips)

- Ball detection precision/recall, tracking accuracy, bounce/contact timing error.
- Speed error in km/h (needs calibrated pitch markers or radar reference).
- Shot-type classification accuracy.

To start: label release frame, bounce frame, contact frame and true outcome for
10–20 deliveries, filmed from behind the bowler at 60 fps with the batter at
least ~120 px wide, and add them to `tests/regression.py`.

## Known limitation: depth from ball size

Where the ball is along the pitch comes from its size in pixels, calibrated
from the batter's height and the assumption that the camera stands behind the
stumps of a 20.12 m pitch. When the camera is somewhere else (a short
throwdown, a car park, the side of a net) or the ball is motion-blurred
(the detector's box grows 2-3x during a hit), length, line, speed and release
point are wrong. The engine then holds the result rather than log it. Shot
direction across the frame is still readable, but it is not reported on its own yet.

## Not implemented (from the requested scope)

The browser now has optional MediaPipe Lite pose inference (33 landmarks) to
supplement bat-swing tracking when the Python pose model is unavailable. Raw
landmark arrays are not retained; pose-derived bat points use wrist/elbow
landmarks and remain an estimate. Dedicated bat orientation, trained shot
classification, umpire signals, audio events, fielding/running-between-wickets
analysis, calibrated pixel→metre mapping from pitch markings, and spin/seam
estimation are not implemented. Existing figures for these are estimates from
the ball track, person boxes, or pose-derived swing points only.

# Detection audit, part 2: 2026-12-17

Reference clip: `IMG_3235.MOV` (4K portrait, 60 fps, camera low behind the
bowler's stumps, batter at the far end). Also re-checked: IMG_3205, IMG_3209,
the "What a Delivery" broadcast clip, "Open net session".

## Fixed

| Area | Problem seen on real footage | Fix |
|---|---|---|
| Ball, clip engine | 4K frames shrunk to 640 px left the far ball at 2-3 px. The model missed it and motion locked onto a moving shadow on the ground (IMG_3235, 2.35-2.77 s). | `clip.HiResFrames`: the ball model reads source frames at up to 1600 px (`BALL_HIRES_SIDE`), in one sequential decode, results mapped back to working pixels. |
| Ball, track rule | A delivery along the line of sight barely crosses the image (48 px on 640) and arcs up then down, so the "must cross 12% of the width, mostly one way" rule dropped it. | A track the ball MODEL confirmed (>=6 points, >=70% model, mean conf >=0.4) may move 4% of the width with a path ratio of 0.3. Blob tracks keep the old rule. |
| Batter pick | The bowler running past the camera (huge, bottom-anchored, cut by the frame) was picked as the batter. | -60 score for a near-camera bowler box on a front view. |
| Swing time | With the delivery lost just before the bat, the swing was searched only BEFORE the track (2.07 s, wrong), and a guard then threw the real track away. | Search both sides. "after-track" only when the track crawls (< 5 batter widths/s), does not grow, and the peak falls in its last quarter or later. IMG_3235: 2.83 s (frames show ~2.84 s). IMG_3205 keeps its swing before the shot. |
| Shot start check | IMG_3205's shot was first seen 0.1 s off the bat, 27 px outside the "near the batter" margin, and refused. | Trace the first points back to the swing time (max 0.2 s) before refusing. |
| Web, false shot | With no 3D delivery fit, batting mode read the whole delivery as a "Cut shot", contact Yes. | `trackIsDelivery` (from `swingCentre === "after-track"`) stops the whole-track shot salvage; the app now says "Ball tracked, but not a measurable delivery". |
| Web, summary | After a failed analysis the summary showed the previous logged ball. | Not shown while the status is invalid. |
| Bat, overlay | A yellow plastic stump 3 m in front of the batter was boxed as "bat pose-wood". | Wood hue 5-26 (measured willow: 7-16; stump: 30 at sat 255). Bat must be within 1.1 batter heights of him and no bigger than 1.2x his box. |
| Ball, overlay | The ball model ran on full 3840 px frames (0.9 s each); stumps were scanned on every frame (4.4 s each). | Ball model at 1600 px; wicket search at 1280 px on 10 frames. 48 4K frames: 344 s down to about 22 s. |
| Overlay sync | Overlay glided between samples seconds apart and lagged the video. | `requestVideoFrameCallback` media time; no interpolation across gaps > 0.35 s; 24 samples/s in analysis. Ball and bat get fading flow trails. |
| Roles | A waiting player with foreground "bats" (white stumps) was named batsman. | Per-frame evidence: share of frames with a bat near the person, late ball hits in his upward zone. |
| Bat class | COCO "baseball bat" boxed 2 of 16 batter crops. | Also class 38 "tennis racket": 10 of 16, all correct. |

## Results now (IMG_3235, 2.0-3.3 s, through the real `/analyse-clip`)

- Ball: 44 points, 2.12-2.92 s, every one from the ball model (`yolo+yolo`).
- Batter: correct box; swing 2.83 s; no bat contact claimed (none was seen).
- App: "Ball tracked, but not a measurable delivery": nothing invented, nothing logged.
- Overlay pass (72 frames): batsman in 72 frames, bones in 69, bat in 49, ball in 42, no bat off the batter.
- IMG_3205: ok, 14 points, swing 0.9 s. IMG_3209: ok, 35 points, contact at 1.38 s.

## Still limited

- No speed, length or line for IMG_3235: from behind the bowler, depth comes only
  from ball size, which stays at 24-29 px, so the 3D delivery fit fails. A side-on or
  behind-the-batter camera, or a pitch calibration, is needed for those.
- Bat: no cricket-bat model is installed. COCO finds rackets better than real bats;
  motion-blurred and edge-on bats are missed.
- The bowler is not named when only half of him is in frame.
- Analysis takes about 35 s for 1.3 s of 4K video on this machine.

## Roles in an indoor net (cric_analysis1.mp4), 2026-12-17

Seen: the bowler (#10), running in from behind the camera and walking back, was
labelled "Batsman 85%"; the real batsman at the far crease got no label.

| Cause | Fix |
|---|---|
| The far batsman is ~50 px tall to the pose model: no skeleton, so no wrist or swing evidence. | People under 220 px tall are posed again on a zoomed crop (`_pose_on_crop`): 15-16 joints instead of none. |
| Wrist motion was measured in frame pixels, so a body running across the frame scored as a swing. | Wrists are measured relative to the body, in body heights. |
| Stray "bat" boxes on the runner (pose-wood, crops) gave him bat evidence. | A player whose feet travel > 0.8 body heights in the first 70% of his frames (bowlers measured 1.0-1.1, batsmen 0.1-0.54) cannot be batsman before the ball arrives; with no usable ball track he can be the bowler. |
| 3 ball sightings within 0.1 s at release were split into "early" and "late", and the late half named the bowler batsman. | Ball tracks spanning < 0.25 s are not used to tell the two ends apart. |
| (IMG_3209) A swap rule moved the batsman role to a bystander near stray ball specks. | No swap from a player holding a bat in 30%+ of frames to one without. |

Now: cric_analysis1 batsman = far player, bowler = #10, skeletons on both.
IMG_3205, IMG_3209, IMG_3235 and "What a Delivery" unchanged and correct.
Still wrong: "Open net session" (the phone zooms 2-4x mid-clip and three people
stand near bats); the striker is missed and a waiting player is named.

## Shot prediction, part 3: 2026-12-17

Reference studied: `~/Desktop/cricket-ai-analyzer` (Cricket AI Studio Pro).
- Its shot classifiers are hand-written decision trees with fixed confidences (e.g. Cover Drive always 0.94). Its bat tracker places a bat at a fixed offset from the wrist, and its swing speed uses a fixed 0.025 m/px. Its zones assume a side-on broadcast camera.
- Its README benchmark (0.42 km/h MAE against a radar over 200 deliveries) has no data or validation code in the repo.
- **Adopted as ideas only:** read the shot from body movement (foot, contact height), return "unknown" when evidence is weak, and centre the shot on the swing phase. No code was copied.

Measured problem: the shipped video model (EfficientNet-B0 + BiGRU) returned **Sweep at 88–100 % for every window of IMG_3205, 3207, 3208 and 3209**. The app showed that as "Model confidence 99 %". On other clips its answers vary. There are no ground-truth shot labels, so its accuracy is unmeasured.

| Fix | Where |
|---|---|
| One combined shot: video-model scores (softened while unverified) × how well each shot type fits the measured direction, launch, carry, contact height and foot. A model answer the ball rules out is shown as ruled out, with the reason. | `web/src/lib/shotFusion.js`, shot panel in `MatchCentre.jsx` |
| Model-only answers are capped at 50 % and labelled unverified. The user's own trained head counts fully. | same |
| The model gets the swing window (contact − 1.0 s to + 0.8 s), not the whole selection. | `shotWindow`, auto-classify effect |
| "Right shot? Yes / No, it was…" saves the swing window as a labelled training clip. | shot panel, Train model tab |
| The shot model seeks to the window instead of decoding from frame 0 (2 s of a long 1080p clip: minutes → 0.3 s). | `service/shot_model.py` |

Limit: the combined answer is still an estimate. The real fix for the camera-view gap is training on your own front-camera clips (Train model tab). Accuracy can only be reported once labelled clips exist.

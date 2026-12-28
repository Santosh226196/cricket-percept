# Cricket ball tracker: Python service + React tablet app

Runs fully on your own computer. No cloud, no API keys.

## Requirements
- Python 3.10+
- Node.js 18+ (npm)

## One command: test and run everything
    bash run-and-test-all.sh   # Mac / Linux: sets up, tests, then starts the one app

This installs dependencies, runs the web and Python service test suites,
smoke-tests the integrated shot classifier, player/ball detection and pose
bones, then starts a **single app** at:

    http://localhost:3000

From a phone or tablet on the same Wi-Fi: `http://YOUR-COMPUTER-IP:3000`.
The Python service runs internally on port 8000 behind this app; there are no
separate dashboards, ports or URLs to open. Press Ctrl+C to stop everything.

For a quick start without the tests:

    bash run-all.sh            # same one app, skips the test suite
    run-all.bat                # Windows

Or one at a time, in two terminals:

    bash run-service.sh        # internal Python service
    bash run-web.sh            # React app

**Only starting the web app** (`cd web && npm run dev`) now starts the Python engine too,
if it is installed and nothing is on port 8000 yet (`web/engineAutostart.js`). `ENGINE=off`
switches that off. If the engine stops, the header says *Engine off* and the Analyse button
warns first: the browser scan alone reads far fewer frames and often loses the ball.

`run-all.sh` builds the site first and serves the finished build, which opens faster on a
phone. After changing the code, start it again, or use `DEV=1 bash run-all.sh` for the
developer version that reloads by itself.

The pages have their own addresses (`/`, `/#video`, `/#vision`, `/#train`), so reload and
the Back button work. The look follows criccross.com; it lives in `web/src/styles/cross.css`.

## Run it (Windows)
    run-all.bat                # or run-service.bat and run-web.bat in two windows

Open http://localhost:3000 (from a tablet on the same Wi-Fi: http://YOUR-COMPUTER-IP:3000).

**Paste this into your terminal to start everything:**
```bash
cd ~/Downloads/cricket-percept && bash run-all.sh
```

Tab "Live tablet": press BOWL NOW. The service projects pace from the tracked segment (no more 300 km/h from a short clip), estimates runs from the post-contact flight and speaks the call.
Tab "Analyse a video": **drop any video** or **open the browser camera** — both options are on the same screen. With the camera, press **Record one ball** (6 s by default, adjustable 1–15 s); the clip is scanned at **4× playback** through the full delivery (release, bounce and shot), and **all calculations start automatically**. The app finds the ball in your browser (no service needed) and draws a **3D pitch and boundary** (Three.js — orbit/zoom, broadcast/batting/top views, ball flight, bounce point, direction arrow) with a **2D toggle**, plus line/length/swing and — in batting mode — the shot direction on a field fan and a **0–100 batsman power rating** with a shot-by-shot session log. Use ◀ Frame / Frame ▶ to inspect the ball frame by frame and trim the detected flight if needed.

## Phone or tablet on its own (no remote, no pairing)
Open the app on the phone/tablet itself (same Wi-Fi: `http://YOUR-COMPUTER-IP:3000`).
Phones and tablets get a single-column layout built around one action:

1. Pick **Bowling / Batting** and **RH / LH bat**.
2. Tap **Record a ball**. This opens the device's own camera app, which works on
   plain HTTP. Film from behind the bowler, then tap *Use video*. Set the phone to
   4K at 60 frames/s: it measures best.
   For the **live camera in the page**, open `https://YOUR-COMPUTER-IP:3443` instead.
   Browsers allow the camera on secure pages only, so the app makes its own
   certificate; the phone warns about it once. It films 1080p at up to 60 frames/s.
   **Whole over** films without stopping and scores the balls meanwhile; **One ball**
   films a short clip, and **Keep going** opens the camera again after every result. `HTTPS_PORT=off` turns the secure address off.
3. Analysis starts automatically (2× playback on mobile, so it keeps every
   frame, and clips up to 20 s are scanned). When it finishes, the page scrolls
   to the result.
4. The result card shows runs, commentary and a **Full analysis** panel:
   - **Bowling:** pace, length, line, swing, release angle (average descent),
     entry angle into the pitch, bounce angle off it, angle across the pitch,
     deviation off the pitch (seam/spin), release height and point, a
     **projected stumps verdict** (hitting / missing off / over the top), and
     side-on + from-above diagrams.
   - **Batting:** shot angle (0° = straight, + off side), launch angle and
     shot plane (along the ground / uppish / lofted / skied), exit speed, carry,
     max height, hang time, contact height, front/back foot estimate, power
     with its breakdown, and a shot-direction + launch diagram.
   - **Shot name:** one of 54 shots scored from the measured ball (direction, launch,
     contact height, bat slope, power, length, footwork), listed in `web/src/lib/shotCatalog.js`.
     Close calls show both shots. Five more (switch hit, helicopter, …) cannot be told
     from ball flight and can only be picked by hand under *Right shot?*.
   - **Yellow-green, red, pink or white ball, filmed from behind the bowler:** the engine follows the
     ball by colour at full resolution and reads bounce, bat contact or a miss from its
     path (`service/ball_colour.py`; a white ball is picked out by how it flies, `service/white_ball.py`).
     This works on small videos (720p, shared clips) too, and each cut in an edited video starts a new ball.
     When you choose a section yourself, start it before the ball leaves the bowler's hand, or pace and length
     stay empty. When the phone recorded its lens, the real camera distance is used;
     otherwise a normal phone camera without zoom is assumed and the result says so.
   - **Several videos at once:** choose or drop them together. They become one list, in the
     order of their file names, and every ball shows which video it came from. A video
     without a ball is listed with the reason.
   - **A whole over in one video:** film without stopping, then upload it (up to 3 GB), or
     choose **Whole over** in the live camera. The engine reads the video, for a live over
     while you are still filming, cuts out every ball it finds and analyses and scores each
     one in bowling order (`service/over.py`, `web/src/lib/overSession.js`). Tap a ball for
     its clip and full report. A ball that could not be measured says why, is not scored,
     and lets you enter what happened. Uploading the same video again does not score it twice.
     Videos over 9 seconds go this way when the engine is running.
   - **Speed:** on a Mac with an M chip the graphics chip reads people, hands and bat four pictures at a
     time (`read_together` in `service/turbo.py`), and a video of up to about 5 seconds is read once instead
     of twice. The answers are those of the slower way (`service/test_same_answers.py`).
   - **Shot report:** the shot, its figures, the full shot list with each shot's share,
     and a wagon wheel in 3D (delivery, bounce, contact, shot and estimated roll, with
     playback) or 2D. A miss, a held result or an unmeasured direction still gets a
     wheel, which says why no shot is drawn. **Both** (bowling + batting) is the default mode.
     In 3D the batter's body and bat move as traced from the video, with the path of the bat's
     end as an orange band (faint where the video hid the bat). Contact (or a miss) is marked, and the fielders of the chosen setup are shown. The ball bounces on after it
     lands, both batters run the 1, 2 or 3 it was worth, and the throw comes back; the
     **Runners** camera follows them.
   - **Ground or air:** *Grounded* (stays down), *Aerial* (at least 70 % of its travel
     in the air) or *Mixed* (in the air, then along the ground); "Not clear" when the
     height was not measured (`web/src/lib/shotHeight.js`).
   - **Runs:** the ball is played against the selected field and rope
     (`web/src/lib/runModel.js`), with the chance of each score. Fielder speed, throw
     and outfield friction are typical values listed at the top of that file.
     **Ground size** (box cricket 30 m, 45, 55, 65 or 75 m) decides what is a 4 or a 6; it
     starts at box cricket. **Field** in the shot report is *Low* (catchers close in, wide gaps, slower
     fielders), *Medium* (the starting choice), *High* (boundary riders and a tight ring, quick
     fielders) or *No fielders* (net practice: a ball that reaches the boundary is 4, over it 6);
     four named fields are in the list beside it. A field always has the whole side of 11,
     closer together on a small ground. **All players** in the 3D view shows them together.
   - **Delivery figures:** speed at release, into the pitch, off the pitch and at the batter, time from
     bounce to bat, length, line, swing, angle across the pitch, turn, release height and point, angles
     in and out, and where it reached the batter (*Figures*). One that was not seen stays empty.
   - **Distance of the ball:** the 3D view counts the metres from the bat and the ball's speed as the
     shot plays, with a line on the grass every 5 or 10 m. *Ball travelled* under it splits the
     distance into air and ground, says how much of it was followed in the video, and who or what
     stopped it (`web/src/lib/ballTravel.js`). It is counted from the bat, not the stumps.
     A shot whose carry was not measured gets no distance.
   - **Stadium:** both 3D wagon wheels stand in a full, moving crowd that cheers a boundary
     (`web/src/lib/stadium.js`). It is scenery. *Crowd sound* turns the roar off.
     **Full screen** is on every wagon wheel; Esc or the same button leaves it. Changing the ground or the field scores every measured ball of the
     innings again. Scores set by hand, wickets and extras stay.
   - Every section shows a **confidence** level based on how much flight was tracked.
5. Tap **Record next ball**. Field, ball list, insights and the manual ball lab sit
   in tabs below, so only one panel shows at a time.
6. **Per-ball runs:** a "this over" strip of run chips (•, 1, 4, 6, W, 1wd …) sits
   under the score. The **Balls** tab groups every ball by over (0.1 … 0.6, with
   extras numbered against the re-bowled ball). Tap a ball to see its commentary,
   full bowling/batting analysis and **View this ball in 3D**.
7. **3D ground** works for any logged ball, also after a reload: each ball keeps a
   small copy of its flight (`track`, `web/src/lib/track3d.js`). Balls logged before
   that are rebuilt from their stored angles. Switch **Delivery / Shot** when a
   ball has both.
8. **Tracking** tab (a section on desktop), step through balls with ‹ ›:
   - **Bowling → Hawk-Eye:** broadcast-style view from behind the bowler. The
     tracked flight is solid red, the bounce and impact are marked, and the
     projected path to the stumps is orange. A DRS-style panel shows **Pitching**
     (in line / outside off / outside leg), **Impact** (in line / umpire's call /
     outside) and **Wickets** (hitting / umpire's call / missing), and a
     decision: Out, Not out, Umpire's call, or Bat involved when the bat hit it.
   - **Bowling → Beehive:** where every delivery crossed the batting crease, from
     the bowler's view, coloured by runs, with All / Dots / Scoring / 4s & 6s /
     Wickets filters. Tap a dot to open that ball.
   - **Batting → Shot tracker:** the shot from above (direction, carry, rolling on
     to the rope for boundaries) with shot angle, launch, exit speed and result.
   - **Batting → Contact map:** where the bat met each ball (height and line).

   Logic: `web/src/lib/hawkeye.js` (tests: `web/tests/hawkeye.test.js`). Umpire's
   call follows the DRS idea: the ball's centre outside the zone but part of the
   ball still clipping it. It's an estimate from one phone camera, not certified
   officiating.

**Match graphs** (first tab of the Match page, built from the logged balls in
`web/src/lib/matchGraphs.js`): Manhattan, worm with an optional target, run rate and
required rate, how the balls were scored, scoring areas, runs by shot, bowling length
and line, ball speed, and ground or air. Each graph has a table view.

Angles are stored with each ball (`angles.bowl`, `angles.bat`) and are computed in
`web/src/lib/angles.js` (unit-tested in `web/tests/angles.test.js`).

## Phone as the camera, laptop as the broadcast desk (optional)
On the laptop, open **Video analysis** and then **Use a phone as the camera**. The panel
shows a QR code and a 6-character pairing code. Put the phone on the same Wi-Fi and scan
the QR: the phone opens `/remote?code=…` already paired. Record a ball there, or choose
a clip from the gallery (a whole over works too). The laptop analyses it like any other
video. Clips sent while one is still being read wait their turn.

- The link uses `https://<this computer>:3443` when that port runs, because phones only
  open the camera on https pages. The phone warns once about the home-made certificate.
- The pairing code belongs to one browser tab (`sessionStorage`), so two laptops stay
  apart. **New code** makes another. Closing the panel disconnects the phone.
- The phone uploads the full-quality video to the engine (`POST /clip`) and tells the
  laptop its id over `/remote-ws` (`service/remote.py`); the laptop then fetches it.
- The address and code rules are in `web/src/lib/phoneLink.js`.

## Enter balls by hand
The **Manual entry** tab on the match page keeps one canonical ball log for the
whole match: right- and left-hand **pitch maps** (release→bounce angle, line/length
zones, dot/1–3/boundary/wicket colours, bowler/over/pace/line/length filters), a
live **score strip** (over chips, score, run rate, bowler figures), manual
ball-by-ball input (travel, hitting distance, extras, free hit, shot power,
angles, field selection, run-out probability), a generated **report** (runs by
zone, dot %, average shot distance, run-out chances, wides/no-balls) and **JSON
import/export**. Manual and automatically analysed balls share the same log, so
the pitch map, wagon wheel, scorecard and report always agree.

## Pick the video or camera
    SOURCE=/path/to/clip.mp4 bash run-service.sh     # analyse a clip each time you press BOWL NOW
    SOURCE=camera:0 bash run-service.sh              # live camera 0, records 4 s after each press
    set SOURCE=C:\clips\net.mp4 && run-service.bat   # Windows

Default is a generated sample.mp4 so you can test with nothing connected.

## Bowling machine
    MACHINE=passive bash run-service.sh                                   # default: no connection, press the machine remote yourself
    MACHINE=serial SERIAL_PORT=/dev/ttyUSB0 bash run-service.sh           # relay board that closes the remote's feed button
Other settings: PULSE_MS=200, AUTO_GAP=8 (seconds between auto balls), AUTO_MAX=12, PITCH_M=20.12.

Relay mode needs your own Arduino/ESP32 firmware that understands F<ms>; (pulse) and X; (open).
Wire it with a qualified person. Keep the machine's own emergency stop working. Nobody in front of an armed machine.

## What works now
- Live tablet: ball detection from motion, pace in km/h, spoken call, Auto-run, Stop, Discard, machine interface.
- Video drop **or** browser camera (record one ball → auto-analysis): automatic ball tracking for both sides —
  - **Bowling:** speed, bounce point on a top-down pitch map, length (m/ft and zone: yorker/full/good/short/bouncer), line (off stump, just outside off, down leg, …), and direction (inswinger/outswinger with lateral movement).
  - **Batting:** carry distance, exit speed, launch angle, hang time, shot direction on a field fan (straight, cover, point, mid-wicket, fine leg, …), and a **power score** (0–100) from exit speed (45%), carry (30%), launch window (15%) and contact/timing (10%) with a quality label and an automatic session log (best, average, fours/sixes).
  - Manual tap/drag fallback, flight trimming, lens calibration from the stumps, and right/left-hand switching for correct off/leg labels.
- **3D cricket ground** (inspired by the game-ready street-pitch style of the Sketchfab reference): procedural hand-painted-style grass/pitch textures, mowing stripes, boundary rope + posts, 30-yard circle, sightscreen, live scoreboard, floodlights, perimeter fence, hoardings, bowler and batter figures (helmet, pads, gloves, animated bat). No external model is downloaded — the reference's NoAI licence is respected and the app stays fully offline.
- **3D flight replay:** play, pause and scrub the ball along its video track; reconstructed paths are labelled as estimates. A single-camera clip cannot provide true 3D depth without calibration or additional views.
- **Match centre** ("live matches" style): switch **Bowling / Batting** in the header. Record or drop **one ball at a time** — including dot balls — and every delivery is analysed and logged automatically. **Only a real delivery is accepted:** bowling needs a tracked ball travelling from release to the batter with a plausible bounce and duration; batting looks for the bat strike (a sudden forward rise, a sharp direction change or a speed gain after the bounce) and a measurable post-contact flight. A real ball the batter misses is logged as a **dot ball**, never a fake shot; idle clips, camera shake and a bat swing with no ball show "No valid delivery" instead of inventing batting speed/power. If the tracker splits a fast delivery and the shot into two tracks — or drops a few frames at the bounce — the fragments are stitched back together before ranking, and a delivery/shot pair is analysed and merged into one scorecard row. Bowling mode shows release speed, length (m/zone), line, **swing in cm** and swing kind (in/out/straight) with a 3D blue swing path and dashed straight reference. Batting mode fits launch from post-contact flight and shows shot region, carry, exit speed, power, fielding-zone fan, and a highlighted fielder most likely to collect the ball. Scoreboard with runs/wickets, overs, run rate, dot balls, 4s/6s, over-by-over summary, ball-by-ball table, and per-ball **analysis time in ms**. Runs are classified from carry, exit speed, launch and the gap to the nearest fielder (6/4/3/2/1/dot — not always 1 after contact), explained under a broadcast-style commentary line, and can be corrected with one click (0/1/2/3/4/6/W). Bowling pace is projected from the tracked flight to the batting crease, so short clips no longer read as 300 km/h. **One TV-style wagon wheel + fielding map** is the primary view (with 3D ground and a bowling bounce map as alternates). It has a clean batter card (runs, balls, SR, 4s+6s, control), mow stripes, boundary rope, 30-yard and 15-yard circles, vertical pitch, striker/keeper/bowler, a realistic eleven-player field chosen from Attacking/Balanced/Defensive/Spin presets, optional shot-zone guides, optional field/shots layers, animated shot lines coloured by run value, left-hand mirroring, clickable run chips as the legend and filter, and hover tooltips. The default view hides zone guides so the ground and your shots read first; extra layers are one tap away. Below it, a **Tactical analysis** panel gives local expected-runs (next 5 overs), wicket risk, batter projection, powerplay/death-over reads, batter weak/strong zones, bowling matchups and a field plan. The projection slots are shaped for LightGBM (runs), XGBoost (wicket risk) and a player-contribution model, but run on a deterministic local form model today so no trained artifacts are required. After **6 balls** the Match centre shows last-over analysis (runs, dots, avg swing cm, avg speed). On the 3D ground: ball movement is a red ground line; bowling shows blue swing path vs dashed straight line; batting shows red shot direction arrow to the highlighted fielder/zone, last-6-ball wagon spokes on the ground, and run lanes between creases for 1/2/3 runs. View presets: **Bowler (broadcast)** / **Batting** / **Top** / **Shot cam** — every preset sits behind the bowler so the striker's end stays at the **top** of the screen, exactly like the wagon wheel (off side on the left for a right-hander, mirrored for a left-hander). The shot cam follows the measured shot without flipping the pitch, and the default field uses realistic square, cover, mid-off/on, mid-wicket, fine-leg and third-man positions. All of these controls sit in a toolbar above the ground box, never on top of the field. Drag to orbit, scroll to zoom, **Zones** toggles sectors, **Fielders** shows named positions, **Place fielder** lets you tap to drop a marker. The match centre is mobile-responsive: segmented buttons share the full width and the scorecard/table stack cleanly.
- **Unified AI vision:** as soon as a playable clip loads, the same Match Centre video shows only six cricket detections — labelled **batsman** and **bowler** boxes, the **ball**, **bat**, **wicket/stumps** and the **pitch** — with 17-point pose bones attached to those two players. Fielders, keepers and unrelated COCO objects are dropped. Detections are sampled by the service and interpolated at video time, so boxes and ball/bat positions move smoothly with the footage instead of jumping between sampled frames. Toggle **Players / Bones / Ball / Bat / Wicket / Pitch** on the video, or press **Expand** to fit the clip to the screen while keeping every overlay aligned; press **Fit screen** or **Esc** to return. The overlay is always present: it says “Detecting…” while the service works and “No batsman/bowler/ball/bat/wicket/pitch in window” when nothing is found. Detection is independent of the **Engine** selector — choosing browser ball tracking does not remove the overlay while the Python service is running. The shot classifier also starts automatically on upload like the reference classifier: the **Unified AI vision** card first shows “CricVision is analysing”, then the large predicted shot, model confidence and the full ten-class probability distribution. **Classify again** re-runs the deep **EfficientNet-B0 + BiGRU attention** model on the current start/end window; full delivery analysis fills it in too. All inference is local and optional — best-effort overlays never invalidate the measured ball call.
- **Velodrome UI:** every screen uses the shared light-grey canvas, white rounded cards, lime/violet accents, pill controls, tabular metrics, responsive 3→2→1 grid and reduced-motion/focus states defined in `DESIGN.md`. The hero, Overview / Video analysis / AI vision tabs, KPI row and Unified AI vision panel are the single entry point for all three integrated reference projects — there are no separate-looking apps or dashboards.
- Session logs persist in browser localStorage. Estimates come from ball size in the image: calibrate the lens and shoot 60 fps or better. The service uses a free local cricket-ball detector (see below). Not built yet: line/length in live tablet mode, ball-by-ball lip sync with a real broadcast feed.

## Free local cricket-ball model
On first service start, the setup installs Ultralytics and downloads the
MIT-licensed, cricket-trained YOLOv8 ball checkpoint (6.25 MB) to
`service/models/cricket-ball-yolov8.pt`. It runs locally with no paid API or
token, and the download is SHA-256 verified. Set `BALL_MODEL=/absolute/path/best.pt`
to use other weights, or `BALL_MODEL=off` to disable the model; if download or
inference fails, motion tracking remains available and `/health` reports why.
`BALL_CONF` tunes confidence. `BALL_IMGSZ` defaults to 960 for more detail on small balls; set it to 640 on a slower CPU for faster analysis. `BALL_SAMPLE_FPS` defaults to 15 model inferences per second to keep CPU analysis responsive while retaining the original frame timestamps; increase it for denser tracks or lower it on slower machines.
After the sampled pass finds a flight, the model also runs on every frame across that flight, so the track stays dense where it matters.

Other detection settings (all optional):

| Setting | Default | What it does |
|---|---|---|
| `BALL_DEVICE` | CPU | `mps` runs the ball model on the Apple-silicon GPU (faster; results can differ slightly from CPU) |
| `BALL_COLOURS` | `tennis,red,yellow` | Ball colours the colour+motion finder looks for. Also `pink`, `green` (green is off by default: grass) |
| `LIVE_WIDTH` | `640` | Working width of live-camera frames (same as uploads) |
| `LIVE_SECONDS` | `4` | Seconds recorded per BOWL NOW press |
| `LIVE_FPS` | camera default | Ask the live camera for this frame rate (60+ recommended) |

Live-tablet pace is an **estimate**: without camera calibration the service assumes the camera frame spans the 20.12 m pitch, so the app shows it as "≈ N km/h est." and says the assumption. See `DETECTION_AUDIT.md` for what is measured, what is estimated and what is not detected.

**License note (YOLO):** This project can use **Ultralytics YOLO** for ball/person/pose detection. **Ultralytics YOLO is AGPL-3.0 licensed**. If you use/distribute/host this project with Ultralytics YOLO, ensure you comply with AGPL-3.0 obligations (including source-code availability requirements where applicable). The default cricket-ball checkpoint referenced above is noted as MIT-licensed by its source; verify third-party model/license terms before production/commercial use.

This checkpoint detects the ball only. Player/bat movement and contact still
come from the separate player and motion analysis, and wicket detection only
recognizes visible LED-stump lighting and stumps knocked out of place. Run-outs and
stumpings are not detected; a catch is only a "chance", from the flight and the field
chosen in the app. Contact and wicket cues are estimates and require review.
`/health` shows the active detector, model path and any model error.

## Python clip engine (more accurate shot direction and beehive)
When `bash run-service.sh` is running, the app sends each recorded or chosen clip
to `POST /analyse-clip` and the Python engine analyses a 20-second section (the
browser also samples frames). For longer uploads, choose the section start time
under the video and analyse that section to target a later delivery. YOLO uses
`BALL_SAMPLE_FPS` to balance speed and track density. It uses the local cricket-ball model or `BALL_MODEL` when set,
then falls back to motion if unavailable. If the service is not running, the app
analyses in the browser as before. Choose under
**Camera & ground settings → Engine** ("Python if running" or "Browser only").

**Player and bat contact.** The engine first finds the people in the frames,
picks the batter (the person the ball travels to) and only then accepts bat
contact: the ball must be inside the batter's area *and* turn sharply or speed
up. For the best person and bat detection add a YOLO model:

    service/.venv/bin/pip install ultralytics
    mkdir -p service/models
    curl -L -o service/models/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt

The engine uses `service/models/yolo11n.pt` automatically when it is there
(`PERSON_MODEL=<path>` picks other weights, `PERSON_MODEL=off` turns it off).
The bat is looked for in a close-up around the batter (COCO "baseball bat" is
the nearest class to a cricket bat); the batter's own height then scales the
swing, so heights do not depend on the camera settings. Bat speed is an estimate:
a bat pointing at the camera looks short, and how short gives its tilt, so the turn
toward the camera is included. It is shown with a range and compared with the least
bat speed that explains how fast the ball left (`web/src/lib/biomech.js`); a speed too
slow for that reads "Not measured".

**Creases.** The popping crease is looked for, never required (`service/crease.py`).
Every answer has a status and a confidence:

| Status | Meaning |
| --- | --- |
| `detected` | The painted line was seen along at least 60 % of its length |
| `reconstructed` | Part of it was seen (25 % or more); the rest is drawn along the same line |
| `estimated` | No line seen; placed 1.22 m in front of the stumps from the stumps, the pitch measurements and the camera. If the stumps are hidden, from the batter's size (low confidence) |
| `unavailable` | Not enough in view |

A white line only counts where a crease can be, so seams and other markings are not
taken for one. The stumps also set the camera distance and the line of the ball.

**Ball speed** is the speed at release, not the average down the pitch (`web/src/lib/releasePace.js`).

**Umpire's view.** Under each analysed ball: stumps hit, LBW, caught, no-ball, wide,
full toss, bye and leg bye (`web/src/lib/umpire.js`), each with a reason, a confidence
and "can't tell" when the clip does not show it. These are suggestions. The score only
changes when you press the button beside one.

Two more models make the ball and bat more accurate (both used automatically
when present in `service/models/`):

    curl -L -o service/models/yolo11s.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt
    curl -L -o service/models/yolo11n-pose.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt

- `yolo11s.pt` (ball assist): after a first colour/motion pass, its "sports
  ball" class looks for the ball around that movement (from 1.3 s before it, so
  the delivery is covered). Its boxes join the blobs, fill gaps, and give a
  steady ball size, which is what depth, distance and pace come from.
  `BALL_ASSIST=off` turns it off; `BALL_ASSIST_IMGSZ=960` is faster, 1280 sees
  a smaller ball. Costs about 0.3 s a frame on a Mac CPU.
- `yolo11n-pose.pt` (wrists and bones): the bat is followed from the batter's
  hands to where its end is seen, and the
  same weights power the 17-point skeleton overlay. `POSE_MODEL=off` turns off
  this Python model; it does not disable the browser MediaPipe fallback.
- `yolov8s-worldv2.pt` (the bat): looks at every frame twice, at the whole close-up
  of the batter and at the part a bat in these hands can reach. `service/bat_track.py`
  keeps the boxes that make one swing and drops stumps, net cords, trouser legs, the
  ball and anything that did not move. A frame where the bat is hidden or blurred away
  has no bat: nothing is guessed. Without this file no bat is drawn. See
  `service/dataset/README.md` for the download. `BAT_MODEL=off` turns it off.
  It adds a few seconds to a clip on a Mac GPU, more on the CPU.
- **Bat flow** (ball report and batting graphs, `web/src/lib/batFlow.js`): the traced bat
  drawn on up to nine frames cut from the video itself, with the path of its end. The
  video player shows the same trace. Both are in the picture's own pixels, never from the
  3D view. The pictures are kept with the last six balls; older balls show the traced body.

When a clip has a detected batter but no YOLO pose points, the Match Centre can
use MediaPipe Pose Landmarker Lite as a browser fallback. It processes video
frames locally in `VIDEO` mode and uses the batter's 33 landmarks to estimate
the wrist/elbow swing path; the existing ball and shot checks remain unchanged.
The WASM runtime and model are fetched from jsDelivr and Google on first use;
video frames are not uploaded. If those assets are unavailable, analysis
continues without pose-derived swing data and shows a warning. Shot labels are
still geometric estimates, not predictions from a trained shot classifier.

A delivery and a shot seen apart (the bowler or the bat hid the ball, or it was
only caught coming back off a net) are joined when the batter's swing falls
between them, so line, length and pace stay on the shot's record.

Without the model the engine uses OpenCV's HOG people model, or, on OpenCV 5
(which has no HOG), shapes that moved once the camera's own pan and shake are
removed. That fallback is a heuristic.

**Which end was the camera?** Shot direction depends on this, so it is read from
the clip (the ball shrinks when filmed from behind the bowler, grows from behind
the batter). The **Camera** setting is used when the clip is unclear; a clear
reading overrides it and the checks say so.

**Right- and left-handers.** *Batter hand* is on **Auto**: the Python engine reads it from
the batter's stance, or you can fix it to right or left. Every ball stores its batter hand. Off/leg side,
line, shot region, wagon wheel and commentary follow that hand. If a ball was
logged with the wrong hand, open *Wrong call?* and tap RH or LH for that ball:
it is re-analysed from the stored track. Manual run corrections are kept.

**Shot direction when the ball is lost at contact.** The bat and body often hide
the ball, so the delivery and the shot become two tracks. Three rules keep the
direction right in that case:
- the camera end is read only from ball positions *before* bat contact, because
  a drive coming back at the camera also grows;
- a "shot" that is really the delivery carrying on after an unseen bounce is
  rejected, and a shot needs at least 5 tracked positions;
- a track that starts with the shot is used from its first frame.

`web/tests/realcamera.test.js` checks this with an independent phone-camera
model. It places the camera behind either end, near or far, zoomed, or off the
pitch line, and the app is not told where it is.

**Can you rely on it?** Each ball shows *Reliable*, *Check these figures* or
*Do not rely on this*. It checks the frame rate, the number of tracked frames,
pace, release height, the bounce, exit speed, carry, launch angle, whether the
shot direction is certain, batter and bat contact, and duplicate clips. When the
direction is uncertain, commentary names only the off or leg side. When a ball is
on hold, only the runs are spoken.

**No silent fallbacks.** Whenever the app has to fall back or assume
something, the ball's checks say so:
- the Python engine failed and the browser was used (with the reason);
- the server assumed 30 fps, rebuilt timestamps, analysed only 20 s, could not
  use the ball model, or player detection failed;
- the camera end was assumed or corrected;
- the browser scan stopped early;
- ball positions were dropped as noise;
- the ball was lost for a while;
- two tracks were joined, or refused because they cannot be the same ball.

Each delivery is also checked physically:
- it must travel toward the batter. If it runs the other way, the other camera
  end is tried; if neither works, the ball is held, so a mirrored shot never
  goes on air;
- the release must be seen;
- the ball must stay near the pitch line and between 0 and 4 m high.

The app refuses to analyse a clip when the video size is unknown, when the track
is mostly noise, or when no batter hand is set. The whole path from a clip's
pixel track to a ball is one tested function: `web/src/lib/clipAnalysis.js`.

## Check the service
    curl http://localhost:8000/health

## Tests
    bash run-and-test-all.sh   # full setup + all tests + smoke tests, then starts the app
    cd web && npm test && npm run build
    cd service && .venv/bin/python -m pytest -q

## Layout
    service/   Python API; features/{ball_detection,batter_detection,pose_detection,shot_detection}/ entry points; existing modules remain compatible
    web/       React: src/components/{LiveTablet,CricketTracker,PitchMap,Field3D,MatchCentre,WagonField}.jsx, src/lib/{cricketMath,pitch,match,analytics,delivery,autoDetect,scanVideo}.js, tests/{pitch,match,speed,analytics,delivery}.test.js; service/test_metrics.py, service/test_yolo.py

## TV and edited clips (cuts, moving camera, wickets)

The ball maths needs one fixed camera filming one delivery. The clip engine
(`service/broadcast_video.py`) now checks for clips that break this:

- **Camera cuts.** The clip is split at every hard cut, and a ball track never
  crosses one. If there is more than one shot, the checks say "Edited clip: N
  camera shots" and name the shot the ball was tracked in.
- **Moving camera.** If the camera zooms more than 10 % or pans more than 25 % of
  the frame during the delivery, there is an error check "TV camera zoomed or
  panned". Speed, length, line and direction are then held: they are not shown
  on air or in the commentary. Frames where the whole picture moves (more than
  150 motion blobs) are not used for ball tracking.
- **Bowled (LED stumps).** In a view down the pitch (a beige strip on green
  grass), the engine watches the batter's stumps. If lit pixels appear there and
  stay lit, the ball is logged as **W — bowled (to confirm)**. This works even
  when the flight could not be measured. Tap W to confirm, or set the runs to
  overrule it. Wooden stumps, LBW and catch chances are suggested in the umpire's view
  and never scored on their own. Run-outs and stumpings are not detected: use W.

## All three references, inside the one app

Everything from the three desktop projects is now a feature of this app, not a
separate URL:

- **Shot classification** (`cricket-shot-classification`): EfficientNet-B0 +
  BiGRU + temporal attention, with the trained checkpoint in
  `service/models/shot-classifier-exp04-best.pth`. `service/shot_model.py` serves
  `POST /predict-shot`; `/health` reports `shotModel`. The Match Centre calls it
  after an analysed batting clip and shows the label plus top probabilities in
  the **Unified AI vision** card.
- **Batsman, bowler, ball, bat, wicket, pitch and pose bones**
  (`Cricket-Vision-AI` + `CricPose360`): `service/vision.py` samples the selected
  video window with local YOLO weights, returning per-frame boxes for exactly
  those six classes plus 17-point COCO skeletons for the two named players via
  `POST /detect-pose`. Fielders, keepers and unrelated objects are filtered out;
  tracks are smoothed, one-frame flickers are rejected and the client rebuilds
  each frame with cubic interpolation at exact video time. Boxes and ball/bat
  marks carry confidence labels, held detections fade, and the ball gets a
  short fading trail. `web/src/components/VisionOverlay.jsx` draws them directly
  on the Match Centre video with Players / Bones / Ball / Bat / Wicket / Pitch
  toggles; the overlay stays visible while detecting and says explicitly when a
  window has no detections. The CricPose360 demo is preserved in
  `service/reference/cricpose360_pose_demo.py`.
- **Browser pose fallback** (`web/src/lib/poseLandmarker.js`): MediaPipe Pose
  Landmarker Lite still estimates wrist/elbow swing points when Python pose
  points are missing, without sending video frames anywhere.
- **Physics and provenance** (`Cricket-Vision-AI` design): ball tracking,
  `BroadcastChecks`, `DeliveryInsight`, canonical results and engine diagnostics
  keep inferences separate from measurements and say when a fallback was used.

Notes:

- Set `SHOT_MODEL=/path/to/weights.pth` or `POSE_MODEL=/path/to/yolo-pose.pt`
  to override the bundled weights; `POSE_MODEL=off` disables Python pose.
- If a model is missing, its endpoint returns a structured `ok:false` result and
  the rest of the analysis continues. The deep shot label is a **second
  opinion**, not a replacement for measured angle, exit speed, carry and
  contact; its confidence is model probability, not ground truth.
- `service/requirements.txt` includes PyTorch/torchvision and Ultralytics, so
  the first run installs the local model dependencies.
- Verified by `bash run-and-test-all.sh`: web tests + build, all Python service
  tests, and `/health`, `/predict-shot`, `/detect-pose` smoke tests.

The original full project sources are kept as read-only references under
`ports/`. They are not started by any app command. See `ports/README.md`.

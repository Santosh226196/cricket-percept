# Cricket ball tracker: Python service + React tablet app

Runs fully on your own computer. No cloud, no API keys.

## Requirements
- Python 3.10+
- Node.js 18+ (npm)

## One command to start everything
    bash run-all.sh            # Mac / Linux: starts service (8000) + web app (5173); Ctrl+C stops both
    run-all.bat                # Windows

Or one at a time, in two terminals:

    bash run-service.sh        # Python service
    bash run-web.sh            # React app

## Run it (Windows)
    run-all.bat                # or run-service.bat and run-web.bat in two windows

Open http://localhost:5173 (from a tablet on the same Wi-Fi: http://YOUR-COMPUTER-IP:5173).

**Paste this into your terminal to start everything:**
```bash
cd ~/Downloads/cricket-percept && bash run-all.sh
```

Tab "Live tablet": press BOWL NOW. The service projects pace from the tracked segment (no more 300 km/h from a short clip), estimates runs from the post-contact flight and speaks the call.
Tab "Analyse a video": **drop any video** or **open the browser camera** — both options are on the same screen. With the camera, press **Record one ball** (6 s by default, adjustable 1–15 s); the clip is captured, scanned at **8× playback** with early finish once a stable flight is found, and **all calculations start automatically**. The app finds the ball in your browser (no service needed) and draws a **3D pitch and boundary** (Three.js — orbit/zoom, bowler/batter/top views, ball flight, bounce point, direction arrow) with a **2D toggle**, plus line/length/swing and — in batting mode — the shot direction on a field fan and a **0–100 batsman power rating** with a shot-by-shot session log. Use ◀ Frame / Frame ▶ to inspect the ball frame by frame and trim the detected flight if needed.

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
- **Match centre** ("live matches" style): switch **Bowling / Batting** in the header. Record or drop **one ball at a time** — including dot balls — and every delivery is analysed and logged automatically. Bowling mode shows release speed, length (m/zone), line, **swing in cm** and swing kind (in/out/straight) with a 3D blue swing path and dashed straight reference. Batting mode finds bat contact (the low point where the ball rises), fits launch from post-contact flight, and shows shot region, carry, exit speed, power, fielding-zone fan, and a highlighted fielder most likely to collect the ball. Scoreboard with runs/wickets, overs, run rate, dot balls, 4s/6s, over-by-over summary, ball-by-ball table, and per-ball **analysis time in ms**. Runs are classified from carry, exit speed, launch and the gap to the nearest fielder (6/4/3/2/1/dot — not always 1 after contact), explained under a broadcast-style commentary line, and can be corrected with one click (0/1/2/3/4/6/W). Bowling pace is projected from the tracked flight to the batting crease, so short clips no longer read as 300 km/h. The **3D ground below** shows the current ball with a live scoreboard. Below it you can switch to **Wagon + field**, **All bounces/All shots** or **Wagon wheel**. The dedicated wagon/fielding map is a top-down ground with mow stripes, boundary rope, 30-yard and 15-yard circles, pitch, WK/bowler/umpires, a full list of off-side/leg-side fielding positions, the eleven shot-zone guides, and animated shot lines coloured by run value. It supports left-hand mirroring, run/zone filters, fielder toggles, hover tooltips, a legend and a 1s–6s / Runs / BF summary. After **6 balls** the Match centre shows a wagon wheel and last-over analysis (runs, dots, avg swing cm, avg speed). On the 3D ground: ball movement is a red ground line; bowling shows blue swing path vs dashed straight line; batting shows red shot direction arrow to the highlighted fielder/zone, last-6-ball wagon spokes on the ground, and run lanes between creases for 1/2/3 runs. View presets: Bowler / Batter / Batting / **Shot cam** (zooms in from the batter along the measured shot) / Top; all of these controls sit in a toolbar above the ground box, never on top of the field. Drag to orbit, scroll to zoom, **Zones** toggles sectors, **Fielders** shows named positions, **Place fielder** lets you tap to drop a marker. The match centre is mobile-responsive: segmented buttons share the full width and the scorecard/table stack cleanly.
- Session logs persist in browser localStorage. Estimates come from ball size in the image: calibrate the lens and shoot 60 fps or better. Not built yet: trained detector, line/length in live tablet mode, ball-by-ball lip sync with a real broadcast feed.

## Check the service
    curl http://localhost:8000/health

## Tests
    cd web && npm test && npm run build
    python3 -m unittest discover -s service -p 'test_*.py'

## Layout
    service/   Python: main.py (API), detect.py, track.py, metrics.py, call.py, source.py, machines/
    web/       React: src/components/{LiveTablet,CricketTracker,PitchMap,Field3D,MatchCentre}.jsx, src/lib/{cricketMath,pitch,match,autoDetect,scanVideo}.js, tests/{pitch,match,speed}.test.js; service/test_metrics.py

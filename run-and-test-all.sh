#!/usr/bin/env bash
# One command to set up, test and run the whole cricket-percept app.
# Everything is integrated into the main app: shot classification, player/ball
# detection and pose bones are available at the single web URL below.
# Ctrl+C stops both the web app and its internal Python service.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

SVC="$ROOT/service"
WEB="$ROOT/web"
SVC_PY="$SVC/.venv/bin/python"

PIDS=()
cleanup() {
  trap - INT TERM EXIT
  [ "${#PIDS[@]}" -eq 0 ] || printf "\nStopping cricket-percept...\n"
  for pid in ${PIDS[@]+"${PIDS[@]}"}; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

step() { printf '\n=== %s ===\n' "$1"; }

wait_for_url() {
  local url="$1" label="$2"
  for _ in $(seq 1 90); do
    if curl -fsS -o /dev/null "$url"; then return 0; fi
    sleep 1
  done
  printf '%s did not become ready at %s\n' "$label" "$url" >&2
  return 1
}

download_if_missing() {
  local path="$1" url="$2" label="$3"
  if [ -f "$path" ]; then return 0; fi
  printf 'Downloading %s...\n' "$label"
  mkdir -p "$(dirname "$path")"
  curl -L --fail --silent --show-error -o "$path" "$url"
}

# Another copy on these ports would answer instead of this one, with older results.
for port in 3000 8000 3443; do
  pid="$( (lsof -nP -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null || true) | head -1)"
  if [ -n "$pid" ]; then
    printf 'Port %s is already in use by: %s\nfrom: %s\n' "$port" "$(ps -o command= -p "$pid" | cut -c1-120)" \
      "$(lsof -a -p "$pid" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p')" >&2
    printf 'If that is an older copy of this app, press Ctrl+C in its window (or run: kill %s) and start again.\n' "$pid" >&2
    exit 1
  fi
done

step "1/4 dependencies"
command -v python3 >/dev/null || { echo "Python 3.10+ is required."; exit 1; }
command -v npm >/dev/null || { echo "Node.js 18+ (npm) is required."; exit 1; }
[ -x "$SVC_PY" ] || python3 -m venv "$SVC/.venv"
"$SVC_PY" -m pip install -q -r "$SVC/requirements.txt"
[ -d "$WEB/node_modules" ] || npm --prefix "$WEB" install
[ -f "$SVC/sample.mp4" ] || (cd "$SVC" && "$SVC_PY" make_sample.py)

# Models used by the integrated features. Each is optional at runtime, but the
# all-in-one command provisions them so the first run exercises every feature.
download_if_missing "$SVC/models/yolo11n-pose.pt" \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt \
  "YOLO pose weights"
if [ ! -f "$SVC/models/shot-classifier-exp04-best.pth" ]; then
  for candidate in \
    "$ROOT/ports/cricket-shot-classification/exp04_best.pth" \
    /Users/apple/Desktop/cricket-shot-classification/exp04_best.pth; do
    if [ -f "$candidate" ]; then
      cp "$candidate" "$SVC/models/shot-classifier-exp04-best.pth"
      break
    fi
  done
fi
(cd "$SVC" && "$SVC_PY" fetch_model.py) || \
  echo "Cricket-ball weights unavailable; motion tracking will be used." >&2

if [ "${SKIP_TESTS:-0}" = "1" ]; then
  step "2/4 tests skipped (SKIP_TESTS=1)"
else
  step "2/4 web app tests"
  npm --prefix "$WEB" test
  npm --prefix "$WEB" run build

  step "3/4 Python service tests"
  (cd "$SVC" && .venv/bin/python -m pytest -q)

  step "4/4 integrated feature smoke tests"
  (cd "$SVC" && .venv/bin/python - <<'PY'
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)
health = client.get("/health").json()
assert health["ok"] is True, health
assert health["shotModel"]["available"] is True, health["shotModel"]
assert health["visionModel"]["available"] is True, health["visionModel"]

with open("sample.mp4", "rb") as fh:
    clip = fh.read()
headers = {"Content-Type": "video/mp4"}

shot = client.post(
    "/predict-shot?start_seconds=0&end_seconds=3",
    content=clip,
    headers=headers,
).json()
assert shot.get("ok"), shot
print("shot:", shot["prediction"], round(shot["confidence"], 1), "%")

vision = client.post(
    "/detect-pose?start_seconds=0&end_seconds=2&max_frames=6",
    content=clip,
    headers=headers,
).json()
assert vision.get("ok"), vision
assert len(vision["joints"]) == 17 and len(vision["bones"]) >= 12, vision
assert 1 <= vision["frameCount"] <= 6 and vision["frames"], vision
print("vision:", vision["frameCount"], "frames,", len(vision["bones"]), "bone edges")
PY
  )
fi

step "starting the one app"
export BALL_MODEL="${BALL_MODEL:-models/cricket-ball-yolov8.pt}"
export SOURCE="${SOURCE:-sample.mp4}"

(cd "$SVC" && exec .venv/bin/python -m uvicorn main:app --host 0.0.0.0 --port 8000) &
PIDS+=($!)
# The finished build opens much faster on a phone than the developer version,
# which sends every source file by itself. DEV=1 keeps the developer version.
WEB_MODE=(preview)
if [ "${DEV:-0}" = "1" ] || ! (cd "$WEB" && ./node_modules/.bin/vite build --logLevel error); then WEB_MODE=(); fi
(cd "$WEB" && SERVICE_URL=http://localhost:8000 exec ./node_modules/.bin/vite ${WEB_MODE[@]+"${WEB_MODE[@]}"} \
  --host 0.0.0.0 --port 3000 --strictPort) &
PIDS+=($!)

wait_for_url http://localhost:8000/health "Python service"
wait_for_url http://localhost:3000 "Web app"
kill -0 "${PIDS[0]}" 2>/dev/null || { echo "The Python service stopped while starting. See the message above." >&2; exit 1; }
ADDRESS="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || hostname -I 2>/dev/null | cut -d' ' -f1 || true)"
ADDRESS="${ADDRESS:-YOUR-COMPUTER-IP}"

cat <<MSG

All integrated features are ready in one app:

  http://localhost:3000

From a phone or tablet on the same Wi-Fi: http://$ADDRESS:3000
With the live camera on the phone: https://$ADDRESS:3443 (accept the warning once)

The Python service runs internally on port 8000 behind this app; there are no
separate dashboards, ports or URLs to open. Ctrl+C stops everything.
MSG

# Stop both if either one exits.
while kill -0 "${PIDS[0]}" 2>/dev/null && kill -0 "${PIDS[1]}" 2>/dev/null; do
  sleep 1
done

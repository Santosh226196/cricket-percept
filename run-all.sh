#!/usr/bin/env bash
# One command to start everything: Python vision service + React app.
# Ctrl+C stops both. Usage: bash run-all.sh
set -uo pipefail
cd "$(dirname "$0")" || exit 1

command -v python3 >/dev/null || { echo "Python 3.10+ is required."; exit 1; }
command -v npm >/dev/null || { echo "Node.js 18+ (npm) is required."; exit 1; }

SVC_PID=""
WEB_PID=""
stop_all() {
  trap - INT TERM EXIT
  [ -n "$SVC_PID" ] && kill "$SVC_PID" 2>/dev/null
  [ -n "$WEB_PID" ] && kill "$WEB_PID" 2>/dev/null
  wait 2>/dev/null
}
trap stop_all INT TERM EXIT

echo "Booting cricket-percept (first run installs dependencies)…"
bash run-service.sh & SVC_PID=$!
bash run-web.sh    & WEB_PID=$!

cat <<'MSG'

  Ready:
    Web app   http://localhost:5173   (tablet: http://YOUR-COMPUTER-IP:5173)
    Service   http://localhost:8000   (health: http://localhost:8000/health)

  Drop a video in the "Analyse a video" tab. Ctrl+C stops both.
MSG

# Stop both if either one exits.
while kill -0 "$SVC_PID" 2>/dev/null && kill -0 "$WEB_PID" 2>/dev/null; do
  sleep 1
done

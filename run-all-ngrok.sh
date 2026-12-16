#!/usr/bin/env bash
# One command: Python service (8000) + React web (5173) + a public ngrok URL.
# Ctrl+C stops all three.
#   bash run-all-ngrok.sh
#
# The web app proxies /health, /analyse-clip, /ws and /remote-ws to the Python
# service, so a single ngrok tunnel on 5173 is enough for phones and browsers.
set -uo pipefail
cd "$(dirname "$0")" || exit 1

for bin in python3 npm ngrok; do
  command -v "$bin" >/dev/null || { echo "$bin is required."; exit 1; }
done

SVC_PID=""; WEB_PID=""; NGROK_PID=""
LOG_DIR="${TMPDIR:-/tmp}"
SVC_LOG="$LOG_DIR/cricket-service.log"
WEB_LOG="$LOG_DIR/cricket-web.log"
NGROK_LOG="$LOG_DIR/cricket-ngrok.log"

cleanup() {
  trap - INT TERM EXIT
  echo ""
  echo "Shutting down..."
  [ -n "$NGROK_PID" ] && kill "$NGROK_PID" 2>/dev/null
  [ -n "$WEB_PID" ] && kill "$WEB_PID" 2>/dev/null
  [ -n "$SVC_PID" ] && kill "$SVC_PID" 2>/dev/null
  wait 2>/dev/null
  exit 0
}
trap cleanup INT TERM EXIT

echo "Starting Python service (8000)..."
bash run-service.sh > "$SVC_LOG" 2>&1 & SVC_PID=$!

echo "Starting web app (5173)..."
bash run-web.sh > "$WEB_LOG" 2>&1 & WEB_PID=$!

# Wait for the web server to answer before opening the tunnel.
for i in $(seq 1 60); do
  curl -s -o /dev/null "http://localhost:5173/" && break
  kill -0 "$WEB_PID" 2>/dev/null || { echo "Web app exited. See $WEB_LOG"; exit 1; }
  sleep 1
done

echo "Starting ngrok tunnel on 5173..."
ngrok http 5173 --log=stdout > "$NGROK_LOG" 2>&1 & NGROK_PID=$!

PUBLIC=""
for i in $(seq 1 30); do
  PUBLIC=$(curl -s http://127.0.0.1:4040/api/tunnels 2>/dev/null \
    | python3 -c 'import sys,json;print(next((t["public_url"] for t in json.load(sys.stdin).get("tunnels",[]) if t["public_url"].startswith("https")),""))' 2>/dev/null)
  [ -n "$PUBLIC" ] && break
  kill -0 "$NGROK_PID" 2>/dev/null || { echo "ngrok exited. See $NGROK_LOG"; exit 1; }
  sleep 1
done

if [ -z "$PUBLIC" ]; then
  echo "Could not read the ngrok URL. Open http://127.0.0.1:4040 or see $NGROK_LOG"
else
  cat <<MSG

  ============================================================
   LOCAL
     Web app   http://localhost:5173/zoota
     Service   http://localhost:8000   (health: /health)

   PUBLIC (ngrok)
     Web app   $PUBLIC/zoota
     Service   $PUBLIC/health   (proxied through the web app)

   Phone on any network: open the PUBLIC web app, then use the
   camera / clip. The phone-remote link uses the same host.
  ============================================================

MSG
fi

echo "Logs: $SVC_LOG | $WEB_LOG | $NGROK_LOG"
echo "Press Ctrl+C to stop everything."

while kill -0 "$SVC_PID" 2>/dev/null && kill -0 "$WEB_PID" 2>/dev/null; do
  sleep 1
done

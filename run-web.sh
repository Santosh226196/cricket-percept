#!/usr/bin/env bash
# Starts the React app on http://localhost:5173
cd "$(dirname "$0")/web" || exit 1
if [ ! -d node_modules ] || [ ! -d node_modules/@mediapipe/tasks-vision ]; then
  npm install --no-audit --no-fund
fi
exec ./node_modules/.bin/vite --host --port "${PORT:-5173}"

#!/usr/bin/env bash
# Starts the React app on http://localhost:5173
cd "$(dirname "$0")/web" || exit 1
[ -d node_modules ] || npm install
exec ./node_modules/.bin/vite --host --port "${PORT:-5173}"

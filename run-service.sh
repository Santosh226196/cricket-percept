#!/usr/bin/env bash
# Starts the Python vision service on http://localhost:8000
cd "$(dirname "$0")/service" || exit 1
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
[ -f sample.mp4 ] || python make_sample.py
# Change SOURCE to your clip, or camera:0 for a live camera. MACHINE=serial SERIAL_PORT=/dev/ttyUSB0 for a relay board.
export SOURCE="${SOURCE:-sample.mp4}"
exec uvicorn main:app --host 0.0.0.0 --port 8000

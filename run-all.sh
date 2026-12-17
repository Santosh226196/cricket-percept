#!/usr/bin/env bash
# Quick start for the single cricket-percept app (same one URL as the full test runner).
# Set RUN_TESTS=1 to run the full test/smoke suite before starting.
set -euo pipefail
cd "$(dirname "$0")" || exit 1

if [ "${RUN_TESTS:-0}" = "1" ]; then
  exec bash run-and-test-all.sh
fi
exec env SKIP_TESTS=1 bash run-and-test-all.sh

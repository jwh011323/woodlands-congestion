#!/usr/bin/env bash
# Start the image server (port 8081) and Label Studio (port 8080) for labelling.
# Stop both with Ctrl+C.
set -euo pipefail
cd "$(dirname "$0")/.."

export COLLECT_ANALYTICS=false SENTRY_DSN="" FRONTEND_SENTRY_DSN=""

.venv/bin/python scripts/serve_images.py &
IMG_PID=$!
trap 'kill $IMG_PID 2>/dev/null' EXIT

.venv-label/bin/label-studio start --data-dir data/label-studio --port 8080 --internal-host localhost

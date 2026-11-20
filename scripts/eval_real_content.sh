#!/usr/bin/env bash
# Real camera content test (pre-registered in docs/PREREGISTRATION_REAL_CONTENT.md).
#
# Scores the shipped model on real photographs (CC0 / public domain, bundled with
# scikit-image) and on a real CCTV clip (OpenCV's vtest.avi) with defects added at known times.
# vtest.avi is downloaded into data/real_content/ (gitignored) and never committed.
#
# Writes models/real_content_metrics.json, models/real_content_evaluation.md and
# models/real_content_video.{json,md}.
set -euo pipefail
cd "$(dirname "$0")/.."
BIN="${MEDIASENTRY_BIN:-build/release/mediasentry}"
PY="${PYTHON:-.venv/bin/python}"
WORK=data/real_content
VTEST="$WORK/vtest.avi"
URL=https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi
[ -x "$BIN" ] || { echo "missing $BIN - run scripts/build.sh first" >&2; exit 1; }
command -v ffmpeg >/dev/null || { echo "the ffmpeg command-line tool is needed to build the test clips" >&2; exit 1; }
mkdir -p "$WORK"
if [ ! -s "$VTEST" ]; then
  echo "downloading $URL"
  curl -fsSL --retry 3 -o "$VTEST.part" "$URL" && mv "$VTEST.part" "$VTEST"
fi
PYTHONPATH="$PWD/python" "$PY" -m mediasentry_ml.evaluate_real_content --vtest "$VTEST" --work "$WORK" \
  --bin "$BIN" --model models/model.json --metrics models/metrics.json

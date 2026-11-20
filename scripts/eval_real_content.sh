#!/usr/bin/env bash
# Real camera content test (docs/PREREGISTRATION_REAL_CONTENT.md, docs/PREREGISTRATION_V3.md).
#
# Usage: [ANALYZE_CONFIG=cfg.json] scripts/eval_real_content.sh [dev|fresh|retest|final] [model.json] [output-prefix]
#   dev   (default): 9 scikit-image photos + OpenCV's vtest.avi CCTV clip (used to find the v2 problem)
#   fresh:           4 scikit-learn / SciPy photos + imageio's cockatoo.mp4 (first opened for the v3 decision)
#   retest:          3 Intel IoT sample videos, CC BY 4.0 (docs/PREREGISTRATION_V3_RETEST.md)
#   final:           3 more Intel IoT sample videos (docs/PREREGISTRATION_RELATIVE_BLUR.md)
# Writes <prefix>.json/.md and <prefix>_video.json/.md
# (default prefix models/real_content for dev, models/real_content_fresh for fresh).
# The source videos are downloaded into data/real_content/ (gitignored) and never committed.
set -euo pipefail
cd "$(dirname "$0")/.."
SET="${1:-dev}"
MODEL="${2:-models/model.json}"
BIN="${MEDIASENTRY_BIN:-build/release/mediasentry}"
PY="${PYTHON:-.venv/bin/python}"
case "$SET" in
  dev)   NAME=vtest.avi;    URL=https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi;          PREFIX="${3:-models/real_content}" ;;
  fresh) NAME=cockatoo.mp4; URL=https://raw.githubusercontent.com/imageio/imageio-binaries/master/images/cockatoo.mp4; PREFIX="${3:-models/real_content_fresh}" ;;
  retest) NAME=retest; PREFIX="${3:-models/real_content_retest}" ;;
  final)  NAME=final;  PREFIX="${3:-models/real_content_final}" ;;
  *) echo "usage: $0 [dev|fresh|retest|final] [model.json] [output-prefix]" >&2; exit 2 ;;
esac
[ -x "$BIN" ] || { echo "missing $BIN - run scripts/build.sh first" >&2; exit 1; }
command -v ffmpeg >/dev/null || { echo "the ffmpeg command-line tool is needed to build the test clips" >&2; exit 1; }
WORK="data/real_content/work_${SET}${ANALYZE_CONFIG:+_custom}"
mkdir -p "$WORK"
VIDEO="data/real_content/$NAME"
if [ "$SET" = retest ] || [ "$SET" = final ]; then
  mkdir -p "$VIDEO"
  if [ "$SET" = retest ]; then CLIPS="car-detection bottle-detection fruit-and-vegetable-detection"
  else CLIPS="store-aisle-detection person-bicycle-car-detection worker-zone-detection"; fi
  for c in $CLIPS; do
    if [ ! -s "$VIDEO/$c.mp4" ]; then
      echo "downloading $c.mp4"
      curl -fsSL --retry 3 -o "$VIDEO/$c.mp4.part" "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/$c.mp4"
      mv "$VIDEO/$c.mp4.part" "$VIDEO/$c.mp4"
    fi
  done
elif [ ! -s "$VIDEO" ]; then
  echo "downloading $URL"
  curl -fsSL --retry 3 -o "$VIDEO.part" "$URL" && mv "$VIDEO.part" "$VIDEO"
fi
PYTHONPATH="$PWD/python" "$PY" -m mediasentry_ml.evaluate_real_content --set "$SET" --video "$VIDEO" \
  --work "$WORK" --bin "$BIN" --model "$MODEL" --metrics "${METRICS:-models/metrics.json}" \
  --out-json "$PREFIX.json" --out-md "$PREFIX.md" --video-prefix "${PREFIX}_video" \
  ${ANALYZE_CONFIG:+--analyze-config "$ANALYZE_CONFIG"}

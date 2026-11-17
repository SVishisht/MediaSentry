#!/usr/bin/env bash
# Temporal ground-truth evaluation: generates synth clips with tuning seeds and with disjoint
# evaluation seeds, analyzes them and compares freeze / black / defect intervals with the
# ground-truth sidecars. Writes models/temporal_metrics.json and models/temporal_evaluation.md.
#
# Usage: scripts/eval_temporal.sh
# Requires: scripts/build.sh (release), the Python venv and models/model.json.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN="${MEDIASENTRY_BIN:-build/release/mediasentry}"
PY="${PYTHON:-.venv/bin/python}"
MODEL="${MEDIASENTRY_MODEL:-models/model.json}"
OUT=data/temporal
[ -x "$BIN" ] || { echo "missing $BIN - run scripts/build.sh first" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "missing $MODEL - run scripts/train.sh first" >&2; exit 1; }
export PYTHONPATH="$PWD/python"
rm -rf "$OUT"
mkdir -p "$OUT/tune" "$OUT/eval"

SECOND_CODEC=mpeg4

# make_clip <dir> <scenario> <duration> <codec> <seed> [extra synth args]
make_clip() {
  local dir="$1" scenario="$2" duration="$3" codec="$4" seed="$5"; shift 5
  local tag="${scenario}_${codec}_seed${seed}"
  for a in "$@"; do [ "$a" = "--vfr" ] && tag="${tag}_vfr"; done
  "$BIN" synth --scenario "$scenario" --output "$dir/$tag.mp4" --truth "$dir/$tag.truth.json" \
    --duration "$duration" --codec "$codec" --seed "$seed" "$@" > /dev/null
  "$BIN" analyze "$dir/$tag.mp4" --model "$MODEL" --output "$dir/$tag.report.json" --quiet
}

echo "== tuning clips (seeds 1-6)"
for seed in 1 2 3 4 5 6; do
  for codec in libx264 "$SECOND_CODEC"; do
    make_clip "$OUT/tune" frozen 12 "$codec" "$seed"
    make_clip "$OUT/tune" mixed 20 "$codec" "$seed"
    make_clip "$OUT/tune" moving 12 "$codec" "$seed"
    make_clip "$OUT/tune" static 12 "$codec" "$seed"
  done
done

echo "== evaluation clips (seeds 101-112)"
for seed in 101 102 103 104 105 106 107 108 109 110 111 112; do
  make_clip "$OUT/eval" frozen 12 libx264 "$seed"
  make_clip "$OUT/eval" mixed 20 libx264 "$seed"
  make_clip "$OUT/eval" moving 12 libx264 "$seed"
  make_clip "$OUT/eval" static 12 libx264 "$seed"
done
for seed in 101 102 103 104 105 106; do
  make_clip "$OUT/eval" frozen 12 "$SECOND_CODEC" "$seed"
  make_clip "$OUT/eval" mixed 20 "$SECOND_CODEC" "$seed"
  make_clip "$OUT/eval" frozen 12 libx264 "$seed" --vfr
  make_clip "$OUT/eval" mixed 20 libx264 "$seed" --vfr
done

echo "== compare with ground truth"
"$PY" -m mediasentry_ml.evaluate_temporal --clips-dir "$OUT/eval" --tuning-dir "$OUT/tune" \
  --metrics-out models/temporal_metrics.json --report-out models/temporal_evaluation.md

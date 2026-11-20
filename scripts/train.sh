#!/usr/bin/env bash
# Workflow steps 4-6: generate the synthetic dataset, extract features with the C++ extractor,
# train, evaluate (baseline, leave-one-family-out, codec robustness) and export the model.
#
# Usage: scripts/train.sh [--scenes N] [--seed S]
# Requires: scripts/build.sh (release) and the Python venv from scripts/setup_*.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

SCENES=270
SEED=20261117
while [ $# -gt 0 ]; do
  case "$1" in
    --scenes) SCENES="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    *) echo "usage: scripts/train.sh [--scenes N] [--seed S]" >&2; exit 2 ;;
  esac
done

BIN="${MEDIASENTRY_BIN:-build/release/mediasentry}"
PY="${PYTHON:-.venv/bin/python}"
[ -x "$BIN" ] || { echo "missing $BIN - run scripts/build.sh first" >&2; exit 1; }
[ -x "$PY" ] || { echo "missing $PY - run scripts/setup_linux.sh or scripts/setup_macos.sh first" >&2; exit 1; }
export PYTHONPATH="$PWD/python"
mkdir -p data models

echo "== [1/6] generate synthetic dataset ($SCENES scenes, seed $SEED) and the hard set"
"$PY" -m mediasentry_ml.generate_dataset --out data/dataset --scenes "$SCENES" --seed "$SEED"
"$PY" -m mediasentry_ml.generate_dataset --out data/dataset_hard --scenes "$SCENES" --seed "$SEED" --hard --quiet

echo "== [2/6] extract features with the C++ extractor"
"$BIN" extract-features --manifest data/dataset/manifest.csv --output data/features.csv
"$BIN" extract-features --manifest data/dataset_hard/manifest.csv --output data/features_hard.csv

echo "== [3/6] train and export the model"
"$PY" -m mediasentry_ml.train_model --features data/features.csv --dataset-dir data/dataset \
  --model-out models/model.json --split-out data/split.json --seed "$SEED"

echo "== [4/6] codec round trip of the held-out test images (H.264 CRF 23 and CRF 35)"
ROUNDTRIP_ARGS=()
if \
   "$BIN" extract-features --manifest data/dataset/test_manifest.csv \
     --output data/features_test_h264_crf23.csv --roundtrip-codec libx264 --roundtrip-quality 23; then
  "$BIN" extract-features --manifest data/dataset/test_manifest.csv \
    --output data/features_test_h264_crf35.csv --roundtrip-codec libx264 --roundtrip-quality 35
  ROUNDTRIP_ARGS=(--roundtrip h264_crf23=data/features_test_h264_crf23.csv
                  --roundtrip h264_crf35=data/features_test_h264_crf35.csv)
else
  echo "libx264 is not available: falling back to MPEG-4 Part 2 at qscale 4 and 12" >&2
  "$BIN" extract-features --manifest data/dataset/test_manifest.csv \
    --output data/features_test_mpeg4_q4.csv --roundtrip-codec mpeg4 --roundtrip-quality 4
  "$BIN" extract-features --manifest data/dataset/test_manifest.csv \
    --output data/features_test_mpeg4_q12.csv --roundtrip-codec mpeg4 --roundtrip-quality 12
  ROUNDTRIP_ARGS=(--roundtrip mpeg4_q4=data/features_test_mpeg4_q4.csv
                  --roundtrip mpeg4_q12=data/features_test_mpeg4_q12.csv)
fi

echo "== [5/6] evaluate"
"$PY" -m mediasentry_ml.evaluate_model --features data/features.csv --split data/split.json \
  --model models/model.json "${ROUNDTRIP_ARGS[@]}" --hard-features data/features_hard.csv \
  --metrics-out models/metrics.json --report-out models/evaluation.md

echo "== [6/6] parity fixture for the C++ inference test"
"$PY" -m mediasentry_ml.make_parity_fixture --model models/model.json --features data/features.csv \
  --split data/split.json --out tests/fixtures/parity_cases.json
"$PY" -m mediasentry_ml.export_model --validate models/model.json
echo "done: models/model.json, models/metrics.json, models/evaluation.md, tests/fixtures/parity_cases.json"

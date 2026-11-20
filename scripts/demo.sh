#!/usr/bin/env bash
# Full demo from a clean state: build, generate the dataset and train the model, generate a
# test clip with known defects, analyze it, validate the report and compare it with the
# clip's ground truth.
#
# Usage: scripts/demo.sh [--keep-model]
#   --keep-model   reuse models/model.json instead of retraining (faster)
# Requires the dependencies from scripts/setup_linux.sh or scripts/setup_macos.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

RETRAIN=1
for arg in "$@"; do
  case "$arg" in
    --keep-model) RETRAIN=0 ;;
    *) echo "usage: scripts/demo.sh [--keep-model]" >&2; exit 2 ;;
  esac
done
PY="${PYTHON:-.venv/bin/python}"
BIN=build/release/mediasentry
export PYTHONPATH="$PWD/python"

echo "=== 1. build (release)"
scripts/build.sh release

if [ "$RETRAIN" = 1 ] || [ ! -f models/model.json ]; then
  echo "=== 2. dataset, C++ feature extraction, training, evaluation, export"
  scripts/train.sh
else
  echo "=== 2. reusing models/model.json"
fi

echo "=== 3. synthetic test clip with known defects (ground truth in reports/demo_clip.truth.json)"
mkdir -p reports
"$BIN" synth --scenario mixed --width 1280 --height 720 --fps 30 --duration 20 --seed 2026 \
  --output reports/demo_clip.mp4 --truth reports/demo_clip.truth.json

echo "=== 4. inspect"
"$BIN" inspect reports/demo_clip.mp4

echo "=== 5. analyze"
"$BIN" analyze reports/demo_clip.mp4 --model models/model.json --output reports/demo_report.json \
    --html reports/demo_report.html

echo "=== 6. validate the report against schemas/report.schema.json"
"$PY" -m mediasentry_ml.validate_report reports/demo_report.json

echo "=== 7. compare with the ground truth"
"$PY" - <<'PYEOF'
import json
truth = json.load(open("reports/demo_clip.truth.json"))
report = json.load(open("reports/demo_report.json"))
detected = {
    "frozen": [(f["start_seconds"], f["end_seconds"]) for f in report["freeze_intervals"]],
    "black": [(s["start_seconds"], s["end_seconds"]) for s in report["black_segments"]],
    "blurred": [(s["start_seconds"], s["end_seconds"]) for s in report["segments"] if s["label"] == "blurry"],
    "dark": [(s["start_seconds"], s["end_seconds"]) for s in report["segments"] if s["label"] == "underexposed"],
    "overexposed": [(s["start_seconds"], s["end_seconds"]) for s in report["segments"] if s["label"] == "overexposed"],
}
print(f"{'interval':<12} {'ground truth (s)':>20} {'detected (s)':>24}")
for iv in truth["intervals"]:
    found = ", ".join(f"{a:.2f}-{b:.2f}" for a, b in detected.get(iv["type"], [])) or "none"
    print(f"{iv['type']:<12} {iv['start_seconds']:>9.2f}-{iv['end_seconds']:<9.2f} {found:>24}")
PYEOF
echo "demo finished: reports/demo_report.json, reports/demo_report.html"

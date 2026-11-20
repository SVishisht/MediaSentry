#!/usr/bin/env bash
# Scores MediaSentry on your own labelled clips (docs/REPRODUCING.md).
#
# Usage: scripts/eval_real.sh [clips-dir] [labels.json]
#   defaults: real/clips and real/labels.json
# Writes models/real_metrics.json and models/real_evaluation.md (commit these two files).
# The clips themselves and real/reports/ are gitignored and never committed.
set -euo pipefail
cd "$(dirname "$0")/.."
CLIPS="${1:-real/clips}"
LABELS="${2:-real/labels.json}"
BIN="${MEDIASENTRY_BIN:-build/release/mediasentry}"
PY="${PYTHON:-.venv/bin/python}"
[ -x "$BIN" ] || { echo "missing $BIN - run scripts/build.sh first" >&2; exit 1; }
[ -d "$CLIPS" ] || { echo "missing clips folder $CLIPS" >&2; exit 1; }
[ -f "$LABELS" ] || { echo "missing $LABELS - copy real/labels.example.json and edit it" >&2; exit 1; }
PYTHONPATH="$PWD/python" "$PY" -m mediasentry_ml.evaluate_real --clips-dir "$CLIPS" --labels "$LABELS" \
  --reports-dir real/reports --model models/model.json --metrics models/metrics.json --bin "$BIN" \
  --out-json models/real_metrics.json --out-md models/real_evaluation.md

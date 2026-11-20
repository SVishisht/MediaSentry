#!/usr/bin/env bash
# Builds the landing page (site/) into one self-contained file: site/dist/index.html.
#
#   scripts/site.sh          refresh the page's data from the repository's results, then build
#   scripts/site.sh --build  build only, from the data already committed in site/src/data
#
# Refreshing needs the release binary (scripts/build.sh), the Python venv and reports/demo_*
# (scripts/demo.sh). Building needs Node.js 20+.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "${1:-}" != "--build" ]; then
  [ -x build/release/mediasentry ] || { echo "missing build/release/mediasentry - run scripts/build.sh" >&2; exit 1; }
  [ -f reports/demo_report.json ] || scripts/demo.sh --keep-model
  PYTHONPATH="$PWD/python" "${PYTHON:-.venv/bin/python}" site/scripts/build_data.py
fi
cd site
if [ -f package-lock.json ]; then npm ci --no-audit --no-fund; else npm install --no-audit --no-fund; fi
npm run lint
npm run build
echo "built site/dist/index.html ($(du -h dist/index.html | cut -f1))"

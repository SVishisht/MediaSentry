#!/usr/bin/env bash
# Runs the automated tests. No network access or external hardware is needed.
#
# Usage: scripts/test.sh [--asan] [--tsan] [--no-python]
#   default   C++ suite (release preset) + Python suite
#   --asan    additionally build the asan preset (AddressSanitizer + UBSan) and run the C++
#             suite and the CLI tests against it
#   --tsan    additionally build the tsan preset (ThreadSanitizer) and run the C++ suite
set -euo pipefail
cd "$(dirname "$0")/.."

ASAN=0
TSAN=0
PYTHON_TESTS=1
for arg in "$@"; do
  case "$arg" in
    --asan) ASAN=1 ;;
    --tsan) TSAN=1 ;;
    --no-python) PYTHON_TESTS=0 ;;
    *) echo "usage: scripts/test.sh [--asan] [--tsan] [--no-python]" >&2; exit 2 ;;
  esac
done
JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)"
PY="${PYTHON:-.venv/bin/python}"

scripts/build.sh release
echo "== C++ tests (release)"
ctest --preset release -j "$JOBS"

if [ "$PYTHON_TESTS" = 1 ]; then
  [ -x "$PY" ] || { echo "missing $PY - run scripts/setup_linux.sh or scripts/setup_macos.sh" >&2; exit 1; }
  echo "== Python tests (release binary)"
  "$PY" -m pytest -q
fi

if [ "$ASAN" = 1 ]; then
  scripts/build.sh asan
  echo "== C++ tests (asan: AddressSanitizer + UndefinedBehaviorSanitizer)"
  ctest --preset asan -j "$JOBS"
  if [ "$PYTHON_TESTS" = 1 ]; then
    echo "== CLI tests against the asan binary"
    MEDIASENTRY_BIN="$PWD/build/asan/mediasentry" "$PY" -m pytest -q tests/python/test_cli.py
  fi
fi
if [ "$TSAN" = 1 ]; then
  scripts/build.sh tsan
  echo "== C++ tests (tsan: ThreadSanitizer)"
  ctest --preset tsan -j "$JOBS"
fi
echo "all requested test suites passed"

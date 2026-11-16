#!/usr/bin/env bash
# Installs MediaSentry build dependencies on macOS with Homebrew and creates the Python venv.
# NOT VERIFIED ON macOS: this script was written on Linux and has not been
# executed on a Mac. No sudo is used.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is required: https://brew.sh" >&2
  exit 1
fi
brew install cmake ninja pkg-config ffmpeg opencv nlohmann-json googletest

PYTHON="${PYTHON:-python3}"
if [ ! -d .venv ]; then
  "$PYTHON" -m venv .venv
fi
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt

echo "--- installed versions ---"
cmake --version | head -1
c++ --version | head -1
for lib in libavformat libavcodec libavutil libswscale opencv4 nlohmann_json gtest; do
  printf '%s %s\n' "$lib" "$(pkg-config --modversion "$lib" 2>/dev/null || echo '?')"
done
.venv/bin/python --version

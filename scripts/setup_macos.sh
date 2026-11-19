#!/usr/bin/env bash
# Installs MediaSentry build dependencies on macOS with Homebrew and creates the Python venv.
# Not yet run on a personal Mac. It is executed by the macOS
# job of .github/workflows/ci.yml (GitHub-hosted macos-latest runner), where it succeeded.
# No sudo is used.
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
for lib in libavformat libavcodec libavutil libswscale opencv5 opencv4 nlohmann_json gtest; do
  pkg-config --exists "$lib" || continue
  printf '%s %s\n' "$lib" "$(pkg-config --modversion "$lib")"
done
.venv/bin/python --version

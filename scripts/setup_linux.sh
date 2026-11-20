#!/usr/bin/env bash
# Installs MediaSentry build dependencies on Debian/Ubuntu and creates the Python venv.
# Verified on Ubuntu 24.04. Uses sudo for apt only.
set -euo pipefail
cd "$(dirname "$0")/.."

sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
  build-essential cmake ninja-build pkg-config ffmpeg \
  libavformat-dev libavcodec-dev libavutil-dev libswscale-dev \
  libopencv-dev nlohmann-json3-dev libgtest-dev python3-venv clang-tidy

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

#!/usr/bin/env bash
# Configures and builds the library, CLI and tests. Usage: scripts/build.sh [release|debug|asan|tsan]
set -euo pipefail
cd "$(dirname "$0")/.."
PRESET="${1:-release}"
cmake --preset "$PRESET"
cmake --build --preset "$PRESET" -j "$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)"
echo "Built preset '$PRESET': build/$PRESET/mediasentry"

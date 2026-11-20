#!/usr/bin/env bash
# Runs clang-tidy with the repository's .clang-tidy over every C++ source of the library, the
# CLI and the C++ tests, using build/release/compile_commands.json. Exits non-zero on any finding.
#
# Usage: scripts/lint.sh
# Requires: clang-tidy (Ubuntu: apt-get install clang-tidy; macOS: brew install llvm) and a
# configured release build (scripts/build.sh).
set -euo pipefail
cd "$(dirname "$0")/.."

TIDY="${CLANG_TIDY:-}"
if [ -z "$TIDY" ]; then
  for candidate in clang-tidy clang-tidy-18 clang-tidy-19 clang-tidy-20 "$(brew --prefix llvm 2>/dev/null)/bin/clang-tidy"; do
    if command -v "$candidate" >/dev/null 2>&1; then TIDY="$candidate"; break; fi
  done
fi
[ -n "$TIDY" ] || { echo "clang-tidy not found (set CLANG_TIDY=/path/to/clang-tidy)" >&2; exit 1; }
[ -f build/release/compile_commands.json ] || scripts/build.sh release

JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)"
echo "== $("$TIDY" --version | grep -i version | head -1)"
FILES=$(git ls-files 'src/*.cpp' 'apps/*.cpp' 'tests/cpp/*.cpp')
COUNT=$(echo "$FILES" | wc -l | tr -d ' ')
echo "== clang-tidy on $COUNT files ($JOBS parallel)"
LOG="$(mktemp)"
status=0
echo "$FILES" | xargs -P "$JOBS" -n 1 "$TIDY" -p build/release --quiet > "$LOG" 2>&1 || status=$?
grep -E "warning:|error:" "$LOG" | sort -u || true
if [ "$status" -ne 0 ]; then
  echo "clang-tidy reported findings (see above)" >&2
  rm -f "$LOG"
  exit 1
fi
rm -f "$LOG"
echo "clang-tidy: 0 findings in $COUNT files"

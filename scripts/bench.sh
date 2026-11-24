#!/usr/bin/env bash
# Reproducible benchmark: generates the inputs with `mediasentry synth`, runs the thread /
# sampling matrix and the optimization before/after pairs, and writes bench/results/*.json
# plus bench/results/summary.md.
#
# Usage: scripts/bench.sh            full run (1280x720 60 s and 1920x1080 30 s, 5 repetitions)
#        BENCH_QUICK=1 scripts/bench.sh   short smoke run (10 s clips, 2 repetitions) written
#                                         to bench/results/quick/ - not for quoting numbers
#        BENCH_OUT=bench/results/macos scripts/bench.sh
#                                         write results to another folder (e.g. per machine)
#        BENCH_ONLY="opt_frame_pool opt_opencv_threads" scripts/bench.sh
#                                         rerun only the runs whose name starts with one of
#                                         the given prefixes (existing inputs are reused)
# Requires: scripts/build.sh (release), the Python venv and models/model.json.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN="${MEDIASENTRY_BIN:-build/release/mediasentry}"
PY="${PYTHON:-.venv/bin/python}"
MODEL="${MEDIASENTRY_MODEL:-models/model.json}"
[ -x "$BIN" ] || { echo "missing $BIN - run scripts/build.sh first" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "missing $MODEL - run scripts/train.sh first" >&2; exit 1; }

if [ "${BENCH_QUICK:-0}" = 1 ]; then
  D720=10; D1080=10; REPEAT=2; OUT=bench/results/quick
else
  D720=60; D1080=30; REPEAT=5; OUT=bench/results
fi
OUT="${BENCH_OUT:-$OUT}"
WARMUP=1
MEDIA=bench/media
mkdir -p "$MEDIA" "$OUT"

HC="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)"
[ "$HC" -gt 8 ] && HC=8
THREADS="1,2,4"
case ",$THREADS," in *",$HC,"*) ;; *) THREADS="$THREADS,$HC" ;; esac
# Thread counts for the convert_in_workers pair (it only applies with 2 or more threads).
PAIR_THREADS="2,4"
case ",$PAIR_THREADS," in *",$HC,"*) ;; *) [ "$HC" -gt 4 ] && PAIR_THREADS="$PAIR_THREADS,$HC" ;; esac

echo "== inputs (H.264 via the project's encoder)"
if [ -n "${BENCH_ONLY:-}" ] && [ -f "$MEDIA/bench_720p.mp4" ] && [ -f "$MEDIA/bench_1080p.mp4" ]; then
  echo "reusing existing inputs in $MEDIA"
else
"$BIN" synth --scenario mixed --width 1280 --height 720 --fps 30 --duration "$D720" --codec libx264 \
  --seed 7 --output "$MEDIA/bench_720p.mp4" --truth "$MEDIA/bench_720p.truth.json"
"$BIN" synth --scenario mixed --width 1920 --height 1080 --fps 30 --duration "$D1080" --codec libx264 \
  --seed 8 --output "$MEDIA/bench_1080p.mp4" --truth "$MEDIA/bench_1080p.truth.json"
fi

run() {  # run <name> <clip> <bench args...>
  local name="$1" clip="$2"; shift 2
  if [ -n "${BENCH_ONLY:-}" ]; then
    local keep=0 prefix
    for prefix in $BENCH_ONLY; do case "$name" in "$prefix"*) keep=1 ;; esac; done
    [ "$keep" = 1 ] || return 0
  fi
  echo "== $name"
  "$BIN" bench "$MEDIA/$clip" --model "$MODEL" --output "$OUT/$name.json" \
    --repeat "$REPEAT" --warmup "$WARMUP" --label "$name" "$@"
}

# ---- Thread / sampling matrix ---------------------------------------------------------------
for clip in 720p 1080p; do
  run "matrix_${clip}_every_frame" "bench_${clip}.mp4" --threads "$THREADS" --every-n 1
  run "matrix_${clip}_5fps" "bench_${clip}.mp4" --threads "$THREADS" --sample-fps 5
done

# ---- Optimization before/after pairs (same input, same machine, same session) ------------
# 1. Fused convert+scale in one sws_scale call vs convert at native size + cv::resize.
run opt_fused_convert_off bench_720p.mp4 --threads 1 --every-n 1 --tuning fused_convert=0
run opt_fused_convert_on  bench_720p.mp4 --threads 1 --every-n 1 --tuning fused_convert=1
# 2. Convert only sampled frames vs convert every decoded frame (5 fps sampling).
run opt_sampled_only_off bench_720p.mp4 --threads 1 --sample-fps 5 --tuning convert_sampled_only=0
run opt_sampled_only_on  bench_720p.mp4 --threads 1 --sample-fps 5 --tuning convert_sampled_only=1
# 3. Frame-buffer pool vs a fresh allocation per sampled frame.
run opt_frame_pool_off bench_720p.mp4 --threads 2 --every-n 1 --tuning use_frame_pool=0
run opt_frame_pool_on  bench_720p.mp4 --threads 2 --every-n 1 --tuning use_frame_pool=1
# 4. OpenCV internal threads limited to 1 while the worker pool runs vs left alone.
run opt_opencv_threads_off bench_720p.mp4 --threads 2 --every-n 1 --tuning limit_opencv_threads=0
run opt_opencv_threads_on  bench_720p.mp4 --threads 2 --every-n 1 --tuning limit_opencv_threads=1
# 5. Luma fast path: sws_scale writes 8-bit grey vs YUV -> BGR -> cvtColor grey.
run opt_luma_fast_path_off bench_720p.mp4 --threads 1,2 --every-n 1 --tuning luma_fast_path=0
run opt_luma_fast_path_on  bench_720p.mp4 --threads 1,2 --every-n 1 --tuning luma_fast_path=1
# 6. macOS only: VideoToolbox hardware decoding vs software decoding (same settings).
if [ "$(uname -s)" = "Darwin" ]; then
  run opt_hwaccel_off bench_720p.mp4 --threads 1 --every-n 1
  run opt_hwaccel_on  bench_720p.mp4 --threads 1 --every-n 1 --hwaccel videotoolbox
fi
# 7. Conversion in the worker threads vs on the decode thread.
run opt_convert_in_workers_off bench_720p.mp4 --threads "$PAIR_THREADS" --every-n 1 --tuning convert_in_workers=0
run opt_convert_in_workers_on  bench_720p.mp4 --threads "$PAIR_THREADS" --every-n 1 --tuning convert_in_workers=1

PYTHONPATH="$PWD/python" "$PY" -m mediasentry_ml.bench_report --results-dir "$OUT" --out "$OUT/summary.md"
echo "done: $OUT/*.json and $OUT/summary.md"

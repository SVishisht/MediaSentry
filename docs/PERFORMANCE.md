# MediaSentry performance

> **All numbers on this page are cloud-VM results**, measured on a shared 2-core Linux VM in a
> cloud VM. They are not Mac results. `scripts/bench.sh` is kept runnable so the
> same measurements can be repeated on a Mac.

Raw results: `bench/results/*.json` (one file per run, each with its exact command and system
description). Rendered tables: `bench/results/summary.md`
(`python -m mediasentry_ml.bench_report --results-dir bench/results --out bench/results/summary.md`).

## Environment

| item | value |
|---|---|
| Machine | Shared cloud VM, x86_64 |
| CPU | Intel(R) Xeon(R) Processor @ 2.10GHz, 2 logical cores (from the result files' `system` block) |
| RAM | 7.8 GiB |
| OS | Ubuntu 24.04.5 LTS, Linux 6.18.44-fc-v726 |
| Compiler | GNU 13.3.0 |
| Build | `release` preset: `-O3 -DNDEBUG -std=c++17 -Wall -Wextra -Wpedantic -Wshadow` (from `ninja -t commands`) |
| FFmpeg | libavformat 60.16.100, libavcodec 60.31.102, libavutil 58.29.100, libswscale 7.5.100 |
| OpenCV | 4.6.0 |
| Model | `lr-b2383c5e2efc-s20261117` (`features/v2`) |

**Code version.** Every result file records `git_commit: 67fedfc2787b`, and the tree was clean
when the binary was built and the benchmark ran (no `-dirty` suffix). This is the code with the
relative blur check on by default. The whole benchmark, the thread/sampling matrix and all five
optimization pairs, ran in one session on 2026-11-20 with
`BENCH_OUT=bench/results scripts/bench.sh`.

**Earlier runs are not comparable.** The VM changes between sessions. The previous full run
(commit `d798844`, the same day) reported a 2.30 GHz CPU and measured 275.1 fps for 720p every
frame at 2 threads; this one reports 2.10 GHz and 208.0 fps. The only code change between them
in the measured path is the relative blur check, which costs 0.157 s of the 12.5 s wall time in
that configuration at 1 thread (the whole `temporal` stage). So most of the difference is the
host, and this page quotes only the current run. Older runs are in git history
(`git show d798844:bench/results/summary.md`, `git show 66a29ee:bench/results/summary.md`).

## Method

- **Inputs**, generated reproducibly by the project's own encoder (`mediasentry synth`, libx264,
  yuv420p, `mixed` scenario so every defect type and a freeze are present):
  - `bench_720p.mp4`: 1280x720, 30 fps, 60 s, seed 7 (1800 frames)
  - `bench_1080p.mp4`: 1920x1080, 30 fps, 30 s, seed 8 (900 frames)
- **Matrix**: sampling at every frame (`--every-n 1`) and at 5 fps by timestamp; worker threads
  1, 2 and 4. The hardware concurrency of this VM is 2, so it is already in the list; 4 threads
  measures oversubscription.
- **Repetitions**: 1 warm-up, then 5 measured runs per configuration; tables give the median
  with (min-max).
- **One process per configuration.** `mediasentry bench` starts itself as a child process
  (`bench-run`) for each thread count, so `getrusage` peak RSS belongs to that configuration only.
  On Linux `ru_maxrss` is in KiB and is converted to bytes (macOS reports bytes).
- **End-to-end time** includes opening the file, demux, decode, sampling, conversion, features,
  inference, temporal analysis, building the report and writing it atomically.
- **Decode-only fps** comes from separate passes in the same process that only demux and decode
  (no conversion): the ceiling for the pipeline.
- `processing fps` = decoded frames / wall time; `sampled frames/s` = analyzed frames / wall
  time; `realtime factor` = media duration / wall time.
- **Stage times** are thread time summed over all threads, so with several threads their sum can
  exceed wall time.
- Decoder threads follow `--threads` (libavcodec frame threading).

Command: `scripts/bench.sh` (it runs every command below and writes the JSON files).

## Results: thread scaling and sampling

Processing fps, median (min-max) of 5 runs:

| input | sampling | 1 thread | 2 threads | 4 threads | decode-only fps (2 threads) |
|---|---|---|---|---|---|
| 720p 60 s | every frame | 144.3 (134.7-144.6) | 208.0 (200.9-211.2) | 215.6 (209.3-226.2) | 468.6 |
| 720p 60 s | 5 fps | 276.6 (272.1-289.5) | 299.8 (280.1-313.5) | 379.2 (349.9-390.5) | 431.4 |
| 1080p 30 s | every frame | 96.4 (88.1-101.2) | 135.0 (134.1-136.5) | 139.1 (136.8-149.5) | 244.6 |
| 1080p 30 s | 5 fps | 148.8 (137.5-159.7) | 191.2 (177.0-199.5) | 221.8 (213.1-228.4) | 210.5 |

Realtime factor (media duration / wall time), median:

| input | sampling | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| 720p 60 s | every frame | 4.81 | 6.93 | 7.19 |
| 720p 60 s | 5 fps | 9.22 | 9.99 | 12.64 |
| 1080p 30 s | every frame | 3.21 | 4.50 | 4.64 |
| 1080p 30 s | 5 fps | 4.96 | 6.37 | 7.39 |

Every configuration processed these files faster than their playback duration on this VM
(realtime factor between 3.21 and 12.64). This is a statement about offline analysis of these
two H.264 files on this VM, not a real-time capture claim.

Peak RSS (MiB, one process per configuration):

| input | sampling | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| 720p 60 s | every frame | 82.1 | 107.2 | 120.1 |
| 720p 60 s | 5 fps | 81.0 | 107.3 | 114.6 |
| 1080p 30 s | every frame | 94.3 | 152.9 | 164.9 |
| 1080p 30 s | 5 fps | 93.5 | 152.3 | 163.7 |

Peak RSS grows with resolution and thread count (more decoder frame threads hold more
full-resolution frames). The 60 s 720p file (1800 frames) peaks lower than the 30 s 1080p file
(900 frames), consistent with memory not growing with video length.

### Reading the scaling

- 1 -> 2 threads gives +44.2% (720p every frame), +8.4% (720p 5 fps), +40.0% (1080p every
  frame), +28.5% (1080p 5 fps). 2 -> 4 threads adds +3.1% to +26.5%; the VM has 2 cores, so
  the larger 4-thread gains in the 5 fps rows come from extra decoder frame threads, and the
  wide min-max spreads there (720p 5 fps at 2 threads: 280.1-313.5) show how noisy this shared
  host was.
- **Every frame**: at 1 thread the stage times are decode 5.41 s, convert/scale 3.50 s,
  features 3.37 s of a 12.48 s wall time (720p). Analysis work is about half of the total, so
  moving it to workers helps most here.
- **5 fps**: decode is 5.27 s of 6.51 s wall time (720p, 1 thread). Every frame must be decoded
  because of inter-frame dependencies, so decode bounds this mode; at 2 threads the pipeline
  reaches 69% (720p) and 91% (1080p) of the decode-only rate.
- Inference costs 0.5-5.5 ms per whole run, and the temporal stage, including the relative blur
  check, 0.014-0.285 s (median stage times).

## Memory bound

The threaded pipeline holds analysis frames only in a fixed `FramePool` of
`queue_capacity + threads + 1` buffers (default `queue_capacity` 8). A buffer goes back to the
pool only after its result has been emitted in order, so the pool bounds the queue, the workers
and the reorder buffer together. Measured on `bench_720p.mp4` at commit `d798844` (unchanged since)
(`mediasentry analyze ... --threads N --max-frames 300`, `performance` section of the report):

| threads | pool size | buffer bytes (640x360 luma) | frame-buffer bound | pool high water | queue high water |
|---|---|---|---|---|---|
| 1 | 1 | 230,400 | 230,400 B (0.22 MiB) | 1 | 0 |
| 2 | 11 | 230,400 | 2,534,400 B (2.42 MiB) | 1 | 1 |
| 4 | 13 | 230,400 | 2,995,200 B (2.86 MiB) | 2 | 1 |

With the luma fast path the buffers hold one byte per pixel; with `luma_fast_path=0` they hold
BGR (691,200 bytes each; bound 7,603,200 B at 2 threads). Peak RSS does not show this
difference (81.9 MiB either way in the luma pair below): the pool is a few MiB next to decoder
buffers and libraries.

At 5 fps the decoder is the bottleneck, so the queue stays nearly empty. The bound covers frame
buffers only; per-frame records kept for the report grow with the number of
sampled frames (they are needed for the report), and decoder-internal buffers grow with
decoder threads.

## Optimization log

All pairs on `bench_720p.mp4`, same session and machine as the matrix, 5 runs after 1 warm-up.
"off" and "on" switch one optimization with `mediasentry bench --tuning <name>=0|1`; everything
else stays at the defaults (so pairs 1-4 run with the luma fast path on). Each switch except
the two that change the conversion path leaves the analysis results unchanged
(`Pipeline.TuningSwitchesDoNotChangeResultsExceptScalingPath`); the luma path's effect on
results is measured separately (`models/fastpath_parity.md`).

| # | optimization | configuration | off: fps | on: fps | change | wall s off -> on | peak RSS MiB off -> on |
|---|---|---|---|---|---|---|---|
| 1 | Convert and scale to analysis resolution in one `sws_scale` call, instead of converting at native resolution and then `cv::resize` | every frame, 1 thread | 96.9 (87.8-97.8) | 146.7 (139.8-154.5) | **+51.4%** | 18.570 -> 12.266 | 85.6 -> 82.2 |
| 2 | Convert only sampled frames, instead of converting every decoded frame | 5 fps, 1 thread | 206.4 (198.8-213.9) | 300.1 (281.6-303.8) | **+45.4%** | 8.722 -> 5.998 | 81.1 -> 81.0 |
| 3 | Reuse frame buffers from the pool, instead of one allocation per sampled frame | every frame, 2 threads | 220.4 (216.6-223.3) | 209.6 (204.9-217.1) | -4.9% (ranges overlap) | 8.168 -> 8.587 | 111.7 -> 111.7 |
| 4 | Limit OpenCV's internal threads to 1 while the worker pool runs, instead of leaving OpenCV's default | every frame, 2 threads | 209.1 (202.8-212.4) | 220.6 (217.9-222.5) | **+5.5%** (ranges do not overlap) | 8.608 -> 8.161 | 112.4 -> 111.5 |
| 5 | Luma fast path: `sws_scale` writes 8-bit grey, instead of BGR followed by `cv::cvtColor` | every frame, 1 thread | 165.9 (148.1-171.9) | 146.8 (138.6-152.5) | **-11.5%** (slower) | 10.847 -> 12.261 | 82.4 -> 81.9 |

Stage medians for pair 5 (seconds, 1800 frames): convert/scale 1.989 -> 3.456, features
3.461 -> 3.330, decode 5.173 -> 5.267.

Commands (from `scripts/bench.sh`):

```bash
mediasentry bench bench/media/bench_720p.mp4 --model models/model.json --repeat 5 --warmup 1 \
  --threads 1 --every-n 1    --tuning fused_convert=0|1          --output bench/results/opt_fused_convert_{off,on}.json
mediasentry bench ... --threads 1 --sample-fps 5 --tuning convert_sampled_only=0|1 --output bench/results/opt_sampled_only_{off,on}.json
mediasentry bench ... --threads 2 --every-n 1    --tuning use_frame_pool=0|1        --output bench/results/opt_frame_pool_{off,on}.json
mediasentry bench ... --threads 2 --every-n 1    --tuning limit_opencv_threads=0|1  --output bench/results/opt_opencv_threads_{off,on}.json
mediasentry bench ... --threads 1 --every-n 1    --tuning luma_fast_path=0|1        --output bench/results/opt_luma_fast_path_{off,on}.json
# macOS only (scripts/bench.sh adds it on Darwin): --hwaccel none | videotoolbox -> opt_hwaccel_{off,on}.json
```

Findings:

1. **Fused convert+scale (+51.4%)**: the unfused path converts every 1280x720 frame at full
   size (convert/scale 9.52 s) and then resizes; one `sws_scale` call produces the 640x360
   frame directly (3.46 s).
2. **Convert only sampled frames (+45.4%)**: at 5 fps only 1 of 6 decoded frames is analyzed;
   converting the other 5 was waste (convert/scale 3.15 s -> 0.53 s).
3. **Frame pool (no measurable gain)**: -4.9% at the median, with overlapping ranges
   (off 216.6-223.3, on 204.9-217.1). Earlier runs measured -7.0% and +0.5%. A 230,400-byte
   allocation per frame is small next to the conversion and feature work. The pool is kept
   because it enforces the memory bound, not for speed.
4. **OpenCV thread limit (+5.5%)**: this time the ranges do not overlap (off 202.8-212.4,
   on 217.9-222.5). The previous run measured +5.5% with overlapping ranges and V1 +0.1%, so the
   effect is small and only now clear of the noise. It stays on.
5. **Luma fast path (slower)**: features get cheaper (-0.13 s) but conversion gets more
   expensive (+1.47 s); the previous run measured -6.4%. The benchmark clips are BT.709, so to give
   the same luma as the BGR path swscale has to apply a colour matrix while writing GRAY8, and
   that conversion is slower than its YUV -> BGR24 conversion in FFmpeg 6.1 on this x86 VM (why
   was not profiled). It passed its accuracy test and makes the frame bound 3x smaller, but the
   smaller bound does not show in peak RSS, so on this evidence the BGR path is the better
   default here. It stays on for now because switching it changes the video features and would
   need the real-content evaluations rerun (D28); scaling the decoder's Y plane directly (no
   matrix) is the untried alternative. The Mac benchmark measures the same pair on ARM.

## Reproduce

```bash
scripts/build.sh            # release preset
scripts/train.sh            # if models/model.json is missing
scripts/bench.sh            # full run, about 40 minutes on the 2-core VM
BENCH_QUICK=1 scripts/bench.sh   # 10 s inputs, 2 repetitions: smoke test, not for quoting
```

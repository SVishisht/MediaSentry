# MediaSentry performance

> Two machines were measured. The main tables are from a shared 2-core Linux cloud VM (x86_64);
> the MacBook Pro (Apple M3 Pro) results are in [macOS (Apple M3 Pro)](#macos-apple-m3-pro).

Raw results: `bench/results/*.json` (one file per run, each with its exact command and system
description). Rendered tables: `bench/results/summary.md`
(`python -m mediasentry_ml.bench_report --results-dir bench/results --out bench/results/summary.md`).

## Environment

| item | value |
|---|---|
| Machine | Shared cloud VM, x86_64 |
| CPU | Intel(R) Xeon(R) Processor @ 2.10GHz, 2 logical cores (from the result files' `system` block) |
| RAM | 7.8 GiB |
| OS | Ubuntu 24.04.5 LTS, Linux 6.18.44-fc-v819 |
| Compiler | GNU 13.3.0 |
| Build | `release` preset: `-O3 -DNDEBUG -std=c++17 -Wall -Wextra -Wpedantic -Wshadow` (from `ninja -t commands`) |
| FFmpeg | libavformat 60.16.100, libavcodec 60.31.102, libavutil 58.29.100, libswscale 7.5.100 |
| OpenCV | 4.6.0 |
| Model | `lr-b2383c5e2efc-s20261117` (`features/v2`) |

**Code version.** Every result file records `git_commit: 03ff474ecfc5`, and the tree was clean
when the binary was built and the benchmark ran (no `-dirty` suffix). This is the code with
conversion in the worker threads (D36). The whole benchmark, the thread/sampling matrix and all
the optimization pairs, ran in one session on 2026-11-24 with
`BENCH_OUT=bench/results scripts/bench.sh`.

**Earlier runs are not comparable.** The VM changes between sessions: the code path at 1 thread
did not change since the previous full run (`48cc8b0`), yet 720p every frame at 1 thread
measured 144.3 fps then and 161.3 fps now. Speed-ups are therefore only stated from pairs
measured in the same session (the optimization log below); older runs are in git history
(`git show 48cc8b0:bench/results/summary.md`, `git show 6a767c2:bench/results/summary.md`).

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
| 720p 60 s | every frame | 161.3 (156.4-165.7) | 261.6 (256.3-262.9) | 252.4 (237.8-258.2) | 462.7 |
| 720p 60 s | 5 fps | 301.4 (276.8-310.7) | 386.7 (369.0-405.0) | 403.6 (383.7-427.6) | 460.1 |
| 1080p 30 s | every frame | 96.8 (93.7-111.6) | 171.6 (159.3-178.0) | 165.7 (150.4-170.1) | 263.5 |
| 1080p 30 s | 5 fps | 173.9 (160.7-181.3) | 234.6 (216.1-246.3) | 238.1 (212.4-260.3) | 267.0 |

Realtime factor (media duration / wall time), median:

| input | sampling | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| 720p 60 s | every frame | 5.38 | 8.72 | 8.41 |
| 720p 60 s | 5 fps | 10.05 | 12.89 | 13.45 |
| 1080p 30 s | every frame | 3.23 | 5.72 | 5.52 |
| 1080p 30 s | 5 fps | 5.80 | 7.82 | 7.94 |

Every configuration processed these files faster than their playback duration on this VM
(realtime factor between 3.23 and 13.45). This is a statement about offline analysis of these
two H.264 files on this VM, not a real-time capture claim.

Peak RSS (MiB, one process per configuration):

| input | sampling | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| 720p 60 s | every frame | 82.3 | 139.3 | 158.8 |
| 720p 60 s | 5 fps | 80.6 | 114.4 | 125.1 |
| 1080p 30 s | every frame | 93.6 | 216.4 | 248.0 |
| 1080p 30 s | 5 fps | 93.8 | 158.8 | 185.9 |

Peak RSS grows with resolution and thread count: more decoder frame threads, and with 2 or more
threads each queued job also keeps its decoded frame alive until a worker has converted it
(see Memory bound). The 60 s 720p file (1800 frames) peaks lower than the 30 s 1080p file
(900 frames), consistent with memory not growing with video length.

### Reading the scaling

- 1 -> 2 threads gives +62.2% (720p every frame), +28.3% (720p 5 fps), +77.3% (1080p every
  frame), +34.9% (1080p 5 fps). 4 threads on this 2-core VM changes throughput by -3.5% to
  +4.4%: there is nothing left to run in parallel on.
- **Every frame**: at 1 thread the stage times are decode 4.81 s, convert/scale 3.21 s,
  features 2.98 s of an 11.16 s wall time (720p). Conversion and features now both run in the
  workers, which is why every-frame analysis gains most from a second thread.
- **5 fps**: decode is 4.83 s of 5.97 s wall time (720p, 1 thread). Every frame must be decoded
  because of inter-frame dependencies, so decode bounds this mode; at 2 threads the pipeline
  reaches 84% (720p) and 88% (1080p) of the decode-only rate.
- Inference costs 0.4-7.2 ms per whole run, and the temporal stage, including the relative blur
  check, 0.011-0.518 s (median stage times, summed over threads).

## Memory bound

The threaded pipeline holds analysis frames only in a fixed `FramePool` of
`queue_capacity + threads + 1` buffers (default `queue_capacity` 8). A buffer goes back to the
pool only after its result has been emitted in order, so the pool bounds the queue, the workers
and the reorder buffer together. Measured on `bench_720p.mp4` at commit `6a767c2` (the pool has
not changed since) (`mediasentry analyze ... --threads N --max-frames 300`, `performance`
section of the report):

| threads | pool size | buffer bytes (640x360 luma) | frame-buffer bound | pool high water | queue high water |
|---|---|---|---|---|---|
| 1 | 1 | 230,400 | 230,400 B (0.22 MiB) | 1 | 0 |
| 2 | 11 | 230,400 | 2,534,400 B (2.42 MiB) | 1 | 1 |
| 4 | 13 | 230,400 | 2,995,200 B (2.86 MiB) | 2 | 1 |

With the luma fast path the buffers hold one byte per pixel; with `luma_fast_path=0` they hold
BGR (691,200 bytes each; bound 7,603,200 B at 2 threads).

Since conversion moved into the workers (D36), each occupied slot can also keep one decoded
frame at native resolution alive (an FFmpeg reference, released as soon as a worker has
converted it), so up to `queue_capacity + threads + 1` decoded frames are held outside the
decoder: 11 x 1,382,400 B = 15.2 MB for 720p yuv420p at 2 threads. The cost is visible in peak
RSS: 112.0 -> 142.8 MiB for 720p every frame at 2 threads in the before/after pair below.

At 5 fps the decoder is the bottleneck, so the queue stays nearly empty. The bound covers frame
buffers and these references only; per-frame records kept for the report grow with the number
of sampled frames (they are needed for the report), and decoder-internal buffers grow with
decoder threads.

## Optimization log

All pairs on `bench_720p.mp4`, same session and machine as the matrix, 5 runs after 1 warm-up.
"off" and "on" switch one optimization with `mediasentry bench --tuning <name>=0|1`; everything
else stays at the defaults (so the other pairs run with the luma fast path on and conversion in
the workers). No switch except the two that change the conversion path changes the analysis
results (`Pipeline.TuningSwitchesDoNotChangeResultsExceptScalingPath`); the luma path's effect
on results is measured separately (`models/fastpath_parity.md`).

| # | optimization | configuration | off: fps | on: fps | change | wall s off -> on | peak RSS MiB off -> on |
|---|---|---|---|---|---|---|---|
| 1 | Convert and scale to analysis resolution in one `sws_scale` call, instead of converting at native resolution and then `cv::resize` | every frame, 1 thread | 110.4 (107.9-114.5) | 171.4 (163.4-181.4) | **+55.3%** | 16.307 -> 10.502 | 85.1 -> 82.0 |
| 2 | Convert only sampled frames, instead of converting every decoded frame | 5 fps, 1 thread | 214.6 (208.2-215.6) | 331.3 (324.5-341.4) | **+54.4%** | 8.387 -> 5.433 | 80.9 -> 80.9 |
| 3 | Reuse frame buffers from the pool, instead of one allocation per sampled frame | every frame, 2 threads | 281.2 (270.3-288.6) | 282.6 (275.5-284.7) | +0.5% (ranges overlap) | 6.402 -> 6.370 | 142.7 -> 141.0 |
| 4 | Limit OpenCV's internal threads to 1 while the worker pool runs, instead of leaving OpenCV's default | every frame, 2 threads | 285.4 (277.4-289.2) | 289.5 (279.6-298.4) | +1.4% (ranges overlap) | 6.306 -> 6.217 | 141.6 -> 139.9 |
| 5 | Luma fast path: `sws_scale` writes 8-bit grey, instead of BGR followed by `cv::cvtColor` | every frame, 1 thread | 191.5 (187.8-193.7) | 166.3 (164.1-170.5) | **-13.2%** (slower) | 9.398 -> 10.822 | 83.2 -> 82.6 |
| 5 | (same) | every frame, 2 threads | 292.5 (285.6-297.0) | 258.6 (250.5-268.3) | **-11.6%** (slower) | 6.155 -> 6.961 | 139.7 -> 140.3 |
| 7 | Convert and scale in the worker threads, instead of on the decode thread | every frame, 2 threads | 215.8 (200.4-220.4) | 281.1 (263.0-287.2) | **+30.3%** | 8.343 -> 6.402 | 112.0 -> 142.8 |
| 7 | (same) | every frame, 4 threads | 247.9 (241.4-272.1) | 291.5 (280.2-302.3) | **+17.6%** | 7.261 -> 6.175 | 120.4 -> 151.9 |

(Pair 6, VideoToolbox, runs on macOS only; see below.)

Commands (from `scripts/bench.sh`):

```bash
mediasentry bench bench/media/bench_720p.mp4 --model models/model.json --repeat 5 --warmup 1 \
  --threads 1 --every-n 1    --tuning fused_convert=0|1          --output bench/results/opt_fused_convert_{off,on}.json
mediasentry bench ... --threads 1 --sample-fps 5 --tuning convert_sampled_only=0|1 --output bench/results/opt_sampled_only_{off,on}.json
mediasentry bench ... --threads 2 --every-n 1    --tuning use_frame_pool=0|1        --output bench/results/opt_frame_pool_{off,on}.json
mediasentry bench ... --threads 2 --every-n 1    --tuning limit_opencv_threads=0|1  --output bench/results/opt_opencv_threads_{off,on}.json
mediasentry bench ... --threads 1,2 --every-n 1  --tuning luma_fast_path=0|1        --output bench/results/opt_luma_fast_path_{off,on}.json
# macOS only (scripts/bench.sh adds it on Darwin): --hwaccel none | videotoolbox -> opt_hwaccel_{off,on}.json
mediasentry bench ... --threads 2,4 --every-n 1  --tuning convert_in_workers=0|1    --output bench/results/opt_convert_in_workers_{off,on}.json
```

Findings:

1. **Fused convert+scale (+55.3%)**: the unfused path converts every 1280x720 frame at full
   size (convert/scale 8.49 s) and then resizes; one `sws_scale` call produces the 640x360
   frame directly (3.00 s).
2. **Convert only sampled frames (+54.4%)**: at 5 fps only 1 of 6 decoded frames is analyzed;
   converting the other 5 was waste (convert/scale 3.10 s -> 0.50 s).
3. **Frame pool (no measurable gain)**: +0.5%, ranges overlap. Earlier runs measured -4.9%,
   -7.0% and +0.5%. A 230,400-byte allocation per frame is small next to the conversion and
   feature work. The pool is kept because it enforces the memory bound, not for speed.
4. **OpenCV thread limit (no measurable gain this time)**: +1.4% with overlapping ranges, after
   +5.5% in the previous run. The effect is small either way; it stays on so that OpenCV's own
   pool does not compete with the workers on machines with more cores.
5. **Luma fast path (slower)**: -13.2% at 1 thread and -11.6% at 2 threads: conversion gets more
   expensive (1.81 -> 3.10 s at 1 thread) by more than features get cheaper (2.92 -> 2.83 s).
   The benchmark clips are BT.709, so to give the same luma as the BGR path swscale has to apply
   a colour matrix while writing GRAY8, and that conversion is slower than its YUV -> BGR24
   conversion in FFmpeg 6.1 on this x86 VM (why was not profiled). It passed its accuracy test
   and makes the frame bound 3x smaller, but the smaller bound does not show in peak RSS. It
   stays the default for the reason recorded in D37. On the Apple M3 Pro it was also slower
   (-4.7%, see below).
7. **Conversion in the workers (+30.3% at 2 threads, +17.6% at 4)**: the decode thread used to
   convert every sampled frame itself, so with every frame analyzed its decode and conversion
   time set the pace (D35). Now it only takes a frame reference and the workers convert in
   parallel. On this 2-core VM the decode thread then shares the cores with two converting
   workers, so its own decode time rises (3.62 -> 5.72 s at 2 threads) while the wall time
   falls (8.34 -> 6.40 s). The cost is memory: peak RSS 112.0 -> 142.8 MiB (decoded frames held
   until converted, see Memory bound). Results are byte-identical either way
   (`Pipeline.TuningSwitchesDoNotChangeResultsExceptScalingPath`,
   `DecoderConvert.FrameConverterMatchesDecoderExactly`).

## macOS (Apple M3 Pro)

Raw results: `bench/results/macos/*.json`; rendered tables: `bench/results/macos/summary.md`.
Same inputs, method and repetitions as above (`BENCH_OUT=bench/results/macos scripts/bench.sh`);
the thread list is 1, 2, 4 and 8.

| item | value |
|---|---|
| Machine | MacBook Pro |
| CPU | Apple M3 Pro, 11 logical cores |
| RAM | 18.0 GiB |
| OS | macOS 26.6 (Darwin 25.6.0), arm64 |
| Compiler | Clang 17.0.0, build type Release |
| FFmpeg | libavformat 63.1.102, libavcodec 63.1.102, libavutil 61.1.102, libswscale 10.1.102 |
| OpenCV | 5.1.0 |
| Code | `git_commit: 0535b7a8ea89`, no `-dirty` suffix. Source, config and model are identical to `48cc8b0` (the previous VM run); the commits in between change only docs, site data and benchmark results |

**These results predate D36:** conversion still ran on the decode thread. They have not been
rerun since that change.

Processing fps, median (min-max) of 5 runs:

| input | sampling | 1 thread | 2 threads | 4 threads | 8 threads | decode-only fps (2 threads) |
|---|---|---|---|---|---|---|
| 720p 60 s | every frame | 317.3 (312.8-323.7) | 638.5 (629.2-641.9) | 805.7 (784.2-808.9) | 799.8 (485.1-810.9) | 930.6 |
| 720p 60 s | 5 fps | 563.3 (544.9-572.6) | 812.8 (769.9-860.0) | 1151.5 (1124.2-1177.3) | 1390.7 (1264.3-1477.2) | 903.8 |
| 1080p 30 s | every frame | 195.6 (187.9-199.8) | 350.2 (317.3-356.7) | 472.7 (450.2-477.4) | 523.5 (513.2-528.3) | 482.7 |
| 1080p 30 s | 5 fps | 309.8 (300.1-316.3) | 467.3 (448.6-468.0) | 657.8 (656.8-658.1) | 833.7 (791.9-836.4) | 499.1 |

Realtime factor (median) and peak RSS (MiB):

| input | sampling | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---|---|---|---|---|
| 720p 60 s | every frame | 10.58 / 50.8 | 21.28 / 60.7 | 26.86 / 75.9 | 26.66 / 105.4 |
| 720p 60 s | 5 fps | 18.78 / 44.6 | 27.09 / 52.7 | 38.38 / 65.3 | 46.36 / 89.7 |
| 1080p 30 s | every frame | 6.52 / 58.8 | 11.67 / 74.1 | 15.76 / 101.7 | 17.45 / 135.1 |
| 1080p 30 s | 5 fps | 10.33 / 58.4 | 15.58 / 70.0 | 21.93 / 90.2 | 27.79 / 133.8 |

Against the VM run on the same code (`48cc8b0`, in git history), the M3 Pro was 2.0-2.2x faster
at 1 thread and 2.4-3.1x faster at 2 threads across the four rows. The OS, compiler, FFmpeg and OpenCV versions differ too, so this compares
the two setups, not the CPUs alone.

### Reading the scaling

- **Every frame** stops scaling at about 4 threads: 1 -> 2 threads +101.2% (720p) and +79.0%
  (1080p), 2 -> 4 +26.2% and +35.0%, 4 -> 8 -0.7% and +10.7%. Conversion runs on the decode
  thread (`src/pipeline/pipeline.cpp`), and from 2 threads on that thread's own work accounts
  for almost all of the wall time: decode plus convert/scale stage time is 2.785 of 2.819 s at
  2 threads, 2.198 of 2.234 s at 4 and 2.220 of 2.251 s at 8 (720p). The workers wait for it,
  so conversion was then moved into the workers (D36; +30.3% at 2 threads on the VM). One of the
  five 720p runs at 8 threads was slow (485.1 fps); the median is not affected.
- **5 fps** is decode-bound as on the VM: from 2 threads on, the pipeline runs at 88-94% of the
  decode-only rate on both clips, and it keeps scaling to 8 threads because the decoder's frame
  threads follow `--threads`.
- Peak RSS grows with thread count (decoder frame threads), from 44.6 MiB to 135.1 MiB.

### Optimization pairs

`bench_720p.mp4`, same session, 5 runs after 1 warm-up:

| # | optimization | configuration | off: fps | on: fps | change | wall s off -> on |
|---|---|---|---|---|---|---|
| 1 | Fused convert+scale | every frame, 1 thread | 224.6 (222.7-225.6) | 326.9 (324.5-328.3) | **+45.5%** | 8.013 -> 5.506 |
| 2 | Convert only sampled frames | 5 fps, 1 thread | 419.2 (418.4-421.6) | 576.3 (575.6-581.3) | **+37.5%** | 4.293 -> 3.123 |
| 3 | Frame-buffer pool | every frame, 2 threads | 636.4 (606.8-654.5) | 612.7 (582.1-619.1) | -3.7% (ranges overlap) | 2.829 -> 2.938 |
| 4 | OpenCV threads limited to 1 | every frame, 2 threads | 605.4 (550.5-614.0) | 601.8 (579.8-630.2) | -0.6% (ranges overlap) | 2.973 -> 2.991 |
| 5 | Luma fast path | every frame, 1 thread | 316.9 (308.8-336.9) | 302.2 (258.6-319.2) | -4.7% (ranges overlap) | 5.680 -> 5.957 |
| 6 | VideoToolbox hardware decoding vs software | every frame, 1 thread | 317.3 (299.0-322.4) | 199.0 (194.1-206.8) | **-37.3%** (slower) | 5.673 -> 9.046 |

- **1 and 2** hold on ARM, a little smaller than in the VM runs (+51.4% and +45.4% at `48cc8b0`).
- **3**: no measurable effect, as on the VM.
- **4**: no measurable effect here (+5.5% in the VM run at `48cc8b0`). OpenCV's default on this
  machine is 11 threads.
- **5**: the same pattern as on the VM: convert/scale 1.178 -> 1.508 s, features 1.550 ->
  1.471 s. Two machines and two CPU architectures agree that the BGR path is faster; why the
  luma path stays the default anyway is D37.
- **6**: VideoToolbox decodes correctly (the report records `hwaccel_used: videotoolbox`, and
  its labels matched software decoding on 100 of 100 frames), but on these clips it is slower:
  the decode-only rate halves (645.9 -> 322.2 fps) and decode plus convert/scale goes from
  4.148 s to 6.324 s. Hardware frames are copied back to system memory before conversion
  (`av_hwframe_transfer_data`). The features stage also rose (1.398 -> 2.289 s) although its
  code does not change with the decoder, so part of the gap may be scheduling rather than
  decoding. This was not profiled. Hardware decoding stays opt-in (`hwaccel` defaults to
  `none`).

## Reproduce

```bash
scripts/build.sh            # release preset
scripts/train.sh            # if models/model.json is missing
scripts/bench.sh            # full run, about 40 minutes on the 2-core VM
caffeinate -i env BENCH_OUT=bench/results/macos scripts/bench.sh   # macOS, keeps the Mac awake
BENCH_QUICK=1 scripts/bench.sh   # 10 s inputs, 2 repetitions: smoke test, not for quoting
```

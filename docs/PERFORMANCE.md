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
| CPU | Intel(R) Xeon(R) Processor @ 2.30GHz, 2 logical cores (from the result files' `system` block) |
| RAM | 7.8 GiB |
| OS | Ubuntu 24.04.5 LTS, Linux 6.18.44-fc-v726 |
| Compiler | GNU 13.3.0 |
| Build | `release` preset: `-O3 -DNDEBUG -std=c++17 -Wall -Wextra -Wpedantic -Wshadow` (from `ninja -t commands`) |
| FFmpeg | libavformat 60.16.100, libavcodec 60.31.102, libavutil 58.29.100, libswscale 7.5.100 |
| OpenCV | 4.6.0 |
| Model | `lr-b2383c5e2efc-s20261117` (`features/v2`) |

**Code version.** Every result file records `git_commit: d7988441845f`, and the tree was clean
when the binary was built and the benchmark ran (no `-dirty` suffix). The whole benchmark, the
thread/sampling matrix and all five optimization pairs, ran in one session on 2026-11-20 with
`BENCH_OUT=bench/results scripts/bench.sh`. Commits after `d798844` change only help text,
`scripts/demo.sh` and documentation, not measured code.

**Comparison with V1.** The V1 numbers (commit `b058544`, files that wrongly said `6c4a60b`,
decision D16) were measured on a VM that reported a 2.10 GHz CPU; this run's VM reports
2.30 GHz. The code also differs: v2 converts to 8-bit luma by default. The two runs are
therefore not a controlled before/after, and this page quotes only the v2 run. The V1 files
are in git history (`git show 66a29ee:bench/results/summary.md`).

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
| 720p 60 s | every frame | 200.6 (193.4-210.6) | 275.1 (268.6-277.0) | 278.3 (262.9-287.2) | 557.8 |
| 720p 60 s | 5 fps | 400.6 (367.1-406.1) | 473.2 (461.8-481.8) | 487.4 (467.8-496.1) | 632.5 |
| 1080p 30 s | every frame | 121.4 (113.8-128.6) | 169.0 (158.9-174.4) | 185.9 (170.3-192.7) | 316.9 |
| 1080p 30 s | 5 fps | 208.2 (194.3-226.9) | 286.5 (285.2-294.3) | 300.2 (286.3-310.5) | 311.8 |

Realtime factor (media duration / wall time), median:

| input | sampling | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| 720p 60 s | every frame | 6.69 | 9.17 | 9.28 |
| 720p 60 s | 5 fps | 13.35 | 15.77 | 16.25 |
| 1080p 30 s | every frame | 4.05 | 5.63 | 6.20 |
| 1080p 30 s | 5 fps | 6.94 | 9.55 | 10.01 |

Every configuration processed these files faster than their playback duration on this VM
(realtime factor between 4.05 and 16.25). This is a statement about offline analysis of these
two H.264 files on this VM, not a real-time capture claim.

Peak RSS (MiB, one process per configuration):

| input | sampling | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| 720p 60 s | every frame | 81.7 | 109.9 | 117.1 |
| 720p 60 s | 5 fps | 80.5 | 107.5 | 115.4 |
| 1080p 30 s | every frame | 93.5 | 152.6 | 167.6 |
| 1080p 30 s | 5 fps | 93.3 | 138.7 | 173.2 |

Peak RSS grows with resolution and thread count (more decoder frame threads hold more
full-resolution frames). The 60 s 720p file (1800 frames) peaks lower than the 30 s 1080p file
(900 frames), consistent with memory not growing with video length.

### Reading the scaling

- 1 -> 2 threads gives +37.1% (720p every frame), +18.1% (720p 5 fps), +39.2% (1080p every
  frame), +37.6% (1080p 5 fps). 2 -> 4 threads adds +1.2% to +10.0%; the VM has 2 cores, so
  this is mostly the extra decoder frame threads and within the min-max spread except for
  1080p every frame.
- **Every frame**: at 1 thread the stage times are decode 3.89 s, convert/scale 2.58 s,
  features 2.35 s of an 8.97 s wall time (720p). Analysis work is about half of the total, so
  moving it to workers helps most here.
- **5 fps**: decode is 3.61 s of 4.49 s wall time (720p, 1 thread). Every frame must be decoded
  because of inter-frame dependencies, so decode bounds this mode; at 2 threads the pipeline
  reaches 75% (720p) and 92% (1080p) of the decode-only rate.
- Inference costs 0.6-4.2 ms per whole run (median stage time; a 10x5 matrix product per frame).

## Memory bound

The threaded pipeline holds analysis frames only in a fixed `FramePool` of
`queue_capacity + threads + 1` buffers (default `queue_capacity` 8). A buffer goes back to the
pool only after its result has been emitted in order, so the pool bounds the queue, the workers
and the reorder buffer together. Measured on `bench_720p.mp4` at commit `d798844`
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
| 1 | Convert and scale to analysis resolution in one `sws_scale` call, instead of converting at native resolution and then `cv::resize` | every frame, 1 thread | 128.8 (116.3-134.6) | 191.1 (178.1-200.2) | **+48.4%** | 13.979 -> 9.420 | 85.1 -> 82.4 |
| 2 | Convert only sampled frames, instead of converting every decoded frame | 5 fps, 1 thread | 256.1 (245.9-260.4) | 387.1 (361.1-393.6) | **+51.1%** | 7.027 -> 4.650 | 80.9 -> 80.4 |
| 3 | Reuse frame buffers from the pool, instead of one allocation per sampled frame | every frame, 2 threads | 259.4 (258.2-268.8) | 241.3 (237.0-278.0) | -7.0% (ranges overlap) | 6.939 -> 7.459 | 110.5 -> 110.8 |
| 4 | Limit OpenCV's internal threads to 1 while the worker pool runs, instead of leaving OpenCV's default | every frame, 2 threads | 245.4 (221.7-272.3) | 259.0 (236.6-275.7) | +5.5% (ranges overlap) | 7.334 -> 6.949 | 110.5 -> 110.3 |
| 5 | Luma fast path: `sws_scale` writes 8-bit grey, instead of BGR followed by `cv::cvtColor` | every frame, 1 thread | 209.2 (182.2-223.6) | 195.7 (189.3-199.6) | **-6.4%** (slower) | 8.604 -> 9.197 | 81.9 -> 81.9 |

Stage medians for pair 5 (seconds, 1800 frames): convert/scale 1.700 -> 2.657, features
2.691 -> 2.400, decode 4.057 -> 3.979.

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

1. **Fused convert+scale (+48.4%)**: the unfused path converts every 1280x720 frame at full
   size (convert/scale 7.03 s) and then resizes; one `sws_scale` call produces the 640x360
   frame directly (2.74 s). The gain is larger than V1's +21.4%. Likely reasons, not isolated: the unfused path now
   also converts to grey at full size, which finding 5 shows is the slower swscale path, and
   the host differs.
2. **Convert only sampled frames (+51.1%)**: at 5 fps only 1 of 6 decoded frames is analyzed;
   converting the other 5 was waste (convert/scale 2.62 s -> 0.42 s).
3. **Frame pool (no measurable gain)**: the median moved by -7.0%, but the "on" range
   (237.0-278.0) contains the whole "off" range; V1 measured +0.5%. A 230,400-byte allocation
   per frame is small next to the conversion and feature work. The pool is kept because it
   enforces the memory bound, not for speed.
4. **OpenCV thread limit (no measurable gain)**: +5.5% median with heavily overlapping ranges;
   V1 measured +0.1%. On 2 cores OpenCV's own pool rarely runs alongside the workers for
   640x360 images. The limit stays on as a guard against oversubscription on machines with
   more cores; that was not measured.
5. **Luma fast path (slower here)**: features get cheaper (no `cvtColor`, -0.29 s) but
   conversion gets more expensive (+0.96 s). The benchmark clips are BT.709, so to give the same
   luma as the BGR path swscale has to apply a colour matrix while writing GRAY8. The stage
   times show that this conversion is slower than its YUV -> BGR24 conversion in FFmpeg 6.1 on
   this x86 VM; why (for example, which routines are vectorized) was not profiled.
   The fast path passed its pre-registered accuracy test (label agreement 1.0000) and makes the
   frame bound 3x smaller, so it stays the default, but it is **not** a speed optimization on
   this machine. Not tried: scaling the decoder's Y plane directly (GRAY8 -> GRAY8, no matrix),
   which would be faster but gives BT.709 luma for BT.709 sources and would need its own parity
   test. The same pair on a Mac (`docs/REPRODUCING.md`) may come out differently,
   since swscale's ARM code paths differ.

## Reproduce

```bash
scripts/build.sh            # release preset
scripts/train.sh            # if models/model.json is missing
scripts/bench.sh            # full run, about 40 minutes on the 2-core VM
BENCH_QUICK=1 scripts/bench.sh   # 10 s inputs, 2 repetitions: smoke test, not for quoting
```

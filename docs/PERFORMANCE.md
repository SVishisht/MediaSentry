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
| CPU | Intel(R) Xeon(R) Processor @ 2.10GHz, 2 logical cores (`lscpu`) |
| RAM | 7.8 GiB |
| OS | Ubuntu 24.04.5 LTS, Linux 6.18.44-fc-v553 |
| Compiler | GNU 13.3.0 |
| Build | `release` preset: `-O3 -DNDEBUG -std=c++17 -Wall -Wextra -Wpedantic -Wshadow` (from `ninja -t commands`) |
| FFmpeg | libavformat 60.16.100, libavcodec 60.31.102, libavutil 58.29.100, libswscale 7.5.100 |
| OpenCV | 4.6.0 |
| Model | `lr-91c74dd31ad6-s20261117` |

**Code version.** The result files record `git_commit: 6c4a60b899de`. That value is wrong: the
commit used to be captured only when CMake configured, so it went stale. The C++ sources that
were built and measured are those of commit `b058544` (pipeline and CLI); after it, only
`scripts/bench.sh` and the Python report renderer changed before the runs. The commit is now
recorded at every build and marked `-dirty` when tracked files differ from HEAD
(`cmake/git_commit.cmake`, decision D16). The measured files were left unedited.

**Sessions.** The thread/sampling matrix and the first two optimization pairs ran in one session
on 2026-11-17. That session was stopped before the last two pairs finished; both halves of those
two pairs (`opt_frame_pool_*`, `opt_opencv_threads_*`) were rerun together on 2026-11-19 on the
same VM type (same CPU model, core count and RAM), with
`BENCH_ONLY="opt_frame_pool opt_opencv_threads" scripts/bench.sh`. Every before/after pair was
therefore measured back to back in one session.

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
| 720p 60 s | every frame | 221.0 (217.6-230.5) | 313.0 (310.4-324.4) | 319.3 (316.7-327.3) | 640.6 |
| 720p 60 s | 5 fps | 390.6 (382.2-413.2) | 505.8 (497.6-523.5) | 504.5 (490.0-515.3) | 613.6 |
| 1080p 30 s | every frame | 140.1 (134.1-143.6) | 190.3 (188.4-199.9) | 203.5 (197.5-212.5) | 326.9 |
| 1080p 30 s | 5 fps | 229.7 (212.1-247.7) | 288.6 (274.7-291.2) | 293.2 (281.1-305.6) | 340.8 |

Realtime factor (media duration / wall time), median:

| input | sampling | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| 720p 60 s | every frame | 7.37 | 10.43 | 10.64 |
| 720p 60 s | 5 fps | 13.02 | 16.86 | 16.82 |
| 1080p 30 s | every frame | 4.67 | 6.34 | 6.78 |
| 1080p 30 s | 5 fps | 7.66 | 9.62 | 9.77 |

Every configuration processed these files faster than their playback duration on this VM
(realtime factor between 4.67 and 16.86). This is a statement about offline analysis of these
two H.264 files on this VM, not a real-time capture claim.

Peak RSS (MiB, one process per configuration):

| input | sampling | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| 720p 60 s | every frame | 82.4 | 112.1 | 136.1 |
| 720p 60 s | 5 fps | 80.8 | 107.1 | 113.7 |
| 1080p 30 s | every frame | 93.8 | 153.1 | 174.2 |
| 1080p 30 s | 5 fps | 93.1 | 152.0 | 173.1 |

Peak RSS grows with resolution and thread count (more decoder frame threads hold more
full-resolution frames). The 60 s 720p file (1800 frames) peaks lower than the 30 s 1080p file
(900 frames), consistent with memory not growing with video length.

### Reading the scaling

- 1 -> 2 threads gives +41.6% (720p every frame), +29.5% (720p 5 fps), +35.8% (1080p every
  frame), +25.6% (1080p 5 fps). 2 -> 4 threads adds at most 6.9% (1080p every frame) and is
  within run-to-run noise elsewhere: the VM has 2 cores.
- **Every frame**: at 1 thread the stage times are decode 3.81 s, convert/scale 1.54 s,
  features 2.65 s of an 8.14 s wall time (720p). Analysis work is about half of the total, so
  moving it to workers helps most here.
- **5 fps**: decode is 3.82 s of 4.61 s wall time (720p, 1 thread). Every frame must be decoded
  because of inter-frame dependencies, so decode bounds this mode; the pipeline at 2 threads
  reaches 82% of the decode-only rate (505.8 vs 613.6 fps).
- Inference costs 0.4-6.7 ms per whole run (median stage time; a 10x5 matrix product per frame).

## Memory bound

The threaded pipeline holds analysis frames only in a fixed `FramePool` of
`queue_capacity + threads + 1` buffers (default `queue_capacity` 8). A buffer goes back to the
pool only after its result has been emitted in order, so the pool bounds the queue, the workers
and the reorder buffer together. Measured on `bench_720p.mp4`
(`mediasentry analyze ... --threads N --max-frames 300`, `performance` section of the report):

| threads | pool size | buffer bytes (640x360 BGR) | frame-buffer bound | pool high water | queue high water |
|---|---|---|---|---|---|
| 1 | 1 | 691,200 | 691,200 B (0.66 MiB) | 1 | 0 |
| 2 | 11 | 691,200 | 7,603,200 B (7.25 MiB) | 2 | 1 |
| 4 | 13 | 691,200 | 8,985,600 B (8.57 MiB) | 2 | 1 |

At 5 fps the decoder is the bottleneck, so the queue stays nearly empty. The bound covers frame
buffers only; per-frame records kept for the report grow with the number of
sampled frames (they are needed for the report), and decoder-internal buffers grow with
decoder threads.

## Optimization log

All pairs on `bench_720p.mp4`, same session and machine, 5 runs after 1 warm-up. "off" and "on"
switch one optimization with `mediasentry bench --tuning <name>=0|1`; everything else is equal.
Each switch leaves the analysis results unchanged
(`Pipeline.TuningSwitchesDoNotChangeResultsExceptScalingPath`; the fused-convert switch changes
the scaling path and is excluded from that identity check).

| # | optimization | configuration | off: fps | on: fps | change | wall s off -> on | peak RSS MiB off -> on |
|---|---|---|---|---|---|---|---|
| 1 | Convert and scale to analysis resolution in one `sws_scale` call, instead of converting at native resolution and then `cv::resize` | every frame, 1 thread | 175.6 (173.7-178.5) | 213.1 (210.1-230.1) | **+21.4%** | 10.252 -> 8.446 | 84.8 -> 82.0 |
| 2 | Convert only sampled frames, instead of converting every decoded frame | 5 fps, 1 thread | 311.2 (287.6-313.9) | 398.0 (368.0-409.4) | **+27.9%** | 5.784 -> 4.522 | 81.0 -> 80.1 |
| 3 | Reuse frame buffers from the pool, instead of one allocation per sampled frame | every frame, 2 threads | 293.0 (290.5-297.5) | 294.6 (293.3-305.7) | +0.5% (within noise) | 6.144 -> 6.111 | 111.7 -> 112.5 |
| 4 | Limit OpenCV's internal threads to 1 while the worker pool runs, instead of leaving OpenCV's default | every frame, 2 threads | 290.8 (288.0-297.7) | 291.2 (282.4-300.6) | +0.1% (within noise) | 6.191 -> 6.182 | 112.2 -> 111.2 |

Commands (from `scripts/bench.sh`):

```bash
mediasentry bench bench/media/bench_720p.mp4 --model models/model.json --repeat 5 --warmup 1 \
  --threads 1 --every-n 1    --tuning fused_convert=0|1          --output bench/results/opt_fused_convert_{off,on}.json
mediasentry bench ... --threads 1 --sample-fps 5 --tuning convert_sampled_only=0|1 --output bench/results/opt_sampled_only_{off,on}.json
mediasentry bench ... --threads 2 --every-n 1    --tuning use_frame_pool=0|1        --output bench/results/opt_frame_pool_{off,on}.json
mediasentry bench ... --threads 2 --every-n 1    --tuning limit_opencv_threads=0|1  --output bench/results/opt_opencv_threads_{off,on}.json
```

Findings:

1. **Fused convert+scale (+21.4%)**: converting a 1280x720 yuv420p frame to BGR at full size and
   then resizing writes a 1280x720 BGR intermediate (4x the 640x360 output) and reads it again;
   one `sws_scale` call produces the 640x360 BGR frame directly.
2. **Convert only sampled frames (+27.9%)**: at 5 fps only 1 of 6 decoded frames is analyzed;
   converting the other 5 was pure waste.
3. **Frame pool (no measurable gain)**: a 691,200-byte allocation per frame is small next to
   about 2.3 ms of conversion and feature extraction per frame (1.54 s + 2.65 s over 1800
   frames, 1 thread), and the allocator can hand the freed block back on the next request. The pool is kept because it
   is what enforces the memory bound, not for speed.
4. **OpenCV thread limit (no measurable gain)**: on 2 cores, OpenCV's own pool rarely runs in
   parallel with the workers for these small (640x360) operations. The limit stays on as a
   guard against oversubscription on machines with more cores; this was not measured there.

## Reproduce

```bash
scripts/build.sh            # release preset
scripts/train.sh            # if models/model.json is missing
scripts/bench.sh            # full run, about 30 minutes on the 2-core VM
BENCH_QUICK=1 scripts/bench.sh   # 10 s inputs, 2 repetitions: smoke test, not for quoting
```

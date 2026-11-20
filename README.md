# MediaSentry

MediaSentry is a local command-line video-quality analyzer. It decodes a prerecorded video with
the FFmpeg libraries, measures the quality of sampled frames with OpenCV, classifies each one as
`usable`, `blurry`, `underexposed`, `overexposed` or `black_frame` with a model trained in
Python and run natively in C++, finds frozen intervals, and writes a versioned JSON report.

It needs no camera, network service or account: everything, including its test media and
training data, is generated locally.

> **Scope.** Userspace multimedia software for macOS and Linux. It was developed, tested and
> benchmarked on **Linux (Ubuntu 24.04, cloud VM)**. On macOS it has been built and tested
> only by GitHub Actions (`macos-latest`: macOS 26.7.2, arm64, FFmpeg 9.0.2, OpenCV 5.1.0),
> where all C++ and Python tests pass; it has **not yet been run or benchmarked on a personal
> Mac**. The classifier was trained on **synthetic data only** and then tested on **real camera
> content**: eight real videos and twelve photographs with defects added by code at known times
> (`docs/EVALUATION.md`, section 10). Defects produced by a real camera (a phone losing focus)
> are not yet measured. The tooling for that and for a Mac benchmark is in the repository; the
> steps are in [docs/REPRODUCING.md](docs/REPRODUCING.md).

## Features

- **C++17 media pipeline on libavformat/libavcodec/libswscale**: container and stream metadata
  (codec, profile, pixel format, colour range and space, time base, frame rates, duration,
  bitrate, rotation), timestamps from `best_effort_timestamp` with a documented fallback,
  sampling by media time (correct for variable frame rate) or every N frames, one fused
  `sws_scale` call that converts straight to 8-bit luma at analysis size (full/limited range
  handled), 90/180/270 rotation applied. Optional VideoToolbox hardware decoding on macOS
  (`--hwaccel videotoolbox`) with automatic software fallback and a report warning.
- **Synthetic clip generator** (`mediasentry synth`) that encodes test clips with libavcodec
  and writes ground-truth sidecars: moving, frozen, mixed (frozen + black + blurred + dark +
  overexposed) and static scenarios, optional variable frame rate.
- **Versioned feature vector `features/v2`**: Laplacian variance, Tenengrad, luma mean and
  standard deviation, dark / bright / black / clipped fractions, Canny edge density, entropy.
  Known-answer tests on constant frames, checkerboards and ramps.
- **ML workflow**: reproducible procedural dataset (5,400 images from 270 scenes in 9
  families), features extracted by the C++ code only, scene-grouped split, grouped
  cross-validation, rule-based baseline, leave-one-family-out, codec round-trip and a
  pre-registered near-boundary "hard set" evaluation, JSON model export.
- **Relative blur check for video**: whether a frame is blurred is judged against the same
  clip's neighbouring frames, not against a fixed sharpness score, because real scenes differ
  in sharpness more than blur changes them. Pre-registered and accepted on real clips it had
  never seen (frame accuracy 0.4248 -> 1.0000).
- **Real-content evaluation** (`scripts/eval_real_content.sh`): real public photographs and
  real videos with defects added at known times; and `scripts/eval_real.sh` for hand-labelled
  clips of your own.
- **Native inference** with a stable softmax; matches scikit-learn within 5.6e-16 on 265 cases.
- **Multi-threaded, bounded-memory pipeline**: decode thread, bounded queue, worker pool,
  reorder buffer; frame memory bounded by a fixed pool; reports identical for any thread count.
- **Temporal analysis**: freeze detection with confidence and a static-scene warning, black
  segments, defect segments with hysteresis, evaluated against ground truth.
- **Static HTML report** (`analyze --html`, `mediasentry html`): summary, timeline of labels,
  segments and freezes as inline SVG, no scripts or network.
- **Robust CLI**: documented exit codes, actionable errors for broken input, SIGINT handling
  without partial reports, atomic report writes, sanitizer-clean tests.
- **Benchmark harness** with per-stage timing, thread scaling, peak RSS and before/after
  optimization runs.
- **Landing page** (`site/`, `scripts/site.sh`): a one-file explainer with a live scrubber over
  the demo clip and a "try to fool it" photo, built from the repository's own result files.

## Architecture

```mermaid
flowchart LR
  F[video file] --> D[decode thread<br/>demux + decode<br/>sample + sws_scale]
  D -->|BoundedQueue<br/>FramePool slots| W1[worker 1]
  D --> W2[worker N]
  W1 --> R[reorder by<br/>sample index]
  W2 --> R
  R --> T[temporal stage<br/>freezes + segments]
  T --> J[report<br/>mediasentry.report/1]
  subgraph worker["each worker"]
    X[features/v2] --> M[model inference] --> S[64x36 signature]
  end
  P[(python: dataset +<br/>training)] -. models/model.json .-> M
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Prerequisites

- C++17 compiler, CMake >= 3.20 (presets), Ninja, pkg-config
- FFmpeg libraries (libavformat, libavcodec, libavutil, libswscale) with development headers;
  libx264 is preferred for test clips, mpeg4/mjpeg are used as fallbacks
- OpenCV (core, imgproc, imgcodecs), nlohmann/json, GoogleTest
- Python >= 3.10 for dataset generation, training and the Python tests (not needed to analyze)

Versions used for every measured result in this repository: Ubuntu 24.04.5, GCC 13.3.0, CMake
3.28.3, FFmpeg 6.1.1 (libavformat 60.16.100, libavcodec 60.31.102), OpenCV 4.6.0,
nlohmann/json 3.11.3, GoogleTest 1.14.0, Python 3.13 with the packages pinned in
`requirements.txt`. The code also builds and passes its tests with FFmpeg 9.0.2, OpenCV 5.1.0,
CMake 4.5 and Apple clang 21 (GitHub Actions macOS runner).

### macOS (verified only on GitHub's hosted macOS runner)

```bash
scripts/setup_macos.sh     # brew install cmake ninja pkg-config ffmpeg opencv nlohmann-json googletest; .venv
```

### Linux (Ubuntu/Debian; verified on Ubuntu 24.04)

```bash
scripts/setup_linux.sh     # apt-get install build-essential cmake ninja-build pkg-config ffmpeg
                           #   libav*-dev libswscale-dev libopencv-dev nlohmann-json3-dev libgtest-dev
                           #   python3-venv; then .venv with requirements.txt (uses sudo)
```

## Build

```bash
scripts/build.sh            # release preset -> build/release/mediasentry
scripts/build.sh asan       # AddressSanitizer + UndefinedBehaviorSanitizer
scripts/build.sh debug
```

Equivalent: `cmake --preset release && cmake --build --preset release`.

## Quick start

```bash
scripts/setup_linux.sh                 # or scripts/setup_macos.sh
scripts/build.sh                       # build library, CLI and tests
scripts/train.sh                       # dataset -> C++ features -> train -> evaluate -> models/model.json
build/release/mediasentry synth --scenario mixed --duration 20 --seed 2026 \
    --output reports/clip.mp4 --truth reports/clip.truth.json
build/release/mediasentry analyze reports/clip.mp4 --model models/model.json \
    --output reports/clip_report.json
scripts/test.sh                        # all tests
```

`scripts/demo.sh` runs all of this (build, train, synth a 720p clip, inspect, analyze, validate
the report, compare with ground truth). `scripts/demo.sh --keep-model` skips retraining.

## Dataset and training

```bash
scripts/train.sh [--scenes 270] [--seed 20261117]
```

1. `python -m mediasentry_ml.generate_dataset` renders 270 scenes x 5 classes x 4 variants at
   640x360 (`data/dataset/`, gitignored), and the pre-registered hard set (`data/dataset_hard/`).
2. `mediasentry extract-features` computes `features/v2` with the C++ extractor.
3. `python -m mediasentry_ml.train_model` validates scenes, splits by scene, picks `C` by
   grouped CV on the training split, trains, evaluates, runs the baseline and leave-one-family-
   out, and exports `models/model.json` (validated against `schemas/model.schema.json`).
4. The held-out images are round-tripped through H.264 CRF 23 and 35
   (`extract-features --roundtrip-codec libx264`) and re-evaluated without retraining; the
   hard-set test scenes are scored with the same model.
5. Results: `models/metrics.json`, `models/evaluation.md`; parity fixture
   `tests/fixtures/parity_cases.json`.

See [docs/DATASET.md](docs/DATASET.md) and [docs/EVALUATION.md](docs/EVALUATION.md).

## Usage

```text
mediasentry --help
mediasentry version
mediasentry inspect <video> [--json]
mediasentry analyze <video> --model <model.json> --output <report.json>
        [--sample-fps F | --every-n N] [--threads N] [--analysis-long-side PX]
        [--freeze-threshold X] [--min-freeze-seconds S] [--min-freeze-frames K]
        [--config <file.json>] [--no-frames] [--include-path] [--max-frames N] [--quiet]
        [--html <report.html>] [--hwaccel none|videotoolbox]
mediasentry html <report.json> --output <report.html>
mediasentry synth --scenario <moving|frozen|mixed|static> --output <clip> --truth <truth.json>
        [--width W --height H --fps F --duration S --codec C --seed N --vfr]
mediasentry extract-features --manifest <images.csv> --output <features.csv>
        [--roundtrip-codec C --roundtrip-quality Q]
mediasentry bench <video> --model <model.json> --output <bench.json>
        [--threads 1,2,4,8] [--repeat N] [--warmup N] [--sample-fps F | --every-n N]
        [--hwaccel none|videotoolbox]
```

Defaults are in [config/default.json](config/default.json); precedence is command line >
`--config` file > built-in defaults.

Exit codes: `0` success, `1` internal error, `2` usage error, `3` input/media error,
`4` model error, `5` output error, `130` interrupted (SIGINT). Errors go to stderr.

### Example

Output of `scripts/demo.sh --keep-model` (cloud VM, 2 threads):

```text
$ mediasentry analyze reports/demo_clip.mp4 --model models/model.json --output reports/demo_report.json
MediaSentry analysis: reports/demo_clip.mp4
  container      : mov,mp4,m4a,3gp,3g2,mj2
  codec          : h264, profile High
  pixel format   : yuv420p (8-bit), range tv, colorspace bt709
  size           : 1280x720
  time base      : 1/15360
  frame rate     : avg 30.000 fps (30/1), real 30.000 fps (30/1)
  duration       : 20.000 s
  bit rate       : 2830.8 kb/s
  decoded frames : 600
  sampled frames : 100 (5 fps by timestamp)
Frame classes (model lr-b2383c5e2efc-s20261117, trained on synthetic data):
  usable             66   66.00%
  blurry             10   10.00%
  underexposed        7    7.00%
  overexposed         9    9.00%
  black_frame         8    8.00%
  heuristic black frames: 8
Defect segments: 4
  black_frame       1.200 -     2.600 s  (1.400 s, 8 frames, mean p=1.000)
  blurry            5.200 -     7.000 s  (1.800 s, 10 frames, mean p=1.000)
  overexposed       9.800 -    11.400 s  (1.600 s, 9 frames, mean p=1.000)
  underexposed     17.800 -    19.000 s  (1.200 s, 7 frames, mean p=1.000)
Black segments (heuristic): 1
  black             1.200 -     2.600 s  (1.400 s, 8 frames)
Freeze intervals: 1
  freeze           13.200 -    14.800 s  (1.600 s, 9 frames, confidence 0.89)
Warnings: 0
Elapsed 1.654 s with 2 thread(s): 362.7 frames/s decoded, 60.4 frames/s analyzed, 12.09x media duration
Report: reports/demo_report.json
```

Ground truth of that clip (from its sidecar) versus detection:

| interval | ground truth (s) | detected (s) |
|---|---|---|
| black | 1.10-2.70 | 1.20-2.60 |
| blurred | 5.10-7.03 | 5.20-7.00 |
| overexposed | 9.63-11.53 | 9.80-11.40 |
| frozen | 13.13-14.93 | 13.20-14.80 |
| dark | 17.73-19.17 | 17.80-19.00 |

`scripts/demo.sh` also writes `reports/demo_report.html` (static page with a timeline).
Excerpt of the generated `reports/demo_report.json` (abridged: some keys and array entries
removed, values unchanged):

```json
{
  "schema": "mediasentry.report/1",
  "tool": { "name": "mediasentry", "version": "1.0.0", "git_commit": "67fedfc2787b-dirty" },
  "model": { "schema": "mediasentry.model/1", "model_version": "lr-b2383c5e2efc-s20261117",
             "feature_schema": "features/v2", "synthetic_training_data": true },
  "config": { "sample_fps": 5.0, "relative_blur": true, "relative_blur_window_seconds": 10.0,
              "relative_blur_drop_factor": 4.0, "relative_blur_floor_laplacian": 5.0 },
  "input": { "file_name": "demo_clip.mp4", "size_bytes": 7084639 },
  "frames": { "decoded": 600, "sampled": 100, "analyzed_duration_seconds": 20.0 },
  "summary": { "defect_frames": 34, "defect_percent": 34.0, "heuristic_black_frames": 8,
               "relative_blur_changed_frames": 0 },
  "segments": [
    { "label": "black_frame", "start_seconds": 1.2, "end_seconds": 2.6, "duration_seconds": 1.4000000000000001,
      "start_frame_index": 36, "end_frame_index": 78, "frame_count": 8, "mean_probability": 0.9999999988005274 }
  ],
  "freeze_intervals": [
    { "start_seconds": 13.2, "end_seconds": 14.799999999999999, "duration_seconds": 1.5999999999999996,
      "start_frame_index": 396, "end_frame_index": 444, "frame_count": 9,
      "mean_difference": 0.000322754970043573, "max_difference": 0.0008067810457516339,
      "confidence": 0.8924150099854756, "overlaps_black": false }
  ],
  "temporal": { "median_difference_outside_freezes": 0.044172113289760354,
                "static_scene_risk": false, "suppressed_black_runs": 1 },
  "frame_records": [
    { "frame_index": 180, "timestamp_seconds": 6.0, "label": "blurry", "model_label": "blurry",
      "sharpness_drop": -5.336713990796452,
      "probabilities": [2.6758367554523843e-10, 0.9999999996593578, 1.2138789471325876e-12, 1.4173202131003319e-11, 5.767132376885813e-11],
      "features": [3.0202184551274858, 266.25927742071065, 0.46979416870915036, 0.09104912847827881, 0.003107638888888889, 0.0, 0.0, 0.0, 0.0, 6.3888332588938646],
      "black": false, "signature_diff": 0.03428819444444445 }
  ],
  "performance": { "threads": 2, "hwaccel_requested": "none", "hwaccel_used": "software",
                   "frame_pool_size": 11, "frame_memory_bound_bytes": 2534400,
                   "stage_seconds": {"decode": 1.3466333550000003, "convert_scale": 0.21623507000000003, "features": 0.296909196, "inference": 0.0002772270000000012, "temporal": 0.013697649, "report_write": 0.001259773},
                   "wall_seconds": 1.6521595629999999, "realtime_factor": 12.10536829970823,
                   "peak_rss_bytes": 96706560 },
  "warnings": []
}
```

## Tests

```bash
scripts/test.sh             # C++ suite (CTest) + Python suite (pytest)
scripts/test.sh --asan      # additionally: C++ suite and CLI tests under ASan + UBSan
```

```bash
scripts/lint.sh             # clang-tidy over every tracked C++ file (.clang-tidy; warnings are errors)
```

No network or hardware is needed once dependencies are installed. Test media is generated by
`mediasentry synth` at test time; tests for an encoder that the local FFmpeg lacks are reported
as **Skipped** with the reason.

Latest results (Ubuntu 24.04 cloud VM; exact commands and output in
[docs/EVALUATION.md](docs/EVALUATION.md)):

| suite | passed | failed | skipped |
|---|---|---|---|
| C++, release (`ctest --preset release`) | 122 | 0 | 0 |
| Python (`pytest`) | 70 | 0 | 0 |
| C++, asan preset (ASan + UBSan + LSan) | 122 | 0 | 0 |
| CLI tests against the asan binary | 34 | 0 | 0 |
| clang-tidy (`scripts/lint.sh`, 31 files) | 0 findings | | |
| GitHub Actions `ubuntu-24.04` (release + asan + clang-tidy) | all | 0 | 0 |
| GitHub Actions `macos-latest` (C++ + Python) | 122 + 70 | 0 | 0 |

Coverage includes known-answer feature tests, model validation and parity, every encoder in
the test media matrix (H.264 yuv420p MP4, H.264 10-bit MP4, MPEG-4 Part 2 in MP4 and AVI,
MJPEG full-range AVI, HEVC MP4, VP9 WebM), VFR sampling, error exit codes, 240 corrupted files, SIGINT, thread-count
determinism, report schema validity, dataset reproducibility, the no-leakage split, and an
end-to-end dataset -> train -> analyze run.

## Benchmark

```bash
scripts/bench.sh            # about 40 minutes on a 2-core VM
```

Inputs are generated by `mediasentry synth` (H.264): 1280x720 30 fps 60 s and 1920x1080 30 fps
30 s. Each configuration runs in its own process, 1 warm-up + 5 measured runs, medians. All
result files record commit `67fedfc2787b` (clean tree, relative blur check on).

**Cloud-VM results** (Intel Xeon @ 2.10 GHz, 2 logical cores, 7.8 GiB; not a Mac):

| input | sampling | threads | processing fps | realtime factor | decode-only fps | peak RSS MiB |
|---|---|---|---|---|---|---|
| 720p 60 s | every frame | 1 | 144.3 | 4.81 | 363.6 | 82.1 |
| 720p 60 s | every frame | 2 | 208.0 | 6.93 | 468.6 | 107.2 |
| 720p 60 s | 5 fps | 1 | 276.6 | 9.22 | 301.3 | 81.0 |
| 720p 60 s | 5 fps | 2 | 299.8 | 9.99 | 431.4 | 107.3 |
| 1080p 30 s | every frame | 1 | 96.4 | 3.21 | 184.6 | 94.3 |
| 1080p 30 s | every frame | 2 | 135.0 | 4.50 | 244.6 | 152.9 |
| 1080p 30 s | 5 fps | 1 | 148.8 | 4.96 | 166.6 | 93.5 |
| 1080p 30 s | 5 fps | 2 | 191.2 | 6.37 | 210.5 | 152.3 |

Measured optimizations (720p, same session): fused convert+scale **+51.4%**, converting only
sampled frames **+45.4%**, limiting OpenCV's threads **+5.5%**; the frame-buffer pool (-4.9%)
is within run-to-run spread; the luma fast path is **11.5% slower** on these BT.709 clips (it
is kept for now for its smaller memory bound; see D28). The shared VM varies between sessions:
an earlier run the same day on a 2.30 GHz host measured 275 fps where this one measured 208.
4-thread results, stage breakdowns and methodology: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Results summary

| what | result | source |
|---|---|---|
| **Real videos never seen before** (3 sources, clean + defect clips, 765 frames) | frame accuracy **1.0000** with the relative blur check; 0.4248 without; all 12 planted defects found | `models/real_content_final*.json` |
| All 8 real videos (settings chosen on the first 5) | 2,171 of 2,187 frames correct (99.3%) | `models/real_content*.json` |
| Real photographs (12, standard ranges) | macro-F1 0.8785 (usable photos read as blurry are the main error) | `models/real_content.json` |
| Classifier, 1,080 held-out synthetic images | macro-F1 0.9898; the rule baseline ties at 0.9898 | `models/metrics.json` |
| Pre-registered hard set, 1,080 near-boundary test images | model macro-F1 0.8724 vs baseline 0.8179 | `models/metrics.json` |
| Leave-one-family-out, worst family | texture macro-F1 0.7614 (usable recall 0.067) | `models/metrics.json` |
| H.264 CRF 35 round trip | macro-F1 -0.0149 | `models/metrics.json` |
| Luma fast path vs BGR path, 98 clips / 6,327 frames | label agreement 1.0000 | `models/fastpath_parity.md` |
| Python/C++ parity | max abs difference 5.551e-16 (265 cases) | `tests/cpp/test_model.cpp` |
| Freeze intervals, 72 synthetic evaluation clips | precision 1.000, recall 1.000, mean boundary error 0.093 s | `models/temporal_metrics.json` |

## Known limitations

- **Trained on synthetic data.** Real content was tested with defects added by code; defects a
  real camera produces are not yet measured. On single images (no clip to compare with) the
  model's absolute blur judgement reads some soft but usable photos as blurry, and the texture
  family generalizes poorly when held out.
- **A clip that is soft from start to end** has no sharper neighbours, so the relative blur
  check only flags it below an absolute floor (a defocused close-up was scored usable).
- **Static scenes look frozen.** A motionless real scene and a frozen video look the same to the
  freeze detector. All 8 planted freezes in real clips were found, but 14 freeze intervals were
  also reported on 8 clean real clips (an empty car park, for example). A whole static clip gets
  halved confidence and a `static_scene_risk` warning; static stretches inside a moving clip do
  not.
- **One label per frame.** Compound defects (blurry and dark) are not modelled; defects are
  global, not regional.
- **Sampling resolution.** Segment and freeze boundaries are accurate to about one sampling
  interval (0.2 s at the default 5 fps).
- **Analysis resolution.** The bundled model expects `--analysis-long-side 640`; videos smaller
  than that are upscaled and may read as blurry (a warning is emitted).
- **Not analyzed:** audio, interlacing, HDR transfer functions.
- **macOS** is verified only through GitHub Actions (build + tests on `macos-latest`); no Mac
  benchmark exists yet. VideoToolbox decoding is implemented but has not been measured on a
  real Mac; the steps to do so are in `docs/REPRODUCING.md`.
- Per-frame records in the report grow with the number of sampled frames (`--no-frames`
  omits them from the file).

## Project layout

```text
apps/mediasentry/main.cpp     CLI: argument parsing, help, terminal summary, exit codes
include/mediasentry/, src/    libmediasentry
  core/                       errors, config, version
  io/                         FFmpeg RAII wrappers, VideoDecoder, VideoEncoder, image I/O
  analysis/                   features/v2, temporal detector, segmenter, feature table
  ml/                         model loader and inference
  pipeline/                   bounded queue, frame pool, analysis pipeline, benchmark
  report/                     report builder, atomic JSON writer, HTML report
  synth/                      synthetic clip generator
  util/                       timers, peak RSS, system info
python/mediasentry_ml/        dataset, training, evaluation, export, parity, validators
schemas/                      model.schema.json, report.schema.json
config/default.json           documented defaults
models/                       exported model, metrics, evaluation reports
tests/cpp/, tests/python/     GoogleTest and pytest suites; tests/fixtures/ parity cases
bench/results/                benchmark JSON results and summary.md
scripts/                      setup, build, train, test, bench, demo, eval_temporal,
                              eval_real, eval_real_content, lint (clang-tidy), site
real/labels.example.json      template for labelling your own clips
docs/                         ARCHITECTURE, DATASET, EVALUATION, PERFORMANCE, DECISIONS,
                              PREREGISTRATION_* (five), REPRODUCING
```

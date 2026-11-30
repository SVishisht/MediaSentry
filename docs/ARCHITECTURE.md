# MediaSentry architecture

MediaSentry is a command-line video-quality analyzer. A static C++17 library
(`libmediasentry`) does all the work; the `mediasentry` executable only parses arguments and
prints results. Python is used offline, to generate the training set and train the model; it is
not needed to analyze a video.

## Components

```mermaid
flowchart LR
  subgraph cli["apps/mediasentry (CLI: parsing + presentation)"]
    A[analyze] --- I[inspect] --- S[synth] --- X[extract-features] --- B[bench]
  end
  subgraph lib["libmediasentry (C++17)"]
    IO["io/<br/>VideoDecoder, FrameConverter, VideoEncoder,<br/>image I/O (libavformat, libavcodec, libswscale)"]
    AN["analysis/<br/>FeatureExtractor, temporal detector,<br/>segmenter, feature table"]
    ML["ml/<br/>Model (JSON loader, softmax)"]
    PL["pipeline/<br/>BoundedQueue, FramePool,<br/>analyze_video, bench"]
    RP["report/<br/>report.schema 1, atomic write"]
    SY["synth/<br/>clip generator + ground truth"]
    CO["core/ util/<br/>Error, config, version, timers, RSS"]
  end
  subgraph py["python/mediasentry_ml (offline)"]
    G[generate_dataset] --> T[train_model] --> E[export_model]
    T --> V[evaluate_model / baseline]
  end
  cli --> lib
  X -- features.csv --> T
  E -- models/model.json --> ML
```

| Directory | Responsibility |
|---|---|
| `include/mediasentry/core`, `src/core` | `Error` + `ErrorCategory`, `AnalysisConfig` (defaults, JSON config file, validation), `PipelineTuning`, version strings |
| `io/` | RAII FFmpeg wrappers; `VideoDecoder` (demux, decode, metadata, timestamps, fused convert+scale to luma or BGR, rotation, optional VideoToolbox with software fallback); `DecodedFrame` and `FrameConverter` (the same conversion on another thread, from a frame reference); `VideoEncoder` (synthetic clips, codec round trip); image loading for the training set |
| `analysis/` | `FeatureExtractor` (`features/v2`), frame signatures and freeze detection, hysteresis segmenter, `extract-features` table builder |
| `ml/` | `Model`: validated loader for `mediasentry.model/1`, standardization, logits, stable softmax |
| `pipeline/` | `BoundedQueue`, `FramePool`, timestamp/every-N sampler, `analyze_video` (sequential and threaded paths), `decode_only`, benchmark harness |
| `report/` | `mediasentry.report/1` builder, finiteness check, atomic JSON write, UTF-8 sanitizing; static HTML report (inline CSS and SVG, no scripts) |
| `synth/` | `mediasentry synth` scenarios and ground-truth sidecars |
| `util/` | stopwatch, peak RSS (`getrusage`), system description for benchmarks |
| `apps/mediasentry/main.cpp` | argument parsing, help text, terminal summary, exit codes, SIGINT flag |
| `python/mediasentry_ml/` | dataset generation, grouped split, training, baseline, evaluation, export, parity fixture, report validation, temporal and benchmark report rendering |

## Data flow of `analyze`

```text
file --> VideoDecoder::read_frame  (every frame is decoded: inter-frame dependencies)
          |
          v
       FrameSampler  -- not sampled --> dropped without conversion
          | sampled (by timestamp, or every Nth frame)
          v
       convert (in the calling thread with --threads 1, in the workers otherwise):
       ONE sws_scale call: native pixel format + range --> 8-bit luma (GRAY8)
          |                at analysis size (longer side = analysis_long_side, default 640;
          |                rotation applied). luma_fast_path=false converts to BGR instead.
          v
       FeatureExtractor (10 features) --> Model::predict (5 class probabilities)
          |                           --> heuristic black flag
          v
       64x36 luma signature
          |
          v  (in sample order)
       signature difference to previous sample
          |
          v
       relative blur check (usable vs blurry from the clip's own frames)
          |
          v
       detect_freezes + build_segments --> report builder --> atomic write
```

### Sampling and timestamps

- Timestamps are `best_effort_timestamp x stream time_base`, in seconds (double precision; for
  the 1/15360 time base libx264 writes at 30 fps one tick is 65 microseconds). If a frame has
  no timestamp (`AV_NOPTS_VALUE`), the decoder falls back to frame index / frame rate (average
  or real frame rate of the stream); the report carries a `missing_timestamps` warning and
  `timestamp_estimated: true` on that frame.
- Timestamp sampling (default 5 fps) takes the first frame at or after each point of a grid
  anchored at the first frame's timestamp, so it follows media time and is correct for
  variable-frame-rate input (`Pipeline.VfrClipIsSampledByTimestamp`). `--every-n N` samples by
  frame count instead.
- Only sampled frames are converted and scaled; all frames are decoded.

### Pixel formats, colour range, rotation

- `sws_scale` converts and scales in one call. `sws_setColorspaceDetails` is set from the
  stream: full range for `yuvj*` formats and `AVCOL_RANGE_JPEG`, limited (MPEG) range
  otherwise. The YUV matrix is the one tagged in the stream (BT.601, BT.709, SMPTE 240M, FCC,
  BT.2020); untagged streams use BT.601 for MJPEG and below 720 lines, BT.709 from 720 lines. Tested with yuv420p, yuvj420p, nv12 and
  yuv420p10le input (test media matrix in `tests/cpp/test_media.cpp`).
- Rotation is read from display-matrix side data, snapped to 0/90/180/270 and applied to the
  analyzed frame (`DecoderConvert.RotationMetadataIsReportedAndApplied`).

## Threading model

`--threads 1` runs every stage in the calling thread. It is the reference path.

`--threads N` (N > 1):

```text
decode thread:   demux, decode, sample, acquire a FramePool slot, take a reference to the
                 decoded frame (no copy), push job
                    |
              BoundedQueue<Job> (capacity queue_capacity, default 8): push blocks when full
                    |
N worker threads: convert/scale the referenced frame into the slot's buffer (one
                  FrameConverter each), drop the reference, then features, inference, black
                  flag, signature (one FeatureExtractor each)
                    |
calling thread:   reorder by sample index, compute signature differences in order,
                  return the slot to the pool, then freeze detection and segmentation
```

- **Where conversion runs.** Conversion used to run on the decode thread. Stage timing on an
  Apple M3 Pro showed that thread's decode plus conversion time equal to the whole wall time
  from 2 threads on (D35), so conversion moved into the workers. A `DecodedFrame` is an FFmpeg
  frame reference (`av_frame_ref`, no pixel copy) owned together with the pool slot; each
  worker has its own `FrameConverter` (its own `SwsContext`), and the converter produces the
  same bytes as `VideoDecoder::convert_current` (`DecoderConvert.FrameConverterMatchesDecoderExactly`).
  `--tuning convert_in_workers=0` restores conversion on the decode thread for benchmarks.

- **Determinism.** Everything that depends on order (signature differences, freeze runs,
  segments, counts) is computed after reordering, so the report is identical for any thread
  count apart from the `performance` section. Tested in C++
  (`Pipeline.ReportsAreIdenticalForAnyThreadCount`, 1/2/3/8 threads) and through the CLI
  (`test_reports_are_identical_across_thread_counts`, 1/2/4/8 threads).
- **No oversubscription.** While more than one worker runs, `cv::setNumThreads(1)` is applied
  and restored afterwards. On the 2-core benchmark VM this made no measurable difference
  (`docs/PERFORMANCE.md`, optimization 4).
- **Race checking.** The C++ suite also runs under ThreadSanitizer (`tsan` preset, CI). FFmpeg
  and OpenCV are not instrumented, so OpenCV's own threading is off in that build and reports
  inside libavcodec, libavutil, libswscale and libx265 are suppressed
  (`tests/cpp/test_support.cpp`); MediaSentry's queue, pool, frame hand-off and result buffers
  are checked.
- **Errors and cancellation.** Any exception in a thread aborts the queue and the pool, wakes
  every blocked thread, joins all threads and is rethrown in the calling thread. SIGINT sets an
  atomic flag (the handler does nothing else); the decode loop polls it once per frame, and the
  run ends with `Error(Interrupted)` before any report is written (exit code 130).

## Memory bound

Analysis frames live only in a `FramePool` of `queue_capacity + threads + 1` buffers
(queued frames, one per busy worker, one being converted). The decode thread must acquire a
slot before converting; a slot is released only after its result has been emitted in order. So
the pool bounds the queue, the workers and the reorder buffer together:

```text
frame memory <= (queue_capacity + threads + 1) x W x H x C bytes
             =  11 x 640 x 360 x 1 = 2,534,400 bytes   (defaults, 2 threads, luma fast path)

C = 1 with the luma fast path (default), 3 with luma_fast_path=false (7,603,200 bytes).
```

The report records the bound and the observed high-water marks (`performance.frame_pool_*`).
With conversion in the workers, each occupied slot can also hold a reference to one decoded
frame at native resolution until a worker has converted it, so at most
`queue_capacity + threads + 1` decoded frames are kept alive outside the decoder (11 x
1,382,400 bytes for 720p yuv420p at 2 threads). Not covered by this bound: FFmpeg's internal
buffers (they grow with decoder threads and resolution) and the per-frame records kept for the report, which grow with the number of
sampled frames. Use `--no-frames` to keep them out of the report file.

## Hardware decoding (macOS, optional)

`--hwaccel videotoolbox` (or `"hwaccel": "videotoolbox"` in a config file) asks the decoder for
a VideoToolbox device (`av_hwdevice_ctx_create`). A `get_format` callback picks the hardware
pixel format when the codec offers it; decoded hardware frames are copied to system memory with
`av_hwframe_transfer_data` and then go through the same `sws_scale` step. If the device cannot
be created, the codec has no VideoToolbox configuration, or the platform is not macOS, the
decoder stays in software and the report gets a `hwaccel_unavailable: ...` warning. The report
records `performance.hwaccel_requested`, `hwaccel_used` and `hardware_frames`, so a run always
says which decoder actually ran. `Pipeline.HwaccelFallsBackToSoftwareOrAgreesWithIt` passes
either on a clean fallback or when hardware frames give the same labels as software; on an
Apple M3 Pro it decoded in hardware and matched on 100 of 100 frames. On the benchmark clips
hardware decoding was slower than software (`docs/PERFORMANCE.md`), so it is off by default.

## Error model

Library code throws `mediasentry::Error` (category + message). `main.cpp` catches it once,
prints `mediasentry: <category> error: <message>` to stderr and exits:

| Exit code | Category | Examples |
|---|---|---|
| 0 | success | |
| 1 | internal | unexpected exception, non-finite value about to be written |
| 2 | usage | unknown option, value out of range, odd width for 4:2:0, `--sample-fps` with `--every-n` |
| 3 | input | missing file, directory, zero-byte file, not a media file, truncated file, no video stream, unsupported codec, no decodable frame |
| 4 | model | missing model, invalid JSON, wrong schema or feature version, wrong feature order, missing class, bad shape, non-finite parameter |
| 5 | output | output directory missing or not writable, output path is a directory |
| 130 | interrupted | SIGINT during `analyze` or `bench` |

Every FFmpeg object (`AVFormatContext`, `AVCodecContext`, `AVFrame`, `AVPacket`,
`SwsContext`) is owned by a `std::unique_ptr` with a custom deleter, so every throw path
releases them. The asan preset runs the whole C++ suite and the CLI tests with
AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer.

## Versioned interfaces

| Version string | Defined in | Checked |
|---|---|---|
| `features/v2` | `include/mediasentry/analysis/feature_extractor.hpp`, this document | model loader rejects any other feature schema (including `features/v1`) |
| `mediasentry.model/1` | `schemas/model.schema.json` | Python `jsonschema` on export; C++ loader on every load |
| `mediasentry.report/1` | `schemas/report.schema.json` | `python -m mediasentry_ml.validate_report`, used by the tests |
| `mediasentry.bench/1` | `src/pipeline/bench.cpp` | benchmark result files |

## Feature definitions (`features/v2`)

All features are computed by `FeatureExtractor` on the analysis-resolution frame (longer side
640 px by default). For video, luma comes straight from `sws_scale` into GRAY8 (the luma fast
path): for BT.601 sources that is the scaled Y plane; for BT.709 sources swscale converts to
RGB-equivalent BT.601 luma, the same value the BGR path produced. Still images (training set)
use `cv::cvtColor(BGR -> GRAY)` (BT.601 weights). Both are 8-bit. `features/v2` has the same ten
features as `features/v1`; the version changed because the video luma source changed. Parity
between the two paths is measured in `models/fastpath_parity.md` (label agreement 1.0000, mean
absolute `luma_mean` difference 0.0045 over 6,327 frames). Sharpness
features depend on scale, which is why training images are rendered at the same resolution and
`analysis_long_side` must match the model (640 for the bundled model).

| # | name | definition | units / range | model transform |
|---|---|---|---|---|
| 0 | `laplacian_var` | variance of the 4-neighbour Laplacian of luma over interior pixels | luma units squared, >= 0 | `log1p` |
| 1 | `tenengrad_mean` | mean of `Gx^2 + Gy^2` from 3x3 Sobel on luma, interior pixels | luma units squared, >= 0 | `log1p` |
| 2 | `luma_mean` | mean luma / 255 | [0, 1] | identity |
| 3 | `luma_std` | population standard deviation of luma / 255 (contrast) | [0, 0.5] | identity |
| 4 | `dark_fraction` | fraction of pixels with luma <= 48 | [0, 1] | identity |
| 5 | `bright_fraction` | fraction of pixels with luma >= 208 | [0, 1] | identity |
| 6 | `black_fraction` | fraction of pixels with luma <= 16 | [0, 1] | identity |
| 7 | `clipped_fraction` | fraction of pixels with luma exactly 0 or 255 | [0, 1] | identity |
| 8 | `edge_density` | fraction of pixels marked by Canny (thresholds 50 / 150, 3x3 aperture) | [0, 1] | identity |
| 9 | `entropy` | Shannon entropy of the 256-bin luma histogram | bits, [0, 8] | identity |

- Images smaller than 3x3 have no interior: the gradient features are 0. An empty image gives
  all zeros. Every value is checked to be finite before it leaves the extractor.
- The two sharpness features are heavy-tailed (0 for a flat frame, 10^4 and more for fine
  texture), so the model sees `log1p` of them. The transform is recorded per feature in the
  model JSON and applied by both Python and C++.
- **Heuristic black flag**: `black_fraction >= 0.98` (`black_fraction_threshold`). It is
  reported per frame and as `black_segments`, independent of the classifier.
- Known-answer tests (`tests/cpp/test_features.cpp`): constant frames (zero gradients, entropy 0,
  exact fractions), checkerboards and ramps with analytically expected values, and direction
  tests for blur, darkening, brightening and black frames.

## Inference

`Model::predict` reproduces scikit-learn's `StandardScaler` + multinomial `LogisticRegression`:

```text
x'_j = log1p(x_j) or x_j          z_j = (x'_j - mean_j) / scale_j
logit_k = intercept_k + sum_j coef_kj z_j
p = softmax(logit), computed as exp(logit - max logit) / sum
```

Parity: 265 cases in `tests/fixtures/parity_cases.json` (held-out samples plus edge cases such
as all-zero and very large features), maximum absolute probability difference to
`predict_proba` 5.551e-16 against a tolerance of 1e-9, identical argmax for all cases
(`Parity.MatchesScikitLearnWithin1e9`).

## Temporal analysis

- **Signature**: 64x36 `INTER_AREA` downscale of the luma plane. **Difference**: mean absolute
  difference of two consecutive signatures / 255, in [0, 1].
- **Freeze**: a run of consecutive sampled frames whose differences stay below
  `freeze_threshold` (0.003), lasting at least `min_freeze_seconds` (1.0 s) **and**
  `min_freeze_frames` (3) frames. One repeated pair is never a freeze.
- **Confidence** = `stillness x persistence x context`, capped at 0.99:
  `stillness = 1 - mean_difference / freeze_threshold`,
  `persistence = min(1, frame_count / (2 x min_freeze_frames))`,
  `context = 0.5` when `static_scene_risk` is set, else 1.
- **static_scene_risk**: the median difference of frame pairs outside the unchanged runs is
  below `static_scene_threshold` (0.006), or freezes exist and no pair lies outside them. A
  warning is added to the report. A static scene and a frozen video look the same to this
  detector; the warning and the halved confidence say so instead of claiming certainty.
- **Black runs**: an unchanged run in which at least half the frames carry the black flag is not
  reported as a freeze; it appears under `black_segments` and is counted in
  `temporal.suppressed_black_runs`. A run with a minority of black frames is reported with
  `overlaps_black: true`.
- **Relative blur check** (`relative_blur`, on by default; `docs/PREREGISTRATION_RELATIVE_BLUR.md`):
  an absolute sharpness score does not transfer between real scenes (a plain wall and a detailed
  street differ by more than blur changes them), so for video the usable-vs-blurry decision is
  made against the clip itself. For each frame the model calls `usable` or `blurry`, the
  reference is the median `log1p(laplacian_var)` of the usable/blurry, non-black frames within
  +-10 s (at least 5, else the model's label stands). The frame is `blurry` when it is more than
  4x softer than that median, or when its Laplacian variance is below 5; otherwise `usable`.
  Exposure and black labels come from the model unchanged. It runs after reordering, in
  O(n x window) time; each frame record keeps `model_label` and `sharpness_drop`, and
  `summary.relative_blur_changed_frames` counts the changes. A clip that is soft from start to
  end has no sharper neighbours and is only caught by the floor.
- **Segments**: per defect class, frames with that final label are merged when they are
  adjacent samples or at most `segment_gap_seconds` (0.5 s) apart; segments shorter than
  `segment_min_seconds` (0.4 s) are dropped. `mean_probability` averages the class probability
  over every frame in the segment, bridged frames included (for blurry segments decided by the
  relative check this is still the model's probability, so it can be low).
- Thresholds were tuned on clips with seeds 1-6 and evaluated on seeds 101-112
  (`docs/EVALUATION.md`).

## Report

`mediasentry.report/1` (`schemas/report.schema.json`) sections, in this fixed order: `schema`,
`tool`, `model`, `features`, `config`, `input`, `media`, `frames`, `summary`, `segments`,
`black_segments`, `freeze_intervals`, `temporal`, `frame_records` (unless `--no-frames`),
`performance`, `warnings`, `limitations`.

- Only `performance` depends on timing, threads or the machine.
- The input is recorded by file name and size; the full path only with `--include-path`. No
  user names, home directories or environment variables are written.
- Every number is checked to be finite before serialization; strings are sanitized to valid
  UTF-8. The file is written to a temporary file in the same directory and renamed into place,
  so a failed or interrupted run never leaves a partial report.

## Configuration

Precedence: command line > `--config <file.json>` > built-in defaults. `config/default.json`
lists every key with its default and a description; loading it gives the same result as the
built-in defaults (`test_default_config_file_matches_built_in_defaults`). Unknown keys are a
usage error; keys starting with `_` are comments.

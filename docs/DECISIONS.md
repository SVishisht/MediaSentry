# Design decisions and findings

Each entry: context, decision, alternatives considered, consequence.

## Development environment

Commands: `uname -a`, `cat /etc/os-release`, `lscpu`, `free -h`, `nproc`, `gcc --version`,
`cmake --version`, `ffmpeg -version`, `ffmpeg -encoders`, `pkg-config --modversion ...`,
`python3 --version`, `pip freeze`.

| Item | Finding |
|---|---|
| Machine | Shared Linux cloud VM (development and Linux benchmarks); macOS checked in CI and on a MacBook Pro |
| OS | Ubuntu 24.04.5 LTS, kernel 6.18.44 (KVM guest) |
| CPU | Intel(R) Xeon(R) Processor @ 2.10GHz, x86_64, 2 vCPUs (1 thread per core), AVX-512 capable |
| RAM | 7.8 GiB, no swap |
| Compiler | GCC 13.3.0 (default `c++`); Clang 18.1.3 also installed |
| Build tools | CMake 3.28.3, Ninja 1.11.1, pkg-config |
| FFmpeg | 6.1.1 (Ubuntu 6.1.1-3ubuntu5): libavformat 60.16.100, libavcodec 60.31.102, libavutil 58.29.100, libswscale 7.5.100 |
| Encoders available | libx264 (8-bit and 10-bit), libx265, mpeg4, mjpeg, libvpx-vp9, libaom-av1, libsvtav1 |
| OpenCV (C++) | 4.6.0 (`libopencv-dev` 4.6.0+dfsg-13.1ubuntu1) |
| nlohmann/json | 3.11.3 |
| GoogleTest | 1.14.0 (`libgtest-dev`) |
| Python | 3.13.18 in `.venv`; numpy 2.5.5, scikit-learn 1.9.1, scipy 1.18.1, opencv-python-headless 5.0.0.93, jsonschema 4.26.0, pytest 9.2.0 |

The `-dev` packages, nlohmann-json and GoogleTest were not preinstalled; they were installed with
apt (now `scripts/setup_linux.sh`).

## D1. Linux is the build and measurement platform

- Context: macOS is a primary target, but no Mac was available for most of development.
- Decision: build, test and benchmark on Ubuntu 24.04. `scripts/setup_macos.sh` and the macOS CI
  job were authored here; the macOS job later passed on GitHub Actions (D19, D20). Every benchmark number is labelled as a
  cloud-VM result.
- Alternatives: none at the time.
- Consequence: every benchmark number is labelled with the machine it ran on; macOS numbers
  were added once a Mac benchmark was run.

## D2. Exceptions with a category, caught at the CLI boundary

- Context: the CLI needs one consistent error type that maps to documented exit codes.
- Decision: `mediasentry::Error` (a `std::runtime_error` with an `ErrorCategory`) is thrown by
  library code and caught once in `apps/mediasentry/main.cpp`.
- Alternatives: `expected`-style result types (C++17 has no `std::expected`; a hand-rolled one
  adds plumbing to every FFmpeg call site).
- Consequence: RAII wrappers make every throw path leak-free; tests assert on `category()`.

## D3. Repository-local git identity

- Context: the repository belongs to a different GitHub account than the machine's default.
- Decision: `git config user.name/user.email` set without `--global`.
- Consequence: history shows a single author.

## D4. Git commit is baked in at configure time (superseded by D16)

- Context: the report must contain the git commit "if available".
- Decision: CMake runs `git rev-parse --short=12 HEAD` at configure time and passes it to
  `src/core/version.cpp` only.
- Alternatives: a build-time custom command (re-links on every commit).
- Consequence: the value can lag behind HEAD until the next `cmake --preset`; `scripts/build.sh`
  always re-runs the configure step.

## D5. Decoder, encoder and features share one commit

- Context: decoder tests need clips, and clips come from the project's own encoder, so the
  decoder, the synth encoder and the feature extractor were developed and verified together.
- Decision: one commit covers all three; later steps are committed separately wherever the tree
  builds and passes on its own.
- Consequence: every commit on `main` builds and passes its tests.

## D6. libx264 runs with `mbtree=0` and a fixed thread count

- Context: `synth` output must be deterministic for a given seed, codec and FFmpeg version. The
  determinism test (generate the same clip twice in one process, compare decoded frames) failed:
  the first GOP differed between the two encodes although the frames handed to the encoder were
  byte-identical (verified by hashing the BGR input and the converted YUV planes).
- Evidence: forcing x264 options one at a time through `x264-params` showed the difference
  disappears with `asm=0`, with `asm=AVX2` and with `mbtree=0` or `rc-lookahead=0`, and remains
  with `asm=AVX512`, `aq-mode=0`, `psy=0`, `weightp=0`, `scenecut=0`. So macroblock-tree rate
  control on the AVX-512 code path of this libx264 build (core 164 r3108, Ubuntu 24.04) is not
  reproducible on this CPU. Valgrind (which hides AVX-512) reported no uninitialised reads in
  MediaSentry's own code.
- Decision: encode with `mbtree=0`. Thread count is fixed at 4 for libx264 (1 for other
  encoders) so the bitstream never depends on the host's core count.
- Verification: 40 consecutive runs of the determinism test produced a single file hash.
- Alternatives: capping x264 at AVX2 (not portable to ARM Macs); single-threaded x264 (slower,
  not needed once mbtree is off).
- Consequence: slightly larger files at a given CRF; rate control is documented in each
  ground-truth sidecar (`encoder.rate_control`).

## D7. Colour handling

- Context: correct conversion needs the stream's matrix and range.
- Decision: the range comes from the frame (`AVCOL_RANGE_JPEG` or a deprecated `yuvj*` pixel
  format means full range; everything else is treated as limited). The matrix comes from the
  stream tag; untagged streams use BT.709 when height >= 720 and BT.601 otherwise, and MJPEG is
  always BT.601 (JFIF). The encoder applies the same rule and tags its output. Deprecated
  `yuvj*` formats are mapped to their regular equivalents before swscale sees them.
- Verification: the media-matrix test compares decoded frames with the rendered source for
  every format; a range mix-up would shift mean luma by more than 10 levels (limit: 2.5).
- Consequence: untagged HD content encoded with BT.601 would be slightly off in colour; luma
  features are barely affected.

## D8. Timestamps are reported as stored

- Decision: frame time = `best_effort_timestamp * stream time_base`, not re-based to zero.
  The first sampled frame anchors the sampling grid. Precision is one time-base tick
  (1/15360 s for the MP4 clips made here, 1 ms for WebM/Matroska).
- Consequence: values agree with `ffprobe -show_frames`; streams with a non-zero start time
  keep it.

## D9. Scaling filter and analysis size

- Decision: one `sws_scale` call with `SWS_BILINEAR | SWS_ACCURATE_RND` converts to BGR24 and
  scales so the longer displayed side equals `analysis_long_side` (default 640). Sources
  smaller than that are scaled up, so features are always computed at the same scale.
- Alternatives: bicubic (slower), `SWS_BITEXACT` (slower; bit-exactness across machines is not
  required, only across thread counts on one machine).
- Consequence: low-resolution sources look soft at analysis resolution and can be classified
  as blurry; documented as a limitation.

## D10. Rotation is applied

- Decision: display-matrix rotation of 90/180/270 degrees is read from
  `codecpar->coded_side_data` (FFmpeg >= 6.1; older `av_stream_get_side_data` behind a version
  guard) and applied with `cv::rotate` after scaling. Other angles are snapped to the nearest
  multiple of 90.
- Note: the sign convention of `av_display_rotation_set` differs between FFmpeg releases, so
  the encoder sets the matrix and verifies it with `av_display_rotation_get`.

## D11. Pipeline threading model and memory bound

- Context: the design is decode thread -> bounded queue -> workers -> reorder buffer ->
  sequential temporal stage, with bounded memory and identical output for any thread count.
- Decision: `--threads 1` runs everything in the calling thread (reference path, no queue).
  `--threads N` (N > 1) runs one decode thread (demux, decode, sample, convert/scale), N workers
  (features, inference, signature) and the calling thread as the ordered collector. Frame
  buffers come from a `FramePool` of `queue_capacity + N + 1` slots; a slot is returned only
  when its result has been emitted in sample order, so the pool bounds the queue, the workers
  and the reorder buffer at once. Bound: `(queue_capacity + N + 1) x width x height x 3` bytes
  of frame data (7.6 MiB for 640x360 with the defaults and N = 2).
- Alternatives: returning the buffer when the worker finishes (the reorder buffer would then
  need its own limit); a lock-free queue (not needed at a few hundred frames per second).
- Consequence: a slow frame delays the release of later buffers; this is the intended
  back-pressure. Per-frame records are kept for the report, so that part
  grows with the number of sampled frames.

## D12. Temporal defaults were tuned on tuning seeds only

- Context: `freeze_threshold` and `static_scene_threshold` need values.
- Evidence (`scripts/eval_temporal.sh`, tuning clips, seeds 1-6, libx264 and mpeg4, table in
  `models/temporal_evaluation.md`): largest signature difference inside a frozen interval
  0.00151, largest on static scenes 0.00177, smallest for moving content 0.00766.
- Decision: `freeze_threshold = 0.003`, `static_scene_threshold = 0.006`. Ground-truth metrics
  are reported only on clips with evaluation seeds 101-112.
- Rule for black frames: an unchanged run in which at least half of the frames carry the
  heuristic black flag is listed under `black_segments` and counted in
  `temporal.suppressed_black_runs`, not reported as a freeze; a run with fewer black frames is
  reported with `overlaps_black = true`.
- `static_scene_risk` uses the median difference of frame pairs *outside* the detected
  unchanged runs (or the absence of any such pair), so a moving video with long freezes does
  not trigger it while a static scene does.
- `segment_gap_seconds` default changed from 0.25 to 0.5 so that a single disagreeing frame at
  the default 5 fps sampling (0.4 s between its neighbours) is bridged.

## D13. Sanitizer run: one third-party leak is suppressed

- Context: under the `asan` preset the HEVC media-matrix test failed with LeakSanitizer reports
  whose stacks are entirely inside `libx265.so` (`x265_encoder_open` -> `SAO::create`).
- Evidence: 61 allocations, 9309 bytes per encoder instance, reported by
  `LSAN_OPTIONS=suppressions=... ./mediasentry_tests --gtest_filter='*hevc_mp4'`; the
  `AVCodecContext` is released by the RAII deleter (`avcodec_free_context`).
- Decision: suppress `leak:libx265` only, through `__lsan_default_suppressions()` compiled into
  the test binary for sanitizer builds (`tests/cpp/test_support.cpp`). All other leaks still
  fail the suite.
- Note: the earlier CTest `ENVIRONMENT` property listed three variables, of which CTest applied
  only the first; sanitizer options that matter are now compiled in.

## D14. Report timing of its own write

- Context: the report must contain stage timings including "report write", but a file cannot
  contain the time it took to write itself.
- Decision: `performance.stage_seconds.report_write` is the time to build and serialize the
  document once (measured before the final write). The benchmark measures the complete write
  (build + serialize + temp file + rename) and reports that as its `report_write` stage.

## D15. Pipeline, CLI and report share one commit

- Context: the pipeline, the analyzer/CLI/report and their tests were built and verified
  together; the codec round-trip evaluation is a step of `scripts/train.sh` and was committed
  with training (`models/metrics.json`, section `codec_robustness`).

## D16. Git commit recorded at build time

- Context: the commit embedded in the binary was read when CMake configured, so rebuilding
  after a new commit kept the old value. The benchmark files from 2026-11-17/19 say `8ba21f3`
  although the measured C++ sources were those of `3804e90`.
- Decision: `cmake/git_commit.cmake` runs as a build step, writes `generated/git_commit.inc`
  only when the value changes, and appends `-dirty` when tracked files differ from HEAD.
- Consequence: reports and benchmark results name the exact code; the stale value in the
  existing benchmark files is explained in `docs/PERFORMANCE.md` instead of being edited.

## D17. Benchmark reruns are filtered, not partial

- Context: the benchmark VM was shut down while `scripts/bench.sh` was running; the last two
  optimization pairs had not finished.
- Decision: `BENCH_ONLY="<prefixes>"` reruns selected runs and reuses the existing inputs. Both
  halves of an interrupted before/after pair are rerun so that each pair is measured in one
  session.

## D18. Skipped tests are visible as skipped

- Context: tests for an unavailable encoder must be reported as SKIPPED, never PASSED.
- Finding: CMake's GoogleTest module already sets `SKIP_REGULAR_EXPRESSION "[  SKIPPED ]"` on
  every test found by `gtest_discover_tests` (visible in the generated
  `build/release/mediasentry_tests[1]_tests.cmake`), so `GTEST_SKIP()` shows as "Skipped".
  An explicit duplicate of that property, added first, made CMake 4.4.5 on the macOS CI
  runner fail to parse the generated test file; it was removed.
- A test-only environment variable, `MEDIASENTRY_TEST_HIDE_ENCODERS=libx265,libvpx-vp9`, makes
  listed encoders count as unavailable so the skip path can be demonstrated on a machine that
  has them all: `ctest -R MediaMatrix` then lists the HEVC and VP9 cases as Skipped.

## D19. FFmpeg 9 / OpenCV 5 on the macOS CI runner

- Context: the GitHub-hosted `macos-latest` runner installs Homebrew FFmpeg 9.0.2 and OpenCV
  5.0.0, a major version newer than the development VM (FFmpeg 6.1.1, OpenCV 4.6.0). Its first
  build failed: `AVCodec::pix_fmts` no longer exists.
- Decision: query encoder pixel formats with `avcodec_get_supported_config()` from libavcodec
  61.13.100 (FFmpeg 7.1) on, `pix_fmts` before that. Checked locally by installing the FFmpeg
  n9.0.2 headers from GitHub into a scratch prefix and running `g++ -fsyntax-only` with the
  project's warning flags over every C++ file: no errors, no deprecation warnings. Link and
  runtime behaviour on FFmpeg 9 and OpenCV 5 are only checked by the macOS CI job.
- `macos-14` was replaced by `macos-latest`: GitHub rejected the `macos-14` runner
  configuration for this repository before any step ran.

## D20. Determinism failure on macOS traced to the OpenCV 5 noise bug

- Context: on the macOS runner (OpenCV 5.0.0) `SceneRenderer.StaticSceneNoiseChangesFramesSlightly`
  failed (mean frame difference 42.6 instead of < 6) and
  `Pipeline.ReportsAreIdenticalForAnyThreadCount` failed for 2, 3 and 8 threads.
- Evidence: in OpenCV 5 a scalar `mean`/`stddev` passed to `RNG::fill`/`randn` on a 3-channel
  matrix applies to channel 0 only (shown with opencv-python 5.0.0: per-channel std
  `[2.21, 0.0, 0.0]` for scalar arguments versus `[2.21, 2.22, 2.22]` with `Scalar::all`). In
  C++ the other channels' noise was not well defined, so `synth` output was not reproducible.
  The most likely link to the determinism failure (inferred, not observed directly): CTest runs
  tests in parallel processes that share the generated-clip cache, so a clip could be
  regenerated with different content between a test's reference run and its threaded runs.
  After the fix the test passes on macOS, and the new OpenCV-thread test rules out the other
  candidate (features depending on OpenCV's thread count).
- Decision: pass `cv::Scalar::all(...)` to every `RNG::fill`. On OpenCV 4.6 the generated clips
  decode identically before and after (checked with `ffmpeg -f framemd5` on `static` and
  `moving` clips). Added `FeatureDeterminism.IndependentOfOpenCvThreadCount` (features and
  signatures are bit-identical with 1 and 4 OpenCV threads) and a JSON diff in the determinism
  test so a future failure names the field. Both tests pass on Linux and macOS.
- A suspected CI hang turned out to be a slow apt mirror (installation stalls of 50-126 s) plus
  a run cancelled early by me; no code change was made for it.

## D21. v2 round: pre-registered before implementation

- Context: three V1 weaknesses (model barely above the rule baseline, `texture` family
  generalizing poorly, two optimizations without effect) and five planned extensions (hardware
  decoding, luma fast path, HTML report, blockiness/noise features, clang-tidy).
- Decision: `docs/PREREGISTRATION_V2.md` (commit `16a053f`) fixed the harder test set, the new
  scene families, the rule for keeping candidate features and the fast-path acceptance test
  before any v2 code or number existed.
- Consequence: the v2 results below follow rules chosen in advance; deviations are listed
  here and in `docs/EVALUATION.md`.

## D22. All three candidate features rejected

- Evidence (`models/feature_selection.json`, extractor of commit `663dd3a`, training split
  only): v1 features A = 0.9951, B mean = 0.9575. `fine_detail_ratio`: A +0.0014, B -0.0084;
  `blockiness`: A -0.0009, B -0.0022; `noise_sigma`: A -0.0016, B -0.0047. The rule needed
  B +0.002 with A down at most 0.002; none qualifies.
- Decision: drop all three; `features/v2` keeps the ten v1 features. The candidate code is in
  git history (`663dd3a`) so the selection can be reproduced.
- Note: `fine_detail_ratio` was meant to make blur detection less content-dependent. It made
  within-training leave-one-family-out worse (geometric 0.911 -> 0.852), so the idea did not
  work in this form.

## D23. Luma fast path accepted; what it computes is narrower than pre-registered

- Evidence (`models/fastpath_parity.json`): 98 clips, 6,327 sampled frames, label agreement
  1.0000, mean |luma_mean difference| 0.0045 (limits 0.99 and 0.01) -> accepted, now default.
- Deviation from the pre-registration text: section 4 described the fast path as "the
  decoder's Y plane". Measured on first frames against FFmpeg's `signalstats` Y average: for a
  BT.601 (smpte170m) stream the fast path equals the Y plane (0.47304 vs 0.47302); for a BT.709
  stream `sws_scale` converts to BT.601 luma of the RGB picture, i.e. the same value as the
  BGR path (0.46691 vs 0.46692; Y plane 0.47394). The acceptance test itself is unaffected.
- Consequence: the luma source for video changed, so the feature schema is now `features/v2`
  (same ten features). The codec round-trip evaluation uses the fast path too, so it measures
  what the analyzer does. Frame buffers are one byte per pixel instead of three.

## D24. VideoToolbox hardware decoding with automatic software fallback

- Decision: `--hwaccel videotoolbox` (analyze, bench; config key `hwaccel`) creates a
  VideoToolbox device, offers its pixel format through `get_format`, copies hardware frames to
  system memory with `av_hwframe_transfer_data`, and otherwise falls back to software with a
  `hwaccel_unavailable: <reason>` warning. Reports record `hwaccel_requested`, `hwaccel_used`
  and `hardware_frames` under `performance`.
- Verification: on Linux only the fallback runs (`Pipeline.HwaccelFallsBackToSoftwareOrAgreesWithIt`
  checks identical features after fallback). On a Mac the same test requires >= 99% label
  agreement with software decoding; on an Apple M3 Pro it decoded in hardware and agreed on
  100 of 100 frames. It was also slower there (D35).

## D25. HTML report is static

- Decision: `mediasentry html` and `analyze --html` render the JSON report into one HTML file
  with inline CSS and SVG, no scripts and no external resources; every report string is
  HTML-escaped (`Html.HostileFileNameIsEscaped`). Interactivity is limited to SVG tooltips.

## D26. clang-tidy configuration

- Decision: `.clang-tidy` enables bugprone-*, clang-analyzer-*, performance-* and a few
  modernize/misc/readability checks, warnings as errors. Disabled: easily-swappable-parameters,
  performance-enum-size, performance-inefficient-string-concatenation (reasons in the file).
- The first run found 29 issues: real cleanups (useless `std::move` of trivially copyable
  records, missing `reserve`, by-value `exception_ptr`, `std::endl`, unused aliases, int
  multiplications widened to 64 bits) were fixed; two intentional patterns carry a `NOLINT`
  with a reason (adjacent string literals in the limitations list, the no-throw destructor's
  empty catch); two false positives were removed by restructuring (repeated "unknown" branches,
  an optional read after `ASSERT_TRUE`). Result: 0 findings in 31 files (`scripts/lint.sh`).

## D27. Intermediate commit

- `663dd3a` (13-feature candidate build) was committed only to make the feature selection
  reproducible; its tests would not pass against the V1 model. It was pushed together with the
  following commits, so CI ran only on the final head.

## D28. Luma fast path stays the default although it is slower here

- Context: the full v2 benchmark (commit `6a767c2`, `bench/results/opt_luma_fast_path_*.json`)
  measured the luma fast path at 195.7 fps vs 209.2 fps for the BGR path (-6.4%, 720p BT.709,
  1 thread). Conversion got slower (+0.96 s) by more than feature extraction got faster
  (-0.29 s).
- Decision: keep `luma_fast_path=true` as the default and report it as a measured slowdown,
  not a speed optimization. It passed the pre-registered accuracy test, makes the frame bound
  3x smaller (2.53 MB vs 7.60 MB at 2 threads), and keeps one luma definition for all video.
- Alternatives: switch the default off (faster on this VM by about 6%, but would need a new
  benchmark run to keep every result file on one commit); scale the decoder's Y plane directly
  without a colour matrix (likely fastest, but changes luma for BT.709 sources and needs its
  own pre-registered parity test). Neither was done.
- Consequence: `--tuning luma_fast_path=0` (on `analyze` and `bench`) restores the BGR path.
  The Mac benchmark (`docs/REPRODUCING.md`) measures the same pair on ARM.

## D29. Real camera content test: a harness bug in the first run

- Context: the first run of `scripts/eval_real_content.sh` (pre-registered in
  `docs/PREREGISTRATION_REAL_CONTENT.md`) passed the prepared photos to the generator's
  `scene_variants` as 8-bit images. The generator works on float32 in [0, 1], so every photo
  variant saturated and was scored as overexposed (model and baseline identical, macro-F1 0.3694).
- Decision: discard that run as a harness error, convert the photos to float32 / 255 (what
  `render_scene` returns), and rerun. Nothing else changed: same images, seed, model, thresholds
  and rules. The video part does not use the generator and gave the same numbers in both runs.
- Consequence: the results in `models/real_content_evaluation.md` are from the corrected run.

## D30. The model calls real camera frames blurry

- Finding (D29's corrected run): on real photographs the model misses most usable images
  (usable recall 0.45, all misses predicted blurry), and on the clean real CCTV clip it calls
  462 of 465 frames blurry, while the one-threshold baseline gets them right.
- Cause, from the model weights: synthetic usable images are much sharper than real camera
  frames (median Laplacian variance 2,192 vs 448 on the CCTV clip). The classes are separated
  so widely that the learned blur boundary sits far above real-camera sharpness.
- Decision: fix it in the training data, under a new pre-registration with an acceptance test
  on real content that was not used to design the fix (`docs/PREREGISTRATION_V3.md`).

## D31. v3 rejected; blur on real video needs a different method

- Context: v3 (usable residual blur up to sigma 1.0) improved fresh real photos (macro-F1
  0.8933 -> 0.9664) and passed the synthetic guardrails, but failed the pre-registered video rule
  twice: on the cockatoo clip (an unchecked label: a defocused close-up) and on the re-test with
  three eye-checked real clips (`docs/PREREGISTRATION_V3_RETEST.md`), where v2, v3 and the rule
  baseline all called every clean frame blurry.
- Decision: keep v2 as the shipped model, as the rules require. Archive v3
  (`models/archive/v3_rejected/`). Treat absolute blur classification as unreliable on real
  video and design a relative method (a frame is blurred when it is much softer than the same
  clip's own frames), pre-registered and tested on clips not used so far (D32).
- Also found: static real scenes (a car park where nothing moves for seconds) produce freeze
  intervals on clean clips. The detector already lowers confidence and raises
  `static_scene_risk` for whole-clip static scenes, but not for static stretches inside a moving
  clip. Documented as a limitation.

## D32. The v3 fresh-photo comparison used v3's ranges (a deviation)

- Context: the fresh-photo part of the v3 acceptance test (`docs/PREREGISTRATION_V3.md`, rule 1)
  ran while `generate_dataset.py` already had the v3 change (usable residual blur up to sigma
  1.0). Both models were therefore scored on usable photos made with v3's range, not the
  standard range the pre-registration referred to. That favoured v3 (v2 0.8933, v3 0.9664).
- Found when the same test, rerun after v2 was restored, gave v2 1.0000 on the fresh photos.
- Consequence: rule 1's "pass" for v3 is not valid evidence. The decision does not change: v3
  failed rule 2 twice and was rejected. The archived files keep their numbers with this note.
  Lesson recorded: evaluation scripts must not read class ranges from code that the change
  under test edits.

## D33. Relative blur check accepted; freezes on static real scenes stay a limitation

- Context: `docs/PREREGISTRATION_RELATIVE_BLUR.md`. On three real clips not used before, frame
  accuracy rose from 0.4248 (model only) to 1.0000 with the check on; synthetic results were
  unchanged; the C++ implementation matched the prototype on every development frame.
- Decision: `relative_blur` is on by default for video. The report keeps the model's own label
  (`model_label`) and the sharpness drop for every frame, and counts the frames the check changed
  (`summary.relative_blur_changed_frames`). `extract-features` and training are unaffected.
- Limitation that remains: a whole clip that is soft from start to end (e.g. a defocused
  close-up) has no sharper neighbours, so only the absolute floor (Laplacian variance 5) can flag
  it. The cockatoo clip is one: its clean frames are scored usable.
- Limitation that remains: the freeze detector cannot tell a frozen video from a real scene with
  no motion. On the clean real clips it reported 8 freeze intervals (final test). It already
  lowers confidence and raises `static_scene_risk` when a whole clip is static; static stretches
  inside a moving clip are not distinguished. Fixing this needs a different signal (for example
  sensor noise, which a frozen frame does not change), with its own pre-registered test.

## D34. Luma fast path: second measurement, default kept for now

- Context: the final benchmark (commit `48cc8b0`) measured the luma fast path at -11.5%
  (`bench/results/opt_luma_fast_path_*.json`), after -6.4% at `6a767c2`. Its smaller frame bound
  does not show in peak RSS (81.9 vs 82.4 MiB).
- Decision: keep it on for this release and record that the BGR path is the better default on
  this evidence. Switching changes the video features slightly, so every real-content
  evaluation and the benchmark would have to be rerun; that is the next change to make, not one
  to slip in after the results were written.

## D35. Apple M3 Pro benchmark: VideoToolbox stays opt-in

- Context: the full benchmark on a MacBook Pro (Apple M3 Pro, `bench/results/macos/`, code
  identical to `48cc8b0`) measured VideoToolbox decoding at 199.0 fps against 317.3 fps in
  software (-37.3%; decode-only 322.2 vs 645.9 fps), with labels matching software decoding.
  The luma fast path was slower there as well (-4.7%, ranges overlap).
- Decision: keep `hwaccel` defaulting to `none`; hardware decoding remains an option for
  machines where it helps. The luma fast path result adds a second machine to D34, which stays
  the next change.
- Also found: with every frame analyzed, the decode thread (decode plus conversion) accounts for
  almost all of the wall time from 2 threads on, which is why 4 -> 8 threads adds nothing at
  720p. Moving conversion into the workers is the candidate fix.

## D36. Conversion moved into the worker threads

- Context: D35's stage timing showed the decode thread (decode plus conversion) setting the pace
  from 2 threads on when every frame is analyzed.
- Decision: the decode thread now only takes an FFmpeg reference to each sampled frame
  (`DecodedFrame`, `av_frame_ref`, no pixel copy), stored with the frame's pool slot; the worker
  that pops the job converts it with its own `FrameConverter` (own `SwsContext`) and drops the
  reference. `--tuning convert_in_workers=0` keeps the old path for before/after measurement.
- Evidence: +30.3% at 2 threads and +17.6% at 4 threads on the 2-core VM (720p every frame,
  `bench/results/opt_convert_in_workers_*.json`, commit `03ff474`). Reports are byte-identical
  to the old path (`Pipeline.TuningSwitchesDoNotChangeResultsExceptScalingPath`), and the
  converter gives the same bytes as the decoder's own conversion for every path and rotation
  (`DecoderConvert.FrameConverterMatchesDecoderExactly`).
- Cost: decoded frames now stay alive until converted, at most `queue_capacity + threads + 1` of
  them; peak RSS rose from 112.0 to 142.8 MiB in that pair.
- Checking: the change adds cross-thread ownership, so the C++ suite now also runs under
  ThreadSanitizer (`tsan` preset, CI). FFmpeg and OpenCV are not instrumented: OpenCV's own
  threading is off in that build, reports inside libavcodec/libavutil/libswscale/libx265 and a
  GDAL lock-order report are suppressed, and one test that deliberately turns on OpenCV's TBB
  pool is skipped. libx265 was added after the first CI run on Ubuntu 24.04, where its own
  encoder threads produced a report while a test wrote an HEVC clip (`Formats/MediaMatrix`,
  `hevc_mp4`).
- Not yet measured: the Apple M3 Pro results (`bench/results/macos/`) predate this change.

## D37. Luma fast path stays the default (closes D34)

- Context: the luma fast path was slower in every measurement: -13.2% at 1 thread and -11.6% at
  2 threads on the VM (`03ff474`), -4.7% on the Apple M3 Pro. D34 named switching it off as the
  next change.
- What switching would take: the fast path is part of the pre-registered `features/v2` definition
  (`docs/PREREGISTRATION_V2.md` section 4), so turning it off changes the feature schema. The
  model version is derived from the feature table, which records the schema, so the model would
  get a new version; the codec round-trip metrics, every real-content and temporal evaluation,
  the demo and the site would have to be regenerated; and the real-content "never seen" result
  would become a rerun on data already used.
- Decision: keep it for this release. A 5-13% throughput gain does not justify redefining the
  feature schema and re-running every evaluation after the results were written; the threading
  change (D36) was the larger and result-neutral win.
- For the next schema change: the BGR path also has a correctness argument, because it gives
  video the same luma as the training images (BT.601 of the RGB picture). It should be made
  together with that change and checked with the existing parity rule (label agreement >= 0.99,
  mean `luma_mean` difference <= 0.01).


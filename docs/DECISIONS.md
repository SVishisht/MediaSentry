# Decisions, deviations and environment findings

Each entry: context, decision, alternatives considered, consequence.

## Environment findings (inspected before any code was written)

Commands: `uname -a`, `cat /etc/os-release`, `lscpu`, `free -h`, `nproc`, `gcc --version`,
`cmake --version`, `ffmpeg -version`, `ffmpeg -encoders`, `pkg-config --modversion ...`,
`python3 --version`, `pip freeze`.

| Item | Finding |
|---|---|
| Session type | Shared Linux cloud VM, not a Mac |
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
| Repository | `github.com/SVishisht/MediaSentry` |

The `-dev` packages, nlohmann-json and GoogleTest were not preinstalled; they were installed with
apt (now `scripts/setup_linux.sh`).

## D1. Linux is the build and measurement platform

- Context: macOS is a primary target, but no Mac was available for most of development.
- Decision: build, test and benchmark on Ubuntu 24.04. `scripts/setup_macos.sh` and the macOS CI
  job are authored but marked "not verified on macOS". Every benchmark number is labelled as a
  cloud-VM result.
- Alternatives: none at the time.
- Consequence: no macOS claim is made anywhere; VideoToolbox cannot be verified yet.

## D2. Exceptions with a category, caught at the CLI boundary

- Context: the CLI needs one consistent error type mapped to exit codes.
- Decision: `mediasentry::Error` (a `std::runtime_error` with an `ErrorCategory`) is thrown by
  library code and caught once in `apps/mediasentry/main.cpp`.
- Alternatives: `expected`-style result types (C++17 has no `std::expected`; a hand-rolled one
  adds plumbing to every FFmpeg call site).
- Consequence: RAII wrappers make every throw path leak-free; tests assert on `category()`.

## D3. Commit identity and trailers

- Context: the repository belongs to a different GitHub account than the machine's default.
- Decision: `git config user.name/user.email` set without `--global`.
- Consequence: history shows a single author.

## D4. Git commit is baked in at configure time

- Context: the report must contain the git commit "if available".
- Decision: CMake runs `git rev-parse --short=12 HEAD` at configure time and passes it to
  `src/core/version.cpp` only.
- Alternatives: a build-time custom command (re-links on every commit).
- Consequence: the value can lag behind HEAD until the next `cmake --preset`; `scripts/build.sh`
  always re-runs the configure step.

## D5. Decoder, encoder and features share one commit

- Context: decoder tests need clips, and clips come
  from the project's own encoder, so decoder (3), synth encoder (4) and features (5) were
  developed and verified together.
- Decision: one commit covers all three; later steps are committed separately wherever
  the tree builds and passes on its own.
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

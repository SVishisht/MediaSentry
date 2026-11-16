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

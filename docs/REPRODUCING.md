# Reproducing the results

How to rebuild everything from a clean checkout, run the benchmark on macOS, and score
MediaSentry on your own recordings.

## Linux or macOS from scratch

```bash
git clone https://github.com/SVishisht/MediaSentry.git && cd MediaSentry
scripts/setup_linux.sh        # macOS: scripts/setup_macos.sh (Homebrew)
scripts/build.sh && scripts/test.sh
scripts/train.sh              # regenerates the dataset and model (byte-identical to models/)
scripts/demo.sh --keep-model  # synthetic clip -> report -> comparison with ground truth
```

## macOS: hardware decoding and benchmark

```bash
build/release/mediasentry_tests --gtest_filter='Pipeline.Hwaccel*'
caffeinate -i env BENCH_OUT=bench/results/macos scripts/bench.sh    # about 30-45 minutes
```

The hardware-decoding test prints `[ HWACCEL ] videotoolbox decoded N frames; label agreement
x/y` when VideoToolbox decoded the clip, and passes without that line when it fell back to
software. On macOS `scripts/bench.sh` adds an `opt_hwaccel_off/on` pair. Keep the machine on
power and otherwise idle while it runs.

## Scoring your own recordings

`scripts/eval_real.sh` analyzes clips you recorded and labelled, and scores the model and the
rule-based baseline against your labels. Nothing is trained or tuned on them.

**Camera settings.** 1080p at 30 fps, H.264 (on iPhone: Settings > Camera > Formats > Most
Compatible), HDR video off. MediaSentry does not interpret HDR transfer functions.

**What to record** (10-15 s each, landscape, a detailed scene, no people or private
documents):

| file name | what to do | label |
|---|---|---|
| `01_sharp_desk.mov` | good light, in focus, slow pan | whole clip `usable` |
| `02_sharp_window.mov` | another scene, same | whole clip `usable` |
| `03_too_close.mov` | lens 3-5 cm from a detailed object for the whole clip | whole clip `blurred` |
| `04_exposure_down.mov` | lock exposure and drag it all the way down | whole clip `dark` |
| `05_exposure_up.mov` | lock exposure and drag it all the way up | whole clip `overexposed` |
| `06_lens_covered.mov` | start recording, then cover the lens | whole clip `black` |
| `07_mixed.mov` | ~4 s normal, ~4 s too close, normal, ~3 s lens covered, normal | `intervals` |
| `08_mixed.mov` | ~3 s normal, ~4 s dark, normal, ~3 s bright, normal | `intervals` |

**Label and score:**

```bash
mkdir -p real/clips                       # put the clips here (gitignored)
cp real/labels.example.json real/labels.json
# edit the start/end seconds for 07 and 08 (half-second precision is enough)
scripts/eval_real.sh                      # writes models/real_metrics.json and models/real_evaluation.md
```

Frames within 0.5 s of a labelled boundary are not scored. Label types: `usable`, `blurred`,
`dark`, `overexposed`, `black`; anything outside the listed intervals counts as `usable`.

**What to expect.** For video, blur is judged against the same clip's neighbouring frames
(`docs/EVALUATION.md`, section 10), so the blurred stretch in `07_mixed.mov` is the direct
test of that. `03_too_close.mov` is soft from start to end and has no sharp neighbours; it is
flagged only below an absolute sharpness floor, a known limitation.

## Real camera content test (no recordings needed)

```bash
scripts/eval_real_content.sh final       # 3 public real videos with defects added at known times
```

Sets `dev`, `fresh`, `retest` and `final` reproduce every table in `docs/EVALUATION.md`,
section 10. The source videos are downloaded at run time and are not part of the repository.

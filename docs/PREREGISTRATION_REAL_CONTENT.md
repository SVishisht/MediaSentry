# Pre-registration: real camera content test

Committed before any image or clip below was generated, analyzed or scored. The point is to
measure how the shipped model behaves on real camera pictures, which it has never seen, without
choosing the test after seeing the answer.

**What this test is and is not.** The *content* is real (photographs and CCTV video recorded by
cameras). The *defects* are applied by code with known parameters, so the labels are exact.
This is not the phone-footage test in `docs/REPRODUCING.md`, where the defects
themselves come from a real camera. Both are needed; this one can run without any hardware.

## Frozen inputs

- Model: `models/model.json`, version `lr-b2383c5e2efc-s20261117` (`features/v2`). No
  retraining, no threshold changes, no feature changes for this test.
- Baseline: the rule thresholds stored in `models/metrics.json` (`baseline.thresholds`).
- Seed for all random choices: 20261120.

## Part 1: real photographs

**Images** (bundled with scikit-image 0.26.0; each is CC0 or public domain per its docstring):
`brick`, `camera`, `chelsea`, `coffee`, `coins`, `grass`, `gravel`, `rocket`, `text`; plus three
frames of `vtest.avi` (frame indices 100, 400, 700; see part 2 for the file).

Excluded, with the reason fixed now: `astronaut` (an identifiable person), `horse` (a binary
silhouette, not a photograph), `hubble_deep_field`, `moon`, `retina`, `cell`, `microaneurysms`,
`ihc`, `phantom`, `page`, `logo`, `color`, `chessboard_*` (astronomy, medical, scanned or
artificial images), `clock_motion` (blurred on purpose), `motorcycle_*` (stereo pair of one
scene; one scene is already represented by other photos of objects).

**Preparation**: grey images are converted to three channels; each image is resized so that
its longer side is 640 px (bicubic when enlarging, area averaging when shrinking), the same
analysis scale as video. No cropping and no exposure normalization: each photo keeps its own
exposure. The native longer side of each image is recorded, because enlarged images are
softer than the training data.

**Validity rule** (the same rule the training data uses, applied to the prepared clean image):
`edge_density >= 0.02` and `luma_mean` in [0.30, 0.70]. Images failing it are reported and
left out of the scores.

**Variants**: the dataset generator's own `scene_variants`, 4 variants per class per image,
in both the standard ranges and the pre-registered hard ranges (`docs/PREREGISTRATION_V2.md`),
so 20 standard and 20 hard images per photo. Features come from `mediasentry extract-features`.

**Reported** for model and baseline, separately for standard and hard: accuracy, macro-F1,
per-class F1, confusion matrix; the same for the texture photos (`brick`, `grass`, `gravel`)
and for the rest; and usable recall per photo.

## Part 2: real video

**Source**: `vtest.avi` from the OpenCV samples (768x576, 10 fps, 795 frames; fixed CCTV view of
people walking). It is downloaded at run time from
`https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi` and never
committed, shown in documentation or used on the project website.

**Clean clip**: the first 600 frames (60 s), re-encoded with libx264 CRF 18, yuv420p, same size.
A human looking at it would call all of it usable; it is labelled `usable` throughout.

**Defect clip**: the same 600 frames with these changes, applied with FFmpeg filters (not the
training code, so the defects differ in implementation from anything the model saw):

| seconds | label | change |
|---|---|---|
| 8-14 | blurred | `gblur=sigma=4` |
| 20-26 | dark | luma `Y' = 16 + 0.30 * (Y' - 16)` |
| 32-38 | overexposed | luma `Y' = 16 + 2.6 * (Y' - 16) + 40`, clipped to 235 |
| 44-48 | black | luma 16, chroma 128 |
| 52-56 | freeze | frame at 52.0 s repeated until 56.0 s (labelled usable for frame classes) |

Encoded with libx264 CRF 18. Both clips are analyzed with `mediasentry analyze` at the default
settings (5 fps sampling).

**Reported**: frame-level scores of model and baseline with `python -m
mediasentry_ml.evaluate_real` (margin 0.5 s, unchanged), interval matches (IoU >= 0.5), and for
the freeze: whether it is detected (IoU >= 0.5), its boundary errors, and any freeze reported on
the clean clip (false positives).

No result of this test changes the model, the thresholds or this document. Anything learned
goes into "next steps", and a later fix would need its own pre-registration.

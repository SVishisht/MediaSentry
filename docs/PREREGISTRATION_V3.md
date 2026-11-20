# Pre-registration: v3 model (realistic camera softness)

Committed before the v3 training data was generated and before any image or clip of the fresh
real test below was opened, analyzed or scored.

## Why

The real camera content test (`docs/PREREGISTRATION_REAL_CONTENT.md`,
`models/real_content_evaluation.md`, decision D30) showed the v2 model calling usable real
frames blurry: usable recall 0.45 on real photographs, 3 of 465 clean CCTV frames called usable.
Synthetic usable images are much sharper than real camera frames, so the learned blur boundary
sits far above real-camera sharpness.

## The one change

In `python/mediasentry_ml/generate_dataset.py`, the residual blur of `usable` images widens
from Gaussian sigma [0, 0.45] px to **[0, 1.0] px** at 640 px width (blur still applied only from
sigma 0.15). Real lenses, demosaicing and compression soften frames by about this much. Nothing
else changes: same scene families, scenes, seed (20261117), other ranges, features
(`features/v2`), split, model type and training procedure. The mildest labelled blur stays
sigma 2.0, so the gap between usable and blurry narrows from 4x to 2x;
`test_severity_ranges_leave_gaps_between_classes` is updated to assert 2x. The pre-registered
hard set (`docs/PREREGISTRATION_V2.md`) is not changed, so its hard-blurry images (sigma 1-2)
now lie just above the new usable range; a lower hard-set score there is expected and will be
reported, not used to reject.

## Fresh real test (never seen before this commit)

- Photos: scikit-learn `china.jpg` and `flower.jpg` (CC BY 2.0, 640x427), SciPy `face`
  (1024x768) and `ascent` (512x512 grey) (both derived from Pixnio, public domain). Same
  preparation, validity rule, seed (20261120) and standard and hard variants as part 1 of the
  real content test.
- Video: imageio's `cockatoo.mp4` (1280x720, 20 fps, 14 s; downloaded at run time from
  `https://raw.githubusercontent.com/imageio/imageio-binaries/master/images/cockatoo.mp4`, never
  committed or shown). A clean clip, and a defect clip made with the same FFmpeg filters as the
  CCTV test: blurred 1.5-3.5 s, dark 4.5-6.5 s, overexposed 7.5-9.5 s, black 10.5-12.0 s,
  frozen 12.5-14.0 s. Encoded with libx264 CRF 18; analyzed at default settings.

## Acceptance rule

v3 replaces v2 only if all of these hold (v2 and v3 are scored on the fresh test in the same run):

1. Fresh photos, standard ranges: v3 macro-F1 >= v2 macro-F1 + 0.02.
2. Fresh video (clean + defect clip, frame level): v3 accuracy >= v2 accuracy + 0.02.
3. Synthetic held-out test split: v3 macro-F1 >= 0.98.
4. Codec round trip H.264 CRF 35 on the synthetic test split: v3 macro-F1 >= 0.95.

If any fails, v2 stays the shipped model and the outcome is reported as is. The seen real
content test (CCTV and the first nine photos) is re-run for v3 and reported, but it does not
decide, because it was used to find the problem. Freeze and black detection do not use the
classifier; the synthetic temporal evaluation is re-run and reported.

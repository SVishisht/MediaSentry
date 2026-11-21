# Pre-registration: relative blur check for video

Committed before the check was implemented in C++ and before any clip of the final test below
was viewed, analyzed or scored.

## Why

Absolute blur classification does not transfer to real video (D31): on three eye-checked real
clips the shipped model (v2), the rejected v3 and the rule baseline all called every clean frame
blurry. Plain walls, asphalt and detailed scenes differ in sharpness by more than blur changes it.

## The method (fixed here)

For video, after the classifier has run and frames are back in order, each sampled frame whose
model label is `usable` or `blurry` gets its blur decision from the clip itself:

- Sharpness `s = log1p(laplacian_var)` (feature 0, already computed).
- Reference frames: sampled frames whose model label is `usable` or `blurry` and that are not
  flagged black by the heuristic.
- Reference value `R`: the median `s` of the reference frames within **±10 s** of the frame
  (the frame itself included), if there are **at least 5**; otherwise the model's label stands.
- The frame is `blurry` if `s < R - ln 4` (Laplacian variance below a quarter of its neighbours'
  median) **or** `s < log1p(5)` (an absolute floor for very soft frames); otherwise `usable`.
- Labels `underexposed`, `overexposed` and `black_frame` come from the model unchanged.

Segments, counts and the report use the final label; each frame record also keeps the model's
own label and the sharpness drop, so both are visible. The check can be switched off
(`relative_blur: false`), which reproduces the model-only behaviour exactly. Still images
(`extract-features`, training) are not affected.

The parameters were chosen on development data that has already been looked at: the CCTV clip,
the cockatoo clip, the three re-test clips and the 120 synthetic temporal clips. On those, frame
accuracy goes from 0.1470 to 0.9887 on real frames (1,422) and stays 1.0000 on synthetic frames
(7,252), measured by a Python prototype on existing reports. Window and drop barely mattered
(5 or 10 s; drops of 3x, 4x and 8x gave the same accuracy); an absolute floor of 10 instead of 5
gave 0.9662. Normalizing sharpness by contrast gave 0.9866 and was not used.

## Final test (clips not used so far)

**Clips** (Intel IoT Dev Kit sample videos, CC BY 4.0, downloaded at run time, never committed or
shown): `store-aisle-detection.mp4`, `person-bicycle-car-detection.mp4`,
`worker-zone-detection.mp4`. Same label check by eye before scoring as in
`docs/PREREGISTRATION_V3_RETEST.md`, recorded in this file before any analysis. Same clip
construction: the first min(duration, 30 s), a clean clip and a defect clip with blurred
0.10-0.20, dark 0.30-0.40, overexposed 0.50-0.60, black 0.70-0.77, frozen 0.85-0.95.

**Acceptance rule**: the C++ implementation is shipped with `relative_blur` on by default if all
of these hold:

1. On the final-test clips (clean and defect, frame level, margin 0.5 s), accuracy with the
   check on >= accuracy with the check off + 0.20.
2. The blurred interval is matched (IoU >= 0.5) in at least 2 of the 3 defect clips with the
   check on.
3. On the 72 synthetic temporal evaluation clips, frame accuracy with the check on >= 0.99, and
   freeze and black interval results are unchanged.
4. The C++ implementation agrees with the Python prototype's decisions on the development clips
   for at least 99% of frames.

If 1, 2 or 3 fails, the check ships switched off by default and the result is reported.

## Label check

Frames at 25%, 50% and 75% of the first 30 s were looked at on 2026-11-20, before any clip
was analyzed:

| clip | source | what the frames show | kept |
|---|---|---|---|
| `store-aisle-detection.mp4` | 720x404, 59.94 fps, 65.4 s | shop aisle of white crockery from above, shoppers walking; in focus, normal exposure | yes |
| `person-bicycle-car-detection.mp4` | 768x432, 12 fps, 53.9 s | empty car park from above, one car passes; in focus, normal exposure, very little texture | yes |
| `worker-zone-detection.mp4` | 1920x1080, 59.94 fps, 75.9 s | warehouse floor with painted zones, a worker in a hi-vis vest walks; in focus, normal exposure | yes |


## Result (run after the label check commit `d5c7d0e`)

| rule | measured | result |
|---|---|---|
| 1. Final clips, frame accuracy on vs off (+0.20 needed) | off 0.4248, on **1.0000** (765 frames) | pass |
| 2. Blurred interval matched in >= 2 of 3 defect clips | 3 of 3 (all 12 defect intervals matched) | pass |
| 3. 72 synthetic evaluation clips: accuracy >= 0.99; freeze and black unchanged | 4,352 of 4,352 frames (1.0000); `models/temporal_metrics.json` overall results identical; the check changed 0 labels | pass |
| 4. C++ agrees with the Python prototype on the development clips | 1,640 of 1,640 frames | pass |

**The relative blur check ships switched on.** Files: `models/real_content_final.{json,md}` (on),
`models/real_content_final_off.{json,md}` (off), with frame tables in the `_video` files.

Not part of the rule, reported because it matters: the freeze detector reported 8 freeze
intervals on the 3 clean final clips (static stretches with no motion, for example the empty car
park) besides finding all 3 planted freezes. See D33.

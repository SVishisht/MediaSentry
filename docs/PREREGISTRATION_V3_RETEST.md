# Pre-registration: v3 video re-test

Committed after the v3 acceptance test in `docs/PREREGISTRATION_V3.md` was run and before any
clip named below was viewed, analyzed or scored.

## Outcome of the first test (reported as run)

| rule | v2 | v3 | result |
|---|---|---|---|
| 1. Fresh photos, standard ranges, macro-F1 (+0.02 needed) | 0.8933 | 0.9664 | pass, but invalid: both scored on v3's usable range (D32) |
| 2. Fresh video, frame accuracy (+0.02 needed) | 0.2059 | 0.2059 | **fail** |
| 3. Synthetic test split macro-F1 >= 0.98 | | 0.9843 | pass |
| 4. H.264 CRF 35 macro-F1 >= 0.95 | | 0.9676 | pass |

Under that rule **v3 is rejected, and v2 remains the shipped model**. Files:
`models/archive/v2/real_content_fresh*.{json,md}` (v2) and `models/real_content_fresh*.{json,md}`
(v3, kept for the record).

Why rule 2 could not tell the models apart: the clean cockatoo clip, labelled `usable` without
anyone looking at it, is an extreme close-up with most of the frame out of focus (median Laplacian
variance 29, against 448 for the CCTV clip). v2, v3 and the rule baseline all call 70 of 70 of its
frames blurry. The test's flaw was the unchecked label, not something either model can fix. This
re-test keeps rule 2 unchanged and fixes the procedure: labels are checked by eye before any
scoring.

## Re-test

**Clips** (Intel IoT Dev Kit sample videos, CC BY 4.0, downloaded at run time from
`https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/<name>`, never committed or
shown): `car-detection.mp4`, `bottle-detection.mp4`, `fruit-and-vegetable-detection.mp4`.

**Label check, before scoring**: for each clip, the frames at 25%, 50% and 75% of the part used are
extracted and looked at. A clip is kept only if a person would call those frames in focus and
normally exposed. The decision for each clip is committed in this file (section "Label check")
before any clip is analyzed.

**Clips built** (same FFmpeg filters as `docs/PREREGISTRATION_REAL_CONTENT.md`): the first
min(duration, 30 s) of each video, re-encoded with libx264 CRF 18 at its own size and frame rate,
as a clean clip (all `usable`) and a defect clip with these stretches, as fractions of the part
used: blurred 0.10-0.20, dark 0.30-0.40, overexposed 0.50-0.60, black 0.70-0.77, frozen 0.85-0.95
(frozen frames count as `usable` for the frame classes).

**Rule** (rule 2 of `docs/PREREGISTRATION_V3.md`, unchanged): frame-level accuracy over all kept
clips (clean and defect), margin 0.5 s, v3 >= v2 + 0.02. If it holds, v3 is shipped, since rules
1, 3 and 4 already passed. If it fails, or if no clip survives the label check, v2 stays the
shipped model and no further re-test is run for v3.

## Label check

Frames at 25%, 50% and 75% of the first 30 s of each clip were looked at on 2026-11-20, before
any clip was analyzed:

| clip | source | what the frames show | kept |
|---|---|---|---|
| `car-detection.mp4` | 768x432, 12.5 fps, 30.2 s | overhead car park, cars driving through; in focus, normal exposure | yes |
| `bottle-detection.mp4` | 640x360, 29.8 fps, 39.9 s | bottles on a table against a wall, a hand moves one; in focus (only the moving bottle shows motion blur), normal exposure | yes |
| `fruit-and-vegetable-detection.mp4` | 960x540, 59.94 fps, 60.6 s | produce passing on a belt in front of a plain wall; in focus, normal exposure, little texture | yes |


## Result (run after the label check commit `bb1ed44`)

| | frames scored | v2 accuracy | v3 accuracy | rule baseline (v2 thresholds) |
|---|---|---|---|---|
| 3 clips, clean + defects | 765 | 0.1242 | 0.1242 | 0.1242 |

**Rule 2 fails (v3 = v2). v3 is rejected and v2 remains the shipped model.** No further re-test
is run for v3. Both models (and the baseline) call all 660 clean frames blurry; dark,
overexposed and black stretches are found (dark: 20 of 30 frames, the other 10 called blurry;
overexposed 30 of 30; black 15 of 15). Files: `models/archive/v2/real_content_retest*` and
`models/archive/v3_rejected/real_content_retest*`.

What this shows: the problem is not where the model's boundary sits but that an absolute
sharpness score does not transfer between real scenes. A plain wall, an asphalt car park and a
detailed CCTV view differ in Laplacian variance by more than blur changes it. Decision D31.

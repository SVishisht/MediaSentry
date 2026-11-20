# MediaSentry on real camera content (video re-test for the v3 decision)

Pre-registered in `docs/PREREGISTRATION_V3.md` (committed before any scoring). Model `lr-b2383c5e2efc-s20261117`, trained on synthetic images only; nothing here was tuned. The pictures are real; the defects are added by code with known parameters, so labels are exact. This is not a test of defects produced by a real camera (that is the phone test in `docs/REPRODUCING.md`).

## Part 2: real video

- `car-detection` (375 frames): a clean clip, and one with FFmpeg-made defects (3-6 s blurred, 9-12 s dark, 15-18 s overexposed, 21-23.1 s black, 25.5-28.5 s frozen).
- `bottle-detection` (895 frames): a clean clip, and one with FFmpeg-made defects (3-6 s blurred, 9-12 s dark, 15-18 s overexposed, 21-23.1 s black, 25.5-28.5 s frozen).
- `fruit-and-vegetable-detection` (1798 frames): a clean clip, and one with FFmpeg-made defects (3-6 s blurred, 9-12 s dark, 15-18 s overexposed, 21-23.1 s black, 25.5-28.5 s frozen).

Full frame-level tables: `models/archive/v2/real_content_retest_video.md`.

|  | accuracy | macro-F1 (5 classes present) |
|---|---|---|
| model | 0.1242 | 0.5764 |
| baseline | 0.1242 | 0.4453 |

|  | pred usable | pred blurry | pred underexposed | pred overexposed | pred black_frame |
|---|---|---|---|---|---|
| true usable | 0 | 660 | 0 | 0 | 0 |
| true blurry | 0 | 30 | 0 | 0 | 0 |
| true underexposed | 0 | 10 | 20 | 0 | 0 |
| true overexposed | 0 | 0 | 0 | 30 | 0 |
| true black_frame | 0 | 0 | 0 | 0 | 15 |

Defect intervals (IoU >= 0.5):

| type | truth | detected | matched | mean boundary error (s) |
|---|---|---|---|---|
| blurred | 3 | 11 | 0 | n/a |
| dark | 3 | 2 | 2 | 0.056 |
| overexposed | 3 | 3 | 3 | 0.073 |
| black | 3 | 3 | 3 | 0.048 |

Freeze detection:

| clip | truth | detected (s) | matched | boundary errors (s) | static_scene_risk |
|---|---|---|---|---|---|
| car-detection_clean | [] | 0.0-4.2, 9.6-14.4, 19.6-25.2 | 0 | - | false |
| car-detection_defects | [[25.5, 28.5]] | 0.0-4.2, 9.0-12.0, 12.2-14.2, 19.6-20.8, 23.2-25.0, 25.6-28.4 | 1 | 0.10, 0.10 | false |
| bottle-detection_clean | [] | 8.0-9.8 | 0 | - | false |
| bottle-detection_defects | [[25.5, 28.5]] | 9.0-11.2, 25.2-28.4 | 1 | 0.29, 0.08 | true |
| fruit-and-vegetable-detection_clean | [] | 0.0-4.6 | 0 | - | false |
| fruit-and-vegetable-detection_defects | [[25.5, 28.5]] | 0.0-2.8, 3.0-4.6, 25.6-28.4 | 1 | 0.11, 0.09 | false |

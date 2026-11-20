# MediaSentry on real camera content (final test for the relative blur check; analyze config {"relative_blur": false})

Pre-registered in `docs/PREREGISTRATION_RELATIVE_BLUR.md` (committed before any scoring). Model `lr-b2383c5e2efc-s20261117`, trained on synthetic images only; nothing here was tuned. The pictures are real; the defects are added by code with known parameters, so labels are exact. This is not a test of defects produced by a real camera (that is the phone test in `docs/REPRODUCING.md`).

## Part 2: real video

- `store-aisle-detection` (1798 frames): a clean clip, and one with FFmpeg-made defects (3-6 s blurred, 9-12 s dark, 15-18 s overexposed, 21-23.1 s black, 25.5-28.5 s frozen).
- `person-bicycle-car-detection` (360 frames): a clean clip, and one with FFmpeg-made defects (3-6 s blurred, 9-12 s dark, 15-18 s overexposed, 21-23.1 s black, 25.5-28.5 s frozen).
- `worker-zone-detection` (1798 frames): a clean clip, and one with FFmpeg-made defects (3-6 s blurred, 9-12 s dark, 15-18 s overexposed, 21-23.1 s black, 25.5-28.5 s frozen).

Full frame-level tables: `models/real_content_final_off_video.md`.

|  | accuracy | macro-F1 (5 classes present) |
|---|---|---|
| model | 0.4248 | 0.7240 |
| baseline | 0.4248 | 0.7240 |

|  | pred usable | pred blurry | pred underexposed | pred overexposed | pred black_frame |
|---|---|---|---|---|---|
| true usable | 220 | 440 | 0 | 0 | 0 |
| true blurry | 0 | 30 | 0 | 0 | 0 |
| true underexposed | 0 | 0 | 30 | 0 | 0 |
| true overexposed | 0 | 0 | 0 | 30 | 0 |
| true black_frame | 0 | 0 | 0 | 0 | 15 |

Defect intervals (IoU >= 0.5):

| type | truth | detected | matched | mean boundary error (s) |
|---|---|---|---|---|
| blurred | 3 | 9 | 1 | 0.099 |
| dark | 3 | 3 | 3 | 0.066 |
| overexposed | 3 | 3 | 3 | 0.071 |
| black | 3 | 3 | 3 | 0.049 |

Freeze detection:

| clip | truth | detected (s) | matched | boundary errors (s) | static_scene_risk |
|---|---|---|---|---|---|
| store-aisle-detection_clean | [] | 0.0-6.0 | 0 | - | false |
| store-aisle-detection_defects | [[25.5, 28.5]] | 0.0-2.8, 3.0-5.8, 25.4-28.4 | 1 | 0.09, 0.09 | false |
| person-bicycle-car-detection_clean | [] | 0.0-1.4, 4.7-13.7, 19.7-29.8 | 0 | - | false |
| person-bicycle-car-detection_defects | [[25.5, 28.5]] | 0.0-1.4, 3.2-6.0, 6.2-8.8, 9.0-12.0, 12.2-13.7, 19.7-20.8, 23.2-28.4, 28.7-29.8 | 1 | 2.25, 0.08 | true |
| worker-zone-detection_clean | [] | 1.0-2.0, 9.4-11.6, 16.8-18.4, 18.8-25.4 | 0 | - | false |
| worker-zone-detection_defects | [[25.5, 28.5]] | 1.0-2.0, 9.0-11.8, 16.8-17.8, 18.8-20.6, 23.2-28.4 | 1 | 2.29, 0.09 | false |

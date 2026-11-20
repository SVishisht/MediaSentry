# MediaSentry on real CCTV video with known defects

2 labelled clips; 555 sampled frames scored (frames within 0.5 s of a labelled boundary skipped). Model `lr-b2383c5e2efc-s20261117`, trained on synthetic data only; nothing was tuned on these clips.

Real camera content (OpenCV's vtest.avi, a fixed CCTV view of people walking) with defects added by FFmpeg filters at known times, as pre-registered in docs/PREREGISTRATION_REAL_CONTENT.md. The defects are made by code; the content is real.

|  | accuracy | macro-F1 (5 classes present) |
|---|---|---|
| logistic regression | 0.1676 | 0.6221 |
| rule-based baseline | 1.0000 | 1.0000 |

## Model

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| usable | 1.0000 | 0.0065 | 0.0128 | 465 |
| blurry | 0.0513 | 1.0000 | 0.0977 | 25 |
| underexposed | 1.0000 | 1.0000 | 1.0000 | 25 |
| overexposed | 1.0000 | 1.0000 | 1.0000 | 25 |
| black_frame | 1.0000 | 1.0000 | 1.0000 | 15 |

|  | pred usable | pred blurry | pred underexposed | pred overexposed | pred black_frame |
|---|---|---|---|---|---|
| true usable | 3 | 462 | 0 | 0 | 0 |
| true blurry | 0 | 25 | 0 | 0 | 0 |
| true underexposed | 0 | 0 | 25 | 0 | 0 |
| true overexposed | 0 | 0 | 0 | 25 | 0 |
| true black_frame | 0 | 0 | 0 | 0 | 15 |

## Baseline

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| usable | 1.0000 | 1.0000 | 1.0000 | 465 |
| blurry | 1.0000 | 1.0000 | 1.0000 | 25 |
| underexposed | 1.0000 | 1.0000 | 1.0000 | 25 |
| overexposed | 1.0000 | 1.0000 | 1.0000 | 25 |
| black_frame | 1.0000 | 1.0000 | 1.0000 | 15 |

|  | pred usable | pred blurry | pred underexposed | pred overexposed | pred black_frame |
|---|---|---|---|---|---|
| true usable | 465 | 0 | 0 | 0 | 0 |
| true blurry | 0 | 25 | 0 | 0 | 0 |
| true underexposed | 0 | 0 | 25 | 0 | 0 |
| true overexposed | 0 | 0 | 0 | 25 | 0 |
| true black_frame | 0 | 0 | 0 | 0 | 15 |

## Intervals (IoU >= 0.5)

| type | truth | detected | matched | precision | recall | mean boundary error (s) |
|---|---|---|---|---|---|---|
| blurred | 1 | 4 | 0 | 0.000 | 0.000 | n/a |
| dark | 1 | 1 | 1 | 1.000 | 1.000 | 0.000 |
| overexposed | 1 | 1 | 1 | 1.000 | 1.000 | 0.000 |
| black | 1 | 1 | 1 | 1.000 | 1.000 | 0.000 |

## Clips

| file | codec | size | rotation | frames scored |
|---|---|---|---|---|
| vtest_clean.mp4 | h264 | 768x576 | 0 | 295 |
| vtest_defects.mp4 | h264 | 768x576 | 0 | 260 |

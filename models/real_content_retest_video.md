# MediaSentry on real video (car-detection+bottle-detection+fruit-and-vegetable-detection) with known defects

6 labelled clips; 765 sampled frames scored (frames within 0.5 s of a labelled boundary skipped). Model `lr-b2383c5e2efc-s20261117`, trained on synthetic data only; nothing was tuned on these clips.

Real camera content (car-detection+bottle-detection+fruit-and-vegetable-detection) with defects added by FFmpeg filters at known times, as pre-registered in docs/PREREGISTRATION_REAL_CONTENT.md / docs/PREREGISTRATION_V3.md. The defects are made by code; the content is real.

|  | accuracy | macro-F1 (5 classes present) |
|---|---|---|
| logistic regression | 0.9869 | 0.9314 |
| rule-based baseline | 0.1242 | 0.4453 |

## Model

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| usable | 1.0000 | 1.0000 | 1.0000 | 660 |
| blurry | 0.7500 | 1.0000 | 0.8571 | 30 |
| underexposed | 1.0000 | 0.6667 | 0.8000 | 30 |
| overexposed | 1.0000 | 1.0000 | 1.0000 | 30 |
| black_frame | 1.0000 | 1.0000 | 1.0000 | 15 |

|  | pred usable | pred blurry | pred underexposed | pred overexposed | pred black_frame |
|---|---|---|---|---|---|
| true usable | 660 | 0 | 0 | 0 | 0 |
| true blurry | 0 | 30 | 0 | 0 | 0 |
| true underexposed | 0 | 10 | 20 | 0 | 0 |
| true overexposed | 0 | 0 | 0 | 30 | 0 |
| true black_frame | 0 | 0 | 0 | 0 | 15 |

## Baseline

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| usable | 0.0000 | 0.0000 | 0.0000 | 660 |
| blurry | 0.0439 | 0.6667 | 0.0823 | 30 |
| underexposed | 0.8824 | 1.0000 | 0.9375 | 30 |
| overexposed | 0.1154 | 1.0000 | 0.2069 | 30 |
| black_frame | 1.0000 | 1.0000 | 1.0000 | 15 |

|  | pred usable | pred blurry | pred underexposed | pred overexposed | pred black_frame |
|---|---|---|---|---|---|
| true usable | 0 | 436 | 4 | 220 | 0 |
| true blurry | 0 | 20 | 0 | 10 | 0 |
| true underexposed | 0 | 0 | 30 | 0 | 0 |
| true overexposed | 0 | 0 | 0 | 30 | 0 |
| true black_frame | 0 | 0 | 0 | 0 | 15 |

## Intervals (IoU >= 0.5)

| type | truth | detected | matched | precision | recall | mean boundary error (s) |
|---|---|---|---|---|---|---|
| blurred | 3 | 4 | 3 | 0.750 | 1.000 | 0.070 |
| dark | 3 | 2 | 2 | 1.000 | 0.667 | 0.056 |
| overexposed | 3 | 3 | 3 | 1.000 | 1.000 | 0.073 |
| black | 3 | 3 | 3 | 1.000 | 1.000 | 0.048 |

## Clips

| file | codec | size | rotation | frames scored |
|---|---|---|---|---|
| car-detection_clean.mp4 | h264 | 768x432 | 0 | 145 |
| car-detection_defects.mp4 | h264 | 768x432 | 0 | 110 |
| bottle-detection_clean.mp4 | h264 | 640x360 | 0 | 145 |
| bottle-detection_defects.mp4 | h264 | 640x360 | 0 | 110 |
| fruit-and-vegetable-detection_clean.mp4 | h264 | 960x540 | 0 | 145 |
| fruit-and-vegetable-detection_defects.mp4 | h264 | 960x540 | 0 | 110 |

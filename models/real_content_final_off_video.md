# MediaSentry on real video (store-aisle-detection+person-bicycle-car-detection+worker-zone-detection) with known defects

6 labelled clips; 765 sampled frames scored (frames within 0.5 s of a labelled boundary skipped). Model `lr-b2383c5e2efc-s20261117`, trained on synthetic data only; nothing was tuned on these clips.

Real camera content (store-aisle-detection+person-bicycle-car-detection+worker-zone-detection) with defects added by FFmpeg filters at known times, as pre-registered in docs/PREREGISTRATION_REAL_CONTENT.md / docs/PREREGISTRATION_V3.md. The defects are made by code; the content is real.

|  | accuracy | macro-F1 (5 classes present) |
|---|---|---|
| logistic regression | 0.4248 | 0.7240 |
| rule-based baseline | 0.4248 | 0.7240 |

## Model

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| usable | 1.0000 | 0.3333 | 0.5000 | 660 |
| blurry | 0.0638 | 1.0000 | 0.1200 | 30 |
| underexposed | 1.0000 | 1.0000 | 1.0000 | 30 |
| overexposed | 1.0000 | 1.0000 | 1.0000 | 30 |
| black_frame | 1.0000 | 1.0000 | 1.0000 | 15 |

|  | pred usable | pred blurry | pred underexposed | pred overexposed | pred black_frame |
|---|---|---|---|---|---|
| true usable | 220 | 440 | 0 | 0 | 0 |
| true blurry | 0 | 30 | 0 | 0 | 0 |
| true underexposed | 0 | 0 | 30 | 0 | 0 |
| true overexposed | 0 | 0 | 0 | 30 | 0 |
| true black_frame | 0 | 0 | 0 | 0 | 15 |

## Baseline

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| usable | 1.0000 | 0.3333 | 0.5000 | 660 |
| blurry | 0.0638 | 1.0000 | 0.1200 | 30 |
| underexposed | 1.0000 | 1.0000 | 1.0000 | 30 |
| overexposed | 1.0000 | 1.0000 | 1.0000 | 30 |
| black_frame | 1.0000 | 1.0000 | 1.0000 | 15 |

|  | pred usable | pred blurry | pred underexposed | pred overexposed | pred black_frame |
|---|---|---|---|---|---|
| true usable | 220 | 440 | 0 | 0 | 0 |
| true blurry | 0 | 30 | 0 | 0 | 0 |
| true underexposed | 0 | 0 | 30 | 0 | 0 |
| true overexposed | 0 | 0 | 0 | 30 | 0 |
| true black_frame | 0 | 0 | 0 | 0 | 15 |

## Intervals (IoU >= 0.5)

| type | truth | detected | matched | precision | recall | mean boundary error (s) |
|---|---|---|---|---|---|---|
| blurred | 3 | 9 | 1 | 0.111 | 0.333 | 0.099 |
| dark | 3 | 3 | 3 | 1.000 | 1.000 | 0.066 |
| overexposed | 3 | 3 | 3 | 1.000 | 1.000 | 0.071 |
| black | 3 | 3 | 3 | 1.000 | 1.000 | 0.049 |

## Clips

| file | codec | size | rotation | frames scored |
|---|---|---|---|---|
| store-aisle-detection_clean.mp4 | h264 | 720x404 | 0 | 145 |
| store-aisle-detection_defects.mp4 | h264 | 720x404 | 0 | 110 |
| person-bicycle-car-detection_clean.mp4 | h264 | 768x432 | 0 | 145 |
| person-bicycle-car-detection_defects.mp4 | h264 | 768x432 | 0 | 110 |
| worker-zone-detection_clean.mp4 | h264 | 1920x1080 | 0 | 145 |
| worker-zone-detection_defects.mp4 | h264 | 1920x1080 | 0 | 110 |

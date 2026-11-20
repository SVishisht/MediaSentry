# MediaSentry on real video (cockatoo) with known defects

2 labelled clips; 102 sampled frames scored (frames within 0.5 s of a labelled boundary skipped). Model `lr-361c3835bbda-s20261117`, trained on synthetic data only; nothing was tuned on these clips.

Real camera content (cockatoo) with defects added by FFmpeg filters at known times, as pre-registered in docs/PREREGISTRATION_REAL_CONTENT.md / docs/PREREGISTRATION_V3.md. The defects are made by code; the content is real.

|  | accuracy | macro-F1 (5 classes present) |
|---|---|---|
| logistic regression | 0.2059 | 0.6258 |
| rule-based baseline | 0.2255 | 0.6360 |

## Model

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| usable | 0.0000 | 0.0000 | 0.0000 | 81 |
| blurry | 0.0690 | 1.0000 | 0.1290 | 6 |
| underexposed | 1.0000 | 1.0000 | 1.0000 | 6 |
| overexposed | 1.0000 | 1.0000 | 1.0000 | 6 |
| black_frame | 1.0000 | 1.0000 | 1.0000 | 3 |

|  | pred usable | pred blurry | pred underexposed | pred overexposed | pred black_frame |
|---|---|---|---|---|---|
| true usable | 0 | 81 | 0 | 0 | 0 |
| true blurry | 0 | 6 | 0 | 0 | 0 |
| true underexposed | 0 | 0 | 6 | 0 | 0 |
| true overexposed | 0 | 0 | 0 | 6 | 0 |
| true black_frame | 0 | 0 | 0 | 0 | 3 |

## Baseline

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| usable | 1.0000 | 0.0247 | 0.0482 | 81 |
| blurry | 0.0706 | 1.0000 | 0.1319 | 6 |
| underexposed | 1.0000 | 1.0000 | 1.0000 | 6 |
| overexposed | 1.0000 | 1.0000 | 1.0000 | 6 |
| black_frame | 1.0000 | 1.0000 | 1.0000 | 3 |

|  | pred usable | pred blurry | pred underexposed | pred overexposed | pred black_frame |
|---|---|---|---|---|---|
| true usable | 2 | 79 | 0 | 0 | 0 |
| true blurry | 0 | 6 | 0 | 0 | 0 |
| true underexposed | 0 | 0 | 6 | 0 | 0 |
| true overexposed | 0 | 0 | 0 | 6 | 0 |
| true black_frame | 0 | 0 | 0 | 0 | 3 |

## Intervals (IoU >= 0.5)

| type | truth | detected | matched | precision | recall | mean boundary error (s) |
|---|---|---|---|---|---|---|
| blurred | 1 | 4 | 0 | 0.000 | 0.000 | n/a |
| dark | 1 | 1 | 1 | 1.000 | 1.000 | 0.300 |
| overexposed | 1 | 1 | 1 | 1.000 | 1.000 | 0.300 |
| black | 1 | 1 | 1 | 1.000 | 1.000 | 0.050 |

## Clips

| file | codec | size | rotation | frames scored |
|---|---|---|---|---|
| cockatoo_clean.mp4 | h264 | 1280x720 | 0 | 65 |
| cockatoo_defects.mp4 | h264 | 1280x720 | 0 | 37 |

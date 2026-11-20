# MediaSentry on real camera content (seen set, used to find the v2 problem)

Pre-registered in `docs/PREREGISTRATION_REAL_CONTENT.md` (committed before any scoring). Model `lr-b2383c5e2efc-s20261117`, trained on synthetic images only; nothing here was tuned. The pictures are real; the defects are added by code with known parameters, so labels are exact. This is not a test of defects produced by a real camera (that is the phone test in `docs/REPRODUCING.md`).

## Part 1: real photographs

Sources (prepared to a 640 px longer side; `native` is the original longer side, so values below 640 were enlarged):

| image | native px | clean edge_density | clean luma_mean | used |
|---|---|---|---|---|
| brick | 512 | 0.0615 | 0.437 | yes |
| camera | 512 | 0.1156 | 0.506 | yes |
| chelsea | 451 | 0.1027 | 0.469 | yes |
| coffee | 600 | 0.1283 | 0.406 | yes |
| coins | 384 | 0.1104 | 0.380 | yes |
| grass | 512 | 0.3229 | 0.464 | yes |
| gravel | 512 | 0.2728 | 0.496 | yes |
| rocket | 640 | 0.0698 | 0.239 | no: luma_mean 0.239 outside [0.3, 0.7] |
| text | 448 | 0.0643 | 0.507 | yes |
| vtest_f100 | 768 | 0.0742 | 0.481 | yes |
| vtest_f400 | 768 | 0.0744 | 0.470 | yes |
| vtest_f700 | 768 | 0.0753 | 0.467 | yes |

### Standard ranges (220 images)

| subset | model macro-F1 | baseline macro-F1 | model accuracy | baseline accuracy |
|---|---|---|---|---|
| all | 0.8785 | 0.9094 | 0.8864 | 0.9136 |
| texture photos (brick, grass, gravel) | 0.9314 | 0.9314 | 0.9333 | 0.9333 |
| other photos and video frames | 0.8565 | 0.9008 | 0.8688 | 0.9062 |

Model:

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| usable | 1.0000 | 0.4545 | 0.6250 | 44 |
| blurry | 0.6377 | 1.0000 | 0.7788 | 44 |
| underexposed | 1.0000 | 1.0000 | 1.0000 | 44 |
| overexposed | 1.0000 | 0.9773 | 0.9885 | 44 |
| black_frame | 1.0000 | 1.0000 | 1.0000 | 44 |

|  | pred usable | pred blurry | pred underexposed | pred overexposed | pred black_frame |
|---|---|---|---|---|---|
| true usable | 20 | 24 | 0 | 0 | 0 |
| true blurry | 0 | 44 | 0 | 0 | 0 |
| true underexposed | 0 | 0 | 44 | 0 | 0 |
| true overexposed | 0 | 1 | 0 | 43 | 0 |
| true black_frame | 0 | 0 | 0 | 0 | 44 |

Usable images per source (4 each):

| image | model usable recall | baseline usable recall | model calls them |
|---|---|---|---|
| brick | 0.00 | 0.00 | blurry |
| camera | 0.00 | 0.25 | blurry |
| chelsea | 0.00 | 0.00 | blurry |
| coffee | 1.00 | 1.00 | - |
| coins | 0.00 | 0.00 | blurry |
| grass | 1.00 | 1.00 | - |
| gravel | 1.00 | 1.00 | - |
| text | 0.00 | 0.00 | blurry |
| vtest_f100 | 0.75 | 1.00 | blurry |
| vtest_f400 | 0.75 | 1.00 | blurry |
| vtest_f700 | 0.50 | 1.00 | blurry |

### Hard ranges (220 images)

| subset | model macro-F1 | baseline macro-F1 | model accuracy | baseline accuracy |
|---|---|---|---|---|
| all | 0.6854 | 0.6771 | 0.6909 | 0.6818 |
| texture photos (brick, grass, gravel) | 0.8191 | 0.7524 | 0.8167 | 0.7500 |
| other photos and video frames | 0.6278 | 0.6458 | 0.6438 | 0.6562 |

Model:

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| usable | 0.3750 | 0.2045 | 0.2647 | 44 |
| blurry | 0.4536 | 1.0000 | 0.6241 | 44 |
| underexposed | 1.0000 | 0.6136 | 0.7606 | 44 |
| overexposed | 1.0000 | 0.6364 | 0.7778 | 44 |
| black_frame | 1.0000 | 1.0000 | 1.0000 | 44 |

|  | pred usable | pred blurry | pred underexposed | pred overexposed | pred black_frame |
|---|---|---|---|---|---|
| true usable | 9 | 35 | 0 | 0 | 0 |
| true blurry | 0 | 44 | 0 | 0 | 0 |
| true underexposed | 8 | 9 | 27 | 0 | 0 |
| true overexposed | 7 | 9 | 0 | 28 | 0 |
| true black_frame | 0 | 0 | 0 | 0 | 44 |

Usable images per source (4 each):

| image | model usable recall | baseline usable recall | model calls them |
|---|---|---|---|
| brick | 0.00 | 0.00 | blurry |
| camera | 0.00 | 0.00 | blurry |
| chelsea | 0.00 | 0.00 | blurry |
| coffee | 0.50 | 0.25 | blurry |
| coins | 0.00 | 0.00 | blurry |
| grass | 1.00 | 1.00 | - |
| gravel | 0.75 | 0.50 | blurry |
| text | 0.00 | 0.00 | blurry |
| vtest_f100 | 0.00 | 0.25 | blurry |
| vtest_f400 | 0.00 | 0.00 | blurry |
| vtest_f700 | 0.00 | 0.25 | blurry |

## Part 2: real video (vtest)

Two clips from `vtest` (600 frames): clean, and with FFmpeg-made defects (8-14 s blurred, 20-26 s dark, 32-38 s overexposed, 44-48 s black, 52-56 s frozen). Full frame-level tables: `models/archive/v2/real_content_video.md`.

|  | accuracy | macro-F1 (5 classes present) |
|---|---|---|
| model | 0.1676 | 0.6221 |
| baseline | 1.0000 | 1.0000 |

|  | pred usable | pred blurry | pred underexposed | pred overexposed | pred black_frame |
|---|---|---|---|---|---|
| true usable | 3 | 462 | 0 | 0 | 0 |
| true blurry | 0 | 25 | 0 | 0 | 0 |
| true underexposed | 0 | 0 | 25 | 0 | 0 |
| true overexposed | 0 | 0 | 0 | 25 | 0 |
| true black_frame | 0 | 0 | 0 | 0 | 15 |

Defect intervals (IoU >= 0.5):

| type | truth | detected | matched | mean boundary error (s) |
|---|---|---|---|---|
| blurred | 1 | 4 | 0 | n/a |
| dark | 1 | 1 | 1 | 0.000 |
| overexposed | 1 | 1 | 1 | 0.000 |
| black | 1 | 1 | 1 | 0.000 |

Freeze detection:

| clip | truth | detected (s) | matched | boundary errors (s) | static_scene_risk |
|---|---|---|---|---|---|
| vtest_clean | [] | 40.4-42.2 | 0 | - | false |
| vtest_defects | [[52.0, 56.0]] | 20.4-21.6, 40.4-42.2, 52.0-55.8 | 1 | 0.00, 0.20 | false |

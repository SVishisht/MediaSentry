# MediaSentry on real camera content (fresh set, first opened for the v3 decision)

Pre-registered in `docs/PREREGISTRATION_V3.md` (committed before any scoring). Model `lr-361c3835bbda-s20261117`, trained on synthetic images only; nothing here was tuned. The pictures are real; the defects are added by code with known parameters, so labels are exact. This is not a test of defects produced by a real camera (that is the phone test in `docs/REPRODUCING.md`).

## Part 1: real photographs

Sources (prepared to a 640 px longer side; `native` is the original longer side, so values below 640 were enlarged):

| image | native px | clean edge_density | clean luma_mean | used |
|---|---|---|---|---|
| china | 640 | 0.1798 | 0.568 | yes |
| flower | 640 | 0.0460 | 0.259 | no: luma_mean 0.259 outside [0.3, 0.7] |
| face | 1024 | 0.2332 | 0.446 | yes |
| ascent | 512 | 0.1001 | 0.343 | yes |

### Standard ranges (60 images)

| subset | model macro-F1 | baseline macro-F1 | model accuracy | baseline accuracy |
|---|---|---|---|---|
| all | 0.9664 | 0.9667 | 0.9667 | 0.9667 |
| other photos and video frames | 0.9664 | 0.9667 | 0.9667 | 0.9667 |

Model:

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| usable | 1.0000 | 0.8333 | 0.9091 | 12 |
| blurry | 0.8571 | 1.0000 | 0.9231 | 12 |
| underexposed | 1.0000 | 1.0000 | 1.0000 | 12 |
| overexposed | 1.0000 | 1.0000 | 1.0000 | 12 |
| black_frame | 1.0000 | 1.0000 | 1.0000 | 12 |

|  | pred usable | pred blurry | pred underexposed | pred overexposed | pred black_frame |
|---|---|---|---|---|---|
| true usable | 10 | 2 | 0 | 0 | 0 |
| true blurry | 0 | 12 | 0 | 0 | 0 |
| true underexposed | 0 | 0 | 12 | 0 | 0 |
| true overexposed | 0 | 0 | 0 | 12 | 0 |
| true black_frame | 0 | 0 | 0 | 0 | 12 |

Usable images per source (4 each):

| image | model usable recall | baseline usable recall | model calls them |
|---|---|---|---|
| china | 1.00 | 1.00 | - |
| face | 0.50 | 0.75 | blurry |
| ascent | 1.00 | 1.00 | - |

### Hard ranges (60 images)

| subset | model macro-F1 | baseline macro-F1 | model accuracy | baseline accuracy |
|---|---|---|---|---|
| all | 0.7296 | 0.7481 | 0.7167 | 0.7333 |
| other photos and video frames | 0.7296 | 0.7481 | 0.7167 | 0.7333 |

Model:

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| usable | 0.4000 | 0.8333 | 0.5405 | 12 |
| blurry | 0.8182 | 0.7500 | 0.7826 | 12 |
| underexposed | 1.0000 | 0.5833 | 0.7368 | 12 |
| overexposed | 1.0000 | 0.4167 | 0.5882 | 12 |
| black_frame | 1.0000 | 1.0000 | 1.0000 | 12 |

|  | pred usable | pred blurry | pred underexposed | pred overexposed | pred black_frame |
|---|---|---|---|---|---|
| true usable | 10 | 2 | 0 | 0 | 0 |
| true blurry | 3 | 9 | 0 | 0 | 0 |
| true underexposed | 5 | 0 | 7 | 0 | 0 |
| true overexposed | 7 | 0 | 0 | 5 | 0 |
| true black_frame | 0 | 0 | 0 | 0 | 12 |

Usable images per source (4 each):

| image | model usable recall | baseline usable recall | model calls them |
|---|---|---|---|
| china | 0.50 | 1.00 | blurry |
| face | 1.00 | 1.00 | - |
| ascent | 1.00 | 1.00 | - |

## Part 2: real video (cockatoo)

Two clips from `cockatoo` (280 frames): clean, and with FFmpeg-made defects (1.5-3.5 s blurred, 4.5-6.5 s dark, 7.5-9.5 s overexposed, 10.5-12 s black, 12.5-14 s frozen). Full frame-level tables: `models/real_content_fresh_video.md`.

|  | accuracy | macro-F1 (5 classes present) |
|---|---|---|
| model | 0.2059 | 0.6258 |
| baseline | 0.2255 | 0.6360 |

|  | pred usable | pred blurry | pred underexposed | pred overexposed | pred black_frame |
|---|---|---|---|---|---|
| true usable | 0 | 81 | 0 | 0 | 0 |
| true blurry | 0 | 6 | 0 | 0 | 0 |
| true underexposed | 0 | 0 | 6 | 0 | 0 |
| true overexposed | 0 | 0 | 0 | 6 | 0 |
| true black_frame | 0 | 0 | 0 | 0 | 3 |

Defect intervals (IoU >= 0.5):

| type | truth | detected | matched | mean boundary error (s) |
|---|---|---|---|---|
| blurred | 1 | 4 | 0 | n/a |
| dark | 1 | 1 | 1 | 0.300 |
| overexposed | 1 | 1 | 1 | 0.300 |
| black | 1 | 1 | 1 | 0.050 |

Freeze detection:

| clip | truth | detected (s) | matched | boundary errors (s) | static_scene_risk |
|---|---|---|---|---|---|
| cockatoo_clean | [] | none | 0 | - | false |
| cockatoo_defects | [[12.5, 14.0]] | 12.6-13.8 | 1 | 0.10, 0.20 | false |

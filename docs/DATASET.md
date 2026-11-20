# MediaSentry training dataset

> **The dataset is synthetic.** Every image is rendered procedurally and degraded by known
> transformations. Nothing is downloaded and no real camera footage is used. Results on this
> data do not predict performance on real footage.

Generator: `python/mediasentry_ml/generate_dataset.py` (generator version `dataset/2`).
Command used for the committed model (`scripts/train.sh`):

```bash
python -m mediasentry_ml.generate_dataset --out data/dataset --scenes 270 --seed 20261117
mediasentry extract-features --manifest data/dataset/manifest.csv --output data/features.csv
# pre-registered hard set (test scenes only are scored; see below)
python -m mediasentry_ml.generate_dataset --out data/dataset_hard --scenes 270 --seed 20261117 --hard
mediasentry extract-features --manifest data/dataset_hard/manifest.csv --output data/features_hard.csv
```

## Size and balance

| item | value (from `models/metrics.json`) |
|---|---|
| Source scenes | 270 (30 per family, 9 families), 0 dropped by the validity check |
| Images | 5400 = 270 scenes x 5 classes x 4 variants, 640x360 |
| Per class | 1080 (`usable`, `blurry`, `underexposed`, `overexposed`, `black_frame`) |
| Train split | 216 scenes, 4320 images, 864 per class |
| Test split | 54 scenes, 1080 images, 216 per class |
| Feature table hash | sha256 `b2383c5e2efc...` (`dataset.features_sha256`; the model version embeds its first 12 hex digits) |

Each image has exactly one label. Compound defects (for example blurry and dark at once) are out
of scope for V1.

## Scene families

Scenes are rendered at the analysis resolution (640x360) so that scale-dependent features
(Laplacian variance, Tenengrad) mean the same thing in training and in video analysis.

| family | content |
|---|---|
| `gradient` | smooth two-colour gradient plus 90-160 fine details (1-px lines, dots, small text) so that blur is visible |
| `geometric` | checkerboards, stripes, rings or polygons over a gradient |
| `text` | lines of text (dark-on-light or light-on-dark) at several sizes, plus boxes |
| `texture` | band-limited multi-octave noise with a fine octave of 2-4 px |
| `shapes` | 40-89 overlapping filled and outlined rectangles, circles and ellipses, plus fine details and light noise |
| `natural` | landscape-like layers: sky gradient with clouds, mountain ridges, textured ground, trees, fences and wires |
| `urban` (v2) | building facades with window grids, signs and a sky band |
| `indoor` (v2) | two walls and a floor with soft light falloff, furniture blocks and framed pictures |
| `foliage` (v2) | dense organic strokes and leaf-like ellipses over a green-brown base |

Every clean scene is then normalized: if its luma standard deviation is below 0.12 it is
stretched to 0.12, and its mean luma is scaled to a seeded target in [0.42, 0.56].

## Classes and severity ranges

Labels come from the generation parameters, never from feature values. Each defect class has
4 variants per scene; variant `v` draws its severity `s` from the `v`-th quarter of [0, 1]
(stratified), and `s` is interpolated linearly into the ranges below.

| class | transformation | parameter range |
|---|---|---|
| `usable` | brightness jitter, gamma jitter, optional residual blur | gain [0.90, 1.10]; gamma [0.92, 1.08]; Gaussian sigma [0, 0.45] px (no blur below 0.15) |
| `blurry` | Gaussian, box or motion blur (chosen at random), plus gain jitter [0.90, 1.10] | Gaussian sigma [2.0, 8.0] px; box size [7, 25] px (odd); motion length [11, 37] px (odd, random angle) |
| `underexposed` | gamma [1.0, 2.0], then gain to a target mean luma | target mean luma [0.06, 0.20] |
| `overexposed` | gain plus offset with clipping | gain [2.2, 5.0]; offset [0.05, 0.30] |
| `black_frame` | variant 0 pure black; others: residual scene x gain plus offset | gain [0, 0.02]; offset [0, 4/255]; noise sigma [0, 1.2/255] |

### Severity gaps (asserted by `test_severity_ranges_leave_gaps_between_classes`)

- **usable vs blurry**: the largest residual blur (sigma 0.45) is at most a quarter of the
  mildest labeled Gaussian blur (sigma 2.0).
- **usable vs underexposed**: the darkest possible usable image has mean luma about
  0.42^1.08 x 0.90 = 0.35, more than 0.1 above the brightest underexposed target (0.20).
- **usable vs overexposed**: the mildest overexposure gain (2.2) is at least 1.9x the largest
  usable gain (1.10).
- **underexposed vs black_frame**: the brightest possible black-frame pixel value
  (0.02 + 4/255 + 3 x 1.2/255, about 0.050) is below the darkest underexposed *mean* (0.06)
  by more than 0.01.

## Hard set (`--hard`, pre-registered in `docs/PREREGISTRATION_V2.md`)

The normal ranges leave wide gaps between classes, so both the model and the rule baseline
score about 0.99. The hard set narrows those gaps. Its ranges were committed (`6000f9c`) before
any hard-set image was generated or scored. It uses the same scenes as the normal set (same
seed) with a separate random stream for the degradations, and only the 54 *test* scenes are
scored, so no training scene is ever evaluated.

| class | hard-set range |
|---|---|
| `usable` | gain [0.85, 0.90) or (1.10, 1.15]; gamma [0.88, 0.92) or (1.08, 1.12]; Gaussian sigma [0.45, 0.60] |
| `blurry` | Gaussian sigma [1, 2); box {3, 5}; motion length [5, 9] |
| `underexposed` | target mean luma (0.20, 0.28] |
| `overexposed` | gain [1.6, 2.2), offset [0, 0.05) |
| `black_frame` | gain [0.02, 0.035], offset [4/255, 6/255] |

These ranges sit between the normal ranges, so the severity-gap guarantees below do not hold
for the hard set. That is the point: it measures behaviour near the class boundaries.

## Nuisance augmentations (all classes)

- Gaussian sensor noise: sigma [0, 2.5/255] (black frames: [0, 1.2/255]).
- JPEG compression with probability 0.8, quality [70, 96].

These are applied to every class, so the classifier cannot learn "JPEG artifacts = usable" or
similar generation shortcuts.

## Scene validity check

After C++ feature extraction, the `usable` images of every scene are checked
(`python/mediasentry_ml/common.py`):

- `edge_density` >= 0.02 (enough fine detail for blur to be visible), and
- `luma_mean` in [0.30, 0.70] (mid-range exposure).

A scene failing either bound is dropped with all of its images. For the committed model, 0 of
270 scenes were dropped. `test_scene_validity_check_flags_bad_scenes` checks that a flat, dark
scene would be flagged.

## Records and reproducibility

`data/dataset/manifest.csv` has one row per image: `image_path`, `scene_id`, `family`, `label`,
`severity`, `defect_kind`, `seed`, `generator_version`. `dataset_info.json` records the seed,
counts and a SHA-256 over all pixel data. All randomness comes from
`numpy.random.default_rng([seed, scene_index, ...])`, so the same seed gives byte-identical
images (`test_same_seed_gives_identical_manifest_and_image_hashes`). The generated data is
gitignored; `scripts/train.sh` recreates it.

## Features come from C++ only

Python never computes features. `mediasentry extract-features` loads each image with
`cv::imread`, applies the same scaling as the video path and the same `FeatureExtractor`, keeps
the manifest columns and appends the 10 `features/v2` columns. This is the single source of
truth that prevents train/inference skew.

## Grouped split (no leakage)

- Unit of splitting: the source scene. All 20 images derived from a scene are in the same split.
- Per scene family, a seeded shuffle (seed 20261117) sends round(20%) of the scenes to test:
  6 test scenes per family, 54 in total.
- `test_split_has_no_scene_leakage_and_covers_all_classes` asserts that train and test scenes
  are disjoint and that every class appears in both splits;
  `test_prepare_split_rejects_leakage_by_construction` checks the same on the split function.
- Hyperparameters (the regularization `C`) are chosen with `StratifiedGroupKFold(n_splits=5)`
  grouped by `scene_id` on the training split only.
- Leave-one-scene-family-out evaluation retrains on eight families and tests on the ninth.

## Limitations

- Synthetic scenes are simpler than real footage: no camera noise model beyond Gaussian noise,
  no lens effects, no real motion, no mixed lighting.
- Defects are global and uniform over the frame; partial defects (a dark corner, a blurred
  subject on a sharp background) are not represented.
- One label per image; compound defects are not modelled.
- Exposure thresholds and severity gaps make the classes cleanly separable by design, which is
  why both the model and the rule-based baseline score about 0.99 on the held-out split. The
  hard set above exists to measure behaviour where the classes are close.

# MediaSentry training dataset

> **The dataset is synthetic.** Every image is rendered procedurally and degraded by known
> transformations. Nothing is downloaded and no real camera footage is used. Results on this
> data do not predict performance on real footage.

Generator: `python/mediasentry_ml/generate_dataset.py` (generator version `dataset/1`).
Command used for the committed model (`scripts/train.sh`):

```bash
python -m mediasentry_ml.generate_dataset --out data/dataset --scenes 180 --seed 20261117
mediasentry extract-features --manifest data/dataset/manifest.csv --output data/features.csv
```

## Size and balance

| item | value (from `models/metrics.json`) |
|---|---|
| Source scenes | 180 (30 per family), 0 dropped by the validity check |
| Images | 3600 = 180 scenes x 5 classes x 4 variants, 640x360 |
| Per class | 720 (`usable`, `blurry`, `underexposed`, `overexposed`, `black_frame`) |
| Train split | 144 scenes, 2880 images, 576 per class |
| Test split | 36 scenes, 720 images, 144 per class |
| Feature table hash | sha256 `91c74dd3...` (`dataset.features_sha256`; the model version embeds its first 12 hex digits) |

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
180 scenes were dropped. `test_scene_validity_check_flags_bad_scenes` checks that a flat, dark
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
the manifest columns and appends the 10 `features/v1` columns. This is the single source of
truth that prevents train/inference skew.

## Grouped split (no leakage)

- Unit of splitting: the source scene. All 20 images derived from a scene are in the same split.
- Per scene family, a seeded shuffle (seed 20261117) sends round(20%) of the scenes to test:
  6 test scenes per family, 36 in total.
- `test_split_has_no_scene_leakage_and_covers_all_classes` asserts that train and test scenes
  are disjoint and that every class appears in both splits;
  `test_prepare_split_rejects_leakage_by_construction` checks the same on the split function.
- Hyperparameters (the regularization `C`) are chosen with `StratifiedGroupKFold(n_splits=5)`
  grouped by `scene_id` on the training split only.
- Leave-one-scene-family-out evaluation retrains on five families and tests on the sixth.

## Limitations

- Synthetic scenes are simpler than real footage: no camera noise model beyond Gaussian noise,
  no lens effects, no real motion, no mixed lighting.
- Defects are global and uniform over the frame; partial defects (a dark corner, a blurred
  subject on a sharp background) are not represented.
- One label per image; compound defects are not modelled.
- Exposure thresholds and severity gaps make the classes cleanly separable by design, which is
  why both the model and the rule-based baseline score above 0.99 on the held-out split.

"""Trains the MediaSentry frame-quality classifier and exports it as JSON.

Input features come from the C++ extractor (``mediasentry extract-features``); this script
never computes image features itself.

Usage:
    python -m mediasentry_ml.train_model --features data/features.csv \
        --dataset-dir data/dataset --model-out models/model.json --split-out data/split.json
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .common import (CLASSES, FeatureTable, apply_transforms, file_sha256, invalid_scenes,
                     labels_to_index, load_feature_table, split_scenes, write_json)
from .export_model import pipeline_to_model_json
from .generate_dataset import MANIFEST_COLUMNS

C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
CV_FOLDS = 5
TEST_FRACTION = 0.2


def make_pipeline(c: float, seed: int) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=5000, tol=1e-8, random_state=seed)),
    ])


def select_c(train: FeatureTable, seed: int) -> tuple[float, dict[str, float]]:
    """Grouped, stratified cross-validation on the training split only."""
    X = apply_transforms(train.X)
    y = labels_to_index(train.labels)
    folds = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    scores: dict[str, float] = {}
    best_c, best = C_GRID[0], -1.0
    for c in C_GRID:
        fold_scores = []
        for fit_idx, val_idx in folds.split(X, y, groups=train.scene_ids):
            assert not set(train.scene_ids[fit_idx]) & set(train.scene_ids[val_idx])
            model = make_pipeline(c, seed).fit(X[fit_idx], y[fit_idx])
            fold_scores.append(f1_score(y[val_idx], model.predict(X[val_idx]), average="macro"))
        mean = float(np.mean(fold_scores))
        scores[f"{c:g}"] = mean
        if mean > best + 1e-9:  # ties keep the smaller C (stronger regularization)
            best_c, best = c, mean
    return best_c, scores


def class_counts(table: FeatureTable) -> dict[str, int]:
    return {c: int(np.sum(table.labels == c)) for c in CLASSES}


def prepare_split(table: FeatureTable, seed: int):
    """Drops invalid scenes, then splits whole scenes into train and test."""
    dropped = invalid_scenes(table)
    keep = np.array([s not in dropped for s in table.scene_ids])
    valid = table.subset(keep)
    train_scenes, test_scenes = split_scenes(valid.scene_ids, valid.families, seed, TEST_FRACTION)
    train = valid.subset(np.array([s in train_scenes for s in valid.scene_ids]))
    test = valid.subset(np.array([s in test_scenes for s in valid.scene_ids]))
    for name, part in (("train", train), ("test", test)):
        missing = [c for c, n in class_counts(part).items() if n == 0]
        if missing:
            raise ValueError(f"{name} split has no samples for classes {missing}")
    if set(train.scene_ids) & set(test.scene_ids):
        raise AssertionError("scene leakage between train and test")
    return valid, train, test, dropped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", required=True, help="features CSV from `mediasentry extract-features`")
    parser.add_argument("--dataset-dir", required=True, help="dataset directory (the test manifest is written here)")
    parser.add_argument("--model-out", required=True)
    parser.add_argument("--split-out", required=True)
    parser.add_argument("--seed", type=int, default=20261117)
    args = parser.parse_args(argv)

    table = load_feature_table(args.features)
    valid, train, test, dropped = prepare_split(table, args.seed)
    best_c, cv_scores = select_c(train, args.seed)
    pipeline = make_pipeline(best_c, args.seed).fit(apply_transforms(train.X), labels_to_index(train.labels))

    dataset_hash = file_sha256(args.features)
    model = pipeline_to_model_json(
        pipeline, seed=args.seed, dataset_hash=dataset_hash, regularization_c=best_c,
        n_train_samples=len(train), n_train_scenes=len(set(train.scene_ids)))
    write_json(args.model_out, model)

    families = sorted(set(valid.families))
    split = {
        "synthetic_data": True,
        "seed": args.seed,
        "method": "whole source scenes; per scene family a seeded shuffle sends round(20%) of the scenes to test",
        "test_fraction": TEST_FRACTION,
        "features_sha256": dataset_hash,
        "images_total": len(table),
        "scenes_total": len(set(table.scene_ids)),
        "scenes_dropped": dropped,
        "train_scenes": sorted(set(train.scene_ids)),
        "test_scenes": sorted(set(test.scene_ids)),
        "class_counts": {"train": class_counts(train), "test": class_counts(test)},
        "scenes_per_family": {
            f: {"train": len({s for s, g in zip(train.scene_ids, train.families) if g == f}),
                "test": len({s for s, g in zip(test.scene_ids, test.families) if g == f})}
            for f in families
        },
        "cross_validation": {
            "method": f"StratifiedGroupKFold(n_splits={CV_FOLDS}) grouped by scene_id, training split only",
            "metric": "macro-F1",
            "mean_score_by_C": cv_scores,
            "selected_C": best_c,
        },
    }
    write_json(args.split_out, split)

    # Manifest of the held-out test images, for the codec round-trip evaluation.
    test_manifest = Path(args.dataset_dir) / "test_manifest.csv"
    with open(test_manifest, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(test.rows)

    print(f"scenes: {split['scenes_total']} total, {len(dropped)} dropped by the validity check")
    print(f"train: {len(train)} images / {len(split['train_scenes'])} scenes, "
          f"test: {len(test)} images / {len(split['test_scenes'])} scenes")
    print(f"cross-validated macro-F1 by C: {cv_scores} -> selected C={best_c:g}")
    print(f"wrote {args.model_out} (model_version {model['model_version']})")
    print(f"wrote {args.split_out} and {test_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

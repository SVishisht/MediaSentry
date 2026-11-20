"""Shared constants and helpers for the MediaSentry ML pipeline."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASSES = ["usable", "blurry", "underexposed", "overexposed", "black_frame"]

FEATURE_SCHEMA = "features/v2"
MODEL_SCHEMA = "mediasentry.model/1"

# Order is defined by the C++ extractor (include/mediasentry/analysis/feature_extractor.hpp).
FEATURE_NAMES = [
    "laplacian_var",
    "tenengrad_mean",
    "luma_mean",
    "luma_std",
    "dark_fraction",
    "bright_fraction",
    "black_fraction",
    "clipped_fraction",
    "edge_density",
    "entropy",
]
V1_FEATURE_COUNT = 10
# Candidates evaluated for v2 and rejected by the pre-registered rule (training split only):
# fine_detail_ratio, blockiness, noise_sigma. Numbers: models/feature_selection.json; the
# extractor that computed them is in commit f7761c0.

# Monotonic transforms applied before scaling; recorded in the model JSON and re-applied by
# the C++ inference code.
FEATURE_TRANSFORMS = {name: "identity" for name in FEATURE_NAMES}
FEATURE_TRANSFORMS["laplacian_var"] = "log1p"
FEATURE_TRANSFORMS["tenengrad_mean"] = "log1p"

# Scene validity bounds, checked on the *usable* images of every source scene after feature
# extraction. A scene failing any bound is dropped entirely (all of its images).
VALID_MIN_EDGE_DENSITY = 0.02
VALID_LUMA_MEAN_RANGE = (0.30, 0.70)

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class FeatureTable:
    """Rows of a features CSV written by ``mediasentry extract-features``."""

    rows: list[dict[str, str]]
    X: np.ndarray  # raw (untransformed) features, shape (n, 10), float64
    labels: np.ndarray  # class names
    scene_ids: np.ndarray
    families: np.ndarray

    def __len__(self) -> int:
        return len(self.rows)

    def subset(self, mask: np.ndarray) -> "FeatureTable":
        idx = np.flatnonzero(mask)
        return FeatureTable(
            rows=[self.rows[i] for i in idx],
            X=self.X[idx],
            labels=self.labels[idx],
            scene_ids=self.scene_ids[idx],
            families=self.families[idx],
        )


def load_feature_table(path: str | Path) -> FeatureTable:
    """Loads a features CSV and checks the feature schema and column order."""
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: no rows")
    missing = [c for c in ["scene_id", "family", "label", "feature_schema", *FEATURE_NAMES] if c not in fieldnames]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    first = fieldnames.index(FEATURE_NAMES[0])
    if fieldnames[first : first + len(FEATURE_NAMES)] != FEATURE_NAMES:
        raise ValueError(f"{path}: feature columns are not in {FEATURE_SCHEMA} order")
    schemas = {r["feature_schema"] for r in rows}
    if schemas != {FEATURE_SCHEMA}:
        raise ValueError(f"{path}: expected feature schema {FEATURE_SCHEMA}, found {sorted(schemas)}")
    X = np.array([[float(r[name]) for name in FEATURE_NAMES] for r in rows], dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError(f"{path}: non-finite feature values")
    labels = np.array([r["label"] for r in rows])
    unknown = sorted(set(labels) - set(CLASSES))
    if unknown:
        raise ValueError(f"{path}: unknown labels {unknown}")
    return FeatureTable(
        rows=rows,
        X=X,
        labels=labels,
        scene_ids=np.array([r["scene_id"] for r in rows]),
        families=np.array([r["family"] for r in rows]),
    )


def apply_transforms(X: np.ndarray) -> np.ndarray:
    """Applies FEATURE_TRANSFORMS column by column."""
    out = np.array(X, dtype=np.float64, copy=True)
    for j, name in enumerate(FEATURE_NAMES):
        if FEATURE_TRANSFORMS[name] == "log1p":
            out[:, j] = np.log1p(out[:, j])
    return out


def labels_to_index(labels: np.ndarray) -> np.ndarray:
    lookup = {c: i for i, c in enumerate(CLASSES)}
    return np.array([lookup[label] for label in labels], dtype=np.int64)


def invalid_scenes(table: FeatureTable) -> dict[str, str]:
    """Returns {scene_id: reason} for scenes whose usable images violate the validity bounds."""
    edge = FEATURE_NAMES.index("edge_density")
    luma = FEATURE_NAMES.index("luma_mean")
    lo, hi = VALID_LUMA_MEAN_RANGE
    bad: dict[str, str] = {}
    for i in np.flatnonzero(table.labels == "usable"):
        scene = str(table.scene_ids[i])
        if table.X[i, edge] < VALID_MIN_EDGE_DENSITY:
            bad.setdefault(scene, f"usable edge_density {table.X[i, edge]:.4f} < {VALID_MIN_EDGE_DENSITY}")
        elif not (lo <= table.X[i, luma] <= hi):
            bad.setdefault(scene, f"usable luma_mean {table.X[i, luma]:.3f} outside [{lo}, {hi}]")
    return bad


def split_scenes(scene_ids: np.ndarray, families: np.ndarray, seed: int, test_fraction: float = 0.2):
    """Grouped split stratified by scene family.

    Whole source scenes go to either train or test; within each family a seeded shuffle sends
    round(test_fraction * n) scenes (at least 1) to the test split.
    Returns (train_scene_set, test_scene_set).
    """
    family_of: dict[str, str] = {}
    for scene, family in zip(scene_ids, families):
        previous = family_of.setdefault(str(scene), str(family))
        if previous != str(family):
            raise ValueError(f"scene {scene} appears in two families")
    rng = np.random.default_rng(seed)
    train: set[str] = set()
    test: set[str] = set()
    for family in sorted(set(family_of.values())):
        scenes = sorted(s for s, f in family_of.items() if f == family)
        order = rng.permutation(len(scenes))
        n_test = max(1, int(round(test_fraction * len(scenes))))
        if len(scenes) < 2:
            raise ValueError(f"family {family} has fewer than 2 scenes; cannot split")
        n_test = min(n_test, len(scenes) - 1)
        for rank, k in enumerate(order):
            (test if rank < n_test else train).add(scenes[k])
    return train, test


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, allow_nan=False)
        fh.write("\n")
    tmp.replace(path)

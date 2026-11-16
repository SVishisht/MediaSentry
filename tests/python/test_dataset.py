"""Synthetic dataset: reproducibility, labels, class balance, severity gaps, grouped split."""

from __future__ import annotations

import csv
import hashlib
import json

import numpy as np
import pytest

from mediasentry_ml import generate_dataset as gd
from mediasentry_ml.common import (CLASSES, FEATURE_NAMES, invalid_scenes, load_feature_table,
                                   split_scenes)
from mediasentry_ml.train_model import prepare_split


def _hash_tree(directory) -> dict[str, str]:
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*")) if p.is_file()}


def test_same_seed_gives_identical_manifest_and_image_hashes(tmp_path):
    a = gd.generate(tmp_path / "a", scenes=12, seed=3, quiet=True)
    b = gd.generate(tmp_path / "b", scenes=12, seed=3, quiet=True)
    assert a["pixel_sha256"] == b["pixel_sha256"]
    assert (tmp_path / "a" / "manifest.csv").read_bytes() == (tmp_path / "b" / "manifest.csv").read_bytes()
    assert _hash_tree(tmp_path / "a") == _hash_tree(tmp_path / "b")


def test_different_seed_gives_different_images(tmp_path):
    a = gd.generate(tmp_path / "a", scenes=12, seed=3, quiet=True)
    b = gd.generate(tmp_path / "b", scenes=12, seed=4, quiet=True)
    assert a["pixel_sha256"] != b["pixel_sha256"]


def test_manifest_records_required_columns_and_one_label_per_image(workspace):
    with open(workspace["dataset"] / "manifest.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert set(rows[0]) == set(gd.MANIFEST_COLUMNS)
    assert len({r["image_path"] for r in rows}) == len(rows), "image listed twice"
    for r in rows:
        assert r["label"] in CLASSES
        assert r["family"] in gd.FAMILIES
        assert r["generator_version"] == gd.GENERATOR_VERSION
        assert 0.0 <= float(r["severity"]) <= 1.0
        assert int(r["seed"]) > 0
        assert (workspace["dataset"] / r["image_path"]).is_file()
    # every scene belongs to exactly one family
    family_of = {}
    for r in rows:
        assert family_of.setdefault(r["scene_id"], r["family"]) == r["family"]


def test_classes_are_balanced_and_all_families_present(workspace):
    info = workspace["info"]
    counts = info["class_counts"]
    assert set(counts) == set(CLASSES)
    assert len(set(counts.values())) == 1, counts
    assert counts["usable"] == info["scenes"] * info["variants_per_class"]
    table = load_feature_table(workspace["features"])
    assert set(table.families) == set(gd.FAMILIES)
    assert len(gd.FAMILIES) >= 5


def test_severity_ranges_leave_gaps_between_classes():
    # usable vs blurry: residual blur stays well below the mildest labeled blur
    assert gd.USABLE_BLUR_SIGMA[1] * 4 <= gd.BLUR_GAUSSIAN_SIGMA[0]
    # usable vs underexposed: darkest usable scene mean stays above the brightest underexposed
    darkest_usable = gd.SCENE_TARGET_MEAN[0] ** gd.USABLE_GAMMA[1] * gd.USABLE_GAIN[0]
    assert darkest_usable > gd.UNDEREXPOSED_TARGET_MEAN[1] + 0.1
    # usable vs overexposed
    assert gd.USABLE_GAIN[1] * 1.9 <= gd.OVEREXPOSED_GAIN[0]
    # underexposed vs black_frame: brightest black pixel value is below the darkest
    # underexposed *mean*
    brightest_black = gd.BLACK_GAIN[1] + gd.BLACK_OFFSET[1] + 3 * gd.BLACK_NOISE_SIGMA[1]
    assert brightest_black < gd.UNDEREXPOSED_TARGET_MEAN[0] - 0.01


def test_labels_match_generation_parameters_in_feature_space(workspace):
    """Sanity check of the generator, not of the classifier: class medians are ordered."""
    table = load_feature_table(workspace["features"])
    luma = table.X[:, FEATURE_NAMES.index("luma_mean")]
    lap = table.X[:, FEATURE_NAMES.index("laplacian_var")]
    black = table.X[:, FEATURE_NAMES.index("black_fraction")]
    med = lambda values, label: float(np.median(values[table.labels == label]))  # noqa: E731
    assert med(luma, "black_frame") < med(luma, "underexposed") < med(luma, "usable") < med(luma, "overexposed")
    assert med(lap, "blurry") < 0.2 * med(lap, "usable")
    assert np.all(black[table.labels == "black_frame"] >= 0.98)
    assert np.all(luma[table.labels == "underexposed"] > luma[table.labels == "black_frame"].max())


def test_scene_validity_check_flags_bad_scenes(workspace):
    table = load_feature_table(workspace["features"])
    assert invalid_scenes(table) == {} or len(invalid_scenes(table)) < len(set(table.scene_ids))
    # Corrupt one usable row so it looks like a flat, dark scene: the scene must be flagged.
    i = int(np.flatnonzero(table.labels == "usable")[0])
    table.X[i, FEATURE_NAMES.index("edge_density")] = 0.0
    assert str(table.scene_ids[i]) in invalid_scenes(table)
    table.X[i, FEATURE_NAMES.index("edge_density")] = 0.2
    table.X[i, FEATURE_NAMES.index("luma_mean")] = 0.05
    assert "luma_mean" in invalid_scenes(table)[str(table.scene_ids[i])]


def test_split_has_no_scene_leakage_and_covers_all_classes(workspace):
    """No source scene may appear in both the training and the test split."""
    split = json.loads(workspace["split"].read_text())
    train, test = set(split["train_scenes"]), set(split["test_scenes"])
    assert train and test
    assert train.isdisjoint(test), "a source scene appears in both splits"
    table = load_feature_table(workspace["features"])
    kept = train | test
    assert kept | set(split["scenes_dropped"]) == set(table.scene_ids)
    # every image of a scene is in the same split, and both splits contain every class
    for name, scenes in (("train", train), ("test", test)):
        labels = {str(l) for s, l in zip(table.scene_ids, table.labels) if s in scenes}
        assert labels == set(CLASSES), f"{name} split is missing classes"
        assert all(n > 0 for n in split["class_counts"][name].values())
    # each family is represented in both splits
    for family, counts in split["scenes_per_family"].items():
        assert counts["train"] >= 1 and counts["test"] >= 1, family
    # the test manifest lists exactly the test scenes
    with open(workspace["dataset"] / "test_manifest.csv", newline="") as fh:
        manifest_scenes = {r["scene_id"] for r in csv.DictReader(fh)}
    assert manifest_scenes == test


def test_split_is_deterministic_and_grouped():
    scenes = np.array([f"s{i:02d}" for i in range(30) for _ in range(5)])
    families = np.array([f"f{i % 3}" for i in range(30) for _ in range(5)])
    a = split_scenes(scenes, families, seed=1)
    b = split_scenes(scenes, families, seed=1)
    c = split_scenes(scenes, families, seed=2)
    assert a == b
    assert a != c
    train, test = a
    assert train.isdisjoint(test) and len(train) + len(test) == 30
    assert len(test) == 6  # 20% of 10 scenes in each of 3 families
    with pytest.raises(ValueError):
        split_scenes(np.array(["x", "x"]), np.array(["f0", "f1"]), seed=1)


def test_prepare_split_rejects_leakage_by_construction(workspace):
    table = load_feature_table(workspace["features"])
    _valid, train, test, _dropped = prepare_split(table, seed=5)
    assert set(train.scene_ids).isdisjoint(set(test.scene_ids))
    assert len(train) + len(test) <= len(table)

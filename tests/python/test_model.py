"""Training, export, schema validation and evaluation outputs."""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

from mediasentry_ml import baseline
from mediasentry_ml.common import (CLASSES, FEATURE_NAMES, FEATURE_SCHEMA, MODEL_SCHEMA,
                                   apply_transforms, load_feature_table)
from mediasentry_ml.export_model import (load_model_json, model_json_to_pipeline, predict_proba,
                                         validate_model_json)


@pytest.fixture(scope="module")
def model(workspace) -> dict:
    return load_model_json(workspace["model"])


def test_exported_model_matches_schema_and_records_provenance(model):
    assert model["schema"] == MODEL_SCHEMA
    assert model["feature_schema"] == FEATURE_SCHEMA
    assert model["feature_names"] == FEATURE_NAMES
    assert model["classes"] == CLASSES
    assert model["feature_transforms"][:2] == ["log1p", "log1p"]
    assert set(model["feature_transforms"][2:]) == {"identity"}
    assert np.array(model["coefficients"]).shape == (5, 10)
    training = model["training"]
    assert training["synthetic_data"] is True
    assert len(training["dataset_hash"]) == 64
    for key in ("seed", "python_version", "numpy_version", "scikit_learn_version", "regularization_C"):
        assert key in training


def test_committed_model_is_valid(repo_root):
    committed = repo_root / "models" / "model.json"
    if not committed.exists():
        pytest.skip("models/model.json not generated yet (run scripts/train.sh)")
    load_model_json(committed)


@pytest.mark.parametrize("mutate, fragment", [
    (lambda m: m.update(schema="mediasentry.model/2"), "schema"),
    (lambda m: m.update(feature_schema="features/v3"), "feature_schema"),
    (lambda m: m["feature_names"].pop(), "feature_names"),
    (lambda m: m["feature_names"].__setitem__(0, "sharpness"), "feature_names"),
    (lambda m: m["classes"].pop(), "classes"),
    (lambda m: m["classes"].__setitem__(4, "usable"), "classes"),
    (lambda m: m["coefficients"].pop(), "coefficients"),
    (lambda m: m["coefficients"][2].append(0.0), "coefficients"),
    (lambda m: m["intercepts"].append(0.0), "intercepts"),
    (lambda m: m["scaler"]["scale"].__setitem__(3, 0.0), "scale"),
    (lambda m: m["feature_transforms"].__setitem__(0, "sqrt"), "feature_transforms"),
    (lambda m: m.pop("training"), "training"),
    (lambda m: m.update(extra_key=1), "extra_key"),
])
def test_schema_rejects_malformed_models(model, mutate, fragment):
    broken = copy.deepcopy(model)
    mutate(broken)
    with pytest.raises(ValueError) as excinfo:
        validate_model_json(broken)
    assert fragment in str(excinfo.value)


def test_validation_rejects_non_finite_parameters(model):
    broken = copy.deepcopy(model)
    broken["coefficients"][0][0] = math.nan
    with pytest.raises(ValueError, match="non-finite"):
        validate_model_json(broken)


def test_rebuilt_pipeline_matches_manual_softmax(model, workspace):
    table = load_feature_table(workspace["features"])
    proba = predict_proba(model, table.X)
    assert proba.shape == (len(table), 5)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-12)
    # Independent numpy implementation of the documented inference formula.
    z = (apply_transforms(table.X) - np.array(model["scaler"]["mean"])) / np.array(model["scaler"]["scale"])
    logits = z @ np.array(model["coefficients"]).T + np.array(model["intercepts"])
    logits -= logits.max(axis=1, keepdims=True)
    manual = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(proba, manual, atol=1e-12)
    assert model_json_to_pipeline(model).named_steps["clf"].coef_.shape == (5, 10)


def test_metrics_file_is_complete_and_consistent(workspace):
    metrics = json.loads(workspace["metrics"].read_text())
    assert metrics["synthetic_data"] is True
    test = metrics["test"]
    assert test["n_samples"] == sum(metrics["dataset"]["class_counts"]["test"].values())
    assert set(test["per_class"]) == set(CLASSES)
    cm = np.array(test["confusion_matrix"]["rows_true_cols_predicted"])
    assert cm.shape == (5, 5) and cm.sum() == test["n_samples"]
    assert test["accuracy"] == pytest.approx(np.trace(cm) / cm.sum())
    for key in ("accuracy", "macro_f1", "weighted_f1"):
        assert 0.0 <= test[key] <= 1.0
        assert 0.0 <= metrics["baseline"]["test"][key] <= 1.0
    assert metrics["baseline"]["test"]["n_samples"] == test["n_samples"], "baseline must use the same split"
    assert set(metrics["leave_one_family_out"]) == set(metrics["dataset"]["scenes_per_family"])
    assert metrics["model_beats_baseline"] == (test["macro_f1"] > metrics["baseline"]["test"]["macro_f1"])
    # The model must be clearly better than chance on the held-out scenes.
    assert test["macro_f1"] > 0.9
    report = workspace["report"].read_text()
    assert "synthetic" in report.lower() and "Leave-one-scene-family-out" in report


def test_baseline_is_tuned_on_training_data_only(workspace):
    table = load_feature_table(workspace["features"])
    split = json.loads(workspace["split"].read_text())
    train_mask = np.array([s in set(split["train_scenes"]) for s in table.scene_ids])
    thresholds = baseline.tune(table.X[train_mask], table.labels[train_mask])
    assert thresholds.black_fraction_min == 0.98  # fixed a priori
    metrics = json.loads(workspace["metrics"].read_text())
    assert metrics["baseline"]["thresholds"] == pytest.approx(thresholds.as_dict())
    predictions = baseline.predict(table.X[~train_mask], thresholds)
    assert set(predictions) <= set(CLASSES)


def test_parity_fixture_shape(workspace):
    fixture = json.loads(workspace["parity"].read_text())
    assert fixture["tolerance"] == 1e-9
    assert len(fixture["cases"]) == fixture["n_held_out_cases"] + fixture["n_edge_cases"]
    names = [c["name"] for c in fixture["cases"]]
    assert "edge_all_zero" in names and "edge_all_max" in names
    for case in fixture["cases"]:
        assert len(case["features"]) == 10 and len(case["probabilities"]) == 5
        assert abs(sum(case["probabilities"]) - 1.0) < 1e-12
        assert case["label"] in CLASSES


def test_committed_parity_fixture_has_at_least_200_cases(repo_root):
    path = repo_root / "tests" / "fixtures" / "parity_cases.json"
    if not path.exists():
        pytest.skip("parity fixture not generated yet (run scripts/train.sh)")
    fixture = json.loads(path.read_text())
    assert len(fixture["cases"]) >= 200
    assert fixture["n_held_out_cases"] >= 200 or fixture["n_held_out_cases"] + fixture["n_edge_cases"] >= 200
    committed_model = json.loads((repo_root / "models" / "model.json").read_text())
    assert fixture["model"] == committed_model, "fixture and models/model.json are out of sync"

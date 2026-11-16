"""Model export: scikit-learn pipeline <-> mediasentry.model/1 JSON.

Also usable as a validator:
    python -m mediasentry_ml.export_model --validate models/model.json
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from jsonschema import Draft202012Validator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .common import (CLASSES, FEATURE_NAMES, FEATURE_SCHEMA, FEATURE_TRANSFORMS, MODEL_SCHEMA,
                     REPO_ROOT, apply_transforms, write_json)

MODEL_SCHEMA_PATH = REPO_ROOT / "schemas" / "model.schema.json"


def pipeline_to_model_json(pipeline: Pipeline, *, seed: int, dataset_hash: str, regularization_c: float,
                           n_train_samples: int, n_train_scenes: int) -> dict:
    """Serializes a fitted StandardScaler + LogisticRegression pipeline."""
    scaler: StandardScaler = pipeline.named_steps["scaler"]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    if list(clf.classes_) != list(range(len(CLASSES))):
        raise ValueError(f"classifier classes {clf.classes_} do not cover all {len(CLASSES)} classes")
    if clf.coef_.shape != (len(CLASSES), len(FEATURE_NAMES)):
        raise ValueError(f"unexpected coefficient shape {clf.coef_.shape}")
    model = {
        "schema": MODEL_SCHEMA,
        "model_version": f"lr-{dataset_hash[:12]}-s{seed}",
        "model_type": "multinomial_logistic_regression",
        "feature_schema": FEATURE_SCHEMA,
        "feature_names": list(FEATURE_NAMES),
        "feature_transforms": [FEATURE_TRANSFORMS[n] for n in FEATURE_NAMES],
        "scaler": {
            "mean": [float(v) for v in scaler.mean_],
            "scale": [float(v) for v in scaler.scale_],
        },
        "classes": list(CLASSES),
        "coefficients": [[float(v) for v in row] for row in clf.coef_],
        "intercepts": [float(v) for v in clf.intercept_],
        "training": {
            "seed": int(seed),
            "dataset_hash": dataset_hash,
            "synthetic_data": True,
            "regularization_C": float(regularization_c),
            "class_weight": "balanced",
            "n_train_samples": int(n_train_samples),
            "n_train_scenes": int(n_train_scenes),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
    }
    validate_model_json(model)
    return model


def validate_model_json(model: dict) -> None:
    """Raises ValueError listing every schema violation (and any non-finite number)."""
    schema = json.loads(MODEL_SCHEMA_PATH.read_text())
    errors = sorted(Draft202012Validator(schema).iter_errors(model), key=lambda e: list(e.path))
    if errors:
        details = "; ".join(f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors[:8])
        raise ValueError(f"model JSON does not match {MODEL_SCHEMA}: {details}")
    numbers = np.array(model["scaler"]["mean"] + model["scaler"]["scale"] + model["intercepts"]
                       + [v for row in model["coefficients"] for v in row], dtype=np.float64)
    if not np.isfinite(numbers).all():
        raise ValueError("model JSON contains non-finite parameters")


def load_model_json(path: str | Path) -> dict:
    model = json.loads(Path(path).read_text())
    validate_model_json(model)
    return model


def model_json_to_pipeline(model: dict) -> Pipeline:
    """Rebuilds a scikit-learn pipeline from exported parameters (used for the parity fixture)."""
    scaler = StandardScaler()
    scaler.mean_ = np.array(model["scaler"]["mean"], dtype=np.float64)
    scaler.scale_ = np.array(model["scaler"]["scale"], dtype=np.float64)
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(FEATURE_NAMES)
    scaler.n_samples_seen_ = 1
    clf = LogisticRegression()
    clf.coef_ = np.array(model["coefficients"], dtype=np.float64)
    clf.intercept_ = np.array(model["intercepts"], dtype=np.float64)
    clf.classes_ = np.arange(len(model["classes"]))
    clf.n_features_in_ = len(FEATURE_NAMES)
    clf.n_iter_ = np.array([0])
    return Pipeline([("scaler", scaler), ("clf", clf)])


def predict_proba(model: dict, X_raw: np.ndarray) -> np.ndarray:
    """scikit-learn predict_proba on raw (untransformed) feature rows."""
    return model_json_to_pipeline(model).predict_proba(apply_transforms(X_raw))


def predict_labels(model: dict, X_raw: np.ndarray) -> np.ndarray:
    return np.array(model["classes"])[np.argmax(predict_proba(model, X_raw), axis=1)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validate", required=True, help="model JSON to validate against the schema")
    args = parser.parse_args(argv)
    model = load_model_json(args.validate)
    print(f"{args.validate}: valid {model['schema']} (model_version {model['model_version']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

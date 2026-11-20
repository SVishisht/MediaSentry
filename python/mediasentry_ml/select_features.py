"""Applies the pre-registered rule for keeping candidate features (docs/PREREGISTRATION_V2.md,
section 3), using the training split only.

Metric A: grouped 5-fold CV macro-F1 (grouped by scene), best over the usual C grid.
Metric B: leave-one-family-out macro-F1 inside the training split (train on the training
          scenes of the other families, validate on the training scenes of the held-out
          family), at the C chosen for metric A; mean and minimum over families.
A candidate is kept if, added alone to the ten v1 features, it raises mean B by >= 0.002 and
lowers A by no more than 0.002.

Usage:
    python -m mediasentry_ml.select_features --features data/features.csv \
        --out models/feature_selection.json
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from .common import FEATURE_NAMES, V1_FEATURE_COUNT, apply_transforms, labels_to_index, load_feature_table, write_json
from .train_model import C_GRID, CV_FOLDS, make_pipeline, prepare_split

MIN_GAIN_B = 0.002
MAX_LOSS_A = 0.002


def grouped_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int) -> tuple[float, dict[str, float]]:
    """Same procedure as train_model.select_c: StratifiedGroupKFold(5) by scene, C grid."""
    folds = list(StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed).split(X, y, groups=groups))
    scores: dict[str, float] = {}
    best_c, best = C_GRID[0], -1.0
    for c in C_GRID:
        fold_scores = [f1_score(y[v], make_pipeline(c, seed).fit(X[f], y[f]).predict(X[v]), average="macro")
                       for f, v in folds]
        scores[f"{c:g}"] = float(np.mean(fold_scores))
        if scores[f"{c:g}"] > best + 1e-9:
            best_c, best = c, scores[f"{c:g}"]
    return best_c, scores


def evaluate_columns(train, columns: list[int], seed: int) -> dict:
    X = apply_transforms(train.X)[:, columns]  # transforms are applied by feature name first
    y = labels_to_index(train.labels)
    best_c, cv_scores = grouped_cv(X, y, train.scene_ids, seed)
    per_family = {}
    for family in sorted(set(train.families)):
        held = train.families == family
        model = make_pipeline(best_c, seed).fit(X[~held], y[~held])
        per_family[family] = float(f1_score(y[held], model.predict(X[held]), average="macro"))
    values = list(per_family.values())
    return {"features": [FEATURE_NAMES[c] for c in columns], "C": best_c,
            "metric_A_cv_macro_f1": cv_scores[f"{best_c:g}"], "metric_A_by_C": cv_scores,
            "metric_B_lofo_mean": float(np.mean(values)), "metric_B_lofo_min": float(np.min(values)),
            "metric_B_by_family": per_family}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=20261117)
    args = parser.parse_args(argv)

    table = load_feature_table(args.features)
    _, train, _, _ = prepare_split(table, args.seed)  # the test split is not used
    base_cols = list(range(V1_FEATURE_COUNT))
    base = evaluate_columns(train, base_cols, args.seed)
    print(f"v1 features: A={base['metric_A_cv_macro_f1']:.4f} B mean={base['metric_B_lofo_mean']:.4f} "
          f"min={base['metric_B_lofo_min']:.4f} (C={base['C']:g})")
    candidates = []
    kept = []
    for c in range(V1_FEATURE_COUNT, len(FEATURE_NAMES)):
        r = evaluate_columns(train, base_cols + [c], args.seed)
        gain_b = r["metric_B_lofo_mean"] - base["metric_B_lofo_mean"]
        loss_a = base["metric_A_cv_macro_f1"] - r["metric_A_cv_macro_f1"]
        keep = gain_b >= MIN_GAIN_B and loss_a <= MAX_LOSS_A
        r.update({"candidate": FEATURE_NAMES[c], "gain_B": gain_b, "loss_A": loss_a, "kept": keep})
        candidates.append(r)
        if keep:
            kept.append(FEATURE_NAMES[c])
        print(f"+ {FEATURE_NAMES[c]:18s}: A={r['metric_A_cv_macro_f1']:.4f} (loss {loss_a:+.4f}) "
              f"B mean={r['metric_B_lofo_mean']:.4f} (gain {gain_b:+.4f}) min={r['metric_B_lofo_min']:.4f} "
              f"-> {'KEEP' if keep else 'drop'}")
    write_json(args.out, {
        "schema": "mediasentry.feature-selection/1",
        "rule": f"keep if mean B gain >= {MIN_GAIN_B} and A loss <= {MAX_LOSS_A}; training split only",
        "training_scenes": len(set(train.scene_ids)), "training_images": len(train),
        "baseline_v1": base, "candidates": candidates, "kept": kept,
    })
    print(f"kept: {kept or 'none'}; wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

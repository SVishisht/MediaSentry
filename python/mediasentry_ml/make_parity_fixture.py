"""Writes the Python/C++ inference parity fixture.

The fixture embeds the model JSON and, for each case, a raw feature vector with the
probabilities scikit-learn's ``predict_proba`` returns for it. The C++ test
(tests/cpp/test_model.cpp) loads the same model and must agree within 1e-9.

Usage:
    python -m mediasentry_ml.make_parity_fixture --model models/model.json \
        --features data/features.csv --split data/split.json --out tests/fixtures/parity_cases.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .common import FEATURE_NAMES, load_feature_table, write_json
from .export_model import load_model_json, predict_proba

PARITY_SCHEMA = "mediasentry.parity/1"
TOLERANCE = 1e-9
HELD_OUT_CASES = 200

# Upper bounds of the valid feature domain for 8-bit images (see docs/ARCHITECTURE.md).
DOMAIN_MAX = {
    "laplacian_var": 1020.0 ** 2,        # +-4*255 checkerboard
    "tenengrad_mean": 2.0 * 1020.0 ** 2,  # both Sobel responses saturated
    "luma_mean": 1.0, "luma_std": 0.5, "dark_fraction": 1.0, "bright_fraction": 1.0,
    "black_fraction": 1.0, "clipped_fraction": 1.0, "edge_density": 1.0, "entropy": 8.0,
}


def edge_cases(seed: int) -> list[tuple[str, np.ndarray]]:
    hi = np.array([DOMAIN_MAX[n] for n in FEATURE_NAMES], dtype=np.float64)
    zero = np.zeros(len(FEATURE_NAMES))
    cases = [("edge_all_zero", zero.copy()), ("edge_all_max", hi.copy()), ("edge_half", hi * 0.5)]
    for j, name in enumerate(FEATURE_NAMES):
        v = zero.copy()
        v[j] = hi[j]
        cases.append((f"edge_only_{name}_max", v))
        v = hi.copy()
        v[j] = 0.0
        cases.append((f"edge_all_max_except_{name}", v))
    black = zero.copy()
    black[[FEATURE_NAMES.index(n) for n in ("dark_fraction", "black_fraction", "clipped_fraction")]] = 1.0
    cases.append(("edge_pure_black_frame", black))
    white = zero.copy()
    white[[FEATURE_NAMES.index(n) for n in ("luma_mean", "bright_fraction", "clipped_fraction")]] = 1.0
    cases.append(("edge_pure_white_frame", white))
    rng = np.random.default_rng(seed)
    for k in range(40):
        cases.append((f"edge_random_{k:02d}", rng.uniform(0.0, 1.0, size=len(hi)) ** 3 * hi))
    return cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    model = load_model_json(args.model)
    split = json.loads(Path(args.split).read_text())
    table = load_feature_table(args.features)
    test_idx = np.flatnonzero(np.array([s in set(split["test_scenes"]) for s in table.scene_ids]))
    if len(test_idx) < HELD_OUT_CASES:
        picked = test_idx
    else:
        picked = test_idx[np.linspace(0, len(test_idx) - 1, HELD_OUT_CASES).round().astype(int)]

    names = [f"heldout_{table.rows[i]['scene_id']}_{Path(table.rows[i]['image_path']).stem}" for i in picked]
    vectors = [table.X[i] for i in picked]
    for name, vec in edge_cases(int(model["training"]["seed"])):
        names.append(name)
        vectors.append(vec)
    X = np.array(vectors, dtype=np.float64)
    proba = predict_proba(model, X)
    if not np.isfinite(proba).all():
        raise SystemExit("non-finite probabilities in parity fixture")
    cases = [
        {"name": names[i], "features": [float(v) for v in X[i]],
         "probabilities": [float(p) for p in proba[i]],
         "label": model["classes"][int(np.argmax(proba[i]))]}
        for i in range(len(names))
    ]
    write_json(args.out, {
        "schema": PARITY_SCHEMA,
        "description": "scikit-learn predict_proba outputs for the embedded model; C++ inference must match",
        "tolerance": TOLERANCE,
        "n_held_out_cases": int(len(picked)),
        "n_edge_cases": int(len(cases) - len(picked)),
        "model": model,
        "cases": cases,
    })
    print(f"wrote {args.out}: {len(cases)} cases ({len(picked)} held-out samples, {len(cases) - len(picked)} edge cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

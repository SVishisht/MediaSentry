"""Transparent rule-based baseline classifier.

A fixed cascade of threshold rules on five features. The black threshold is fixed a priori
(the same value the analyzer uses for its heuristic black flag); the other three thresholds
are tuned on the training split only, by coordinate ascent on macro-F1.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import f1_score

from .common import CLASSES, FEATURE_NAMES

_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}


@dataclass
class BaselineThresholds:
    black_fraction_min: float = 0.98   # a priori
    luma_mean_max_dark: float = 0.25   # tuned
    bright_fraction_min: float = 0.40  # tuned
    log_laplacian_max_blur: float = 5.0  # tuned, on log1p(laplacian_var)

    def as_dict(self) -> dict:
        return asdict(self)


def predict(X_raw: np.ndarray, th: BaselineThresholds) -> np.ndarray:
    """Rule cascade: black -> underexposed -> overexposed -> blurry -> usable."""
    black = X_raw[:, _IDX["black_fraction"]] >= th.black_fraction_min
    dark = X_raw[:, _IDX["luma_mean"]] <= th.luma_mean_max_dark
    bright = X_raw[:, _IDX["bright_fraction"]] >= th.bright_fraction_min
    blurry = np.log1p(X_raw[:, _IDX["laplacian_var"]]) <= th.log_laplacian_max_blur
    out = np.full(X_raw.shape[0], "usable", dtype=object)
    out[blurry] = "blurry"
    out[bright] = "overexposed"
    out[dark] = "underexposed"
    out[black] = "black_frame"
    return out.astype(str)


def tune(X_train: np.ndarray, y_train: np.ndarray, passes: int = 2) -> BaselineThresholds:
    """Tunes the three free thresholds on training data only."""
    th = BaselineThresholds()
    grids = {
        "luma_mean_max_dark": np.linspace(0.10, 0.40, 61),
        "bright_fraction_min": np.linspace(0.05, 0.90, 86),
        "log_laplacian_max_blur": np.linspace(2.0, 9.0, 141),
    }

    def score(candidate: BaselineThresholds) -> float:
        return f1_score(y_train, predict(X_train, candidate), labels=CLASSES, average="macro", zero_division=0)

    for _ in range(passes):
        for name, grid in grids.items():
            best_value, best_score = getattr(th, name), score(th)
            for value in grid:
                setattr(th, name, float(value))
                current = score(th)
                if current > best_score + 1e-12:
                    best_value, best_score = float(value), current
            setattr(th, name, best_value)
    return th

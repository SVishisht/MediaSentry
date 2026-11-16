"""Shared pytest fixtures: paths, the CLI binary, and a small end-to-end trained workspace."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from mediasentry_ml import (evaluate_model, generate_dataset, make_parity_fixture,  # noqa: E402
                            train_model)

SMALL_SCENES = 24
SMALL_SEED = 77


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def mediasentry_bin() -> str:
    """Path of the CLI under test; override with MEDIASENTRY_BIN (e.g. the asan build)."""
    path = Path(os.environ.get("MEDIASENTRY_BIN", REPO_ROOT / "build" / "release" / "mediasentry"))
    if not path.is_file():
        pytest.fail(f"CLI binary not found at {path}; run scripts/build.sh first")
    return str(path)


def run_cli(binary: str, *args: str, timeout: float = 120.0, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run([binary, *args], capture_output=True, text=True, timeout=timeout, **kwargs)


@pytest.fixture(scope="session")
def cli(mediasentry_bin):
    def _run(*args: str, timeout: float = 120.0, **kwargs) -> subprocess.CompletedProcess:
        return run_cli(mediasentry_bin, *args, timeout=timeout, **kwargs)
    return _run


@pytest.fixture(scope="session")
def workspace(tmp_path_factory, cli) -> dict:
    """Small dataset -> C++ features -> trained model -> metrics, built once per test session.

    This is the same sequence scripts/train.sh runs, at a reduced size, in a temp directory.
    """
    root = tmp_path_factory.mktemp("workspace")
    dataset = root / "dataset"
    info = generate_dataset.generate(dataset, SMALL_SCENES, SMALL_SEED, quiet=True)
    features = root / "features.csv"
    proc = cli("extract-features", "--manifest", str(dataset / "manifest.csv"), "--output", str(features))
    assert proc.returncode == 0, proc.stderr
    model = root / "model.json"
    split = root / "split.json"
    assert train_model.main(["--features", str(features), "--dataset-dir", str(dataset),
                             "--model-out", str(model), "--split-out", str(split),
                             "--seed", str(SMALL_SEED)]) == 0
    metrics = root / "metrics.json"
    report = root / "evaluation.md"
    assert evaluate_model.main(["--features", str(features), "--split", str(split), "--model", str(model),
                                "--metrics-out", str(metrics), "--report-out", str(report)]) == 0
    parity = root / "parity_cases.json"
    assert make_parity_fixture.main(["--model", str(model), "--features", str(features),
                                     "--split", str(split), "--out", str(parity)]) == 0
    return {"root": root, "dataset": dataset, "info": info, "features": features, "model": model,
            "split": split, "metrics": metrics, "report": report, "parity": parity}

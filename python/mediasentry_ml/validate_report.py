"""Validates analysis reports against schemas/report.schema.json.

Usage:
    python -m mediasentry_ml.validate_report reports/demo.json [more.json ...]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

from .common import REPO_ROOT

REPORT_SCHEMA_PATH = REPO_ROOT / "schemas" / "report.schema.json"


def _reject_constant(name: str):
    raise ValueError(f"non-finite JSON constant {name}")


def load_strict(path: str | Path) -> dict:
    """Parses JSON as strict UTF-8 and rejects NaN / Infinity literals."""
    text = Path(path).read_bytes().decode("utf-8", errors="strict")
    return json.loads(text, parse_constant=_reject_constant)


def non_finite_paths(node, path: str = "") -> list[str]:
    if isinstance(node, float) and not math.isfinite(node):
        return [path]
    if isinstance(node, dict):
        return [p for k, v in node.items() for p in non_finite_paths(v, f"{path}/{k}")]
    if isinstance(node, list):
        return [p for i, v in enumerate(node) for p in non_finite_paths(v, f"{path}/{i}")]
    return []


def validate_report(report: dict) -> list[str]:
    """Returns a list of problems (empty when the report is valid)."""
    schema = json.loads(REPORT_SCHEMA_PATH.read_text())
    problems = [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}"
                for e in sorted(Draft202012Validator(schema).iter_errors(report), key=lambda e: list(e.path))]
    problems += [f"{p}: non-finite number" for p in non_finite_paths(report)]
    if not problems:
        sampled = report["frames"]["sampled"]
        if sum(c["count"] for c in report["summary"]["classes"]) != sampled:
            problems.append("summary/classes: counts do not add up to frames/sampled")
        if "frame_records" in report and len(report["frame_records"]) != sampled:
            problems.append("frame_records: length differs from frames/sampled")
        if report["config"]["include_frames"] != ("frame_records" in report):
            problems.append("frame_records: presence disagrees with config/include_frames")
    return problems


def main(argv: list[str] | None = None) -> int:
    paths = sys.argv[1:] if argv is None else argv
    if not paths:
        print(__doc__, file=sys.stderr)
        return 2
    status = 0
    for path in paths:
        try:
            problems = validate_report(load_strict(path))
        except (OSError, ValueError) as exc:
            problems = [str(exc)]
        if problems:
            status = 1
            print(f"{path}: INVALID")
            for p in problems[:20]:
                print(f"  {p}")
        else:
            print(f"{path}: valid mediasentry.report/1")
    return status


if __name__ == "__main__":
    raise SystemExit(main())

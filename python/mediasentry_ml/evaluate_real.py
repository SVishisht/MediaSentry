"""Evaluates MediaSentry on real video clips that you recorded and labelled yourself.

Input: a folder of clips and a labels file (see real/labels.example.json and
docs/REPRODUCING.md). Each clip has either

    {"file": "dark_room.mov", "whole": "dark"}             one condition for the whole clip, or
    {"file": "walk.mov", "intervals": [                    labelled stretches; the rest is usable
        {"type": "blurred", "start_seconds": 3.0, "end_seconds": 7.5}, ...]}

Interval / whole types: usable, blurred, dark, overexposed, black.

Scoring (both the trained model and the rule-based baseline, from the same per-frame features):

- Frame level: every sampled frame gets the true label of the interval it lies in (or "usable"
  outside all intervals). Frames within --margin seconds of an interval boundary, and the first
  and last --margin seconds of whole-clip labels, are skipped, because hand-marked boundaries
  and camera auto-exposure transitions are not exact.
- Interval level (clips with intervals): detected segments of the matching class against the
  labelled intervals, IoU >= 0.5, as in the synthetic temporal evaluation.

The model file and its baseline thresholds are read from --model and --metrics. Nothing is
trained or tuned on these clips.

Usage:
    python -m mediasentry_ml.evaluate_real --clips-dir real/clips --labels real/labels.json \
        --reports-dir real/reports --model models/model.json --metrics models/metrics.json \
        --bin build/release/mediasentry --out-json models/real_metrics.json \
        --out-md models/real_evaluation.md
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from . import baseline as baseline_rules
from .common import CLASSES, FEATURE_NAMES, write_json
from .evaluate_model import compute_metrics, _confusion_table, _metrics_table, _table
from .evaluate_temporal import match_intervals

TYPE_TO_CLASS = {"usable": "usable", "blurred": "blurry", "dark": "underexposed",
                 "overexposed": "overexposed", "black": "black_frame"}


def load_labels(path: Path) -> list[dict]:
    doc = json.loads(path.read_text())
    clips = doc.get("clips")
    if not isinstance(clips, list) or not clips:
        raise SystemExit(f"{path}: expected {{\"clips\": [...]}} with at least one clip")
    for c in clips:
        if "file" not in c:
            raise SystemExit(f"{path}: every clip needs a 'file'")
        if ("whole" in c) == ("intervals" in c):
            raise SystemExit(f"{path}: clip {c['file']} needs exactly one of 'whole' or 'intervals'")
        types = [c["whole"]] if "whole" in c else [iv["type"] for iv in c["intervals"]]
        for t in types:
            if t not in TYPE_TO_CLASS:
                raise SystemExit(f"{path}: clip {c['file']}: unknown type '{t}' (use {sorted(TYPE_TO_CLASS)})")
        for iv in c.get("intervals", []):
            if not iv["end_seconds"] > iv["start_seconds"]:
                raise SystemExit(f"{path}: clip {c['file']}: interval end must be after start")
    return clips


def analyze(bin_path: str, model: str, clip: Path, report: Path, config: str | None = None) -> dict:
    report.parent.mkdir(parents=True, exist_ok=True)
    extra = ["--config", config] if config else []
    proc = subprocess.run([bin_path, "analyze", str(clip), "--model", model, "--output", str(report), "--quiet", *extra],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"analyze failed for {clip} (exit {proc.returncode}): {proc.stderr.strip()}")
    return json.loads(report.read_text())


def true_label(clip: dict, t: float, t_end: float, margin: float) -> str | None:
    """True class of a frame at media time t, or None if it should be skipped."""
    if "whole" in clip:
        if t < margin or t > t_end - margin:
            return None
        return TYPE_TO_CLASS[clip["whole"]]
    for iv in clip["intervals"]:
        if abs(t - iv["start_seconds"]) < margin or abs(t - iv["end_seconds"]) < margin:
            return None
        if iv["start_seconds"] <= t <= iv["end_seconds"]:
            return TYPE_TO_CLASS[iv["type"]]
    return "usable"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips-dir", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--reports-dir", required=True)
    parser.add_argument("--model", default="models/model.json")
    parser.add_argument("--metrics", default="models/metrics.json", help="for the baseline thresholds")
    parser.add_argument("--bin", default="build/release/mediasentry")
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    parser.add_argument("--title", default="MediaSentry on real footage")
    parser.add_argument("--analyze-config", default=None, help="JSON config passed to `mediasentry analyze --config`")
    parser.add_argument("--description", default=None,
                        help="replaces the default intro paragraph (which assumes hand-labelled phone clips)")
    args = parser.parse_args(argv)

    clips = load_labels(Path(args.labels))
    metrics = json.loads(Path(args.metrics).read_text())
    thresholds = baseline_rules.BaselineThresholds(**metrics["baseline"]["thresholds"])
    y_true, y_model, y_base = [], [], []
    per_clip = []
    interval_counts = {t: {"truth": 0, "detected": 0, "matched": 0, "errors": []} for t in TYPE_TO_CLASS if t != "usable"}
    for clip in clips:
        path = Path(args.clips_dir) / clip["file"]
        if not path.is_file():
            raise SystemExit(f"missing clip {path}")
        report = analyze(args.bin, args.model, path, Path(args.reports_dir) / (Path(clip["file"]).stem + ".json"),
                         args.analyze_config)
        if report["features"]["names"] != FEATURE_NAMES:
            raise SystemExit("feature names in the report differ from this Python package")
        frames = report["frame_records"]
        t0 = report["frames"]["first_timestamp_seconds"]
        t_end = report["frames"]["analyzed_duration_seconds"]
        X = np.array([f["features"] for f in frames], dtype=np.float64)
        base_pred = baseline_rules.predict(X, thresholds)
        used = 0
        for f, bp in zip(frames, base_pred):
            label = true_label(clip, f["timestamp_seconds"] - t0, t_end, args.margin)
            if label is None:
                continue
            used += 1
            y_true.append(label)
            y_model.append(f["label"])
            y_base.append(str(bp))
        per_clip.append({"file": clip["file"], "frames_sampled": len(frames), "frames_scored": used,
                         "codec": report["media"]["codec"], "size": f"{report['media']['width']}x{report['media']['height']}",
                         "rotation_degrees": report["media"]["rotation_degrees"], "warnings": report["warnings"]})
        for iv_type, counts in interval_counts.items():
            truth = [(iv["start_seconds"], iv["end_seconds"]) for iv in clip.get("intervals", []) if iv["type"] == iv_type]
            if "whole" in clip:
                continue
            key, cls = ("black_segments", None) if iv_type == "black" else ("segments", TYPE_TO_CLASS[iv_type])
            det = [(s["start_seconds"] - t0, s["end_seconds"] - t0) for s in report[key] if cls is None or s["label"] == cls]
            m = match_intervals(det, truth)
            counts["truth"] += len(truth)
            counts["detected"] += len(det)
            counts["matched"] += len(m)
            for i, k, _ in m:
                counts["errors"] += [abs(det[i][0] - truth[k][0]), abs(det[i][1] - truth[k][1])]

    if not y_true:
        raise SystemExit("no frames could be scored (clips too short for the margin?)")
    present = [c for c in CLASSES if c in set(y_true)]
    model_m = compute_metrics(np.array(y_true), np.array(y_model))
    base_m = compute_metrics(np.array(y_true), np.array(y_base))
    from sklearn.metrics import f1_score
    for m, pred in ((model_m, y_model), (base_m, y_base)):
        m["macro_f1_present_classes"] = float(f1_score(y_true, pred, labels=present, average="macro", zero_division=0))
    intervals = {t: {"truth": c["truth"], "detected": c["detected"], "matched": c["matched"],
                     "precision": c["matched"] / c["detected"] if c["detected"] else None,
                     "recall": c["matched"] / c["truth"] if c["truth"] else None,
                     "mean_boundary_error_seconds": float(np.mean(c["errors"])) if c["errors"] else None}
                 for t, c in interval_counts.items() if c["truth"] or c["detected"]}
    out = {"schema": "mediasentry.real-eval/1", "real_footage": True, "model_version": metrics["model_version"],
           "clips": len(clips), "frames_scored": len(y_true), "margin_seconds": args.margin,
           "classes_present": present, "model": model_m, "baseline": base_m,
           "intervals": intervals, "per_clip": per_clip}
    write_json(args.out_json, out)

    intro = args.description or ("This is a small, informal test: one recording device, hand-marked boundaries, "
                                 "few clips. Treat it as a sanity check of synthetic-to-real transfer, not a benchmark.")
    source = "labelled clips" if args.description else "clips recorded and labelled by hand"
    lines = [f"# {args.title}", "",
             f"{len(clips)} {source}; {len(y_true)} sampled frames scored "
             f"(frames within {args.margin} s of a labelled boundary skipped). Model `{metrics['model_version']}`, "
             "trained on synthetic data only; nothing was tuned on these clips.", "",
             intro, "",
             _table(["", "accuracy", f"macro-F1 ({len(present)} classes present)"],
                    [["logistic regression", f"{model_m['accuracy']:.4f}", f"{model_m['macro_f1_present_classes']:.4f}"],
                     ["rule-based baseline", f"{base_m['accuracy']:.4f}", f"{base_m['macro_f1_present_classes']:.4f}"]]), "",
             "## Model", "", _metrics_table(model_m), "", _confusion_table(model_m), "",
             "## Baseline", "", _metrics_table(base_m), "", _confusion_table(base_m), ""]
    if intervals:
        lines += ["## Intervals (IoU >= 0.5)", "",
                  _table(["type", "truth", "detected", "matched", "precision", "recall", "mean boundary error (s)"],
                         [[t, str(v["truth"]), str(v["detected"]), str(v["matched"]),
                           "n/a" if v["precision"] is None else f"{v['precision']:.3f}",
                           "n/a" if v["recall"] is None else f"{v['recall']:.3f}",
                           "n/a" if v["mean_boundary_error_seconds"] is None else f"{v['mean_boundary_error_seconds']:.3f}"]
                          for t, v in intervals.items()]), ""]
    lines += ["## Clips", "", _table(["file", "codec", "size", "rotation", "frames scored"],
                                    [[c["file"], c["codec"], c["size"], str(c["rotation_degrees"]), str(c["frames_scored"])]
                                     for c in per_clip]), ""]
    Path(args.out_md).write_text("\n".join(lines))
    print(f"real footage: {len(y_true)} frames; model accuracy {model_m['accuracy']:.4f}, "
          f"baseline accuracy {base_m['accuracy']:.4f}; wrote {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

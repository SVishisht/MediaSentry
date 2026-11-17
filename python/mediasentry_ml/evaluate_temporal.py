"""Temporal ground-truth evaluation on `mediasentry synth` clips.

Compares the freeze intervals, heuristic black segments and classifier defect segments in
analysis reports with the ground-truth sidecars written by `mediasentry synth`.

A detected interval matches a ground-truth interval of the same type when their
intersection-over-union is >= 0.5 (one-to-one, best IoU first). Reported per type:
interval-level precision and recall, and the mean absolute boundary error of the matches.

Usage:
    python -m mediasentry_ml.evaluate_temporal --clips-dir data/temporal/eval \
        --tuning-dir data/temporal/tune --metrics-out models/temporal_metrics.json \
        --report-out models/temporal_evaluation.md

Every `<name>.report.json` in a directory must have a `<name>.truth.json` next to it.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .common import write_json

IOU_THRESHOLD = 0.5

# ground-truth interval type -> (report key, label filter)
DETECTORS = {
    "frozen": ("freeze_intervals", None),
    "black": ("black_segments", None),
    "blurred": ("segments", "blurry"),
    "dark": ("segments", "underexposed"),
    "overexposed": ("segments", "overexposed"),
}


def iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def match_intervals(detected: list[tuple[float, float]], truth: list[tuple[float, float]]):
    """Greedy one-to-one matching by descending IoU. Returns [(det_index, truth_index, iou)]."""
    pairs = sorted(((iou(d, t), i, k) for i, d in enumerate(detected) for k, t in enumerate(truth)),
                   reverse=True)
    used_d: set[int] = set()
    used_t: set[int] = set()
    matches = []
    for score, i, k in pairs:
        if score < IOU_THRESHOLD:
            break
        if i in used_d or k in used_t:
            continue
        used_d.add(i)
        used_t.add(k)
        matches.append((i, k, score))
    return matches


def load_pairs(directory: Path) -> list[dict]:
    clips = []
    for report_path in sorted(directory.glob("*.report.json")):
        truth_path = report_path.with_name(report_path.name.replace(".report.json", ".truth.json"))
        if not truth_path.is_file():
            raise SystemExit(f"missing ground truth for {report_path}")
        report = json.loads(report_path.read_text())
        truth = json.loads(truth_path.read_text())
        clips.append({
            "name": report_path.name.replace(".report.json", ""),
            "report": report,
            "truth": truth,
            "scenario": truth["scenario"],
            "codec": truth["encoder"]["codec"],
            "vfr": bool(truth["parameters"]["vfr"]),
            "seed": int(truth["parameters"]["seed"]),
        })
    if not clips:
        raise SystemExit(f"no *.report.json files in {directory}")
    return clips


def detected_intervals(report: dict, truth_type: str) -> list[tuple[float, float]]:
    key, label = DETECTORS[truth_type]
    return [(e["start_seconds"], e["end_seconds"]) for e in report[key]
            if label is None or e["label"] == label]


def truth_intervals(truth: dict, truth_type: str) -> list[tuple[float, float]]:
    return [(e["start_seconds"], e["end_seconds"]) for e in truth["intervals"] if e["type"] == truth_type]


def empty_counts() -> dict:
    return {"clips": 0, "truth": 0, "detected": 0, "matched": 0,
            "start_errors": [], "end_errors": [], "ious": []}


def finish(counts: dict) -> dict:
    matched = counts["matched"]
    errors = counts["start_errors"] + counts["end_errors"]
    return {
        "clips": counts["clips"],
        "truth_intervals": counts["truth"],
        "detected_intervals": counts["detected"],
        "matched": matched,
        "precision": matched / counts["detected"] if counts["detected"] else None,
        "recall": matched / counts["truth"] if counts["truth"] else None,
        "mean_start_error_seconds": sum(counts["start_errors"]) / matched if matched else None,
        "mean_end_error_seconds": sum(counts["end_errors"]) / matched if matched else None,
        "mean_boundary_error_seconds": sum(errors) / len(errors) if errors else None,
        "max_boundary_error_seconds": max(errors) if errors else None,
        "mean_iou": sum(counts["ious"]) / matched if matched else None,
    }


def evaluate(clips: list[dict]) -> dict:
    """Aggregates interval metrics over non-static clips, overall and per (codec, vfr) group."""
    overall = {t: empty_counts() for t in DETECTORS}
    groups: dict[str, dict] = defaultdict(lambda: {t: empty_counts() for t in DETECTORS})
    static = {"clips": 0, "static_scene_risk": 0, "freeze_intervals": 0, "max_confidence": 0.0}
    moving_false_freezes = 0
    moving_clips = 0
    double_reports = 0
    for clip in clips:
        report, truth = clip["report"], clip["truth"]
        if clip["scenario"] == "static":
            static["clips"] += 1
            static["static_scene_risk"] += int(report["temporal"]["static_scene_risk"])
            static["freeze_intervals"] += len(report["freeze_intervals"])
            for f in report["freeze_intervals"]:
                static["max_confidence"] = max(static["max_confidence"], f["confidence"])
            continue
        if clip["scenario"] == "moving":
            moving_clips += 1
            moving_false_freezes += len(report["freeze_intervals"])
        # A black interval must never also be reported as a freeze.
        for b in truth_intervals(truth, "black"):
            double_reports += sum(1 for f in detected_intervals(report, "frozen") if iou(f, b) > 0.0)
        group = f"{clip['codec']}{' vfr' if clip['vfr'] else ''}"
        for truth_type in DETECTORS:
            det = detected_intervals(report, truth_type)
            tru = truth_intervals(truth, truth_type)
            matches = match_intervals(det, tru)
            for counts in (overall[truth_type], groups[group][truth_type]):
                counts["clips"] += 1
                counts["truth"] += len(tru)
                counts["detected"] += len(det)
                counts["matched"] += len(matches)
                for i, k, score in matches:
                    counts["start_errors"].append(abs(det[i][0] - tru[k][0]))
                    counts["end_errors"].append(abs(det[i][1] - tru[k][1]))
                    counts["ious"].append(score)
    return {
        "overall": {t: finish(c) for t, c in overall.items()},
        "by_group": {g: {t: finish(c) for t, c in per.items()} for g, per in sorted(groups.items())},
        "moving_clips": moving_clips,
        "false_freezes_on_moving_clips": moving_false_freezes,
        "black_intervals_also_reported_as_freeze": double_reports,
        "static": static,
    }


def difference_statistics(clips: list[dict]) -> dict:
    """Signature-difference distribution of consecutive sampled frames, by ground-truth context."""
    buckets: dict[str, list[float]] = defaultdict(list)
    for clip in clips:
        frames = clip["report"].get("frame_records")
        if not frames:
            raise SystemExit(f"{clip['name']}: report has no frame_records (do not use --no-frames)")
        frozen = truth_intervals(clip["truth"], "frozen")
        black = truth_intervals(clip["truth"], "black")
        for a, b in zip(frames, frames[1:]):
            ta, tb = a["timestamp_seconds"], b["timestamp_seconds"]

            def inside(intervals):
                return any(s <= ta and tb < e for s, e in intervals)

            if clip["scenario"] == "static":
                key = "static scene"
            elif inside(frozen):
                key = "inside frozen interval"
            elif inside(black):
                key = "inside black interval"
            else:
                key = "moving content"
            buckets[key].append(b["signature_diff"])
    out = {}
    for key, values in sorted(buckets.items()):
        values.sort()
        n = len(values)
        out[key] = {"pairs": n, "min": values[0], "median": values[n // 2],
                    "p90": values[min(n - 1, (9 * n) // 10)], "max": values[-1]}
    return out


def fmt(value, digits=3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_markdown(metrics: dict) -> str:
    lines = [
        "# MediaSentry temporal ground-truth evaluation",
        "",
        "> Clips are generated by `mediasentry synth`; the ground truth comes from its sidecar files.",
        "> These numbers describe synthetic clips only.",
        "",
        "Generated by `scripts/eval_temporal.sh` (`python -m mediasentry_ml.evaluate_temporal`); "
        "machine-readable copy in `models/temporal_metrics.json`.",
        "",
        f"- Analysis settings: {metrics['analysis_settings']}",
        f"- Evaluation clips: {metrics['evaluation_clips']} (seeds {metrics['evaluation_seeds']}); "
        f"tuning clips: {metrics['tuning_clips']} (seeds {metrics['tuning_seeds']}). "
        "Thresholds were chosen on the tuning clips only.",
        f"- A detection matches a ground-truth interval at IoU >= {IOU_THRESHOLD}.",
        "",
        "## Interval metrics on the evaluation clips (all codecs)",
        "",
        "| ground-truth type | detector | truth | detected | matched | precision | recall | mean start error (s) | mean end error (s) | mean boundary error (s) | max boundary error (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    names = {"frozen": "freeze detector", "black": "heuristic black segments",
             "blurred": "classifier `blurry` segments", "dark": "classifier `underexposed` segments",
             "overexposed": "classifier `overexposed` segments"}
    ev = metrics["evaluation"]
    for t, m in ev["overall"].items():
        lines.append(f"| {t} | {names[t]} | {m['truth_intervals']} | {m['detected_intervals']} | {m['matched']} | "
                     f"{fmt(m['precision'])} | {fmt(m['recall'])} | {fmt(m['mean_start_error_seconds'])} | "
                     f"{fmt(m['mean_end_error_seconds'])} | {fmt(m['mean_boundary_error_seconds'])} | "
                     f"{fmt(m['max_boundary_error_seconds'])} |")
    lines += ["", "## Freeze and black intervals by encoder", "",
              "| group | type | clips | truth | detected | matched | precision | recall | mean boundary error (s) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for group, per in ev["by_group"].items():
        for t in ("frozen", "black"):
            m = per[t]
            if m["truth_intervals"] == 0 and m["detected_intervals"] == 0:
                continue
            lines.append(f"| {group} | {t} | {m['clips']} | {m['truth_intervals']} | {m['detected_intervals']} | "
                         f"{m['matched']} | {fmt(m['precision'])} | {fmt(m['recall'])} | "
                         f"{fmt(m['mean_boundary_error_seconds'])} |")
    s = ev["static"]
    lines += [
        "",
        "## Negative and ambiguous cases",
        "",
        f"- Moving clips: {ev['moving_clips']}; freeze intervals reported on them: "
        f"{ev['false_freezes_on_moving_clips']}.",
        f"- Black intervals that were also reported as a freeze: {ev['black_intervals_also_reported_as_freeze']}.",
        f"- Static-scene clips: {s['clips']}; `static_scene_risk` raised on {s['static_scene_risk']}; "
        f"freeze intervals reported on them: {s['freeze_intervals']} (highest confidence "
        f"{s['max_confidence']:.2f}). A static scene is indistinguishable from a frozen video for this "
        "detector, so these are reported as freezes with halved confidence plus the warning; they are "
        "not counted in the precision above.",
        "",
        "## Signature differences on the tuning clips",
        "",
        "Normalized mean absolute difference between consecutive sampled 64x36 luma signatures.",
        "",
        "| context | pairs | min | median | p90 | max |",
        "|---|---|---|---|---|---|",
    ]
    for key, d in metrics["tuning_difference_statistics"].items():
        lines.append(f"| {key} | {d['pairs']} | {d['min']:.5f} | {d['median']:.5f} | {d['p90']:.5f} | {d['max']:.5f} |")
    lines += ["", metrics["threshold_note"], ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips-dir", required=True, help="evaluation clips (reports + truth)")
    parser.add_argument("--tuning-dir", required=True, help="tuning clips (reports + truth)")
    parser.add_argument("--metrics-out", required=True)
    parser.add_argument("--report-out", required=True)
    args = parser.parse_args(argv)

    eval_clips = load_pairs(Path(args.clips_dir))
    tune_clips = load_pairs(Path(args.tuning_dir))
    eval_seeds = sorted({c["seed"] for c in eval_clips})
    tune_seeds = sorted({c["seed"] for c in tune_clips})
    if set(eval_seeds) & set(tune_seeds):
        raise SystemExit("evaluation and tuning clips share seeds; they must be disjoint")
    config = eval_clips[0]["report"]["config"]
    for clip in eval_clips + tune_clips:
        if clip["report"]["config"] != config:
            raise SystemExit(f"{clip['name']}: analysis config differs from the first clip")
    stats = difference_statistics(tune_clips)
    frozen_max = stats.get("inside frozen interval", {}).get("max")
    moving_min = stats.get("moving content", {}).get("min")
    static_max = stats.get("static scene", {}).get("max")
    note = (f"`freeze_threshold` = {config['freeze_threshold']} lies between the largest difference inside a "
            f"frozen interval ({fmt(frozen_max, 5)}) and the smallest difference of moving content "
            f"({fmt(moving_min, 5)}) on the tuning clips. `static_scene_threshold` = "
            f"{config['static_scene_threshold']} lies between the largest static-scene difference "
            f"({fmt(static_max, 5)}) and the smallest moving-content difference.")
    metrics = {
        "schema": "mediasentry.temporal-eval/1",
        "synthetic_data": True,
        "iou_threshold": IOU_THRESHOLD,
        "analysis_settings": (f"sampling {config.get('sample_fps', config.get('every_n'))} "
                              f"({config['sampling_mode']}), freeze_threshold {config['freeze_threshold']}, "
                              f"min_freeze_seconds {config['min_freeze_seconds']}, min_freeze_frames "
                              f"{config['min_freeze_frames']}, segment_min_seconds {config['segment_min_seconds']}, "
                              f"segment_gap_seconds {config['segment_gap_seconds']}"),
        "config": config,
        "evaluation_clips": len(eval_clips),
        "evaluation_seeds": f"{eval_seeds[0]}-{eval_seeds[-1]}",
        "tuning_clips": len(tune_clips),
        "tuning_seeds": f"{tune_seeds[0]}-{tune_seeds[-1]}",
        "evaluation": evaluate(eval_clips),
        "tuning_set_metrics": evaluate(tune_clips),
        "tuning_difference_statistics": stats,
        "threshold_note": note,
    }
    write_json(args.metrics_out, metrics)
    Path(args.report_out).write_text(render_markdown(metrics))
    ov = metrics["evaluation"]["overall"]
    print(f"wrote {args.metrics_out} and {args.report_out}")
    for t in ("frozen", "black"):
        print(f"  {t}: precision {fmt(ov[t]['precision'])} recall {fmt(ov[t]['recall'])} "
              f"mean boundary error {fmt(ov[t]['mean_boundary_error_seconds'])} s "
              f"({ov[t]['matched']}/{ov[t]['truth_intervals']} matched)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

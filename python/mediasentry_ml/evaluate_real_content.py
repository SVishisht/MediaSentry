"""Real camera content test, exactly as pre-registered in docs/PREREGISTRATION_REAL_CONTENT.md.

Part 1 scores the shipped model and the rule baseline on real photographs (CC0 / public-domain
images bundled with scikit-image, plus three frames of OpenCV's vtest.avi) degraded by the
dataset generator's own code, in the standard and the hard ranges.

Part 2 builds two clips from the real CCTV video vtest.avi (a clean one, and one with
FFmpeg-made blur, dark, overexposed, black and frozen stretches at known times), analyzes both
with `mediasentry analyze`, and scores them with `mediasentry_ml.evaluate_real` plus a freeze
check.

Nothing is trained or tuned here. vtest.avi is downloaded to the work directory at run time and
is never committed.

Usage (scripts/eval_real_content.sh):
    python -m mediasentry_ml.evaluate_real_content --vtest data/real_content/vtest.avi \\
        --work data/real_content --bin build/release/mediasentry
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from . import baseline as baseline_rules
from . import evaluate_real
from . import generate_dataset as gd
from .common import CLASSES, FEATURE_NAMES, VALID_LUMA_MEAN_RANGE, VALID_MIN_EDGE_DENSITY, load_feature_table, write_json
from .evaluate_model import _confusion_table, _metrics_table, _table, compute_metrics
from .evaluate_temporal import match_intervals
from .export_model import load_model_json, predict_labels

SEED = 20261120
PHOTOS = ["brick", "camera", "chelsea", "coffee", "coins", "grass", "gravel", "rocket", "text"]
TEXTURE_PHOTOS = {"brick", "grass", "gravel"}
VTEST_STILL_FRAMES = [100, 400, 700]
CLIP_FRAMES = 600
CLIP_FPS = 10
FREEZE = (52.0, 56.0)
DEFECTS = [  # (label type, start s, end s, FFmpeg filter), fixed by the pre-registration
    ("blurred", 8.0, 14.0, "gblur=sigma=4"),
    ("dark", 20.0, 26.0, "lutyuv=y='16+(val-16)*0.30'"),
    ("overexposed", 32.0, 38.0, "lutyuv=y='clip(16+(val-16)*2.6+40,16,235)'"),
    ("black", 44.0, 48.0, "lutyuv=y=16:u=128:v=128"),
]


def prepare(img: np.ndarray) -> np.ndarray:
    """Three channels, longer side 640 px (bicubic up, area down); no crop, no exposure change."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    h, w = img.shape[:2]
    scale = 640.0 / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(img, size, interpolation=interp)


def load_sources(vtest: Path) -> list[tuple[str, np.ndarray, int]]:
    import skimage.data as skd

    out = []
    for name in PHOTOS:
        rgb = getattr(skd, name)()
        img = rgb if rgb.ndim == 2 else cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2BGR)
        out.append((name, img, max(img.shape[:2])))
    cap = cv2.VideoCapture(str(vtest))
    frames = {}
    i = 0
    while i <= max(VTEST_STILL_FRAMES):
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f"{vtest}: could not read frame {i}")
        if i in VTEST_STILL_FRAMES:
            frames[i] = frame
        i += 1
    cap.release()
    out += [(f"vtest_f{i}", frames[i], 768) for i in VTEST_STILL_FRAMES]
    return out


def write_manifest(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=gd.MANIFEST_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def extract(bin_path: str, manifest: Path, out: Path) -> None:
    proc = subprocess.run([bin_path, "extract-features", "--manifest", str(manifest), "--output", str(out)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"extract-features failed: {proc.stderr.strip()}")


def score(y_true, y_pred) -> dict:
    return compute_metrics(np.asarray(y_true), np.asarray(y_pred))


def part1(sources, work: Path, bin_path: str, model: dict, thresholds) -> dict:
    clean_dir = work / "photos" / "clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    clean_rows, prepared = [], {}
    for name, img, native in sources:
        p = prepare(img)
        prepared[name] = (p, native)
        cv2.imwrite(str(clean_dir / f"{name}.png"), p)
        clean_rows.append({"image_path": f"clean/{name}.png", "scene_id": name, "family": "real", "label": "usable",
                           "severity": "0", "defect_kind": "clean", "seed": "0", "generator_version": "real"})
    write_manifest(work / "photos" / "clean_manifest.csv", clean_rows)
    extract(bin_path, work / "photos" / "clean_manifest.csv", work / "photos" / "clean_features.csv")
    clean = load_feature_table(work / "photos" / "clean_features.csv")
    edge, luma = FEATURE_NAMES.index("edge_density"), FEATURE_NAMES.index("luma_mean")
    lo, hi = VALID_LUMA_MEAN_RANGE
    validity = {}
    for i, sid in enumerate(clean.scene_ids):
        e, m = clean.X[i, edge], clean.X[i, luma]
        reason = None
        if e < VALID_MIN_EDGE_DENSITY:
            reason = f"edge_density {e:.4f} < {VALID_MIN_EDGE_DENSITY}"
        elif not lo <= m <= hi:
            reason = f"luma_mean {m:.3f} outside [{lo}, {hi}]"
        validity[str(sid)] = {"edge_density": float(e), "luma_mean": float(m), "excluded": reason}
    kept = [n for n, _, _ in sources if validity[n]["excluded"] is None]

    results = {}
    for hard in (False, True):
        tag = "hard" if hard else "standard"
        rows = []
        img_dir = work / "photos" / tag
        img_dir.mkdir(parents=True, exist_ok=True)
        for idx, name in enumerate(kept):
            p, _ = prepared[name]
            clean_f = p.astype(np.float32) / 255.0  # the generator works on float32 BGR in [0, 1]
            for label, v, kind, severity, vseed, img in gd.scene_variants(clean_f, SEED, idx, gd.VARIANTS_PER_CLASS, hard):
                fn = f"{name}_{label}_{v}.png"
                cv2.imwrite(str(img_dir / fn), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                fam = "texture_photo" if name in TEXTURE_PHOTOS else ("cctv_frame" if name.startswith("vtest") else "photo")
                rows.append({"image_path": f"{tag}/{fn}", "scene_id": name, "family": fam, "label": label,
                             "severity": f"{severity:.4f}", "defect_kind": kind, "seed": str(vseed),
                             "generator_version": gd.GENERATOR_VERSION})
        write_manifest(work / "photos" / f"{tag}_manifest.csv", rows)
        extract(bin_path, work / "photos" / f"{tag}_manifest.csv", work / "photos" / f"{tag}_features.csv")
        t = load_feature_table(work / "photos" / f"{tag}_features.csv")
        ym = predict_labels(model, t.X)
        yb = baseline_rules.predict(t.X, thresholds)
        texture = np.isin(t.scene_ids, list(TEXTURE_PHOTOS))
        per_photo = {}
        for name in kept:
            mask = (t.scene_ids == name) & (t.labels == "usable")
            per_photo[name] = {"usable_recall_model": float(np.mean(ym[mask] == "usable")),
                               "usable_recall_baseline": float(np.mean(yb[mask] == "usable")),
                               "usable_predicted_as_model": sorted(set(ym[mask].tolist()) - {"usable"}),
                               "accuracy_model": float(np.mean(ym[t.scene_ids == name] == t.labels[t.scene_ids == name]))}
        results[tag] = {
            "n_images": int(len(t)),
            "model": score(t.labels, ym), "baseline": score(t.labels, yb),
            "texture_photos": {"model": score(t.labels[texture], ym[texture]),
                               "baseline": score(t.labels[texture], yb[texture])},
            "other": {"model": score(t.labels[~texture], ym[~texture]),
                      "baseline": score(t.labels[~texture], yb[~texture])},
            "per_photo": per_photo,
        }
    return {"sources": {n: {"native_long_side": prepared[n][1], **validity[n]} for n, _, _ in sources},
            "kept": kept, **results}


def build_clip(vtest: Path, out: Path, defects: bool) -> None:
    cap = cv2.VideoCapture(str(vtest))
    frames = []
    for _ in range(CLIP_FRAMES):
        ok, f = cap.read()
        if not ok:
            raise SystemExit(f"{vtest}: shorter than {CLIP_FRAMES} frames")
        frames.append(f)
    cap.release()
    if defects:
        a, b = int(FREEZE[0] * CLIP_FPS), int(FREEZE[1] * CLIP_FPS)
        for i in range(a, b):
            frames[i] = frames[a]
    h, w = frames[0].shape[:2]
    vf = ["format=yuv420p"]
    if defects:
        vf += [f"{flt}:enable='between(t,{s},{e})'" for _, s, e, flt in DEFECTS]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", str(CLIP_FPS), "-i", "-", "-vf", ",".join(vf), "-c:v", "libx264", "-crf", "18",
           "-pix_fmt", "yuv420p", str(out)]
    proc = subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed: {proc.stderr.decode().strip()}")


def part2(vtest: Path, work: Path, bin_path: str, model_path: str, metrics_path: str, out_prefix: Path) -> dict:
    clips = work / "video"
    clips.mkdir(parents=True, exist_ok=True)
    build_clip(vtest, clips / "vtest_clean.mp4", False)
    build_clip(vtest, clips / "vtest_defects.mp4", True)
    labels = {"clips": [
        {"file": "vtest_clean.mp4", "whole": "usable"},
        {"file": "vtest_defects.mp4", "intervals": [
            {"type": t, "start_seconds": s, "end_seconds": e} for t, s, e, _ in DEFECTS]},
    ]}
    (clips / "labels.json").write_text(json.dumps(labels, indent=2))
    evaluate_real.main([
        "--clips-dir", str(clips), "--labels", str(clips / "labels.json"), "--reports-dir", str(clips / "reports"),
        "--model", model_path, "--metrics", metrics_path, "--bin", bin_path,
        "--out-json", str(out_prefix.with_suffix(".json")), "--out-md", str(out_prefix.with_suffix(".md")),
        "--title", "MediaSentry on real CCTV video with known defects",
        "--description", "Real camera content (OpenCV's vtest.avi, a fixed CCTV view of people walking) with "
                         "defects added by FFmpeg filters at known times, as pre-registered in "
                         "docs/PREREGISTRATION_REAL_CONTENT.md. The defects are made by code; the content is real.",
    ])
    freeze = {}
    for name, truth in (("vtest_clean", []), ("vtest_defects", [FREEZE])):
        rep = json.loads((clips / "reports" / f"{name}.json").read_text())
        t0 = rep["frames"]["first_timestamp_seconds"]
        det = [(f["start_seconds"] - t0, f["end_seconds"] - t0) for f in rep["freeze_intervals"]]
        m = match_intervals(det, truth)
        freeze[name] = {"truth": [list(x) for x in truth], "detected": [list(x) for x in det],
                        "confidences": [f["confidence"] for f in rep["freeze_intervals"]],
                        "matched": len(m),
                        "boundary_errors_seconds": [e for i, k, _ in m for e in (abs(det[i][0] - truth[k][0]),
                                                                                  abs(det[i][1] - truth[k][1]))],
                        "static_scene_risk": rep["temporal"]["static_scene_risk"],
                        "median_difference_outside_freezes": rep["temporal"]["median_difference_outside_freezes"],
                        "warnings": rep["warnings"]}
    return {"frame_scores": json.loads(out_prefix.with_suffix(".json").read_text()), "freeze": freeze}


def f4(x) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def render(res: dict) -> str:
    p1, p2 = res["photos"], res["video"]
    L = ["# MediaSentry on real camera content", "",
         "Pre-registered in `docs/PREREGISTRATION_REAL_CONTENT.md` (committed before any scoring). "
         f"Model `{res['model_version']}`, trained on synthetic images only; nothing here was tuned. "
         "The pictures are real; the defects are added by code with known parameters, so labels are exact. "
         "This is not a test of defects produced by a real camera (that is the phone test in "
         "`docs/REPRODUCING.md`).", "",
         "## Part 1: real photographs", "",
         "Sources (prepared to a 640 px longer side; `native` is the original longer side, so values "
         "below 640 were enlarged):", "",
         _table(["image", "native px", "clean edge_density", "clean luma_mean", "used"],
                [[n, str(v["native_long_side"]), f"{v['edge_density']:.4f}", f"{v['luma_mean']:.3f}",
                  "yes" if v["excluded"] is None else f"no: {v['excluded']}"] for n, v in p1["sources"].items()]), ""]
    for tag in ("standard", "hard"):
        r = p1[tag]
        L += [f"### {tag.capitalize()} ranges ({r['n_images']} images)", "",
              _table(["subset", "model macro-F1", "baseline macro-F1", "model accuracy", "baseline accuracy"],
                     [[name, f4(r_[0]["model"]["macro_f1"]), f4(r_[0]["baseline"]["macro_f1"]),
                       f4(r_[0]["model"]["accuracy"]), f4(r_[0]["baseline"]["accuracy"])]
                      for name, r_ in (("all", (r,)), ("texture photos (brick, grass, gravel)", (r["texture_photos"],)),
                                       ("other photos and CCTV frames", (r["other"],)))]), "",
              "Model:", "", _metrics_table(r["model"]), "", _confusion_table(r["model"]), "",
              "Usable images per source (4 each):", "",
              _table(["image", "model usable recall", "baseline usable recall", "model calls them"],
                     [[n, f"{v['usable_recall_model']:.2f}", f"{v['usable_recall_baseline']:.2f}",
                       ", ".join(v["usable_predicted_as_model"]) or "-"] for n, v in r["per_photo"].items()]), ""]
    fs, fz = p2["frame_scores"], p2["freeze"]
    L += ["## Part 2: real CCTV video", "",
          "Two 60 s clips from `vtest.avi` (768x576, 10 fps): clean, and with FFmpeg-made defects at "
          "8-14 s blur, 20-26 s dark, 32-38 s overexposed, 44-48 s black, 52-56 s frozen. "
          "Full frame-level tables: `models/real_content_video.md`.", "",
          _table(["", "accuracy", f"macro-F1 ({len(fs['classes_present'])} classes present)"],
                 [["model", f4(fs["model"]["accuracy"]), f4(fs["model"]["macro_f1_present_classes"])],
                  ["baseline", f4(fs["baseline"]["accuracy"]), f4(fs["baseline"]["macro_f1_present_classes"])]]), "",
          _confusion_table(fs["model"]), "",
          "Defect intervals (IoU >= 0.5):", "",
          _table(["type", "truth", "detected", "matched", "mean boundary error (s)"],
                 [[t, str(v["truth"]), str(v["detected"]), str(v["matched"]),
                   "n/a" if v["mean_boundary_error_seconds"] is None else f"{v['mean_boundary_error_seconds']:.3f}"]
                  for t, v in fs["intervals"].items()]), "",
          "Freeze detection:", "",
          _table(["clip", "truth", "detected (s)", "matched", "boundary errors (s)", "static_scene_risk"],
                 [[n, str(v["truth"]), ", ".join(f"{a:.1f}-{b:.1f}" for a, b in v["detected"]) or "none",
                   str(v["matched"]), ", ".join(f"{e:.2f}" for e in v["boundary_errors_seconds"]) or "-",
                   str(v["static_scene_risk"]).lower()] for n, v in fz.items()]), ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vtest", required=True)
    ap.add_argument("--work", default="data/real_content")
    ap.add_argument("--bin", default="build/release/mediasentry")
    ap.add_argument("--model", default="models/model.json")
    ap.add_argument("--metrics", default="models/metrics.json")
    ap.add_argument("--out-json", default="models/real_content_metrics.json")
    ap.add_argument("--out-md", default="models/real_content_evaluation.md")
    ap.add_argument("--video-prefix", default="models/real_content_video")
    a = ap.parse_args(argv)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    model = load_model_json(a.model)
    metrics = json.loads(Path(a.metrics).read_text())
    thresholds = baseline_rules.BaselineThresholds(**metrics["baseline"]["thresholds"])
    res = {"schema": "mediasentry.real-content-eval/1", "preregistration": "docs/PREREGISTRATION_REAL_CONTENT.md",
           "model_version": model["model_version"], "seed": SEED, "classes": CLASSES,
           "photos": part1(load_sources(Path(a.vtest)), work, a.bin, model, thresholds),
           "video": part2(Path(a.vtest), work, a.bin, a.model, a.metrics, Path(a.video_prefix))}
    write_json(a.out_json, res)
    Path(a.out_md).write_text(render(res))
    s, h = res["photos"]["standard"], res["photos"]["hard"]
    print(f"photos standard: model {s['model']['macro_f1']:.4f} / baseline {s['baseline']['macro_f1']:.4f}; "
          f"hard: model {h['model']['macro_f1']:.4f} / baseline {h['baseline']['macro_f1']:.4f}; wrote {a.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

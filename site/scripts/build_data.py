"""Builds the data the landing page shows, from the repository's own result files.

Run from the repository root (scripts/site.sh does this):
    PYTHONPATH=python .venv/bin/python site/scripts/build_data.py

Writes
  site/src/data/facts.json     every number on the page, each with the file it came from
  site/src/data/timeline.json  per-frame labels of reports/demo_report.json (scripts/demo.sh)
  site/src/data/demo_report.html  the HTML report of the same run
  site/src/assets/demo_atlas.jpg  thumbnails of the sampled frames of reports/demo_clip.mp4
  site/src/data/slider.json    real model output for a photo at a grid of blur / brightness
  site/src/assets/photo.jpg    that photo (scikit-learn's china.jpg, CC BY 2.0, danielbuechele), 640 px wide

Nothing here is estimated: the slider grid is rendered in Python, measured by the C++
`mediasentry extract-features`, and classified with the shipped model (models/model.json),
which matches the C++ inference to 1e-9 (tests/cpp/test_model.cpp).
"""

from __future__ import annotations

import csv
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from mediasentry_ml.common import load_feature_table
from mediasentry_ml.export_model import load_model_json, predict_proba
from mediasentry_ml.generate_dataset import MANIFEST_COLUMNS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site" / "src" / "data"
BIN = ROOT / "build" / "release" / "mediasentry"
SIGMAS = [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8]
GAINS = [0.02, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]


def load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def facts() -> dict:
    m = load("models/metrics.json")
    t = load("models/temporal_metrics.json")
    bench = load("bench/results/matrix_720p_every_frame.json")
    by_t = {c["threads"]: c for c in bench["configurations"]}
    mac = load("bench/results/macos/matrix_720p_every_frame.json")
    mac_t = {c["threads"]: c for c in mac["configurations"]}

    def video(rel: str) -> dict:
        r = load(rel)
        fs = r["video"]["frame_scores"]
        cm = fs["model"]["confusion_matrix"]["rows_true_cols_predicted"]
        iv = fs["intervals"]
        return {"file": rel, "frames": fs["frames_scored"], "accuracy": fs["model"]["accuracy"],
                "clean_usable": cm[0][0], "clean_total": sum(cm[0]),
                "defects_found": sum(v["matched"] for v in iv.values()), "defects_total": sum(v["truth"] for v in iv.values()),
                "planted_freezes_found": sum(v["matched"] for v in r["video"]["freeze"].values()),
                "false_freezes_clean": sum(len(v["detected"]) for k, v in r["video"]["freeze"].items() if k.endswith("_clean")),
                "clean_clips": sum(1 for k in r["video"]["freeze"] if k.endswith("_clean"))}

    sets = [
        ("A CCTV camera", "1 video, 2 clips", "models/archive/v2/real_content.json", "models/real_content.json", "used to find the problem"),
        ("A defocused close-up", "1 video, 2 clips", "models/archive/v2/real_content_fresh.json", "models/real_content_fresh.json", "used to choose settings"),
        ("Car park, bottles, produce", "3 videos, 6 clips", "models/archive/v2/real_content_retest.json", "models/real_content_retest.json", "used to choose settings"),
        ("Shop, car park, warehouse", "3 videos, 6 clips", "models/real_content_final_off.json", "models/real_content_final.json", "never seen before the test"),
    ]
    real = [{"name": n, "what": w, "role": role, "off": video(off), "on": video(on)} for n, w, off, on, role in sets]
    photos = load("models/real_content.json")["photos"]["standard"]
    return {
        "model_version": m["model_version"],
        "real_video": {"sets": real},
        "real_photos": {"source": "models/real_content.json", "images": photos["n_images"], "macro_f1": photos["model"]["macro_f1"]},
        "synthetic": {
            "source": "models/metrics.json",
            "test_images": m["test"]["n_samples"], "test_macro_f1": m["test"]["macro_f1"],
            "baseline_test_macro_f1": m["baseline"]["test"]["macro_f1"],
            "hard_macro_f1": m["hard_set"]["model"]["macro_f1"],
            "baseline_hard_macro_f1": m["hard_set"]["baseline"]["macro_f1"],
            "images": m["dataset"]["images_total"], "scenes": m["dataset"]["scenes_total"],
        },
        "temporal": {"source": "models/temporal_metrics.json", "clips": t["evaluation_clips"],
                     "overall": t["evaluation"]["overall"],
                     "false_freezes_on_moving_clips": t["evaluation"]["false_freezes_on_moving_clips"]},
        "speed": {
            "source": "bench/results/matrix_720p_every_frame.json",
            "cpu": bench["system"]["cpu_model"], "cores": bench["system"]["logical_cores"],
            "fps_2t": by_t[2]["processing_fps"]["median"], "realtime_2t": by_t[2]["realtime_factor"]["median"],
        },
        "speed_mac": {
            "source": "bench/results/macos/matrix_720p_every_frame.json",
            "cpu": mac["system"]["cpu_model"],
            "fps_2t": mac_t[2]["processing_fps"]["median"], "realtime_2t": mac_t[2]["realtime_factor"]["median"],
        },
    }


def timeline() -> dict:
    r = load("reports/demo_report.json")
    truth = load("reports/demo_clip.truth.json")
    frames = [{"t": round(f["timestamp_seconds"], 2), "label": f["label"],
               "p": [round(p, 4) for p in f["probabilities"]], "black": f["black"]} for f in r["frame_records"]]
    # Thumbnail atlas: the decoded frame behind every sampled record, in order.
    cols, tw, th = 10, 224, 126
    wanted = {f["frame_index"]: k for k, f in enumerate(r["frame_records"])}
    rows = -(-len(wanted) // cols)
    atlas = np.zeros((rows * th, cols * tw, 3), np.uint8)
    cap = cv2.VideoCapture(str(ROOT / "reports" / "demo_clip.mp4"))
    idx = 0
    while wanted:
        ok, img = cap.read()
        if not ok:
            raise SystemExit("demo_clip.mp4 ended before every sampled frame was found")
        if idx in wanted:
            k = wanted.pop(idx)
            y, x = (k // cols) * th, (k % cols) * tw
            atlas[y:y + th, x:x + tw] = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        idx += 1
    cap.release()
    cv2.imwrite(str(ROOT / "site" / "src" / "assets" / "demo_atlas.jpg"), atlas, [cv2.IMWRITE_JPEG_QUALITY, 60])
    (OUT / "demo_report.html").write_text((ROOT / "reports" / "demo_report.html").read_text())
    return {"source": "reports/demo_report.json (scripts/demo.sh)", "duration": r["frames"]["analyzed_duration_seconds"],
            "classes": r["model"]["classes"], "frames": frames,
            "segments": [{"label": s["label"], "start": s["start_seconds"], "end": s["end_seconds"],
                          "p": round(s["mean_probability"], 3)} for s in r["segments"]],
            "freezes": [{"start": f["start_seconds"], "end": f["end_seconds"], "confidence": round(f["confidence"], 2)}
                        for f in r["freeze_intervals"]],
            "black": [{"start": b["start_seconds"], "end": b["end_seconds"]} for b in r["black_segments"]],
            "truth": [{"type": iv["type"], "start": iv["start_seconds"], "end": iv["end_seconds"]} for iv in truth["intervals"]],
            "atlas": {"columns": cols, "tile_width": tw, "tile_height": th},
            "elapsed": r["performance"]["wall_seconds"], "threads": r["performance"]["threads"]}


def slider() -> dict:
    from sklearn.datasets import load_sample_image

    rgb = load_sample_image("china.jpg")  # 427x640, CC BY 2.0, danielbuechele on Flickr
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    assets = ROOT / "site" / "src" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(assets / "photo.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    base = bgr.astype(np.float32) / 255.0
    model = load_model_json(ROOT / "models" / "model.json")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rows, keys = [], []
        for si, s in enumerate(SIGMAS):
            blurred = cv2.GaussianBlur(base, (0, 0), s) if s > 0 else base
            for gi, g in enumerate(GAINS):
                img = np.clip(blurred * g, 0, 1)  # same as CSS brightness(g) on the shown image
                name = f"s{si}_g{gi}.png"
                cv2.imwrite(str(tmp / name), (img * 255 + 0.5).astype(np.uint8))
                rows.append({"image_path": name, "scene_id": "photo", "family": "demo", "label": "usable",
                             "severity": "0", "defect_kind": "demo", "seed": "0", "generator_version": "demo"})
                keys.append((si, gi))
        with open(tmp / "m.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        subprocess.run([str(BIN), "extract-features", "--manifest", str(tmp / "m.csv"),
                        "--output", str(tmp / "f.csv")], check=True, capture_output=True)
        table = load_feature_table(tmp / "f.csv")
    P = predict_proba(model, table.X)
    grid = [[None] * len(GAINS) for _ in SIGMAS]
    for (si, gi), p, x in zip(keys, P, table.X):
        grid[si][gi] = {"p": [round(float(v), 4) for v in p], "label": model["classes"][int(np.argmax(p))],
                        "lap": round(float(x[0]), 1), "luma": round(float(x[2]), 3)}
    return {"source": "C++ extract-features + models/model.json on scikit-learn china.jpg (CC BY 2.0, danielbuechele)",
            "model_version": model["model_version"], "classes": model["classes"],
            "sigmas": SIGMAS, "gains": GAINS, "grid": grid, "width": int(bgr.shape[1]), "height": int(bgr.shape[0])}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / "site" / "src" / "assets").mkdir(parents=True, exist_ok=True)
    for name, fn in (("facts", facts), ("timeline", timeline), ("slider", slider)):
        (OUT / f"{name}.json").write_text(json.dumps(fn(), indent=1))
        print(f"wrote site/src/data/{name}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Measures the luma fast path against the BGR path (docs/PREREGISTRATION_V2.md, section 4).

Every clip is analyzed twice with the same model: --tuning luma_fast_path=0 (YUV -> BGR ->
BT.601 grey) and --tuning luma_fast_path=1 (sws_scale writes the Y plane as 8-bit grey). The
sampled frames are identical in both runs, so they are compared one to one.

Acceptance (fixed in advance): label agreement >= 99% of sampled frames, and mean absolute
difference of luma_mean <= 0.01.

Usage:
    python -m mediasentry_ml.fastpath_parity --bin build/release/mediasentry --model models/model.json \
        --clips data/temporal/eval/*.mp4 build/release/test_media/*.mp4 \
        --out-json models/fastpath_parity.json --out-md models/fastpath_parity.md
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import FEATURE_NAMES, write_json

MIN_LABEL_AGREEMENT = 0.99
MAX_LUMA_MEAN_ABS_DIFF = 0.01


def run(bin_path: str, model: str, clip: str, fast: bool, out: Path) -> dict:
    proc = subprocess.run([bin_path, "analyze", clip, "--model", model, "--output", str(out), "--quiet",
                           "--threads", "2", "--tuning", f"luma_fast_path={1 if fast else 0}"],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"analyze failed on {clip}: {proc.stderr.strip()}")
    return json.loads(out.read_text())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args(argv)

    total = agree = 0
    luma_idx = FEATURE_NAMES.index("luma_mean")
    abs_diff = defaultdict(list)          # feature -> |fast - bgr|
    rel_diff = defaultdict(list)          # feature -> |fast - bgr| / max(|bgr|, eps)
    by_group: dict[str, dict] = defaultdict(lambda: {"clips": 0, "frames": 0, "agree": 0, "luma": []})
    disagreements = []
    with tempfile.TemporaryDirectory() as tmp:
        for clip in sorted(set(args.clips)):
            a = run(args.bin, args.model, clip, False, Path(tmp) / "bgr.json")
            b = run(args.bin, args.model, clip, True, Path(tmp) / "luma.json")
            fa, fb = a["frame_records"], b["frame_records"]
            if [f["frame_index"] for f in fa] != [f["frame_index"] for f in fb]:
                raise SystemExit(f"{clip}: the two runs sampled different frames")
            media = a["media"]
            group = f"{media['codec']} {media['pixel_format']} {media['color_range']} {media['color_space']}"
            g = by_group[group]
            g["clips"] += 1
            for x, y in zip(fa, fb):
                total += 1
                g["frames"] += 1
                same = x["label"] == y["label"]
                agree += same
                g["agree"] += same
                if not same and len(disagreements) < 20:
                    disagreements.append({"clip": Path(clip).name, "t": x["timestamp_seconds"],
                                          "bgr": x["label"], "luma": y["label"]})
                for k, name in enumerate(FEATURE_NAMES):
                    d = abs(y["features"][k] - x["features"][k])
                    abs_diff[name].append(d)
                    rel_diff[name].append(d / max(abs(x["features"][k]), 1e-9))
                g["luma"].append(abs(y["features"][luma_idx] - x["features"][luma_idx]))
    agreement = agree / total
    luma_mad = float(np.mean(abs_diff["luma_mean"]))
    accepted = agreement >= MIN_LABEL_AGREEMENT and luma_mad <= MAX_LUMA_MEAN_ABS_DIFF
    features = {n: {"mean_abs_diff": float(np.mean(abs_diff[n])), "max_abs_diff": float(np.max(abs_diff[n])),
                    "median_rel_diff": float(np.median(rel_diff[n]))} for n in FEATURE_NAMES}
    groups = {k: {"clips": v["clips"], "frames": v["frames"], "label_agreement": v["agree"] / v["frames"],
                  "luma_mean_mean_abs_diff": float(np.mean(v["luma"]))} for k, v in sorted(by_group.items())}
    out = {"schema": "mediasentry.fastpath-parity/1", "rule": {
               "min_label_agreement": MIN_LABEL_AGREEMENT, "max_luma_mean_abs_diff": MAX_LUMA_MEAN_ABS_DIFF},
           "clips": len(set(args.clips)), "frames": total, "label_agreement": agreement,
           "luma_mean_mean_abs_diff": luma_mad, "accepted": accepted, "features": features,
           "by_stream_type": groups, "first_disagreements": disagreements}
    write_json(args.out_json, out)
    lines = ["# Luma fast path parity", "",
             f"{out['clips']} clips, {total} sampled frames, each analyzed with the BGR path and with the luma fast path "
             "(same model, same sampled frames). Rule fixed in docs/PREREGISTRATION_V2.md section 4.", "",
             f"- Label agreement: **{agreement:.4f}** (required >= {MIN_LABEL_AGREEMENT})",
             f"- Mean |luma_mean difference|: **{luma_mad:.5f}** (required <= {MAX_LUMA_MEAN_ABS_DIFF})",
             f"- Result: **{'accepted' if accepted else 'rejected'}**", "",
             "| stream type | clips | frames | label agreement | mean abs luma_mean diff |", "|---|---|---|---|---|"]
    lines += [f"| {k} | {v['clips']} | {v['frames']} | {v['label_agreement']:.4f} | {v['luma_mean_mean_abs_diff']:.5f} |"
              for k, v in groups.items()]
    lines += ["", "| feature | mean abs diff | max abs diff | median relative diff |", "|---|---|---|---|"]
    lines += [f"| {n} | {v['mean_abs_diff']:.6g} | {v['max_abs_diff']:.6g} | {v['median_rel_diff']:.4g} |"
              for n, v in features.items()]
    Path(args.out_md).write_text("\n".join(lines) + "\n")
    print(f"fast path: {total} frames, label agreement {agreement:.4f}, luma_mean MAD {luma_mad:.5f} -> "
          f"{'ACCEPTED' if accepted else 'REJECTED'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

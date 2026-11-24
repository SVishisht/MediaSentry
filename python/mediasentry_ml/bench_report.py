"""Renders bench/results/*.json (written by `mediasentry bench`) as Markdown tables.

Usage:
    python -m mediasentry_ml.bench_report --results-dir bench/results --out bench/results/summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MIB = 1024.0 * 1024.0

OPTIMIZATIONS = [
    ("opt_fused_convert", "Fused convert+scale (one `sws_scale` call) vs native-size convert + `cv::resize`",
     "every frame, 1 thread"),
    ("opt_sampled_only", "Convert only sampled frames vs convert every decoded frame", "5 fps sampling, 1 thread"),
    ("opt_frame_pool", "Frame-buffer pool vs one allocation per sampled frame", "every frame, 2 threads"),
    ("opt_opencv_threads", "OpenCV internal threads limited to 1 vs left at default", "every frame, 2 threads"),
    ("opt_luma_fast_path", "Luma fast path (sws_scale writes grey) vs YUV -> BGR -> grey", "every frame"),
    ("opt_hwaccel", "VideoToolbox hardware decoding vs software decoding (macOS only)", "every frame, 1 thread"),
    ("opt_convert_in_workers", "Convert/scale in the worker threads vs on the decode thread", "every frame"),
]


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def sampling_text(config: dict) -> str:
    if config["sampling_mode"] == "every_n":
        return "every frame" if config["every_n"] == 1 else f"every {config['every_n']} frames"
    return f"{config['sample_fps']:g} fps by timestamp"


def spread(d: dict, digits: int = 1) -> str:
    return f"{d['median']:.{digits}f} ({d['min']:.{digits}f}-{d['max']:.{digits}f})"


def matrix_table(bench: dict) -> list[str]:
    media = bench["input"]["media"]
    lines = [
        f"### {bench['input']['file_name']}: {media['width']}x{media['height']} {media['codec']}, "
        f"{media['duration_seconds']:.0f} s, {sampling_text(bench['config'])}",
        "",
        f"Command: `{bench['command']}`",
        "",
        "| threads | decode-only fps | processing fps | sampled frames/s | realtime factor | wall s | peak RSS MiB |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in bench["configurations"]:
        lines.append(f"| {c['threads']} | {spread(c['decode_only_fps'])} | {spread(c['processing_fps'])} | "
                     f"{spread(c['sampled_fps'])} | {spread(c['realtime_factor'], 2)} | "
                     f"{spread(c['wall_seconds'], 3)} | {c['peak_rss_bytes'] / MIB:.1f} |")
    lines += ["", "Stage time (median, seconds of thread time summed over threads):", "",
              "| threads | decode | convert/scale | features | inference | temporal | report write | sum | wall |",
              "|---|---|---|---|---|---|---|---|---|"]
    for c in bench["configurations"]:
        s = c["stage_seconds_median"]
        total = sum(s.values())
        lines.append(f"| {c['threads']} | {s['decode']:.3f} | {s['convert_scale']:.3f} | {s['features']:.3f} | "
                     f"{s['inference']:.4f} | {s['temporal']:.3f} | {s['report_write']:.3f} | {total:.3f} | "
                     f"{c['wall_seconds']['median']:.3f} |")
    lines.append("")
    return lines


def optimization_rows(results: Path) -> list[str]:
    lines = ["| optimization | configuration | off: processing fps | on: processing fps | change | "
             "off: wall s | on: wall s | off: peak RSS MiB | on: peak RSS MiB |",
             "|---|---|---|---|---|---|---|---|---|"]
    for stem, title, setup in OPTIMIZATIONS:
        off, on = load(results / f"{stem}_off.json"), load(results / f"{stem}_on.json")
        if off is None or on is None:
            continue
        # One row per thread count (pairs measured at several thread counts get several rows).
        for a, b in zip(off["configurations"], on["configurations"]):
            change = (b["processing_fps"]["median"] / a["processing_fps"]["median"] - 1.0) * 100.0
            row_setup = setup
            if "thread" not in setup:
                row_setup = f"{setup}, {a['threads']} thread{'s' if a['threads'] != 1 else ''}"
            if b.get("hwaccel_requested", "none") != "none":
                # Say which decoder really ran: a silent software fallback must not look like a result.
                row_setup = f"{row_setup}; decoder used: {b.get('hwaccel_used', 'unknown')}"
            lines.append(f"| {title} | {row_setup} | {spread(a['processing_fps'])} | {spread(b['processing_fps'])} | "
                         f"{change:+.1f}% | {a['wall_seconds']['median']:.3f} | {b['wall_seconds']['median']:.3f} | "
                         f"{a['peak_rss_bytes'] / MIB:.1f} | {b['peak_rss_bytes'] / MIB:.1f} |")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    results = Path(args.results_dir)
    matrices = [b for b in (load(p) for p in sorted(results.glob("matrix_*.json"))) if b]
    if not matrices:
        raise SystemExit(f"no matrix_*.json in {results}")
    system = matrices[0]["system"]
    first = matrices[0]
    lines = [
        "# MediaSentry benchmark results",
        "",
        "Generated by `scripts/bench.sh` (`python -m mediasentry_ml.bench_report`). Values are "
        f"medians of {first['repeat']} runs after {first['warmup']} warm-up, with (min-max).",
        "",
        "## Environment",
        "",
        f"- OS: {system['os']} ({system['kernel']}, {system['machine']})",
        f"- CPU: {system['cpu_model']}, {system['logical_cores']} logical cores",
        f"- RAM: {system['ram_bytes'] / (1024 ** 3):.1f} GiB",
        f"- Compiler: {system['compiler']}, build type {system['build_type']}",
        f"- FFmpeg: {system['ffmpeg']}",
        f"- OpenCV: {system['opencv']}",
        f"- Tool: {first['tool']['name']} {first['tool']['version']} (commit {first['tool']['git_commit']}), "
        f"model {first['model_version']}",
        "",
        "## Thread and sampling matrix",
        "",
    ]
    for bench in matrices:
        lines += matrix_table(bench)
    lines += ["## Optimization before/after (bench_720p.mp4)", ""]
    lines += optimization_rows(results)
    lines += ["", "## Method", "", first["method"], ""]
    Path(args.out).write_text("\n".join(lines))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

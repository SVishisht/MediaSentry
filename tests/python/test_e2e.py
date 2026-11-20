"""End-to-end: dataset generation -> C++ feature extraction -> training -> analysis -> report
validation, plus the benchmark command and the temporal evaluation tool."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mediasentry_ml import evaluate_temporal
from mediasentry_ml.validate_report import load_strict, validate_report


def test_end_to_end_train_then_analyze(workspace, cli, tmp_path):
    # `workspace` generated a dataset, extracted features with the C++ CLI and trained a model.
    model = workspace["model"]
    metrics = json.loads(Path(workspace["metrics"]).read_text())
    assert metrics["test"]["macro_f1"] > 0.8
    clip, truth = tmp_path / "mixed.mp4", tmp_path / "mixed.truth.json"
    assert cli("synth", "--scenario", "mixed", "--duration", "20", "--seed", "55",
               "--output", str(clip), "--truth", str(truth)).returncode == 0
    report_path = tmp_path / "mixed.report.json"
    proc = cli("analyze", str(clip), "--model", str(model), "--output", str(report_path))
    assert proc.returncode == 0, proc.stderr
    report = load_strict(report_path)
    assert validate_report(report) == []
    # The freshly trained model's version is the one recorded in the report.
    assert report["model"]["model_version"] == json.loads(Path(model).read_text())["model_version"]
    assert report["frames"]["decoded"] == 600
    # The frozen and black intervals of the ground truth are found.
    expected = {i["type"]: (i["start_seconds"], i["end_seconds"]) for i in json.loads(truth.read_text())["intervals"]}
    assert len(report["freeze_intervals"]) == 1
    assert abs(report["freeze_intervals"][0]["start_seconds"] - expected["frozen"][0]) <= 0.21
    assert len(report["black_segments"]) == 1
    assert abs(report["black_segments"][0]["start_seconds"] - expected["black"][0]) <= 0.21


def test_bench_command_writes_complete_result(cli, repo_root, tmp_path):
    clip = tmp_path / "bench.mp4"
    assert cli("synth", "--scenario", "moving", "--duration", "3", "--seed", "56",
               "--output", str(clip), "--truth", str(tmp_path / "bench.truth.json")).returncode == 0
    out = tmp_path / "bench.json"
    proc = cli("bench", str(clip), "--model", str(repo_root / "models" / "model.json"), "--output", str(out),
               "--threads", "1,2", "--repeat", "2", "--warmup", "1", "--every-n", "2",
               "--tuning", "use_frame_pool=0", "--label", "test")
    assert proc.returncode == 0, proc.stderr
    assert "process fps" in proc.stdout
    bench = json.loads(out.read_text())
    assert bench["schema"] == "mediasentry.bench/1"
    assert bench["label"] == "test"
    assert bench["tuning"]["use_frame_pool"] is False
    assert bench["config"]["sampling_mode"] == "every_n"
    for key in ("os", "cpu_model", "logical_cores", "ram_bytes", "compiler", "build_type", "ffmpeg", "opencv"):
        assert bench["system"][key], key
    assert [c["threads"] for c in bench["configurations"]] == [1, 2]
    for c in bench["configurations"]:
        assert c["decoded_frames"] == 90 and c["sampled_frames"] == 45
        assert len(c["wall_seconds_runs"]) == 2
        for key in ("wall_seconds", "processing_fps", "sampled_fps", "realtime_factor", "decode_only_fps"):
            assert c[key]["min"] <= c[key]["median"] <= c[key]["max"]
            assert c[key]["min"] > 0
        assert set(c["stage_seconds_median"]) == {"decode", "convert_scale", "features", "inference",
                                                  "temporal", "report_write"}
        assert c["peak_rss_bytes"] > 1 << 20
    assert cli("bench", str(tmp_path / "missing.mp4"), "--model", str(repo_root / "models" / "model.json"),
               "--output", str(out)).returncode == 3


def test_interval_matching_rules():
    assert evaluate_temporal.iou((0, 2), (1, 3)) == 1 / 3
    assert evaluate_temporal.iou((0, 1), (2, 3)) == 0.0
    # one-to-one: two detections over one truth interval give one match
    matches = evaluate_temporal.match_intervals([(0.0, 1.0), (0.1, 1.1)], [(0.0, 1.05)])
    assert len(matches) == 1 and matches[0][0] == 0
    assert evaluate_temporal.match_intervals([(0.0, 1.0)], [(0.6, 2.0)]) == []


def test_temporal_evaluation_tool(cli, repo_root, tmp_path):
    model = str(repo_root / "models" / "model.json")
    for directory, seeds in (("tune", (1,)), ("eval", (201, 202))):
        d = tmp_path / directory
        d.mkdir()
        for seed in seeds:
            for scenario, duration in (("frozen", "12"), ("mixed", "20"), ("moving", "6"), ("static", "6")):
                stem = d / f"{scenario}_{seed}"
                assert cli("synth", "--scenario", scenario, "--duration", duration, "--seed", str(seed),
                           "--output", f"{stem}.mp4", "--truth", f"{stem}.truth.json").returncode == 0
                assert cli("analyze", f"{stem}.mp4", "--model", model, "--output", f"{stem}.report.json",
                           "--quiet").returncode == 0
    metrics_path = tmp_path / "temporal.json"
    assert evaluate_temporal.main(["--clips-dir", str(tmp_path / "eval"), "--tuning-dir", str(tmp_path / "tune"),
                                   "--metrics-out", str(metrics_path),
                                   "--report-out", str(tmp_path / "temporal.md")]) == 0
    m = json.loads(metrics_path.read_text())["evaluation"]
    assert m["overall"]["frozen"]["recall"] == 1.0 and m["overall"]["frozen"]["precision"] == 1.0
    assert m["overall"]["black"]["recall"] == 1.0
    assert m["overall"]["frozen"]["mean_boundary_error_seconds"] <= 0.2
    assert m["false_freezes_on_moving_clips"] == 0
    assert m["black_intervals_also_reported_as_freeze"] == 0
    assert m["static"]["static_scene_risk"] == m["static"]["clips"] == 2


def test_real_footage_evaluator_on_a_stand_in_clip(cli, mediasentry_bin, repo_root, tmp_path):
    """Exercises scripts/eval_real.sh's Python side with synthetic clips standing in for phone
    clips: one clip labelled with intervals (from its ground truth) and one whole-clip label."""
    from mediasentry_ml import evaluate_real

    clips = tmp_path / "clips"
    clips.mkdir()
    mixed, truth = clips / "mixed.mp4", tmp_path / "mixed.truth.json"
    assert cli("synth", "--scenario", "mixed", "--duration", "20", "--seed", "77",
               "--output", str(mixed), "--truth", str(truth)).returncode == 0
    assert cli("synth", "--scenario", "moving", "--duration", "6", "--seed", "78",
               "--output", str(clips / "sharp.mp4"), "--truth", str(tmp_path / "sharp.truth.json")).returncode == 0
    to_real = {"blurred": "blurred", "dark": "dark", "overexposed": "overexposed", "black": "black"}
    intervals = [{"type": to_real[i["type"]], "start_seconds": i["start_seconds"], "end_seconds": i["end_seconds"]}
                 for i in json.loads(truth.read_text())["intervals"] if i["type"] in to_real]
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"clips": [{"file": "mixed.mp4", "intervals": intervals},
                                            {"file": "sharp.mp4", "whole": "usable"}]}))
    out_json, out_md = tmp_path / "real.json", tmp_path / "real.md"
    assert evaluate_real.main([
        "--clips-dir", str(clips), "--labels", str(labels), "--reports-dir", str(tmp_path / "reports"),
        "--model", str(repo_root / "models" / "model.json"), "--metrics", str(repo_root / "models" / "metrics.json"),
        "--bin", mediasentry_bin, "--out-json", str(out_json), "--out-md", str(out_md)]) == 0
    r = json.loads(out_json.read_text())
    assert r["clips"] == 2 and r["frames_scored"] > 80
    assert set(r["classes_present"]) == {"usable", "blurry", "underexposed", "overexposed", "black_frame"}
    assert r["model"]["accuracy"] > 0.9
    for t in ("blurred", "dark", "overexposed", "black"):
        assert r["intervals"][t]["truth"] == 1 and r["intervals"][t]["matched"] == 1, t
    assert "real footage" in out_md.read_text().lower()

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"clips": [{"file": "sharp.mp4", "whole": "fuzzy"}]}))
    with pytest.raises(SystemExit):
        evaluate_real.main(["--clips-dir", str(clips), "--labels", str(bad), "--reports-dir", str(tmp_path / "r2"),
                            "--bin", mediasentry_bin, "--out-json", str(out_json), "--out-md", str(out_md)])

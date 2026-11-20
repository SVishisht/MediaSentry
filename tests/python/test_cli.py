"""CLI-level tests: help, exit codes, error handling, robustness corpus, SIGINT, determinism,
report schema validity."""

from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import time
import wave
from pathlib import Path

import pytest

from mediasentry_ml.validate_report import load_strict, validate_report

EXIT_OK, EXIT_INTERNAL, EXIT_USAGE, EXIT_INPUT, EXIT_MODEL, EXIT_OUTPUT, EXIT_SIGINT = 0, 1, 2, 3, 4, 5, 130


@pytest.fixture(scope="session")
def model_path(repo_root) -> str:
    return str(repo_root / "models" / "model.json")


@pytest.fixture(scope="session")
def clips(tmp_path_factory, cli) -> dict:
    """Small synth clips shared by the tests in this module."""
    root = tmp_path_factory.mktemp("clips")
    out = {"root": root}
    for name, args in {
        "moving": ["--scenario", "moving", "--duration", "4", "--seed", "41"],
        "mixed": ["--scenario", "mixed", "--duration", "20", "--seed", "42"],
        "long": ["--scenario", "moving", "--duration", "40", "--seed", "43", "--width", "1280", "--height", "720"],
    }.items():
        clip = root / f"{name}.mp4"
        proc = cli("synth", *args, "--output", str(clip), "--truth", str(root / f"{name}.truth.json"))
        assert proc.returncode == 0, proc.stderr
        out[name] = str(clip)
    return out


def analyze(cli, clip, model, out, *extra, timeout=120.0):
    return cli("analyze", str(clip), "--model", str(model), "--output", str(out), *extra, timeout=timeout)


# ---------------------------------------------------------------------------------------------
# Help, version, usage errors
# ---------------------------------------------------------------------------------------------

def test_help_and_version(cli):
    proc = cli("--help")
    assert proc.returncode == EXIT_OK
    for word in ("inspect", "analyze", "synth", "extract-features", "bench", "Exit codes"):
        assert word in proc.stdout
    for command in ("inspect", "analyze", "synth", "extract-features", "bench"):
        sub = cli(command, "--help")
        assert sub.returncode == EXIT_OK and "Usage: mediasentry " + command in sub.stdout
    version = cli("version")
    assert version.returncode == EXIT_OK
    assert "mediasentry 1.0.0" in version.stdout
    for schema in ("features/v2", "mediasentry.model/1", "mediasentry.report/1"):
        assert schema in version.stdout


@pytest.mark.parametrize("args, fragment", [
    ([], "Usage"),
    (["frobnicate"], "unknown command"),
    (["analyze"], "missing <video>"),
    (["analyze", "CLIP"], "missing required option '--model'"),
    (["analyze", "CLIP", "--model", "MODEL"], "missing required option '--output'"),
    (["analyze", "CLIP", "--model", "MODEL", "--output", "OUT", "--threads", "0"], "--threads"),
    (["analyze", "CLIP", "--model", "MODEL", "--output", "OUT", "--threads", "x"], "needs an integer"),
    (["analyze", "CLIP", "--model", "MODEL", "--output", "OUT", "--sample-fps", "5", "--every-n", "2"],
     "mutually exclusive"),
    (["analyze", "CLIP", "--model", "MODEL", "--output", "OUT", "--sample-fps", "-1"], "--sample-fps"),
    (["analyze", "CLIP", "--model", "MODEL", "--output", "OUT", "--freeze-threshold", "2"], "freeze-threshold"),
    (["analyze", "CLIP", "--model", "MODEL", "--output", "OUT", "--min-freeze-frames", "1"], "min-freeze-frames"),
    (["analyze", "CLIP", "--model", "MODEL", "--output", "OUT", "--bogus"], "unknown option"),
    (["analyze", "CLIP", "--model", "MODEL", "--output", "OUT", "--hwaccel", "cuda"], "--hwaccel"),
    (["analyze", "CLIP", "EXTRA", "--model", "MODEL", "--output", "OUT"], "unexpected argument"),
    (["analyze", "CLIP", "--model", "MODEL", "--output", "OUT", "--config", "/nonexistent.json"], "config file"),
    (["synth", "--scenario", "moving", "--output", "OUT.mp4", "--truth", "T.json", "--width", "321"], "even"),
    (["synth", "--scenario", "nope", "--output", "OUT.mp4", "--truth", "T.json"], "--scenario"),
    (["extract-features", "--output", "x.csv"], "--manifest"),
    (["bench", "CLIP", "--model", "MODEL", "--output", "OUT", "--threads", "1,zero"], "needs an integer"),
    (["inspect"], "missing <video>"),
])
def test_usage_errors_exit_2_with_help(cli, clips, model_path, tmp_path, args, fragment):
    subst = {"CLIP": clips["moving"], "MODEL": model_path, "OUT": str(tmp_path / "out.json"),
             "OUT.mp4": str(tmp_path / "out.mp4"), "T.json": str(tmp_path / "t.json")}
    proc = cli(*[subst.get(a, a) for a in args])
    assert proc.returncode == EXIT_USAGE, proc.stderr
    assert fragment in proc.stderr
    assert "Usage" in proc.stderr
    assert proc.stdout == ""
    assert not (tmp_path / "out.json").exists()


# ---------------------------------------------------------------------------------------------
# Input, model and output errors
# ---------------------------------------------------------------------------------------------

def make_bad_inputs(root: Path, valid_clip: str) -> dict[str, tuple[Path, str]]:
    cases: dict[str, tuple[Path, str]] = {}
    cases["nonexistent"] = (root / "missing.mp4", "file not found")
    directory = root / "a_directory.mp4"
    directory.mkdir()
    cases["directory"] = (directory, "is a directory")
    empty = root / "empty.mp4"
    empty.write_bytes(b"")
    cases["zero_byte"] = (empty, "empty")
    text = root / "notes.mp4"
    text.write_text("this is not a video file, just text with a video extension\n" * 20)
    cases["text_named_mp4"] = (text, "cannot")
    data = Path(valid_clip).read_bytes()
    truncated = root / "truncated.mp4"
    truncated.write_bytes(data[: len(data) // 3])  # the MP4 index (moov) is at the end
    cases["truncated"] = (truncated, "truncated")
    audio = root / "audio_only.wav"
    with wave.open(str(audio), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x01" * 8000)
    cases["audio_only"] = (audio, "audio stream")
    return cases


def test_bad_inputs_exit_3_with_actionable_message(cli, clips, model_path, tmp_path):
    for name, (path, fragment) in make_bad_inputs(tmp_path, clips["moving"]).items():
        out = tmp_path / f"{name}.json"
        for proc in (analyze(cli, path, model_path, out), cli("inspect", str(path))):
            assert proc.returncode == EXIT_INPUT, f"{name}: {proc.returncode} {proc.stderr}"
            assert proc.stderr.startswith("mediasentry: input error:"), proc.stderr
            assert fragment in proc.stderr, f"{name}: {proc.stderr}"
        assert not out.exists(), name


def test_model_errors_exit_4(cli, clips, model_path, tmp_path):
    out = tmp_path / "r.json"
    good = json.loads(Path(model_path).read_text())
    cases = {"missing.json": None, "garbage.json": "{ not json"}
    wrong_version = dict(good, schema="mediasentry.model/9")
    cases["wrong_version.json"] = json.dumps(wrong_version)
    wrong_features = dict(good, feature_names=good["feature_names"][:-1])
    cases["wrong_features.json"] = json.dumps(wrong_features)
    cases["nan.json"] = json.dumps(good).replace('"intercepts": [', '"intercepts": [NaN, ', 1)
    missing_class = dict(good, classes=good["classes"][:-1])
    cases["missing_class.json"] = json.dumps(missing_class)
    for name, text in cases.items():
        path = tmp_path / name
        if text is not None:
            path.write_text(text)
        proc = analyze(cli, clips["moving"], path, out)
        assert proc.returncode == EXIT_MODEL, f"{name}: {proc.returncode} {proc.stderr}"
        assert proc.stderr.startswith("mediasentry: model error:"), proc.stderr
        assert not out.exists()


def test_output_errors_exit_5(cli, clips, model_path, tmp_path):
    for target in (tmp_path / "no_such_dir" / "r.json", tmp_path):
        proc = analyze(cli, clips["moving"], model_path, target)
        assert proc.returncode == EXIT_OUTPUT, proc.stderr
        assert proc.stderr.startswith("mediasentry: output error:")
    if os.geteuid() != 0:  # root ignores directory permissions
        locked = tmp_path / "locked"
        locked.mkdir()
        locked.chmod(0o500)
        proc = analyze(cli, clips["moving"], model_path, locked / "r.json")
        assert proc.returncode == EXIT_OUTPUT


# ---------------------------------------------------------------------------------------------
# Successful analysis: report validity, summary, config precedence, determinism
# ---------------------------------------------------------------------------------------------

def strip_performance(report: dict) -> dict:
    return {k: v for k, v in report.items() if k != "performance"}


def test_report_is_schema_valid_and_summary_is_complete(cli, clips, model_path, tmp_path):
    out = tmp_path / "mixed.json"
    proc = analyze(cli, clips["mixed"], model_path, out, "--threads", "2")
    assert proc.returncode == EXIT_OK, proc.stderr
    for text in ("codec", "decoded frames", "sampled frames", "Frame classes", "Defect segments",
                 "Black segments", "Freeze intervals", "Warnings", "Elapsed", "frames/s", f"Report: {out}"):
        assert text in proc.stdout, text
    report = load_strict(out)
    assert validate_report(report) == []
    assert report["input"]["file_name"] == "mixed.mp4"
    assert "path" not in report["input"]
    raw = out.read_text()
    for leak in (str(tmp_path), os.path.expanduser("~"), os.environ.get("USER", "\0unset")):
        assert leak not in raw
    assert not list(tmp_path.glob("*.tmp*")), "temporary report file left behind"
    assert len(report["freeze_intervals"]) == 1
    assert len(report["black_segments"]) == 1
    assert {s["label"] for s in report["segments"]} == {"blurry", "underexposed", "overexposed", "black_frame"}


def test_relative_blur_can_be_switched_off_by_config(cli, clips, model_path, tmp_path):
    on, off = tmp_path / "on.json", tmp_path / "off.json"
    cfg = tmp_path / "cfg.json"
    cfg.write_text('{"relative_blur": false}')
    assert analyze(cli, clips["mixed"], model_path, on).returncode == EXIT_OK
    assert analyze(cli, clips["mixed"], model_path, off, "--config", str(cfg)).returncode == EXIT_OK
    r_on, r_off = load_strict(on), load_strict(off)
    for r in (r_on, r_off):
        assert validate_report(r) == []
    assert r_on["config"]["relative_blur"] is True and r_off["config"]["relative_blur"] is False
    # Off: the final label is the model's label and no frame carries a sharpness reference.
    assert r_off["summary"]["relative_blur_changed_frames"] == 0
    assert all(f["label"] == f["model_label"] and f["sharpness_drop"] is None for f in r_off["frame_records"])
    # On: the counter matches the frames whose label differs, and reference values are finite.
    changed = sum(f["label"] != f["model_label"] for f in r_on["frame_records"])
    assert r_on["summary"]["relative_blur_changed_frames"] == changed
    assert any(f["sharpness_drop"] is not None for f in r_on["frame_records"])
    # Both find the blurred stretch of the synthetic clip.
    for r in (r_on, r_off):
        assert "blurry" in {s["label"] for s in r["segments"]}


def test_report_variants_are_schema_valid(cli, clips, model_path, tmp_path):
    variants = {
        "no_frames": ["--no-frames"],
        "include_path": ["--include-path"],
        "every_n": ["--every-n", "7"],
        "max_frames": ["--max-frames", "50", "--threads", "1"],
        "small_side": ["--analysis-long-side", "320"],
    }
    for name, extra in variants.items():
        out = tmp_path / f"{name}.json"
        proc = analyze(cli, clips["moving"], model_path, out, "--quiet", *extra)
        assert proc.returncode == EXIT_OK, proc.stderr
        assert proc.stdout == ""
        report = load_strict(out)
        assert validate_report(report) == [], name
    assert "frame_records" not in load_strict(tmp_path / "no_frames.json")
    assert load_strict(tmp_path / "include_path.json")["input"]["path"] == clips["moving"]
    assert load_strict(tmp_path / "every_n.json")["frames"]["sampled"] == 18  # ceil(120 / 7)
    assert load_strict(tmp_path / "max_frames.json")["frames"]["decoded"] == 50


def test_config_precedence_cli_over_file_over_defaults(cli, clips, model_path, tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"sample_fps": 2.0, "min_freeze_frames": 4, "_comment": "ignored"}))
    out = tmp_path / "r.json"
    assert analyze(cli, clips["moving"], model_path, out, "--quiet", "--config", str(config)).returncode == 0
    cfg = load_strict(out)["config"]
    assert cfg["sample_fps"] == 2.0 and cfg["min_freeze_frames"] == 4
    assert cfg["freeze_threshold"] == 0.003  # built-in default
    assert analyze(cli, clips["moving"], model_path, out, "--quiet", "--config", str(config),
                   "--sample-fps", "10", "--min-freeze-frames", "5").returncode == 0
    cfg = load_strict(out)["config"]
    assert cfg["sample_fps"] == 10.0 and cfg["min_freeze_frames"] == 5
    config.write_text(json.dumps({"every_n": 4}))
    assert analyze(cli, clips["moving"], model_path, out, "--quiet", "--config", str(config),
                   "--sample-fps", "10").returncode == 0
    assert load_strict(out)["config"]["sampling_mode"] == "timestamp"
    config.write_text(json.dumps({"no_such_key": 1}))
    assert analyze(cli, clips["moving"], model_path, out, "--config", str(config)).returncode == EXIT_USAGE


def test_default_config_file_matches_built_in_defaults(cli, clips, model_path, repo_root, tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert analyze(cli, clips["moving"], model_path, a, "--quiet").returncode == 0
    assert analyze(cli, clips["moving"], model_path, b, "--quiet",
                   "--config", str(repo_root / "config" / "default.json")).returncode == 0
    assert strip_performance(load_strict(a)) == strip_performance(load_strict(b))


def test_reports_are_identical_across_thread_counts(cli, clips, model_path, tmp_path):
    reference = None
    for threads in (1, 2, 4, 8):
        out = tmp_path / f"t{threads}.json"
        proc = analyze(cli, clips["mixed"], model_path, out, "--quiet", "--threads", str(threads))
        assert proc.returncode == EXIT_OK, proc.stderr
        report = load_strict(out)
        assert report["performance"]["threads"] == threads
        stripped = json.dumps(strip_performance(report), sort_keys=False)
        if reference is None:
            reference = stripped
        assert stripped == reference, f"threads={threads} differs from threads=1"


def test_inspect_json(cli, clips):
    proc = cli("inspect", clips["moving"], "--json")
    assert proc.returncode == EXIT_OK
    info = json.loads(proc.stdout)
    assert info["decoded_frames"] == 120
    assert info["media"]["codec"] in ("h264", "mpeg4", "mjpeg")
    assert info["media"]["width"] == 640 and info["media"]["height"] == 360


# ---------------------------------------------------------------------------------------------
# Robustness corpus through the CLI
# ---------------------------------------------------------------------------------------------

def test_corrupted_files_never_crash_or_hang(cli, clips, model_path, tmp_path):
    original = Path(clips["moving"]).read_bytes()
    rng = random.Random(20261117)
    corpus: list[tuple[str, bytes]] = []
    for i in range(25):
        keep = 1 + (len(original) - 2) * i // 24
        corpus.append((f"trunc_{i:02d}", original[:keep]))
    for i in range(35):
        data = bytearray(original)
        flips = 1 + i if i < 10 else 2 ** (i % 12)
        lo, hi = (0, min(len(data), 4096)) if i % 3 == 0 else ((len(data) // 2, len(data)) if i % 3 == 1 else (0, len(data)))
        for _ in range(flips):
            data[rng.randrange(lo, hi)] ^= 1 << rng.randrange(8)
        corpus.append((f"flip_{i:02d}", bytes(data)))
    assert len(corpus) >= 50
    outcomes = {EXIT_OK: 0, EXIT_INPUT: 0}
    slowest = 0.0
    for name, data in corpus:
        path = tmp_path / f"{name}.mp4"
        path.write_bytes(data)
        out = tmp_path / f"{name}.json"
        start = time.monotonic()
        proc = analyze(cli, path, model_path, out, "--quiet", "--threads", "2", timeout=30.0)  # raises on timeout
        slowest = max(slowest, time.monotonic() - start)
        assert proc.returncode in outcomes, f"{name}: exit {proc.returncode}\n{proc.stderr}"
        outcomes[proc.returncode] += 1
        if proc.returncode == EXIT_OK:
            assert validate_report(load_strict(out)) == [], name
        else:
            assert proc.stderr.startswith("mediasentry: input error:"), name
            assert not out.exists(), name
        path.unlink()
    assert outcomes[EXIT_INPUT] > 0
    print(f"\nrobustness corpus: {len(corpus)} files, {outcomes[EXIT_OK]} analyzed, "
          f"{outcomes[EXIT_INPUT]} rejected with exit 3, slowest {slowest:.2f} s")


# ---------------------------------------------------------------------------------------------
# SIGINT
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("threads", [1, 2])
def test_sigint_exits_130_and_writes_no_report(mediasentry_bin, clips, model_path, tmp_path, threads):
    out = tmp_path / "interrupted.json"
    # Analyze every frame of a 40 s 720p clip so the run is long enough to interrupt.
    proc = subprocess.Popen([mediasentry_bin, "analyze", clips["long"], "--model", model_path,
                             "--output", str(out), "--every-n", "1", "--threads", str(threads)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(0.4)
    assert proc.poll() is None, "analysis finished before SIGINT could be sent"
    proc.send_signal(signal.SIGINT)
    stdout, stderr = proc.communicate(timeout=30)
    assert proc.returncode == EXIT_SIGINT, (proc.returncode, stderr)
    assert "interrupted" in stderr
    assert not out.exists()
    assert not list(tmp_path.glob("*.tmp*")), "partial report left behind"

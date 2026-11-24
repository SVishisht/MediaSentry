// MediaSentry command-line interface.
//
// This file contains argument parsing and presentation only. All behaviour lives in the
// mediasentry library so that tests can call it directly.
#include <atomic>
#include <cmath>
#include <csignal>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "mediasentry/analysis/feature_table.hpp"
#include "mediasentry/core/config.hpp"
#include "mediasentry/core/error.hpp"
#include "mediasentry/core/version.hpp"
#include "mediasentry/io/video_decoder.hpp"
#include "mediasentry/io/video_encoder.hpp"
#include "mediasentry/ml/model.hpp"
#include "mediasentry/pipeline/bench.hpp"
#include "mediasentry/pipeline/pipeline.hpp"
#include "mediasentry/report/html_report.hpp"
#include "mediasentry/report/report.hpp"
#include "mediasentry/synth/synth.hpp"

using namespace mediasentry;

namespace {

// ---------------------------------------------------------------------------------------------
// Help text
// ---------------------------------------------------------------------------------------------

const char* const kGlobalHelp =
    R"(MediaSentry - local video-quality analyzer

Usage:
  mediasentry --help
  mediasentry version
  mediasentry inspect <video> [--json]
  mediasentry analyze <video> --model <model.json> --output <report.json> [options]
  mediasentry synth --scenario <moving|frozen|mixed|static> --output <clip> --truth <truth.json> [options]
  mediasentry extract-features --manifest <images.csv> --output <features.csv> [options]
  mediasentry bench <video> --model <model.json> --output <bench.json> [options]
  mediasentry html <report.json> --output <report.html>

Run 'mediasentry <command> --help' for the options of one command.

Exit codes:
  0 success            2 usage error         3 input/media error
  4 model error        5 output/IO error     1 unexpected internal error
  130 interrupted (SIGINT)
)";

const char* const kInspectHelp =
    R"(Usage: mediasentry inspect <video> [--json]

Decodes the whole video stream and prints container and stream metadata, the number of
decoded frames and the first/last frame timestamps.

Options:
  --json    print a JSON object instead of text
)";

const char* const kSynthHelp =
    R"(Usage: mediasentry synth --scenario <moving|frozen|mixed|static> --output <clip> --truth <truth.json>
                         [--width W] [--height H] [--fps F] [--duration S] [--codec C]
                         [--seed N] [--vfr] [--quality Q] [--pix-fmt FMT] [--rotate DEG]

Renders a procedural test clip, encodes it with libavcodec and writes a ground-truth sidecar.

Scenarios:
  moving   continuous motion, no defects
  frozen   moving scene with known frozen intervals (needs --duration >= 4)
  mixed    moving scene with frozen, black, blurred, dark and overexposed intervals
           (needs --duration >= 10)
  static   naturally static scene with sensor-like noise (freeze-ambiguity case)

Options:
  --width W, --height H   frame size, both even (default 640x360)
  --fps F                 nominal frame rate (default 30)
  --duration S            seconds (default 10)
  --codec C               auto | libx264 | mpeg4 | mjpeg | libx265 | libvpx-vp9 (default auto:
                          libx264, falling back to mpeg4, then mjpeg)
  --seed N                scene and timeline seed (default 1)
  --vfr                   write irregular frame timestamps (not with .avi)
  --quality Q             CRF (libx264/libx265/libvpx-vp9) or qscale (mpeg4/mjpeg)
  --pix-fmt FMT           encoder pixel format, e.g. yuv420p10le
  --rotate DEG            write 90/180/270 degree display-matrix metadata
)";

const char* const kExtractHelp =
    R"(Usage: mediasentry extract-features --manifest <images.csv> --output <features.csv>
                                    [--roundtrip-codec C] [--roundtrip-quality Q]
                                    [--analysis-long-side PX]

Loads every image listed in the manifest's `image_path` column (relative paths are resolved
against the manifest's directory), scales it to analysis resolution and writes the manifest
columns followed by `feature_schema` and the feature columns in schema order.

Options:
  --roundtrip-codec C     encode all images as one clip with encoder C, decode it again and
                          extract features from the decoded frames (codec-robustness test)
  --roundtrip-quality Q   CRF or qscale for the round trip (default: codec default)
  --analysis-long-side PX longer side of the analysis frame (default 640)
)";

const char* const kAnalyzeHelp =
    R"(Usage: mediasentry analyze <video> --model <model.json> --output <report.json>
                           [--sample-fps F | --every-n N] [--threads N] [--analysis-long-side PX]
                           [--freeze-threshold X] [--min-freeze-seconds S] [--min-freeze-frames K]
                           [--config <file.json>] [--no-frames] [--include-path]
                           [--max-frames N] [--quiet] [--html <report.html>]
                           [--hwaccel none|videotoolbox] [--tuning KEY=0|1]...

Decodes the video, classifies sampled frames, detects frozen intervals and defect segments,
prints a summary and writes a JSON report (schema mediasentry.report/1).

Options:
  --model FILE             exported model (models/model.json after scripts/train.sh)
  --output FILE            report destination, written atomically
  --sample-fps F           analyze F frames per second of media time (default 5)
  --every-n N              analyze every Nth decoded frame instead (not with --sample-fps)
  --threads N              worker threads, 1-64 (default: hardware concurrency, at most 8);
                           1 runs everything in one thread; results do not depend on N
  --decoder-threads N      libavcodec decoder threads (default: same as --threads)
  --hwaccel none|videotoolbox
                           hardware decoding (macOS); falls back to software with a warning
  --analysis-long-side PX  longer side of the analyzed frame (default 640; the bundled model
                           was trained at 640)
  --freeze-threshold X     signature difference below which frames count as unchanged, (0, 1]
  --min-freeze-seconds S   minimum duration of a freeze (default 1.0)
  --min-freeze-frames K    minimum number of sampled frames in a freeze (default 3)
  --config FILE            JSON file with defaults (see config/default.json);
                           precedence: command line > --config > built-in defaults
  --no-frames              leave per-frame records out of the report
  --include-path           store the full input path in the report (default: file name only)
  --html FILE              also write a self-contained HTML page of the report
  --max-frames N           stop after N decoded frames
  --quiet                  do not print the summary
  --tuning KEY=0|1         switch one pipeline optimization off or on (repeatable); keys:
                           fused_convert, convert_sampled_only, use_frame_pool,
                           limit_opencv_threads, luma_fast_path (0 = convert via BGR),
                           convert_in_workers (0 = convert on the decode thread)
)";

const char* const kBenchHelp =
    R"(Usage: mediasentry bench <video> --model <model.json> --output <bench.json>
                         [--threads 1,2,4,8] [--repeat N] [--warmup N]
                         [--sample-fps F | --every-n N] [--analysis-long-side PX]
                         [--max-frames N] [--label TEXT] [--tuning KEY=0|1]...

Measures the analysis pipeline. Every thread count runs in its own process (so that peak RSS
is per configuration): warm-up runs, then N measured end-to-end analyses, then decode-only
passes. Writes a mediasentry.bench/1 JSON document and prints a table.

Options:
  --threads LIST    comma-separated worker thread counts (default: 1,2,4,<hardware threads>)
  --repeat N        measured repetitions per configuration (default 5)
  --warmup N        unmeasured warm-up repetitions (default 1)
  --sample-fps F    timestamp sampling rate (default 5)
  --every-n N       sample every Nth frame instead (1 = every frame)
  --label TEXT      free text stored in the result
  --hwaccel NAME    none (default) or videotoolbox (macOS hardware decoding)
  --tuning KEY=0|1  switch one optimization off (0) or on (1), for before/after measurements:
                    fused_convert, convert_sampled_only, use_frame_pool, limit_opencv_threads,
                    luma_fast_path, convert_in_workers
)";

const char* const kHtmlHelp =
    R"(Usage: mediasentry html <report.json> --output <report.html>

Renders an analysis report (mediasentry.report/1) as one self-contained HTML page: summary,
timeline of defect segments, black segments and freezes, tables, media details, performance,
warnings and limitations. No scripts or external resources.
)";

void print_help_for(const std::string& command, FILE* out) {
  if (command == "inspect") std::fputs(kInspectHelp, out);
  else if (command == "analyze") std::fputs(kAnalyzeHelp, out);
  else if (command == "bench" || command == "bench-run") std::fputs(kBenchHelp, out);
  else if (command == "synth") std::fputs(kSynthHelp, out);
  else if (command == "extract-features") std::fputs(kExtractHelp, out);
  else if (command == "html") std::fputs(kHtmlHelp, out);
  else std::fputs(kGlobalHelp, out);
}

// ---------------------------------------------------------------------------------------------
// Argument parsing
// ---------------------------------------------------------------------------------------------

struct OptionSpec {
  const char* name;   // without leading dashes
  bool takes_value;
  bool repeatable = false;
};

struct ParsedArgs {
  std::vector<std::string> positionals;
  std::map<std::string, std::vector<std::string>> values;
  std::set<std::string> flags;
  bool help = false;

  bool has(const std::string& name) const { return values.count(name) != 0; }
  bool flag(const std::string& name) const { return flags.count(name) != 0; }
  const std::string& str(const std::string& name) const { return values.at(name).back(); }
};

[[noreturn]] void usage(const std::string& msg) { throw Error(ErrorCategory::Usage, msg); }

ParsedArgs parse_args(const std::vector<std::string>& args, const std::vector<OptionSpec>& specs) {
  ParsedArgs parsed;
  bool options_done = false;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string& a = args[i];
    if (options_done || a.size() < 2 || a.compare(0, 2, "--") != 0) {
      if (!options_done && a == "-h") {
        parsed.help = true;
        continue;
      }
      parsed.positionals.push_back(a);
      continue;
    }
    if (a == "--") {
      options_done = true;
      continue;
    }
    std::string name = a.substr(2);
    std::string inline_value;
    bool has_inline = false;
    const auto eq = name.find('=');
    if (eq != std::string::npos) {
      inline_value = name.substr(eq + 1);
      name = name.substr(0, eq);
      has_inline = true;
    }
    if (name == "help") {
      parsed.help = true;
      continue;
    }
    const OptionSpec* spec = nullptr;
    for (const OptionSpec& s : specs)
      if (name == s.name) spec = &s;
    if (!spec) usage("unknown option '--" + name + "'");
    if (!spec->takes_value) {
      if (has_inline) usage("option '--" + name + "' does not take a value");
      parsed.flags.insert(name);
      continue;
    }
    std::string value;
    if (has_inline) {
      value = inline_value;
    } else {
      if (i + 1 >= args.size()) usage("option '--" + name + "' needs a value");
      value = args[++i];
    }
    if (parsed.has(name) && !spec->repeatable) usage("option '--" + name + "' given twice");
    parsed.values[name].push_back(value);
  }
  return parsed;
}

long long parse_integer(const std::string& text, const std::string& name) {
  if (text.empty()) usage("option '--" + name + "' needs an integer, got an empty value");
  char* end = nullptr;
  errno = 0;
  const long long v = std::strtoll(text.c_str(), &end, 10);
  if (errno != 0 || end == text.c_str() || *end != '\0')
    usage("option '--" + name + "' needs an integer, got '" + text + "'");
  return v;
}

double parse_number(const std::string& text, const std::string& name) {
  if (text.empty()) usage("option '--" + name + "' needs a number, got an empty value");
  char* end = nullptr;
  errno = 0;
  const double v = std::strtod(text.c_str(), &end);
  if (errno != 0 || end == text.c_str() || *end != '\0' || !std::isfinite(v))
    usage("option '--" + name + "' needs a finite number, got '" + text + "'");
  return v;
}

long long int_option(const ParsedArgs& p, const std::string& name, long long fallback,
                     long long lo, long long hi) {
  if (!p.has(name)) return fallback;
  const long long v = parse_integer(p.str(name), name);
  if (v < lo || v > hi)
    usage("option '--" + name + "' must be in [" + std::to_string(lo) + ", " + std::to_string(hi) +
          "], got " + std::to_string(v));
  return v;
}

std::string string_option(const ParsedArgs& p, const std::string& name,
                          const std::string& fallback = "") {
  if (!p.has(name)) return fallback;
  if (p.str(name).empty()) usage("option '--" + name + "' must not be empty");
  return p.str(name);
}

std::string require_option(const ParsedArgs& p, const std::string& name) {
  if (!p.has(name)) usage("missing required option '--" + name + "'");
  return string_option(p, name);
}

void expect_positionals(const ParsedArgs& p, std::size_t count, const char* what) {
  if (p.positionals.size() < count) usage(std::string("missing ") + what);
  if (p.positionals.size() > count)
    usage("unexpected argument '" + p.positionals[count] + "'");
}

// ---------------------------------------------------------------------------------------------
// Presentation helpers
// ---------------------------------------------------------------------------------------------

std::string rate_text(const Rational& r) {
  if (r.num <= 0 || r.den <= 0) return "unknown";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.3f fps (%d/%d)", r.value(), r.num, r.den);
  return buf;
}

void print_media_info(const MediaInfo& m) {
  std::printf("  container      : %s\n", m.container_format.c_str());
  std::printf("  codec          : %s%s%s\n", m.codec_name.c_str(), m.profile.empty() ? "" : ", profile ",
              m.profile.c_str());
  std::printf("  pixel format   : %s (%d-bit), range %s, colorspace %s\n", m.pixel_format.c_str(),
              m.bit_depth, m.color_range.c_str(), m.color_space.c_str());
  std::printf("  size           : %dx%d", m.width, m.height);
  if (m.rotation_degrees != 0)
    std::printf(" (rotation %d deg, displayed %dx%d)", m.rotation_degrees, m.display_width,
                m.display_height);
  std::printf("\n");
  std::printf("  time base      : %d/%d\n", m.time_base.num, m.time_base.den);
  std::printf("  frame rate     : avg %s, real %s\n", rate_text(m.avg_frame_rate).c_str(),
              rate_text(m.real_frame_rate).c_str());
  if (m.duration_seconds) std::printf("  duration       : %.3f s\n", *m.duration_seconds);
  else std::printf("  duration       : unknown\n");
  if (m.bit_rate) std::printf("  bit rate       : %.1f kb/s\n", static_cast<double>(*m.bit_rate) / 1000.0);
  else std::printf("  bit rate       : unknown\n");
}

// ---------------------------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------------------------

int cmd_version() {
  std::printf("%s %s\n", kToolName, kToolVersion);
  std::printf("commit: %s\n", git_commit().c_str());
  std::printf("build: %s, %s\n", build_type().c_str(), compiler_string().c_str());
  std::printf("ffmpeg: %s\n", ffmpeg_versions().c_str());
  std::printf("opencv: %s\n", opencv_version().c_str());
  std::printf("schemas: %s, %s, %s\n", kFeatureSchemaVersion, kModelSchemaVersion,
              kReportSchemaVersion);
  return kExitSuccess;
}

int cmd_inspect(const std::vector<std::string>& args) {
  const ParsedArgs p = parse_args(args, {{"json", false}});
  if (p.help) {
    print_help_for("inspect", stdout);
    return kExitSuccess;
  }
  expect_positionals(p, 1, "<video> argument");
  VideoDecoder decoder(p.positionals[0]);
  double first_ts = 0.0, last_ts = 0.0;
  bool any = false;
  while (decoder.read_frame()) {
    if (!any) first_ts = decoder.timestamp_seconds();
    last_ts = decoder.timestamp_seconds();
    any = true;
  }
  if (!any)
    throw Error(ErrorCategory::Input,
                "no video frame could be decoded from '" + p.positionals[0] + "'");
  const MediaInfo& m = decoder.info();
  const std::vector<std::string> warnings = decoder.warnings();
  if (p.flag("json")) {
    nlohmann::ordered_json j;
    j["media"] = media_info_json(m);
    j["file_size_bytes"] = m.file_size_bytes;
    j["decoded_frames"] = decoder.decoded_frames();
    j["first_timestamp_seconds"] = first_ts;
    j["last_timestamp_seconds"] = last_ts;
    j["warnings"] = warnings;
    assert_all_finite(j);
    std::cout << j.dump(2) << "\n";
    return kExitSuccess;
  }
  std::printf("%s\n", p.positionals[0].c_str());
  print_media_info(m);
  std::printf("  decoded frames : %lld\n", static_cast<long long>(decoder.decoded_frames()));
  std::printf("  timestamps     : first %.6f s, last %.6f s\n", first_ts, last_ts);
  for (const std::string& w : warnings) std::printf("  warning        : %s\n", w.c_str());
  return kExitSuccess;
}

int cmd_synth(const std::vector<std::string>& args) {
  const ParsedArgs p = parse_args(
      args, {{"scenario", true}, {"output", true}, {"truth", true},   {"width", true},
             {"height", true},   {"fps", true},    {"duration", true}, {"codec", true},
             {"seed", true},     {"vfr", false},   {"quality", true},  {"pix-fmt", true},
             {"rotate", true}});
  if (p.help) {
    print_help_for("synth", stdout);
    return kExitSuccess;
  }
  expect_positionals(p, 0, "");
  SynthOptions o;
  o.scenario = require_option(p, "scenario");
  o.output = require_option(p, "output");
  o.truth_path = require_option(p, "truth");
  o.width = static_cast<int>(int_option(p, "width", o.width, 32, 8192));
  o.height = static_cast<int>(int_option(p, "height", o.height, 32, 8192));
  o.fps = static_cast<int>(int_option(p, "fps", o.fps, 1, 240));
  if (p.has("duration")) o.duration = parse_number(p.str("duration"), "duration");
  o.codec = string_option(p, "codec", o.codec);
  o.seed = static_cast<std::uint64_t>(int_option(p, "seed", 1, 0, 4294967295LL));
  o.vfr = p.flag("vfr");
  o.quality = static_cast<int>(int_option(p, "quality", -1, 0, 63));
  o.pixel_format = string_option(p, "pix-fmt");
  o.rotation = static_cast<int>(int_option(p, "rotate", 0, 0, 270));
  const SynthResult r = generate_synth_clip(o);
  std::printf("wrote %s: %s %dx%d, %lld frames, %.3f s, codec %s (%s), %s\n", o.output.c_str(),
              o.scenario.c_str(), o.width, o.height, static_cast<long long>(r.frame_count),
              r.duration_seconds, r.codec.c_str(), r.pixel_format.c_str(), r.rate_control.c_str());
  for (const TruthInterval& iv : r.intervals)
    std::printf("  truth: %-11s %.3f - %.3f s\n", iv.type.c_str(), iv.start_seconds,
                iv.end_seconds);
  std::printf("wrote %s\n", o.truth_path.c_str());
  return kExitSuccess;
}

int cmd_extract_features(const std::vector<std::string>& args) {
  const ParsedArgs p = parse_args(args, {{"manifest", true},
                                         {"output", true},
                                         {"roundtrip-codec", true},
                                         {"roundtrip-quality", true},
                                         {"analysis-long-side", true}});
  if (p.help) {
    print_help_for("extract-features", stdout);
    return kExitSuccess;
  }
  expect_positionals(p, 0, "");
  ExtractOptions o;
  o.manifest = require_option(p, "manifest");
  o.output = require_option(p, "output");
  o.roundtrip_codec = string_option(p, "roundtrip-codec");
  o.roundtrip_quality = static_cast<int>(int_option(p, "roundtrip-quality", -1, 0, 63));
  o.analysis_long_side = static_cast<int>(int_option(p, "analysis-long-side", 640, 16, 4096));
  const ExtractSummary s = extract_features_from_manifest(o);
  std::printf("wrote %s: %lld rows, %s", o.output.c_str(), static_cast<long long>(s.rows),
              kFeatureSchemaVersion);
  if (!s.roundtrip_codec.empty())
    std::printf(", round trip %s (%s)", s.roundtrip_codec.c_str(),
                s.roundtrip_rate_control.c_str());
  std::printf("\n");
  return kExitSuccess;
}

// ---------------------------------------------------------------------------------------------
// SIGINT handling: the handler only sets a flag that the pipeline polls once per frame.
// ---------------------------------------------------------------------------------------------

std::atomic<bool> g_interrupted{false};

extern "C" void on_sigint(int) { g_interrupted.store(true); }

void install_sigint_handler() {
  struct sigaction sa {};
  sa.sa_handler = on_sigint;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  sigaction(SIGINT, &sa, nullptr);
}

// Applies the sampling / analysis options shared by `analyze` and `bench`.
void apply_sampling_options(const ParsedArgs& p, AnalysisConfig& cfg) {
  if (p.has("sample-fps") && p.has("every-n"))
    usage("--sample-fps and --every-n are mutually exclusive");
  if (p.has("sample-fps")) {
    cfg.sample_fps = parse_number(p.str("sample-fps"), "sample-fps");
    if (!(cfg.sample_fps > 0.0 && cfg.sample_fps <= 1000.0))
      usage("option '--sample-fps' must be in (0, 1000]");
    cfg.every_n = 0;
  }
  if (p.has("every-n")) cfg.every_n = static_cast<int>(int_option(p, "every-n", 1, 1, 1000000));
  cfg.analysis_long_side =
      static_cast<int>(int_option(p, "analysis-long-side", cfg.analysis_long_side, 16, 4096));
  cfg.max_frames = int_option(p, "max-frames", cfg.max_frames, 1, 1000000000000LL);
}

void require_input_file_argument(const std::string& path, const char* what) {
  if (path.empty()) usage(std::string(what) + " must not be empty");
}

std::string seconds_text(double s) {
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%.3f", s);
  return buf;
}

void print_analysis_summary(const std::string& input, const AnalysisResult& r, const Model& model,
                            const AnalysisConfig& cfg, const ReportWriteInfo& w,
                            const std::string& output) {
  std::printf("MediaSentry analysis: %s\n", input.c_str());
  print_media_info(r.media);
  std::printf("  decoded frames : %lld\n", static_cast<long long>(r.decoded_frames));
  if (cfg.every_n > 0)
    std::printf("  sampled frames : %lld (every %d frame(s))\n",
                static_cast<long long>(r.sampled_frames), cfg.every_n);
  else
    std::printf("  sampled frames : %lld (%.3g fps by timestamp)\n",
                static_cast<long long>(r.sampled_frames), cfg.sample_fps);
  std::printf("Frame classes (model %s, trained on synthetic data):\n",
              model.model_version().c_str());
  const double total = r.sampled_frames > 0 ? static_cast<double>(r.sampled_frames) : 1.0;
  for (std::size_t c = 0; c < model.classes().size(); ++c) {
    std::printf("  %-13s %7lld  %6.2f%%\n", model.classes()[c].c_str(),
                static_cast<long long>(r.class_counts[c]),
                100.0 * static_cast<double>(r.class_counts[c]) / total);
  }
  std::printf("  heuristic black frames: %lld\n", static_cast<long long>(r.heuristic_black_frames));
  std::printf("Defect segments: %zu\n", r.segments.size());
  for (const Segment& s : r.segments)
    std::printf("  %-13s %9s - %9s s  (%.3f s, %d frames, mean p=%.3f)\n", s.label.c_str(),
                seconds_text(s.start_seconds).c_str(), seconds_text(s.end_seconds).c_str(),
                s.duration_seconds, s.frame_count, s.mean_score);
  std::printf("Black segments (heuristic): %zu\n", r.black_segments.size());
  for (const Segment& s : r.black_segments)
    std::printf("  %-13s %9s - %9s s  (%.3f s, %d frames)\n", "black",
                seconds_text(s.start_seconds).c_str(), seconds_text(s.end_seconds).c_str(),
                s.duration_seconds, s.frame_count);
  std::printf("Freeze intervals: %zu\n", r.temporal.freezes.size());
  for (const FreezeInterval& f : r.temporal.freezes)
    std::printf("  %-13s %9s - %9s s  (%.3f s, %d frames, confidence %.2f%s)\n", "freeze",
                seconds_text(f.start_seconds).c_str(), seconds_text(f.end_seconds).c_str(),
                f.duration_seconds, f.frame_count, f.confidence,
                f.overlaps_black ? ", overlaps black" : "");
  std::printf("Warnings: %zu\n", r.warnings.size());
  for (const std::string& warning : r.warnings) std::printf("  %s\n", warning.c_str());
  const double wall = r.wall_seconds + w.total_seconds;
  std::printf("Elapsed %.3f s with %d thread(s): %.1f frames/s decoded, %.1f frames/s analyzed, "
              "%.2fx media duration\n",
              wall, r.threads, static_cast<double>(r.decoded_frames) / wall,
              static_cast<double>(r.sampled_frames) / wall, r.analyzed_duration_seconds / wall);
  std::printf("Report: %s\n", output.c_str());
}

int cmd_analyze(const std::vector<std::string>& args) {
  const ParsedArgs p = parse_args(
      args, {{"model", true},          {"output", true},             {"sample-fps", true},
             {"every-n", true},        {"threads", true},            {"decoder-threads", true},
             {"analysis-long-side", true}, {"freeze-threshold", true},
             {"min-freeze-seconds", true}, {"min-freeze-frames", true}, {"config", true},
             {"no-frames", false},     {"include-path", false},      {"max-frames", true},
             {"quiet", false},         {"tuning", true, true},       {"html", true},
             {"hwaccel", true}});
  if (p.help) {
    print_help_for("analyze", stdout);
    return kExitSuccess;
  }
  expect_positionals(p, 1, "<video> argument");
  const std::string video = p.positionals[0];
  require_input_file_argument(video, "<video>");
  const std::string model_path = require_option(p, "model");
  const std::string output = require_option(p, "output");

  AnalysisConfig cfg;  // built-in defaults
  if (p.has("config")) load_config_file(string_option(p, "config"), cfg);
  apply_sampling_options(p, cfg);
  cfg.threads = static_cast<int>(int_option(p, "threads", cfg.threads, 1, 64));
  cfg.decoder_threads =
      static_cast<int>(int_option(p, "decoder-threads", cfg.decoder_threads, 1, 64));
  if (p.has("freeze-threshold"))
    cfg.freeze_threshold = parse_number(p.str("freeze-threshold"), "freeze-threshold");
  if (p.has("min-freeze-seconds"))
    cfg.min_freeze_seconds = parse_number(p.str("min-freeze-seconds"), "min-freeze-seconds");
  cfg.min_freeze_frames =
      static_cast<int>(int_option(p, "min-freeze-frames", cfg.min_freeze_frames, 2, 100000));
  if (p.has("hwaccel")) cfg.hwaccel = p.str("hwaccel");
  if (p.flag("no-frames")) cfg.include_frames = false;
  if (p.flag("include-path")) cfg.include_path = true;
  cfg.validate();
  PipelineTuning tuning;
  if (p.has("tuning"))
    for (const std::string& t : p.values.at("tuning")) tuning.apply(t);

  const Model model = Model::load(model_path);
  check_output_path(output);
  const std::string html = p.has("html") ? string_option(p, "html") : "";
  if (!html.empty()) check_output_path(html);
  install_sigint_handler();
  const AnalysisResult result = analyze_video(video, cfg, model, tuning, &g_interrupted);
  if (g_interrupted.load())
    throw Error(ErrorCategory::Interrupted, "interrupted; no report was written");
  const ReportWriteInfo w = write_analysis_report(result, cfg, model, video, output);
  if (!html.empty()) write_html_report_file(output, html);
  if (!p.flag("quiet")) {
    print_analysis_summary(video, result, model, cfg, w, output);
    if (!html.empty()) std::printf("HTML  : %s\n", html.c_str());
  }
  return kExitSuccess;
}

std::vector<int> parse_thread_list(const std::string& text) {
  std::vector<int> out;
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t comma = text.find(',', start);
    const std::string item =
        text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
    const long long v = parse_integer(item, "threads");
    if (v < 1 || v > 64) usage("option '--threads' entries must be in [1, 64], got '" + item + "'");
    if (std::find(out.begin(), out.end(), static_cast<int>(v)) == out.end())
      out.push_back(static_cast<int>(v));
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  return out;
}

BenchOptions bench_options_from(const ParsedArgs& p) {
  BenchOptions o;
  o.video = p.positionals[0];
  require_input_file_argument(o.video, "<video>");
  o.model = require_option(p, "model");
  apply_sampling_options(p, o.config);
  o.repeat = static_cast<int>(int_option(p, "repeat", 5, 1, 1000));
  o.warmup = static_cast<int>(int_option(p, "warmup", 1, 0, 100));
  o.label = p.has("label") ? p.str("label") : "";
  if (p.has("hwaccel")) o.config.hwaccel = p.str("hwaccel");
  o.config.validate();
  if (p.has("tuning")) {
    for (const std::string& t : p.values.at("tuning")) {
      o.tuning.apply(t);
      o.tuning_args.push_back(t);
    }
  }
  return o;
}

const std::vector<OptionSpec> kBenchSpecs = {
    {"model", true},   {"output", true},     {"threads", true},
    {"repeat", true},  {"warmup", true},     {"sample-fps", true},
    {"every-n", true}, {"analysis-long-side", true}, {"max-frames", true},
    {"label", true},   {"tuning", true, true}, {"hwaccel", true}};

int cmd_bench(const std::vector<std::string>& args, const std::string& argv0) {
  const ParsedArgs p = parse_args(args, kBenchSpecs);
  if (p.help) {
    print_help_for("bench", stdout);
    return kExitSuccess;
  }
  expect_positionals(p, 1, "<video> argument");
  BenchOptions o = bench_options_from(p);
  const std::string output = require_option(p, "output");
  if (p.has("threads")) {
    o.threads = parse_thread_list(p.str("threads"));
  } else {
    AnalysisConfig probe;
    o.threads = {1, 2, 4};
    const int hc = probe.effective_threads();
    if (std::find(o.threads.begin(), o.threads.end(), hc) == o.threads.end())
      o.threads.push_back(hc);
  }
  o.command_line = "mediasentry bench";
  for (const std::string& a : args) o.command_line += " " + a;
  check_output_path(output);
  install_sigint_handler();
  const nlohmann::ordered_json j = run_bench(o, self_executable_path(argv0), &g_interrupted);
  write_json_atomic(j, output);

  std::printf("%-8s %12s %12s %12s %10s %12s %10s\n", "threads", "decode fps", "process fps",
              "sampled fps", "realtime", "wall s", "RSS MiB");
  for (const auto& c : j["configurations"]) {
    const double rss = c["peak_rss_bytes"].is_null()
                           ? 0.0
                           : c["peak_rss_bytes"].get<double>() / (1024.0 * 1024.0);
    std::printf("%-8d %12.1f %12.1f %12.1f %9.2fx %12.3f %10.1f\n", c["threads"].get<int>(),
                c["decode_only_fps"]["median"].get<double>(),
                c["processing_fps"]["median"].get<double>(),
                c["sampled_fps"]["median"].get<double>(),
                c["realtime_factor"]["median"].get<double>(),
                c["wall_seconds"]["median"].get<double>(), rss);
  }
  std::printf("(medians of %d runs after %d warm-up; details in %s)\n", o.repeat, o.warmup,
              output.c_str());
  return kExitSuccess;
}

// Internal: one benchmark configuration in this process; prints its JSON to stdout.
int cmd_bench_run(const std::vector<std::string>& args) {
  const ParsedArgs p = parse_args(args, kBenchSpecs);
  expect_positionals(p, 1, "<video> argument");
  const BenchOptions o = bench_options_from(p);
  const int threads = static_cast<int>(int_option(p, "threads", 1, 1, 64));
  install_sigint_handler();
  const nlohmann::ordered_json j = run_bench_configuration(o, threads, &g_interrupted);
  assert_all_finite(j);
  std::cout << j.dump() << '\n' << std::flush;  // the parent reads this before we exit
  return kExitSuccess;
}


int cmd_html(const std::vector<std::string>& args) {
  const ParsedArgs p = parse_args(args, {{"output", true}});
  if (p.help) {
    std::fputs(kHtmlHelp, stdout);
    return kExitSuccess;
  }
  expect_positionals(p, 1, "<report.json> argument");
  const std::string output = require_option(p, "output");
  check_output_path(output);
  write_html_report_file(p.positionals[0], output);
  std::printf("wrote %s\n", output.c_str());
  return kExitSuccess;
}

int run(const std::vector<std::string>& argv, std::string& command, const std::string& argv0) {
  if (argv.empty()) {
    std::fputs(kGlobalHelp, stderr);
    return kExitUsage;
  }
  command = argv[0];
  const std::vector<std::string> rest(argv.begin() + 1, argv.end());
  if (command == "--help" || command == "-h" || command == "help") {
    std::fputs(kGlobalHelp, stdout);
    return kExitSuccess;
  }
  if (command == "version" || command == "--version") return cmd_version();
  if (command == "inspect") return cmd_inspect(rest);
  if (command == "synth") return cmd_synth(rest);
  if (command == "extract-features") return cmd_extract_features(rest);
  if (command == "analyze") return cmd_analyze(rest);
  if (command == "html") return cmd_html(rest);
  if (command == "bench") return cmd_bench(rest, argv0);
  if (command == "bench-run") return cmd_bench_run(rest);
  const std::string unknown = command;
  command.clear();
  usage("unknown command '" + unknown + "'");
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> args;
  for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
  std::string command;
  try {
    return run(args, command, argc > 0 ? argv[0] : "mediasentry");
  } catch (const Error& e) {
    std::fprintf(stderr, "mediasentry: %s error: %s\n", category_name(e.category()), e.what());
    if (e.category() == ErrorCategory::Usage) {
      std::fputs("\n", stderr);
      print_help_for(command, stderr);
    }
    return exit_code_for(e.category());
  } catch (const std::bad_alloc&) {
    std::fprintf(stderr, "mediasentry: internal error: out of memory\n");
    return kExitInternal;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mediasentry: internal error: %s\n", e.what());
    return kExitInternal;
  }
}

// MediaSentry command-line interface.
//
// This file contains argument parsing and presentation only. All behaviour lives in the
// mediasentry library so that tests can call it directly.
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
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

void print_help_for(const std::string& command, FILE* out) {
  if (command == "inspect") std::fputs(kInspectHelp, out);
  else if (command == "synth") std::fputs(kSynthHelp, out);
  else if (command == "extract-features") std::fputs(kExtractHelp, out);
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

int run(const std::vector<std::string>& argv, std::string& command) {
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
    return run(args, command);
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

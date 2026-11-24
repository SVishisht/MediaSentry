#include "mediasentry/core/config.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <thread>

#include "mediasentry/core/error.hpp"

namespace mediasentry {

namespace {

[[noreturn]] void usage(const std::string& msg) { throw Error(ErrorCategory::Usage, msg); }

double get_number(const nlohmann::json& v, const std::string& key, const std::string& source) {
  if (!v.is_number()) usage(source + ": '" + key + "' must be a number");
  const double d = v.get<double>();
  if (!std::isfinite(d)) usage(source + ": '" + key + "' must be finite");
  return d;
}

std::int64_t get_integer(const nlohmann::json& v, const std::string& key,
                         const std::string& source) {
  if (!v.is_number_integer()) usage(source + ": '" + key + "' must be an integer");
  return v.get<std::int64_t>();
}

bool get_bool(const nlohmann::json& v, const std::string& key, const std::string& source) {
  if (!v.is_boolean()) usage(source + ": '" + key + "' must be true or false");
  return v.get<bool>();
}

}  // namespace

void AnalysisConfig::validate() const {
  if (every_n < 0) usage("--every-n must be >= 1");
  if (every_n == 0 && !(sample_fps > 0.0 && sample_fps <= 1000.0))
    usage("--sample-fps must be in (0, 1000]");
  if (analysis_long_side < 16 || analysis_long_side > 4096)
    usage("--analysis-long-side must be in [16, 4096]");
  if (max_frames < 0) usage("--max-frames must be >= 0");
  if (!(freeze_threshold > 0.0 && freeze_threshold <= 1.0))
    usage("--freeze-threshold must be in (0, 1]");
  if (!(min_freeze_seconds >= 0.0 && min_freeze_seconds <= 3600.0))
    usage("--min-freeze-seconds must be in [0, 3600]");
  if (min_freeze_frames < 2 || min_freeze_frames > 100000)
    usage("--min-freeze-frames must be in [2, 100000]");
  if (!(static_scene_threshold >= 0.0 && static_scene_threshold <= 1.0))
    usage("static_scene_threshold must be in [0, 1]");
  if (!(black_fraction_threshold > 0.0 && black_fraction_threshold <= 1.0))
    usage("black_fraction_threshold must be in (0, 1]");
  if (!(segment_min_seconds >= 0.0 && segment_min_seconds <= 3600.0))
    usage("segment_min_seconds must be in [0, 3600]");
  if (!(segment_gap_seconds >= 0.0 && segment_gap_seconds <= 3600.0))
    usage("segment_gap_seconds must be in [0, 3600]");
  if (!(relative_blur_window_seconds > 0.0 && relative_blur_window_seconds <= 3600.0))
    usage("relative_blur_window_seconds must be in (0, 3600]");
  if (!(relative_blur_drop_factor > 1.0 && relative_blur_drop_factor <= 1e6))
    usage("relative_blur_drop_factor must be in (1, 1e6]");
  if (!(relative_blur_floor_laplacian >= 0.0 && relative_blur_floor_laplacian <= 1e9))
    usage("relative_blur_floor_laplacian must be in [0, 1e9]");
  if (relative_blur_min_reference < 1 || relative_blur_min_reference > 100000)
    usage("relative_blur_min_reference must be in [1, 100000]");
  if (threads < 0 || threads > 64) usage("--threads must be in [1, 64]");
  if (decoder_threads < 0 || decoder_threads > 64) usage("--decoder-threads must be in [1, 64]");
  if (queue_capacity < 1 || queue_capacity > 1024) usage("queue_capacity must be in [1, 1024]");
  if (hwaccel != "none" && hwaccel != "videotoolbox")
    usage("--hwaccel must be 'none' or 'videotoolbox', got '" + hwaccel + "'");
}

void AnalysisConfig::apply_json(const nlohmann::json& j, const std::string& source) {
  if (!j.is_object()) usage(source + ": top level must be a JSON object");
  for (auto it = j.begin(); it != j.end(); ++it) {
    const std::string& k = it.key();
    const auto& v = it.value();
    if (!k.empty() && k[0] == '_') continue;  // documentation keys
    if (k == "sample_fps") sample_fps = get_number(v, k, source);
    else if (k == "every_n") every_n = static_cast<int>(get_integer(v, k, source));
    else if (k == "analysis_long_side")
      analysis_long_side = static_cast<int>(get_integer(v, k, source));
    else if (k == "max_frames") max_frames = get_integer(v, k, source);
    else if (k == "freeze_threshold") freeze_threshold = get_number(v, k, source);
    else if (k == "min_freeze_seconds") min_freeze_seconds = get_number(v, k, source);
    else if (k == "min_freeze_frames")
      min_freeze_frames = static_cast<int>(get_integer(v, k, source));
    else if (k == "static_scene_threshold") static_scene_threshold = get_number(v, k, source);
    else if (k == "black_fraction_threshold")
      black_fraction_threshold = get_number(v, k, source);
    else if (k == "segment_min_seconds") segment_min_seconds = get_number(v, k, source);
    else if (k == "segment_gap_seconds") segment_gap_seconds = get_number(v, k, source);
    else if (k == "relative_blur") relative_blur = get_bool(v, k, source);
    else if (k == "relative_blur_window_seconds")
      relative_blur_window_seconds = get_number(v, k, source);
    else if (k == "relative_blur_drop_factor") relative_blur_drop_factor = get_number(v, k, source);
    else if (k == "relative_blur_floor_laplacian")
      relative_blur_floor_laplacian = get_number(v, k, source);
    else if (k == "relative_blur_min_reference")
      relative_blur_min_reference = static_cast<int>(get_integer(v, k, source));
    else if (k == "threads") threads = static_cast<int>(get_integer(v, k, source));
    else if (k == "decoder_threads") decoder_threads = static_cast<int>(get_integer(v, k, source));
    else if (k == "queue_capacity") queue_capacity = static_cast<int>(get_integer(v, k, source));
    else if (k == "include_frames") include_frames = get_bool(v, k, source);
    else if (k == "include_path") include_path = get_bool(v, k, source);
    else if (k == "hwaccel") {
      if (!v.is_string()) usage(source + ": 'hwaccel' must be a string");
      hwaccel = v.get<std::string>();
    }
    else usage(source + ": unknown config key '" + k + "'");
  }
}

nlohmann::ordered_json AnalysisConfig::to_json() const {
  nlohmann::ordered_json j;
  if (every_n > 0) {
    j["sampling_mode"] = "every_n";
    j["every_n"] = every_n;
  } else {
    j["sampling_mode"] = "timestamp";
    j["sample_fps"] = sample_fps;
  }
  j["analysis_long_side"] = analysis_long_side;
  j["max_frames"] = max_frames;
  j["freeze_threshold"] = freeze_threshold;
  j["min_freeze_seconds"] = min_freeze_seconds;
  j["min_freeze_frames"] = min_freeze_frames;
  j["static_scene_threshold"] = static_scene_threshold;
  j["black_fraction_threshold"] = black_fraction_threshold;
  j["segment_min_seconds"] = segment_min_seconds;
  j["segment_gap_seconds"] = segment_gap_seconds;
  j["relative_blur"] = relative_blur;
  j["relative_blur_window_seconds"] = relative_blur_window_seconds;
  j["relative_blur_drop_factor"] = relative_blur_drop_factor;
  j["relative_blur_floor_laplacian"] = relative_blur_floor_laplacian;
  j["relative_blur_min_reference"] = relative_blur_min_reference;
  j["include_frames"] = include_frames;
  j["include_path"] = include_path;
  return j;
}

int AnalysisConfig::effective_threads() const {
  if (threads > 0) return threads;
  const unsigned hc = std::thread::hardware_concurrency();
  return static_cast<int>(std::clamp<unsigned>(hc == 0 ? 1U : hc, 1U, 8U));
}

int AnalysisConfig::effective_decoder_threads() const {
  return decoder_threads > 0 ? decoder_threads : effective_threads();
}

void load_config_file(const std::string& path, AnalysisConfig& cfg) {
  std::ifstream in(path);
  if (!in) usage("cannot open config file '" + path + "'");
  nlohmann::json j;
  try {
    in >> j;
  } catch (const nlohmann::json::exception& e) {
    usage("config file '" + path + "' is not valid JSON: " + e.what());
  }
  cfg.apply_json(j, "config file '" + path + "'");
}

void PipelineTuning::apply(const std::string& assignment) {
  const auto eq = assignment.find('=');
  if (eq == std::string::npos) usage("--tuning expects key=0|1, got '" + assignment + "'");
  const std::string key = assignment.substr(0, eq);
  const std::string val = assignment.substr(eq + 1);
  if (val != "0" && val != "1") usage("--tuning " + key + " expects 0 or 1");
  const bool b = val == "1";
  if (key == "fused_convert") fused_convert = b;
  else if (key == "convert_sampled_only") convert_sampled_only = b;
  else if (key == "use_frame_pool") use_frame_pool = b;
  else if (key == "limit_opencv_threads") limit_opencv_threads = b;
  else if (key == "luma_fast_path") luma_fast_path = b;
  else if (key == "convert_in_workers") convert_in_workers = b;
  else usage("unknown --tuning key '" + key + "'");
}

nlohmann::ordered_json PipelineTuning::to_json() const {
  nlohmann::ordered_json j;
  j["fused_convert"] = fused_convert;
  j["convert_sampled_only"] = convert_sampled_only;
  j["use_frame_pool"] = use_frame_pool;
  j["limit_opencv_threads"] = limit_opencv_threads;
  j["luma_fast_path"] = luma_fast_path;
  j["convert_in_workers"] = convert_in_workers;
  return j;
}

}  // namespace mediasentry

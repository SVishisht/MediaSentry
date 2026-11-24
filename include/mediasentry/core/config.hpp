// Effective analysis configuration. Precedence: CLI flags > --config file > built-in defaults.
// The built-in defaults below are mirrored in config/default.json (a test asserts they agree).
#pragma once

#include <cstdint>
#include <string>

#include <nlohmann/json.hpp>

namespace mediasentry {

struct AnalysisConfig {
  // --- Sampling -------------------------------------------------------------
  double sample_fps = 5.0;        // timestamp-based sampling rate; used when every_n == 0
  int every_n = 0;                // > 0: sample every Nth decoded frame instead
  int analysis_long_side = 640;   // longer side of the analysis-resolution frame, px
  std::int64_t max_frames = 0;    // stop after this many decoded frames (0 = no limit)

  // --- Temporal analysis ----------------------------------------------------
  double freeze_threshold = 0.003;         // signature difference below this = "unchanged"
  double min_freeze_seconds = 1.0;
  int min_freeze_frames = 3;
  double static_scene_threshold = 0.006;   // median signature difference below this = warning
  double black_fraction_threshold = 0.98;  // heuristic black flag: black_fraction >= this
  double segment_min_seconds = 0.4;        // defect segments shorter than this are dropped
  double segment_gap_seconds = 0.5;        // member frames up to this far apart are joined

  // --- Relative blur check (video; docs/PREREGISTRATION_RELATIVE_BLUR.md) -----
  // A usable/blurry frame is blurry when its log1p(laplacian_var) is below the median of its
  // neighbours within +-window by more than ln(drop_factor), or below log1p(floor_laplacian).
  bool relative_blur = true;
  double relative_blur_window_seconds = 10.0;
  double relative_blur_drop_factor = 4.0;
  double relative_blur_floor_laplacian = 5.0;
  int relative_blur_min_reference = 5;

  // --- Execution (never changes results; reported under "performance") ---------
  int threads = 0;          // worker threads; 0 = hardware concurrency capped at 8
  int decoder_threads = 0;  // libavcodec decoder threads; 0 = same as `threads`
  int queue_capacity = 8;   // bounded queue between decode thread and workers
  std::string hwaccel = "none";  // "none" or "videotoolbox" (macOS); falls back to software

  // --- Report ---------------------------------------------------------------
  bool include_frames = true;  // per-frame records in the report
  bool include_path = false;   // full input path in the report (default: file name only)

  // Validates ranges; throws Error(Usage) with an actionable message.
  void validate() const;
  // Overlays keys from a JSON object (unknown keys and wrong types are usage errors;
  // keys starting with '_' are documentation and ignored).
  void apply_json(const nlohmann::json& j, const std::string& source);
  // Result-affecting configuration only (stable key order).
  nlohmann::ordered_json to_json() const;
  // Resolved worker / decoder thread counts.
  int effective_threads() const;
  int effective_decoder_threads() const;
};

// Loads a JSON config file and overlays it on `cfg`. Throws Error(Usage) on problems.
void load_config_file(const std::string& path, AnalysisConfig& cfg);

// Switches used only by the benchmark to measure optimizations (before/after). Defaults are
// the optimized paths; none of them is exposed as a normal `analyze` option.
struct PipelineTuning {
  bool fused_convert = true;         // false: convert at native size, then cv::resize
  bool convert_sampled_only = true;  // false: convert every decoded frame
  bool use_frame_pool = true;        // false: allocate a fresh buffer per sampled frame
  bool limit_opencv_threads = true;  // false: leave OpenCV's internal thread pool alone
  bool luma_fast_path = true;        // false: YUV -> BGR -> grey (the features/v1 path)
  bool convert_in_workers = true;    // false: convert on the decode thread (threads > 1 only)
  // Parses "key=value" (value 0/1). Throws Error(Usage) for unknown keys.
  void apply(const std::string& assignment);
  nlohmann::ordered_json to_json() const;
};

}  // namespace mediasentry

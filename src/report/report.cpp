#include "mediasentry/report/report.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <system_error>

#include <unistd.h>

#include "mediasentry/core/error.hpp"
#include "mediasentry/core/version.hpp"
#include "mediasentry/util/memory_usage.hpp"
#include "mediasentry/util/timer.hpp"

namespace mediasentry {

namespace {

nlohmann::ordered_json rational_json(const Rational& r) {
  nlohmann::ordered_json j;
  if (r.num <= 0 || r.den <= 0) return nullptr;
  j["num"] = r.num;
  j["den"] = r.den;
  j["value"] = r.value();
  return j;
}

void check_finite(const nlohmann::ordered_json& j, const std::string& path) {
  if (j.is_number_float()) {
    if (!std::isfinite(j.get<double>()))
      throw Error(ErrorCategory::Internal, "non-finite number in JSON output at '" + path + "'");
  } else if (j.is_object()) {
    for (auto it = j.begin(); it != j.end(); ++it) check_finite(it.value(), path + "/" + it.key());
  } else if (j.is_array()) {
    std::size_t i = 0;
    for (const auto& v : j) check_finite(v, path + "/" + std::to_string(i++));
  }
}

}  // namespace

nlohmann::ordered_json media_info_json(const MediaInfo& info) {
  nlohmann::ordered_json j;
  j["container_format"] = info.container_format;
  j["codec"] = info.codec_name;
  j["codec_long_name"] = info.codec_long_name;
  if (info.profile.empty()) j["profile"] = nullptr;
  else j["profile"] = info.profile;
  j["pixel_format"] = info.pixel_format;
  j["bit_depth"] = info.bit_depth;
  j["color_range"] = info.color_range;
  j["color_space"] = info.color_space;
  j["width"] = info.width;
  j["height"] = info.height;
  j["rotation_degrees"] = info.rotation_degrees;
  j["display_width"] = info.display_width;
  j["display_height"] = info.display_height;
  j["time_base"] = {{"num", info.time_base.num}, {"den", info.time_base.den}};
  j["avg_frame_rate"] = rational_json(info.avg_frame_rate);
  j["real_frame_rate"] = rational_json(info.real_frame_rate);
  if (info.duration_seconds) j["duration_seconds"] = *info.duration_seconds;
  else j["duration_seconds"] = nullptr;
  if (info.start_time_seconds) j["start_time_seconds"] = *info.start_time_seconds;
  else j["start_time_seconds"] = nullptr;
  if (info.bit_rate) j["bit_rate"] = *info.bit_rate;
  else j["bit_rate"] = nullptr;
  if (info.header_frame_count) j["header_frame_count"] = *info.header_frame_count;
  else j["header_frame_count"] = nullptr;
  j["stream_index"] = info.stream_index;
  j["stream_count"] = info.stream_count;
  return j;
}

void assert_all_finite(const nlohmann::ordered_json& j) { check_finite(j, ""); }

std::string sanitize_utf8(const std::string& text) {
  std::string out;
  out.reserve(text.size());
  const auto* s = reinterpret_cast<const unsigned char*>(text.data());
  const std::size_t n = text.size();
  std::size_t i = 0;
  while (i < n) {
    const unsigned char c = s[i];
    std::size_t len = 0;
    std::uint32_t cp = 0;
    if (c < 0x80) { len = 1; cp = c; }
    else if (c >= 0xC2 && c <= 0xDF) { len = 2; cp = c & 0x1FU; }
    else if (c >= 0xE0 && c <= 0xEF) { len = 3; cp = c & 0x0FU; }
    else if (c >= 0xF0 && c <= 0xF4) { len = 4; cp = c & 0x07U; }
    bool ok = len != 0 && i + len <= n;
    for (std::size_t k = 1; ok && k < len; ++k) {
      if ((s[i + k] & 0xC0U) != 0x80U) ok = false;
      else cp = (cp << 6) | (s[i + k] & 0x3FU);
    }
    // Reject overlong forms, surrogates and values past U+10FFFF.
    if (ok && ((len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000) ||
               (cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF))
      ok = false;
    if (ok) {
      out.append(text, i, len);
      i += len;
    } else {
      out += "\xEF\xBF\xBD";  // U+FFFD
      ++i;
    }
  }
  return out;
}

const std::vector<std::string>& report_limitations() {
  // Adjacent string literals below are intentional line continuations.
  // NOLINTBEGIN(bugprone-suspicious-missing-comma)
  static const std::vector<std::string> kLimitations = {
      "The classifier was trained on synthetic, procedurally generated images. It was tested on "
      "real camera content with defects added by code (docs/EVALUATION.md); defects produced by "
      "a real camera have not been measured.",
      "For video, blur is judged against neighbouring frames (relative_blur); a clip that is "
      "soft from start to end is only flagged below an absolute sharpness floor.",
      "Each frame gets exactly one label; compound defects (for example blurry and dark at "
      "once) are not modelled.",
      "Only sampled frames are analyzed, so segment and freeze boundaries are accurate to about "
      "one sampling interval.",
      "A naturally static scene looks like a frozen video; freeze intervals are candidates, "
      "not certainties (see static_scene_risk and the confidence value). On clean real clips "
      "with motionless stretches, freezes were reported where nothing was wrong.",
      "Features are computed at the analysis resolution; fine detail lost by downscaling, or "
      "softness added by upscaling small videos, affects the sharpness features.",
      "Audio streams, interlacing and HDR transfer functions are not analyzed.",
  };
  // NOLINTEND(bugprone-suspicious-missing-comma)
  return kLimitations;
}

namespace {

nlohmann::ordered_json segment_json(const Segment& s, const char* score_key) {
  nlohmann::ordered_json j;
  j["label"] = s.label;
  j["start_seconds"] = s.start_seconds;
  j["end_seconds"] = s.end_seconds;
  j["duration_seconds"] = s.duration_seconds;
  j["start_frame_index"] = s.start_frame_index;
  j["end_frame_index"] = s.end_frame_index;
  j["frame_count"] = s.frame_count;
  j[score_key] = s.mean_score;
  return j;
}

}  // namespace

nlohmann::ordered_json build_report(const AnalysisResult& r, const AnalysisConfig& config,
                                    const Model& model, const std::string& input_path,
                                    double report_write_seconds) {
  namespace fs = std::filesystem;
  nlohmann::ordered_json j;
  j["schema"] = kReportSchemaVersion;
  {
    nlohmann::ordered_json tool;
    tool["name"] = kToolName;
    tool["version"] = kToolVersion;
    const std::string commit = git_commit();
    if (commit.empty() || commit == "unknown") tool["git_commit"] = nullptr;
    else tool["git_commit"] = commit;
    j["tool"] = tool;
  }
  {
    nlohmann::ordered_json m;
    m["schema"] = kModelSchemaVersion;
    m["model_version"] = model.model_version();
    m["feature_schema"] = kFeatureSchemaVersion;
    m["classes"] = model.classes();
    m["synthetic_training_data"] = true;
    j["model"] = m;
  }
  {
    nlohmann::ordered_json f;
    f["schema"] = kFeatureSchemaVersion;
    f["names"] = nlohmann::ordered_json::array();
    for (const char* name : kFeatureNames) f["names"].push_back(name);
    j["features"] = f;
  }
  j["config"] = config.to_json();
  {
    nlohmann::ordered_json in;
    in["file_name"] = sanitize_utf8(fs::path(input_path).filename().string());
    in["size_bytes"] = r.media.file_size_bytes;
    if (config.include_path) {
      std::error_code ec;
      const fs::path abs = fs::absolute(fs::path(input_path), ec);
      in["path"] = sanitize_utf8(ec ? input_path : abs.lexically_normal().string());
    }
    j["input"] = in;
  }
  j["media"] = media_info_json(r.media);
  {
    nlohmann::ordered_json f;
    f["decoded"] = r.decoded_frames;
    f["sampled"] = r.sampled_frames;
    f["first_timestamp_seconds"] = r.first_timestamp;
    f["last_timestamp_seconds"] = r.last_timestamp;
    f["analyzed_duration_seconds"] = r.analyzed_duration_seconds;
    f["stopped_at_max_frames"] = r.stopped_at_max_frames;
    j["frames"] = f;
  }
  {
    nlohmann::ordered_json s;
    s["classes"] = nlohmann::ordered_json::array();
    std::int64_t defects = 0;
    const double total = r.sampled_frames > 0 ? static_cast<double>(r.sampled_frames) : 1.0;
    for (std::size_t c = 0; c < model.classes().size(); ++c) {
      const std::int64_t count = c < r.class_counts.size() ? r.class_counts[c] : 0;
      if (static_cast<int>(c) != model.usable_index()) defects += count;
      nlohmann::ordered_json e;
      e["label"] = model.classes()[c];
      e["count"] = count;
      e["percent"] = 100.0 * static_cast<double>(count) / total;
      s["classes"].push_back(e);
    }
    s["defect_frames"] = defects;
    s["defect_percent"] = 100.0 * static_cast<double>(defects) / total;
    s["heuristic_black_frames"] = r.heuristic_black_frames;
    std::int64_t changed = 0;
    for (const FrameRecord& f : r.frames)
      if (f.prediction.label != f.model_label) ++changed;
    s["relative_blur_changed_frames"] = changed;
    j["summary"] = s;
  }
  j["segments"] = nlohmann::ordered_json::array();
  for (const Segment& s : r.segments) j["segments"].push_back(segment_json(s, "mean_probability"));
  j["black_segments"] = nlohmann::ordered_json::array();
  for (const Segment& s : r.black_segments)
    j["black_segments"].push_back(segment_json(s, "mean_black_fraction"));
  j["freeze_intervals"] = nlohmann::ordered_json::array();
  for (const FreezeInterval& f : r.temporal.freezes) {
    nlohmann::ordered_json e;
    e["start_seconds"] = f.start_seconds;
    e["end_seconds"] = f.end_seconds;
    e["duration_seconds"] = f.duration_seconds;
    e["start_frame_index"] = f.start_frame_index;
    e["end_frame_index"] = f.end_frame_index;
    e["frame_count"] = f.frame_count;
    e["mean_difference"] = f.mean_difference;
    e["max_difference"] = f.max_difference;
    e["confidence"] = f.confidence;
    e["overlaps_black"] = f.overlaps_black;
    j["freeze_intervals"].push_back(e);
  }
  {
    nlohmann::ordered_json t;
    t["signature"] = std::to_string(kSignatureWidth) + "x" + std::to_string(kSignatureHeight) +
                     " area-averaged luma";
    t["compared_pairs"] = r.temporal.compared_pairs;
    t["median_difference"] = r.temporal.median_difference;
    t["pairs_outside_freezes"] = r.temporal.pairs_outside_freezes;
    t["median_difference_outside_freezes"] = r.temporal.median_difference_outside_freezes;
    t["static_scene_risk"] = r.temporal.static_scene_risk;
    t["suppressed_black_runs"] = r.temporal.suppressed_black_runs;
    j["temporal"] = t;
  }
  if (config.include_frames) {
    nlohmann::ordered_json frames = nlohmann::ordered_json::array();
    for (const FrameRecord& f : r.frames) {
      nlohmann::ordered_json e;
      e["frame_index"] = f.frame_index;
      e["timestamp_seconds"] = f.timestamp;
      e["timestamp_estimated"] = f.timestamp_estimated;
      e["label"] = model.classes()[static_cast<std::size_t>(f.prediction.label)];
      e["probabilities"] = f.prediction.probabilities;
      e["features"] = f.features;
      e["black"] = f.black;
      if (f.signature_diff < 0.0) e["signature_diff"] = nullptr;
      else e["signature_diff"] = f.signature_diff;
      e["model_label"] = model.classes()[static_cast<std::size_t>(f.model_label)];
      if (f.sharpness_reference) e["sharpness_drop"] = f.sharpness_drop;
      else e["sharpness_drop"] = nullptr;
      frames.push_back(std::move(e));
    }
    j["frame_records"] = std::move(frames);
  }
  {
    nlohmann::ordered_json p;
    p["threads"] = r.threads;
    p["decoder_threads"] = r.decoder_threads;
    p["hwaccel_requested"] = r.hwaccel_requested;
    p["hwaccel_used"] = r.hwaccel_used;
    p["hardware_frames"] = r.hardware_frames;
    p["opencv_threads"] = r.opencv_threads;
    p["queue_capacity"] = r.queue_capacity;
    p["queue_high_water"] = r.queue_high_water;
    p["frame_pool_size"] = r.pool_size;
    p["frame_pool_high_water"] = r.pool_high_water;
    p["frame_buffer_bytes"] = r.frame_buffer_bytes;
    p["frame_memory_bound_bytes"] = r.frame_buffer_bytes * r.pool_size;
    nlohmann::ordered_json st;
    st["decode"] = r.timings.decode_seconds;
    st["convert_scale"] = r.timings.convert_seconds;
    st["features"] = r.timings.feature_seconds;
    st["inference"] = r.timings.inference_seconds;
    st["temporal"] = r.timings.temporal_seconds;
    st["report_write"] = report_write_seconds;
    p["stage_seconds"] = st;
    const double wall = r.wall_seconds + report_write_seconds;
    p["wall_seconds"] = wall;
    p["processing_fps"] = wall > 0.0 ? static_cast<double>(r.decoded_frames) / wall : 0.0;
    p["sampled_fps"] = wall > 0.0 ? static_cast<double>(r.sampled_frames) / wall : 0.0;
    p["realtime_factor"] = wall > 0.0 ? r.analyzed_duration_seconds / wall : 0.0;
    const std::int64_t rss = peak_rss_bytes();
    if (rss > 0) p["peak_rss_bytes"] = rss;
    else p["peak_rss_bytes"] = nullptr;
    j["performance"] = p;
  }
  j["warnings"] = r.warnings;
  j["limitations"] = report_limitations();
  return j;
}

void check_output_path(const std::string& path) {
  namespace fs = std::filesystem;
  if (path.empty()) throw Error(ErrorCategory::Output, "no output path given");
  std::error_code ec;
  const fs::path dest(path);
  if (fs::is_directory(dest, ec))
    throw Error(ErrorCategory::Output, "output path '" + path + "' is a directory");
  const fs::path dir = dest.has_parent_path() ? dest.parent_path() : fs::path(".");
  if (!fs::is_directory(dir, ec))
    throw Error(ErrorCategory::Output,
                "output directory '" + dir.string() + "' does not exist");
  if (::access(dir.c_str(), W_OK) != 0)
    throw Error(ErrorCategory::Output,
                "output directory '" + dir.string() + "' is not writable");
}

ReportWriteInfo write_analysis_report(const AnalysisResult& result, const AnalysisConfig& config,
                                      const Model& model, const std::string& input_path,
                                      const std::string& output_path) {
  Stopwatch sw;
  // First pass: build and serialize once to measure the cost, then record that cost in the
  // document that is actually written.
  nlohmann::ordered_json report = build_report(result, config, model, input_path, 0.0);
  assert_all_finite(report);
  try {
    (void)report.dump(2, ' ', false, nlohmann::json::error_handler_t::strict);
  } catch (const nlohmann::json::exception& e) {
    throw Error(ErrorCategory::Internal, std::string("cannot serialize report: ") + e.what());
  }
  ReportWriteInfo info;
  info.build_seconds = sw.seconds();
  report = build_report(result, config, model, input_path, info.build_seconds);
  info.wall_seconds = result.wall_seconds + info.build_seconds;
  write_json_atomic(report, output_path);
  info.total_seconds = sw.seconds();
  return info;
}

void write_json_atomic(const nlohmann::ordered_json& j, const std::string& path) {
  assert_all_finite(j);
  namespace fs = std::filesystem;
  if (path.empty()) throw Error(ErrorCategory::Output, "no output path given");
  std::error_code ec;
  const fs::path dest(path);
  if (fs::is_directory(dest, ec))
    throw Error(ErrorCategory::Output, "output path '" + path + "' is a directory");
  const fs::path dir = dest.has_parent_path() ? dest.parent_path() : fs::path(".");
  if (!fs::is_directory(dir, ec))
    throw Error(ErrorCategory::Output,
                "output directory '" + dir.string() + "' does not exist");
  const fs::path tmp =
      dir / (dest.filename().string() + ".tmp." + std::to_string(static_cast<long>(getpid())));
  std::string text;
  try {
    // error_handler strict: invalid UTF-8 in any string is an error, never silently emitted.
    text = j.dump(2, ' ', false, nlohmann::json::error_handler_t::strict);
  } catch (const nlohmann::json::exception& e) {
    throw Error(ErrorCategory::Internal, std::string("cannot serialize JSON: ") + e.what());
  }
  text.push_back('\n');
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw Error(ErrorCategory::Output, "cannot create '" + tmp.string() + "'");
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    out.flush();
    if (!out) {
      out.close();
      fs::remove(tmp, ec);
      throw Error(ErrorCategory::Output, "failed to write '" + tmp.string() + "'");
    }
  }
  fs::rename(tmp, dest, ec);
  if (ec) {
    const std::string why = ec.message();
    fs::remove(tmp, ec);
    throw Error(ErrorCategory::Output, "cannot move report into place at '" + path + "': " + why);
  }
}

}  // namespace mediasentry

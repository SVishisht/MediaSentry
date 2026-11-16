#include "mediasentry/report/report.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <system_error>

#include <unistd.h>

#include "mediasentry/core/error.hpp"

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

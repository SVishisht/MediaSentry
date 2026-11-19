// Shared helpers for the C++ test suite: generated-media cache and small file utilities.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace mstest {

std::string source_dir();
std::string media_dir();   // build/<preset>/test_media, created on demand
std::string model_path();  // models/model.json in the source tree

struct ClipSpec {
  std::string scenario = "moving";
  int width = 320;
  int height = 180;
  int fps = 30;
  double duration = 2.0;
  std::string codec = "libx264";
  std::uint64_t seed = 1;
  bool vfr = false;
  std::string pixel_format;
  int rotation = 0;
  std::string extension = ".mp4";
};

// Generates the clip with the project's encoder (or reuses a cached copy made by an earlier
// test process) and returns its path. The sidecar is at truth_path(clip).
std::string ensure_clip(const ClipSpec& spec);
std::string truth_path(const std::string& clip_path);

nlohmann::json load_json(const std::string& path);
std::vector<unsigned char> read_file(const std::string& path);
void write_file(const std::string& path, const std::vector<unsigned char>& data);
// A path under media_dir()/tmp that is unique to this process.
std::string temp_path(const std::string& name);

// VideoEncoder::available(), except that encoders listed in the comma-separated environment
// variable MEDIASENTRY_TEST_HIDE_ENCODERS count as unavailable. This lets the skip path of the
// media tests be exercised on a machine that has every encoder.
bool encoder_available(const std::string& name);

}  // namespace mstest

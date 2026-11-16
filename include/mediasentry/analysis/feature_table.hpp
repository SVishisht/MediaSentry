// `mediasentry extract-features`: runs the C++ FeatureExtractor over a CSV manifest of images
// and writes a CSV with the manifest columns followed by the feature columns in schema order.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mediasentry {

struct ExtractOptions {
  std::string manifest;          // CSV with a header row and an `image_path` column
  std::string output;            // CSV to write (atomically)
  int analysis_long_side = 640;
  // Optional codec round trip: all images are encoded in manifest order as one clip (one image
  // per frame), decoded again with VideoDecoder, and features come from the decoded frames.
  std::string roundtrip_codec;   // "" = no round trip
  int roundtrip_quality = -1;    // CRF / qscale, -1 = codec default
};

struct ExtractSummary {
  std::int64_t rows = 0;
  std::string roundtrip_codec;         // resolved encoder name, "" without round trip
  std::string roundtrip_rate_control;  // e.g. "crf=23, preset=veryfast, gop=12"
};

inline constexpr int kRoundtripGop = 12;
inline constexpr int kRoundtripFps = 25;

// Throws Error(Usage) for bad options, Error(Input) for manifest or image problems and
// Error(Output) when the CSV cannot be written.
ExtractSummary extract_features_from_manifest(const ExtractOptions& options);

// Minimal RFC-4180 style CSV helpers (quotes supported, no embedded newlines).
std::vector<std::string> split_csv_line(const std::string& line);
std::string csv_escape(const std::string& field);

}  // namespace mediasentry

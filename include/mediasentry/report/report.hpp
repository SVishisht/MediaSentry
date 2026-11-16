// JSON serialization of media metadata and analysis results (schema mediasentry.report/1).
#pragma once

#include <string>

#include <nlohmann/json.hpp>

#include "mediasentry/io/video_decoder.hpp"

namespace mediasentry {

// Media metadata as a JSON object with stable key order. Unknown values are null.
nlohmann::ordered_json media_info_json(const MediaInfo& info);

// Serializes `j` (2-space indent, UTF-8) to `path` atomically: the text is written to a
// temporary file in the same directory and renamed over the destination, so readers never see
// a partial file. Throws Error(Output) on failure and Error(Internal) if `j` contains a
// non-finite number.
void write_json_atomic(const nlohmann::ordered_json& j, const std::string& path);

// Throws Error(Internal) naming the offending key path if any number in `j` is NaN or infinite.
void assert_all_finite(const nlohmann::ordered_json& j);

}  // namespace mediasentry

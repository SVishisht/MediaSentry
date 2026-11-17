// JSON serialization of media metadata and analysis results (schema mediasentry.report/1).
#pragma once

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "mediasentry/core/config.hpp"
#include "mediasentry/io/video_decoder.hpp"
#include "mediasentry/ml/model.hpp"
#include "mediasentry/pipeline/pipeline.hpp"

namespace mediasentry {

// Media metadata as a JSON object with stable key order. Unknown values are null.
nlohmann::ordered_json media_info_json(const MediaInfo& info);

// Serializes `j` (2-space indent, UTF-8) to `path` atomically: the text is written to a
// temporary file in the same directory and renamed over the destination, so readers never see
// a partial file. Throws Error(Output) on failure and Error(Internal) if `j` contains a
// non-finite number.
void write_json_atomic(const nlohmann::ordered_json& j, const std::string& path);

// Builds the mediasentry.report/1 document for a finished analysis. Everything that depends on
// timing, thread count or the machine is under the single key "performance"; the rest of the
// document is identical for any thread count. `report_write_seconds` is stored as
// performance.stage_seconds.report_write and added to the wall time.
nlohmann::ordered_json build_report(const AnalysisResult& result, const AnalysisConfig& config,
                                    const Model& model, const std::string& input_path,
                                    double report_write_seconds = 0.0);

struct ReportWriteInfo {
  double build_seconds = 0.0;   // building + serializing the document (recorded in the report)
  double total_seconds = 0.0;   // build_seconds + writing the file and renaming it into place
  double wall_seconds = 0.0;    // pipeline wall time + build_seconds (as stored in the report)
};

// Builds the report and writes it atomically to `output_path`.
ReportWriteInfo write_analysis_report(const AnalysisResult& result, const AnalysisConfig& config,
                                      const Model& model, const std::string& input_path,
                                      const std::string& output_path);

// Fails early (Error(Output)) if `path` cannot be a report destination: empty, a directory, or
// in a directory that does not exist or is not writable.
void check_output_path(const std::string& path);

// Replaces invalid UTF-8 sequences with U+FFFD so arbitrary file names can be stored in JSON.
std::string sanitize_utf8(const std::string& text);

// Static list of known limitations included in every report.
const std::vector<std::string>& report_limitations();

// Throws Error(Internal) naming the offending key path if any number in `j` is NaN or infinite.
void assert_all_finite(const nlohmann::ordered_json& j);

}  // namespace mediasentry

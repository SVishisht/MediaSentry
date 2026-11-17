// Report document: content, finiteness, privacy defaults and atomic writing.
#include <cmath>
#include <filesystem>
#include <limits>

#include <gtest/gtest.h>

#include "mediasentry/core/error.hpp"
#include "mediasentry/core/version.hpp"
#include "mediasentry/pipeline/pipeline.hpp"
#include "mediasentry/report/report.hpp"
#include "test_support.hpp"

using namespace mediasentry;
namespace fs = std::filesystem;

namespace {

const Model& model() {
  static const Model m = Model::load(mstest::model_path());
  return m;
}

std::string mixed_clip() {
  mstest::ClipSpec s;
  s.scenario = "mixed";
  s.width = 640;
  s.height = 360;
  s.duration = 20.0;
  s.seed = 24;
  return mstest::ensure_clip(s);
}

}  // namespace

TEST(Report, ContainsEveryRequiredSectionInStableOrder) {
  const std::string clip = mixed_clip();
  AnalysisConfig cfg;
  cfg.threads = 2;
  const AnalysisResult r = analyze_video(clip, cfg, model());
  const nlohmann::ordered_json j = build_report(r, cfg, model(), clip, 0.01);
  const std::vector<std::string> expected = {
      "schema", "tool", "model", "features", "config", "input", "media", "frames", "summary",
      "segments", "black_segments", "freeze_intervals", "temporal", "frame_records",
      "performance", "warnings", "limitations"};
  std::vector<std::string> keys;
  for (auto it = j.begin(); it != j.end(); ++it) keys.push_back(it.key());
  EXPECT_EQ(keys, expected);
  EXPECT_EQ(j["schema"], kReportSchemaVersion);
  EXPECT_EQ(j["tool"]["version"], kToolVersion);
  EXPECT_EQ(j["model"]["model_version"], model().model_version());
  EXPECT_EQ(j["model"]["feature_schema"], kFeatureSchemaVersion);
  EXPECT_EQ(j["features"]["names"].size(), static_cast<std::size_t>(kFeatureCount));
  EXPECT_EQ(j["frames"]["decoded"], 600);
  EXPECT_EQ(j["frames"]["sampled"], 100);
  EXPECT_EQ(j["frame_records"].size(), 100U);
  EXPECT_EQ(j["frame_records"][0]["features"].size(), static_cast<std::size_t>(kFeatureCount));
  EXPECT_EQ(j["frame_records"][0]["probabilities"].size(), static_cast<std::size_t>(kClassCount));
  EXPECT_TRUE(j["frame_records"][0]["signature_diff"].is_null());
  EXPECT_TRUE(j["frame_records"][1]["signature_diff"].is_number());
  double percent = 0.0;
  std::int64_t count = 0;
  for (const auto& c : j["summary"]["classes"]) {
    percent += c["percent"].get<double>();
    count += c["count"].get<std::int64_t>();
  }
  EXPECT_NEAR(percent, 100.0, 1e-9);
  EXPECT_EQ(count, 100);
  EXPECT_DOUBLE_EQ(j["performance"]["stage_seconds"]["report_write"].get<double>(), 0.01);
  for (const char* k : {"decode", "convert_scale", "features", "inference", "temporal"})
    EXPECT_GT(j["performance"]["stage_seconds"][k].get<double>(), 0.0) << k;
  EXPECT_GT(j["performance"]["processing_fps"].get<double>(), 0.0);
  EXPECT_GT(j["performance"]["realtime_factor"].get<double>(), 0.0);
  EXPECT_GT(j["performance"]["peak_rss_bytes"].get<std::int64_t>(), 1 << 20);
  EXPECT_FALSE(j["limitations"].empty());
  EXPECT_NO_THROW(assert_all_finite(j));
}

TEST(Report, PathIsOmittedUnlessRequestedAndFramesCanBeOmitted) {
  const std::string clip = mixed_clip();
  AnalysisConfig cfg;
  cfg.threads = 1;
  const AnalysisResult r = analyze_video(clip, cfg, model());
  nlohmann::ordered_json j = build_report(r, cfg, model(), clip);
  EXPECT_FALSE(j["input"].contains("path"));
  EXPECT_EQ(j["input"]["file_name"], fs::path(clip).filename().string());
  // No directory of the input leaks anywhere in the default report.
  EXPECT_EQ(j.dump().find(fs::path(clip).parent_path().string()), std::string::npos);
  cfg.include_path = true;
  cfg.include_frames = false;
  j = build_report(r, cfg, model(), clip);
  EXPECT_EQ(j["input"]["path"], fs::absolute(clip).lexically_normal().string());
  EXPECT_FALSE(j.contains("frame_records"));
}

TEST(Report, ValidWhenNoDefectsAreFound) {
  mstest::ClipSpec s;
  s.width = 640;
  s.height = 360;
  s.duration = 6.0;
  s.seed = 21;
  const std::string clip = mstest::ensure_clip(s);
  AnalysisConfig cfg;
  cfg.threads = 1;
  const AnalysisResult r = analyze_video(clip, cfg, model());
  const std::string out = mstest::temp_path("no_defects.json");
  write_analysis_report(r, cfg, model(), clip, out);
  const nlohmann::json j = mstest::load_json(out);
  EXPECT_TRUE(j["segments"].empty());
  EXPECT_TRUE(j["freeze_intervals"].empty());
  EXPECT_TRUE(j["black_segments"].empty());
  EXPECT_EQ(j["summary"]["defect_frames"], 0);
  EXPECT_GT(j["performance"]["stage_seconds"]["report_write"].get<double>(), 0.0);
}

TEST(Report, NonFiniteNumbersAreRejectedBeforeWriting) {
  nlohmann::ordered_json j;
  j["a"]["b"] = {1.0, std::numeric_limits<double>::quiet_NaN()};
  try {
    assert_all_finite(j);
    FAIL();
  } catch (const Error& e) {
    EXPECT_NE(std::string(e.what()).find("/a/b/1"), std::string::npos) << e.what();
  }
  const std::string out = mstest::temp_path("nonfinite.json");
  j["a"]["b"] = std::numeric_limits<double>::infinity();
  EXPECT_THROW(write_json_atomic(j, out), Error);
  EXPECT_FALSE(fs::exists(out));
}

TEST(Report, AtomicWriteLeavesNoTemporaryFileAndReplacesExisting) {
  const std::string dir = mstest::temp_path("atomic_dir");
  fs::create_directories(dir);
  const std::string out = dir + "/report.json";
  nlohmann::ordered_json j;
  j["value"] = 1;
  write_json_atomic(j, out);
  j["value"] = 2;
  write_json_atomic(j, out);
  EXPECT_EQ(mstest::load_json(out)["value"], 2);
  int entries = 0;
  for (const auto& e : fs::directory_iterator(dir)) {
    ++entries;
    EXPECT_EQ(e.path().filename(), "report.json");
  }
  EXPECT_EQ(entries, 1);
  // A failed write keeps the previous report intact.
  j["value"] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(write_json_atomic(j, out), Error);
  EXPECT_EQ(mstest::load_json(out)["value"], 2);
}

TEST(Report, OutputPathProblemsAreOutputErrors) {
  for (const std::string& path :
       {std::string(""), mstest::media_dir(), std::string("/nonexistent_dir/report.json")}) {
    try {
      check_output_path(path);
      FAIL() << path;
    } catch (const Error& e) {
      EXPECT_EQ(e.category(), ErrorCategory::Output);
    }
  }
  EXPECT_NO_THROW(check_output_path(mstest::temp_path("fine.json")));
}

TEST(Report, SanitizeUtf8) {
  EXPECT_EQ(sanitize_utf8("plain.mp4"), "plain.mp4");
  EXPECT_EQ(sanitize_utf8("caf\xC3\xA9 \xE6\x97\xA5.mp4"), "caf\xC3\xA9 \xE6\x97\xA5.mp4");
  EXPECT_EQ(sanitize_utf8("bad\xFFname"), "bad\xEF\xBF\xBDname");
  EXPECT_EQ(sanitize_utf8("cut\xE6\x97"), "cut\xEF\xBF\xBD\xEF\xBF\xBD");
  EXPECT_EQ(sanitize_utf8("\xC0\xAF"), "\xEF\xBF\xBD\xEF\xBF\xBD");  // overlong
  nlohmann::ordered_json j;
  j["name"] = sanitize_utf8("bad\xFFname");
  EXPECT_NO_THROW(j.dump(2, ' ', false, nlohmann::json::error_handler_t::strict));
}

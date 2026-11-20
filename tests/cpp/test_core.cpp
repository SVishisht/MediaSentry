#include <gtest/gtest.h>

#include <fstream>

#include <nlohmann/json.hpp>

#include "mediasentry/core/config.hpp"
#include "mediasentry/core/error.hpp"
#include "mediasentry/core/version.hpp"
#include "mediasentry/util/memory_usage.hpp"
#include "mediasentry/util/system_info.hpp"

using namespace mediasentry;

TEST(Error, ExitCodesMatchDocumentation) {
  EXPECT_EQ(exit_code_for(ErrorCategory::Usage), 2);
  EXPECT_EQ(exit_code_for(ErrorCategory::Input), 3);
  EXPECT_EQ(exit_code_for(ErrorCategory::Model), 4);
  EXPECT_EQ(exit_code_for(ErrorCategory::Output), 5);
  EXPECT_EQ(exit_code_for(ErrorCategory::Internal), 1);
  EXPECT_EQ(exit_code_for(ErrorCategory::Interrupted), 130);
}

TEST(Version, SchemaStrings) {
  EXPECT_STREQ(kFeatureSchemaVersion, "features/v2");
  EXPECT_STREQ(kModelSchemaVersion, "mediasentry.model/1");
  EXPECT_STREQ(kReportSchemaVersion, "mediasentry.report/1");
  EXPECT_FALSE(ffmpeg_versions().empty());
  EXPECT_FALSE(compiler_string().empty());
}

TEST(Config, DefaultsAreValidAndMatchDefaultJson) {
  AnalysisConfig defaults;
  EXPECT_NO_THROW(defaults.validate());
  AnalysisConfig from_file;
  // Start from deliberately different values so the file must set every key.
  from_file.sample_fps = 1.0;
  from_file.analysis_long_side = 100;
  from_file.freeze_threshold = 0.5;
  from_file.min_freeze_seconds = 9.0;
  from_file.min_freeze_frames = 9;
  from_file.static_scene_threshold = 0.5;
  from_file.black_fraction_threshold = 0.5;
  from_file.segment_min_seconds = 9.0;
  from_file.segment_gap_seconds = 9.0;
  from_file.queue_capacity = 99;
  from_file.include_frames = false;
  from_file.include_path = true;
  from_file.hwaccel = "videotoolbox";
  load_config_file(std::string(MEDIASENTRY_SOURCE_DIR) + "/config/default.json", from_file);
  EXPECT_EQ(from_file.to_json(), defaults.to_json());
  EXPECT_EQ(from_file.threads, defaults.threads);
  EXPECT_EQ(from_file.decoder_threads, defaults.decoder_threads);
  EXPECT_EQ(from_file.queue_capacity, defaults.queue_capacity);
  EXPECT_EQ(from_file.hwaccel, defaults.hwaccel);
}

TEST(Config, RejectsUnknownKeysAndBadTypes) {
  AnalysisConfig cfg;
  EXPECT_THROW(cfg.apply_json(nlohmann::json{{"no_such_key", 1}}, "test"), Error);
  EXPECT_THROW(cfg.apply_json(nlohmann::json{{"sample_fps", "fast"}}, "test"), Error);
  EXPECT_THROW(cfg.apply_json(nlohmann::json::array(), "test"), Error);
  EXPECT_NO_THROW(cfg.apply_json(nlohmann::json{{"_comment", "ignored"}}, "test"));
}

TEST(Config, ValidateRejectsOutOfRangeValues) {
  auto expect_usage = [](const AnalysisConfig& cfg) {
    try {
      cfg.validate();
      FAIL() << "expected a usage error";
    } catch (const Error& e) {
      EXPECT_EQ(e.category(), ErrorCategory::Usage);
    }
  };
  AnalysisConfig c;
  c.sample_fps = 0.0;
  expect_usage(c);
  c = AnalysisConfig{};
  c.analysis_long_side = 4;
  expect_usage(c);
  c = AnalysisConfig{};
  c.freeze_threshold = -0.1;
  expect_usage(c);
  c = AnalysisConfig{};
  c.min_freeze_frames = 1;
  expect_usage(c);
  c = AnalysisConfig{};
  c.threads = 1000;
  expect_usage(c);
}

TEST(Config, RelativeBlurKeysAreValidated) {
  AnalysisConfig c;
  c.relative_blur_drop_factor = 1.0;
  EXPECT_THROW(c.validate(), Error);
  c = AnalysisConfig{};
  c.relative_blur_window_seconds = 0.0;
  EXPECT_THROW(c.validate(), Error);
  c = AnalysisConfig{};
  c.relative_blur_min_reference = 0;
  EXPECT_THROW(c.validate(), Error);
  c = AnalysisConfig{};
  c.apply_json(nlohmann::json::parse(R"({"relative_blur": false, "relative_blur_drop_factor": 8})"), "t");
  EXPECT_FALSE(c.relative_blur);
  EXPECT_DOUBLE_EQ(c.relative_blur_drop_factor, 8.0);
  EXPECT_NO_THROW(c.validate());
  EXPECT_THROW(c.apply_json(nlohmann::json::parse(R"({"relative_blur": 1})"), "t"), Error);
}

TEST(Config, ThreadDefaultsResolve) {
  AnalysisConfig c;
  EXPECT_GE(c.effective_threads(), 1);
  EXPECT_LE(c.effective_threads(), 8);
  c.threads = 3;
  EXPECT_EQ(c.effective_threads(), 3);
  EXPECT_EQ(c.effective_decoder_threads(), 3);
  c.decoder_threads = 1;
  EXPECT_EQ(c.effective_decoder_threads(), 1);
}

TEST(Tuning, ParsesAssignments) {
  PipelineTuning t;
  t.apply("fused_convert=0");
  EXPECT_FALSE(t.fused_convert);
  EXPECT_THROW(t.apply("nope=1"), Error);
  EXPECT_THROW(t.apply("fused_convert=2"), Error);
  EXPECT_THROW(t.apply("fused_convert"), Error);
}

TEST(SystemInfo, ReportsPlausibleValues) {
  const SystemInfo info = collect_system_info();
  EXPECT_GE(info.logical_cores, 1);
  EXPECT_FALSE(info.kernel.empty());
  EXPECT_GT(peak_rss_bytes(), 1024 * 1024);
  const auto j = to_json(info);
  EXPECT_TRUE(j.contains("cpu_model"));
}

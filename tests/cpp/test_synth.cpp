// Synthetic clip generator: option validation, ground-truth sidecars, determinism.
#include <gtest/gtest.h>

#include <filesystem>

#include <opencv2/imgproc.hpp>

#include "mediasentry/core/error.hpp"
#include "mediasentry/core/version.hpp"
#include "mediasentry/io/video_decoder.hpp"
#include "mediasentry/io/video_encoder.hpp"
#include "mediasentry/synth/synth.hpp"
#include "test_support.hpp"

using namespace mediasentry;
namespace fs = std::filesystem;

namespace {

SynthOptions base_options(const std::string& name) {
  SynthOptions o;
  o.scenario = "moving";
  o.output = mstest::temp_path(name + ".mp4");
  o.truth_path = mstest::temp_path(name + ".json");
  o.width = 160;
  o.height = 96;
  o.duration = 1.0;
  return o;
}

void expect_usage_error(const SynthOptions& o) {
  try {
    generate_synth_clip(o);
    FAIL() << "expected a usage error";
  } catch (const Error& e) {
    EXPECT_EQ(e.category(), ErrorCategory::Usage) << e.what();
  }
}

std::vector<cv::Mat> decode_all(const std::string& path) {
  VideoDecoder decoder(path);
  std::vector<cv::Mat> frames;
  cv::Mat f;
  while (decoder.read_frame()) {
    decoder.convert_current(f, 160, true);
    frames.push_back(f.clone());
  }
  return frames;
}

}  // namespace

TEST(SynthOptions, RejectsOddDimensionsAndBadValues) {
  SynthOptions o = base_options("odd");
  o.width = 161;
  expect_usage_error(o);
  o = base_options("odd_h");
  o.height = 97;
  expect_usage_error(o);
  o = base_options("bad_scenario");
  o.scenario = "sideways";
  expect_usage_error(o);
  o = base_options("bad_codec");
  o.codec = "no_such_encoder";
  expect_usage_error(o);
  o = base_options("short_mixed");
  o.scenario = "mixed";
  o.duration = 5.0;
  expect_usage_error(o);
  o = base_options("bad_fps");
  o.fps = 0;
  expect_usage_error(o);
  o = base_options("vfr_avi");
  o.output = mstest::temp_path("vfr.avi");
  o.codec = "mpeg4";
  o.vfr = true;
  expect_usage_error(o);
}

TEST(SynthOptions, UnwritableOutputIsAnOutputError) {
  SynthOptions o = base_options("nowhere");
  o.output = "/nonexistent_dir_for_mediasentry_tests/clip.mp4";
  try {
    generate_synth_clip(o);
    FAIL() << "expected an output error";
  } catch (const Error& e) {
    EXPECT_EQ(e.category(), ErrorCategory::Output) << e.what();
  }
}

TEST(SynthTruth, MovingAndStaticHaveNoIntervals) {
  for (const char* scenario : {"moving", "static"}) {
    SynthOptions o = base_options(std::string("truth_") + scenario);
    o.scenario = scenario;
    const SynthResult r = generate_synth_clip(o);
    EXPECT_TRUE(r.intervals.empty());
    const nlohmann::json truth = mstest::load_json(o.truth_path);
    EXPECT_EQ(truth.at("schema"), kTruthSchemaVersion);
    EXPECT_EQ(truth.at("scenario"), scenario);
    EXPECT_EQ(truth.at("frame_count"), 30);
    EXPECT_EQ(truth.at("parameters").at("seed"), 1);
    EXPECT_TRUE(truth.at("intervals").empty());
  }
}

TEST(SynthTruth, FrozenIntervalsAreExactRepeatsInTheSource) {
  SynthOptions o = base_options("truth_frozen");
  o.scenario = "frozen";
  o.duration = 8.0;
  o.seed = 21;
  o.quality = 1;  // near-lossless, so decoded differences reflect the source, not the codec
  const SynthResult r = generate_synth_clip(o);
  ASSERT_FALSE(r.intervals.empty());
  const std::vector<cv::Mat> frames = decode_all(o.output);
  ASSERT_EQ(static_cast<std::int64_t>(frames.size()), r.frame_count);
  for (const TruthInterval& iv : r.intervals) {
    EXPECT_EQ(iv.type, "frozen");
    EXPECT_GE(iv.end_seconds - iv.start_seconds, 1.4);
    EXPECT_NEAR(iv.start_seconds, static_cast<double>(iv.start_frame) / o.fps, 1e-9);
    EXPECT_NEAR(iv.end_seconds, static_cast<double>(iv.end_frame) / o.fps, 1e-9);
    // Inside the interval decoded frames barely change; across its start they change a lot.
    const auto diff = [&](std::int64_t a, std::int64_t b) {
      cv::Mat d;
      cv::absdiff(frames[static_cast<size_t>(a)], frames[static_cast<size_t>(b)], d);
      return cv::mean(d)[0] + cv::mean(d)[1] + cv::mean(d)[2];
    };
    const std::int64_t mid = (iv.start_frame + iv.end_frame) / 2;
    EXPECT_LT(diff(iv.start_frame, mid), 4.0);
    EXPECT_LT(diff(mid, iv.end_frame - 1), 4.0);
    EXPECT_GT(diff(iv.start_frame - 8, mid), 20.0);
    EXPECT_GT(diff(iv.end_frame - 1, iv.end_frame + 8), 20.0);
  }
}

TEST(SynthTruth, MixedContainsEveryDefectTypeWithoutOverlap) {
  SynthOptions o = base_options("truth_mixed");
  o.scenario = "mixed";
  o.duration = 20.0;
  o.seed = 9;
  const SynthResult r = generate_synth_clip(o);
  ASSERT_EQ(r.intervals.size(), 5U);
  std::vector<std::string> types;
  for (std::size_t i = 0; i < r.intervals.size(); ++i) {
    const TruthInterval& iv = r.intervals[i];
    types.push_back(iv.type);
    EXPECT_LT(iv.start_seconds, iv.end_seconds);
    EXPECT_GE(iv.end_seconds - iv.start_seconds, 1.2);
    if (i > 0) {
      EXPECT_GE(iv.start_seconds, r.intervals[i - 1].end_seconds + 0.5);
    }
  }
  std::sort(types.begin(), types.end());
  EXPECT_EQ(types, (std::vector<std::string>{"black", "blurred", "dark", "frozen", "overexposed"}));

  // The black interval really is black in the decoded clip.
  const std::vector<cv::Mat> frames = decode_all(o.output);
  for (const TruthInterval& iv : r.intervals) {
    if (iv.type != "black") continue;
    const cv::Mat& f = frames[static_cast<size_t>((iv.start_frame + iv.end_frame) / 2)];
    EXPECT_LT(cv::mean(f)[0] + cv::mean(f)[1] + cv::mean(f)[2], 6.0);
  }
}

TEST(SynthDeterminism, SameSeedGivesIdenticalDecodedContentAndTruth) {
  SynthOptions a = base_options("det_a");
  SynthOptions b = base_options("det_b");
  a.scenario = b.scenario = "frozen";
  a.duration = b.duration = 4.0;
  a.seed = b.seed = 77;
  const SynthResult ra = generate_synth_clip(a);
  const SynthResult rb = generate_synth_clip(b);
  EXPECT_EQ(ra.truth, rb.truth);
  const std::vector<cv::Mat> fa = decode_all(a.output);
  const std::vector<cv::Mat> fb = decode_all(b.output);
  ASSERT_EQ(fa.size(), fb.size());
  for (std::size_t i = 0; i < fa.size(); ++i)
    ASSERT_EQ(cv::norm(fa[i], fb[i], cv::NORM_INF), 0.0) << "frame " << i;
}

TEST(SynthDeterminism, DifferentSeedsGiveDifferentScenes) {
  SynthOptions a = base_options("seed_a");
  SynthOptions b = base_options("seed_b");
  a.seed = 1;
  b.seed = 2;
  generate_synth_clip(a);
  generate_synth_clip(b);
  const std::vector<cv::Mat> fa = decode_all(a.output);
  const std::vector<cv::Mat> fb = decode_all(b.output);
  ASSERT_FALSE(fa.empty());
  EXPECT_GT(cv::norm(fa[0], fb[0], cv::NORM_L1) / static_cast<double>(fa[0].total()), 10.0);
}

TEST(SynthFallback, AutoCodecResolvesToAnAvailableEncoder) {
  const std::string codec = VideoEncoder::resolve_auto();
  EXPECT_TRUE(VideoEncoder::available(codec));
  SynthOptions o = base_options("auto_codec");
  const SynthResult r = generate_synth_clip(o);
  EXPECT_EQ(r.codec, codec);
  // The built-in fallback encoders always produce decodable clips too.
  for (const char* fallback : {"mpeg4", "mjpeg"}) {
    if (!VideoEncoder::available(fallback)) continue;
    SynthOptions f = base_options(std::string("fallback_") + fallback);
    f.codec = fallback;
    generate_synth_clip(f);
    EXPECT_EQ(decode_all(f.output).size(), 30U);
  }
}

TEST(SceneRenderer, StaticSceneNoiseChangesFramesSlightly) {
  SceneRenderer renderer(320, 180, 4, false);
  cv::Mat a, b;
  renderer.render(0.0, a);
  renderer.render(1.0, b);
  EXPECT_EQ(cv::norm(a, b, cv::NORM_INF), 0.0);  // the scene itself never moves
  renderer.add_sensor_noise(a, 0);
  renderer.add_sensor_noise(b, 1);
  cv::Mat d;
  cv::absdiff(a, b, d);
  const double mean_diff = (cv::mean(d)[0] + cv::mean(d)[1] + cv::mean(d)[2]) / 3.0;
  EXPECT_GT(mean_diff, 0.5);
  EXPECT_LT(mean_diff, 6.0);
}

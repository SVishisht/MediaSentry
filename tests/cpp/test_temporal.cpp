// Unit tests for signatures, freeze detection and segmentation (no media needed).
#include <gtest/gtest.h>

#include "mediasentry/analysis/segmenter.hpp"
#include "mediasentry/analysis/temporal_detector.hpp"
#include "mediasentry/core/error.hpp"

using namespace mediasentry;

namespace {

// Observations at `fps` with the given consecutive differences (first frame has none).
std::vector<TemporalObservation> make_obs(const std::vector<double>& diffs, double fps = 5.0) {
  std::vector<TemporalObservation> o(diffs.size() + 1);
  for (std::size_t i = 0; i < o.size(); ++i) {
    o[i].timestamp = static_cast<double>(i) / fps;
    o[i].frame_index = static_cast<std::int64_t>(i) * 6;
    o[i].diff_prev = i == 0 ? -1.0 : diffs[i - 1];
  }
  return o;
}

}  // namespace

TEST(Signature, DifferenceIsNormalizedToUnitRange) {
  Signature black, white, gray;
  black.fill(0);
  white.fill(255);
  gray.fill(51);
  EXPECT_DOUBLE_EQ(signature_difference(black, black), 0.0);
  EXPECT_DOUBLE_EQ(signature_difference(black, white), 1.0);
  EXPECT_DOUBLE_EQ(signature_difference(white, black), 1.0);
  EXPECT_DOUBLE_EQ(signature_difference(black, gray), 0.2);
}

TEST(Signature, AreaDownscaleOfKnownImages) {
  cv::Mat scratch;
  Signature s;
  cv::Mat constant(360, 640, CV_8UC1, cv::Scalar(77));
  compute_signature(constant, s, scratch);
  for (auto v : s) EXPECT_EQ(v, 77);
  // Left half black, right half white: 640/64 = 10 px per cell, so cells are pure.
  cv::Mat halves(360, 640, CV_8UC1, cv::Scalar(0));
  halves(cv::Rect(320, 0, 320, 360)).setTo(255);
  compute_signature(halves, s, scratch);
  EXPECT_EQ(s[0], 0);
  EXPECT_EQ(s[31], 0);
  EXPECT_EQ(s[32], 255);
  EXPECT_EQ(s[63], 255);
  compute_signature(cv::Mat(), s, scratch);
  for (auto v : s) EXPECT_EQ(v, 0);
  EXPECT_THROW(compute_signature(cv::Mat(4, 4, CV_8UC3), s, scratch), Error);
}

TEST(FreezeDetector, OneRepeatedPairIsNeverAFreeze) {
  TemporalConfig cfg;
  const TemporalResult r = detect_freezes(make_obs({0.05, 0.0, 0.05, 0.05}), cfg);
  EXPECT_TRUE(r.freezes.empty());
  EXPECT_FALSE(r.static_scene_risk);
}

TEST(FreezeDetector, NeedsBothMinimumFramesAndMinimumDuration) {
  TemporalConfig cfg;  // 1.0 s and 3 frames
  // 4 unchanged frames at 5 fps span 0.6 s: enough frames, too short.
  EXPECT_TRUE(detect_freezes(make_obs({0.05, 0, 0, 0, 0.05}), cfg).freezes.empty());
  // 6 unchanged frames span exactly 1.0 s.
  const TemporalResult r = detect_freezes(make_obs({0.05, 0, 0, 0, 0, 0, 0.05}), cfg);
  ASSERT_EQ(r.freezes.size(), 1U);
  EXPECT_DOUBLE_EQ(r.freezes[0].start_seconds, 0.2);
  EXPECT_DOUBLE_EQ(r.freezes[0].end_seconds, 1.2);
  EXPECT_DOUBLE_EQ(r.freezes[0].duration_seconds, 1.0);
  EXPECT_EQ(r.freezes[0].frame_count, 6);
  EXPECT_EQ(r.freezes[0].start_frame_index, 6);
  EXPECT_EQ(r.freezes[0].end_frame_index, 36);
  // At 1 fps two unchanged frames last long enough but are fewer than min_freeze_frames.
  EXPECT_TRUE(detect_freezes(make_obs({0.05, 0, 0.05}, 0.5), cfg).freezes.empty());
}

TEST(FreezeDetector, StatisticsAndConfidenceFormula) {
  TemporalConfig cfg;
  cfg.freeze_threshold = 0.004;
  const TemporalResult r =
      detect_freezes(make_obs({0.05, 0.001, 0.002, 0.001, 0.002, 0.003, 0.05, 0.06}), cfg);
  ASSERT_EQ(r.freezes.size(), 1U);
  const FreezeInterval& f = r.freezes[0];
  EXPECT_NEAR(f.mean_difference, 0.0018, 1e-12);
  EXPECT_DOUBLE_EQ(f.max_difference, 0.003);
  EXPECT_FALSE(r.static_scene_risk);
  // stillness (1 - 0.0018/0.004) * persistence (6 / (2*3) = 1) * context 1
  EXPECT_NEAR(f.confidence, 1.0 - 0.0018 / 0.004, 1e-12);
  EXPECT_EQ(r.compared_pairs, 8);
  EXPECT_EQ(r.pairs_outside_freezes, 3);
  EXPECT_DOUBLE_EQ(r.median_difference_outside_freezes, 0.05);
}

TEST(FreezeDetector, ConfidenceIsNeverCertain) {
  TemporalConfig cfg;
  std::vector<double> diffs(40, 0.0);
  diffs.front() = 0.05;
  diffs.back() = 0.05;
  const TemporalResult r = detect_freezes(make_obs(diffs), cfg);
  ASSERT_EQ(r.freezes.size(), 1U);
  EXPECT_DOUBLE_EQ(r.freezes[0].confidence, 0.99);
}

TEST(FreezeDetector, StaticSceneHalvesConfidenceAndSetsRisk) {
  TemporalConfig cfg;
  // Everything is unchanged: one long run, no motion anywhere else.
  TemporalResult r = detect_freezes(make_obs(std::vector<double>(30, 0.0005)), cfg);
  ASSERT_EQ(r.freezes.size(), 1U);
  EXPECT_TRUE(r.static_scene_risk);
  EXPECT_LE(r.freezes[0].confidence, 0.5);
  // Low but super-threshold motion outside the run also raises the risk.
  std::vector<double> diffs(12, 0.0045);
  for (int i = 3; i < 9; ++i) diffs[static_cast<std::size_t>(i)] = 0.0;
  r = detect_freezes(make_obs(diffs), cfg);
  ASSERT_EQ(r.freezes.size(), 1U);
  EXPECT_TRUE(r.static_scene_risk);
}

TEST(FreezeDetector, BlackRunsAreSuppressedNotReported) {
  TemporalConfig cfg;
  std::vector<TemporalObservation> o = make_obs({0.05, 0.3, 0, 0, 0, 0, 0, 0, 0.3, 0.05});
  for (std::size_t i = 2; i <= 8; ++i) o[i].black = true;
  const TemporalResult r = detect_freezes(o, cfg);
  EXPECT_TRUE(r.freezes.empty());
  EXPECT_EQ(r.suppressed_black_runs, 1);
  EXPECT_FALSE(r.static_scene_risk);
  // A run with a minority of black frames is reported and marked.
  for (std::size_t i = 4; i <= 8; ++i) o[i].black = false;
  const TemporalResult r2 = detect_freezes(o, cfg);
  ASSERT_EQ(r2.freezes.size(), 1U);
  EXPECT_TRUE(r2.freezes[0].overlaps_black);
  EXPECT_EQ(r2.suppressed_black_runs, 0);
}

TEST(FreezeDetector, HandlesTinyInputs) {
  TemporalConfig cfg;
  EXPECT_TRUE(detect_freezes({}, cfg).freezes.empty());
  EXPECT_TRUE(detect_freezes(make_obs({}), cfg).freezes.empty());
  const TemporalResult r = detect_freezes(make_obs({0.0}), cfg);
  EXPECT_TRUE(r.freezes.empty());
  EXPECT_EQ(r.compared_pairs, 1);
}

TEST(Segmenter, MergesAcrossShortGapsAndDropsShortSegments) {
  SegmenterConfig cfg;  // min 0.4 s, gap 0.5 s
  const int n = 20;
  std::vector<double> ts(n), scores(n, 0.9);
  std::vector<std::int64_t> idx(n);
  std::vector<char> member(n, 0);
  for (int i = 0; i < n; ++i) {
    ts[static_cast<std::size_t>(i)] = i * 0.2;
    idx[static_cast<std::size_t>(i)] = std::int64_t{i} * 6;
  }
  // members: 2,3,4, gap at 5, 6,7 -> one segment 2..7 ; lone 12 -> dropped ; 15,16 -> 0.2 s dropped
  for (int i : {2, 3, 4, 6, 7, 12, 15, 16}) member[static_cast<std::size_t>(i)] = 1;
  scores[5] = 0.3;
  const std::vector<Segment> s = build_segments("blurry", ts, idx, member, scores, cfg);
  ASSERT_EQ(s.size(), 1U);
  EXPECT_EQ(s[0].label, "blurry");
  EXPECT_DOUBLE_EQ(s[0].start_seconds, 0.4);
  EXPECT_DOUBLE_EQ(s[0].end_seconds, 1.4);
  EXPECT_EQ(s[0].frame_count, 6);
  EXPECT_EQ(s[0].member_count, 5);
  EXPECT_EQ(s[0].start_frame_index, 12);
  EXPECT_EQ(s[0].end_frame_index, 42);
  EXPECT_NEAR(s[0].mean_score, (5 * 0.9 + 0.3) / 6.0, 1e-12);
  // Without gap tolerance the same input splits, and both halves survive only if long enough.
  cfg.gap_seconds = 0.0;
  const std::vector<Segment> split = build_segments("blurry", ts, idx, member, scores, cfg);
  ASSERT_EQ(split.size(), 1U);
  EXPECT_EQ(split[0].frame_count, 3);
}

TEST(Segmenter, AdjacentSamplesJoinEvenWhenSparse) {
  SegmenterConfig cfg;
  const std::vector<double> ts = {0, 2, 4, 6};
  const std::vector<std::int64_t> idx = {0, 60, 120, 180};
  const std::vector<Segment> s = build_segments("x", ts, idx, {1, 1, 1, 0}, {1, 1, 1, 1}, cfg);
  ASSERT_EQ(s.size(), 1U);
  EXPECT_DOUBLE_EQ(s[0].duration_seconds, 4.0);
  EXPECT_TRUE(build_segments("x", {}, {}, {}, {}, cfg).empty());
  EXPECT_THROW(build_segments("x", ts, idx, {1}, {1.0}, cfg), Error);
}

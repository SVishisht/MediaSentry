// Queue / pool behaviour and whole-pipeline tests on generated clips.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <thread>

#include <gtest/gtest.h>

#include "mediasentry/core/error.hpp"
#include "mediasentry/ml/model.hpp"
#include "mediasentry/pipeline/bounded_queue.hpp"
#include "mediasentry/pipeline/frame_pool.hpp"
#include "mediasentry/pipeline/pipeline.hpp"
#include "mediasentry/report/report.hpp"
#include "test_support.hpp"

using namespace mediasentry;

namespace {

const Model& model() {
  static const Model m = Model::load(mstest::model_path());
  return m;
}

AnalysisResult analyze(const std::string& clip, int threads, AnalysisConfig cfg = {}) {
  cfg.threads = threads;
  return analyze_video(clip, cfg, model());
}

nlohmann::ordered_json report_without_performance(const AnalysisResult& r,
                                                  const AnalysisConfig& cfg,
                                                  const std::string& clip) {
  nlohmann::ordered_json j = build_report(r, cfg, model(), clip);
  j.erase("performance");
  return j;
}

std::vector<std::pair<double, double>> truth_of(const std::string& clip, const std::string& type) {
  std::vector<std::pair<double, double>> out;
  const nlohmann::json truth = mstest::load_json(mstest::truth_path(clip));
  for (const auto& iv : truth.at("intervals"))
    if (iv.at("type").get<std::string>() == type)
      out.emplace_back(iv.at("start_seconds").get<double>(), iv.at("end_seconds").get<double>());
  return out;
}

mstest::ClipSpec spec(const std::string& scenario, double duration, std::uint64_t seed) {
  mstest::ClipSpec s;
  s.scenario = scenario;
  s.width = 640;
  s.height = 360;
  s.duration = duration;
  s.seed = seed;
  return s;
}

// Path and both values of the first difference between two JSON documents ("" if equal), so a
// determinism failure names the field instead of printing two whole reports.
std::string first_difference(const nlohmann::ordered_json& a, const nlohmann::ordered_json& b,
                             const std::string& path = "") {
  if (a.type() != b.type()) return path + ": " + a.dump() + " vs " + b.dump();
  if (a.is_object()) {
    for (auto it = a.begin(); it != a.end(); ++it) {
      if (!b.contains(it.key())) return path + "/" + it.key() + ": missing in second";
      const std::string d = first_difference(it.value(), b[it.key()], path + "/" + it.key());
      if (!d.empty()) return d;
    }
    if (a.size() != b.size()) return path + ": extra keys in second";
    return "";
  }
  if (a.is_array()) {
    if (a.size() != b.size())
      return path + ": length " + std::to_string(a.size()) + " vs " + std::to_string(b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      const std::string d = first_difference(a[i], b[i], path + "/" + std::to_string(i));
      if (!d.empty()) return d;
    }
    return "";
  }
  if (a != b) {
    char buf[96];
    if (a.is_number_float() && b.is_number_float()) {
      std::snprintf(buf, sizeof(buf), "%.17g vs %.17g", a.get<double>(), b.get<double>());
      return path + ": " + buf;
    }
    return path + ": " + a.dump() + " vs " + b.dump();
  }
  return "";
}

}  // namespace

TEST(BoundedQueue, BlocksProducerAtCapacityAndPreservesOrder) {
  BoundedQueue<int> q(3);
  std::atomic<int> pushed{0};
  std::thread producer([&] {
    for (int i = 0; i < 50; ++i) {
      ASSERT_TRUE(q.push(i));
      ++pushed;
    }
    q.close();
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(pushed.load(), 3);  // back-pressure: the producer is blocked at capacity
  EXPECT_EQ(q.size(), 3U);
  int v = -1, expected = 0;
  while (q.pop(v)) EXPECT_EQ(v, expected++);
  producer.join();
  EXPECT_EQ(expected, 50);
  EXPECT_LE(q.high_water(), 3U);
  EXPECT_FALSE(q.push(1));  // closed
}

TEST(BoundedQueue, AbortWakesBlockedThreads) {
  BoundedQueue<int> q(1);
  ASSERT_TRUE(q.push(1));
  std::atomic<bool> returned{false};
  std::thread blocked([&] {
    EXPECT_FALSE(q.push(2));
    returned = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  EXPECT_FALSE(returned.load());
  q.abort();
  blocked.join();
  int v = 0;
  EXPECT_FALSE(q.pop(v));
}

TEST(FramePool, BlocksWhenExhaustedAndReusesBuffers) {
  FramePool pool(2);
  const int a = pool.acquire();
  const int b = pool.acquire();
  ASSERT_GE(a, 0);
  ASSERT_GE(b, 0);
  ASSERT_NE(a, b);
  pool.buffer(a).create(36, 64, CV_8UC3);
  const unsigned char* data = pool.buffer(a).data;
  std::atomic<int> got{-2};
  std::thread waiter([&] { got = pool.acquire(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  EXPECT_EQ(got.load(), -2);  // blocked: both slots are in use
  pool.release(a);
  waiter.join();
  EXPECT_EQ(got.load(), a);
  pool.buffer(a).create(36, 64, CV_8UC3);
  EXPECT_EQ(pool.buffer(a).data, data);  // same allocation
  EXPECT_EQ(pool.high_water(), 2U);
  pool.abort();
  EXPECT_EQ(pool.acquire(), -1);
  // Without reuse the buffer is freed on release.
  FramePool no_reuse(1, false);
  const int s = no_reuse.acquire();
  no_reuse.buffer(s).create(36, 64, CV_8UC3);
  no_reuse.release(s);
  EXPECT_TRUE(no_reuse.buffer(no_reuse.acquire()).empty());
}

TEST(Pipeline, MovingClipHasNoFreezeAndIsUsable) {
  const std::string clip = mstest::ensure_clip(spec("moving", 6.0, 21));
  const AnalysisResult r = analyze(clip, 1);
  EXPECT_EQ(r.decoded_frames, 180);
  EXPECT_EQ(r.sampled_frames, 30);  // 5 fps over 6 s
  EXPECT_TRUE(r.temporal.freezes.empty());
  EXPECT_FALSE(r.temporal.static_scene_risk);
  EXPECT_TRUE(r.segments.empty());
  EXPECT_TRUE(r.black_segments.empty());
  EXPECT_EQ(r.class_counts[static_cast<std::size_t>(model().usable_index())], 30);
  EXPECT_NEAR(r.analyzed_duration_seconds, 6.0, 1e-6);
  EXPECT_TRUE(r.warnings.empty());
}

TEST(Pipeline, FrozenClipIsDetectedWithinBoundaryTolerance) {
  const std::string clip = mstest::ensure_clip(spec("frozen", 12.0, 22));
  const auto truth = truth_of(clip, "frozen");
  ASSERT_FALSE(truth.empty());
  const AnalysisResult r = analyze(clip, 2);
  ASSERT_EQ(r.temporal.freezes.size(), truth.size());
  const double tolerance = 0.2 + 1e-6;  // one sampling interval at 5 fps
  for (std::size_t i = 0; i < truth.size(); ++i) {
    const FreezeInterval& f = r.temporal.freezes[i];
    EXPECT_GE(f.start_seconds, truth[i].first - 1e-6);
    EXPECT_LE(f.start_seconds, truth[i].first + tolerance);
    EXPECT_LE(f.end_seconds, truth[i].second + 1e-6);
    EXPECT_GE(f.end_seconds, truth[i].second - tolerance - 1.0 / 30.0);
    EXPECT_GT(f.confidence, 0.3);
    EXPECT_LE(f.confidence, 0.99);
    EXPECT_FALSE(f.overlaps_black);
  }
  EXPECT_FALSE(r.temporal.static_scene_risk);
}

TEST(Pipeline, StaticClipRaisesStaticSceneRisk) {
  const std::string clip = mstest::ensure_clip(spec("static", 6.0, 23));
  const AnalysisResult r = analyze(clip, 1);
  EXPECT_TRUE(r.temporal.static_scene_risk);
  bool warned = false;
  for (const std::string& w : r.warnings) warned = warned || w.rfind("static_scene_risk", 0) == 0;
  EXPECT_TRUE(warned);
  for (const FreezeInterval& f : r.temporal.freezes) EXPECT_LE(f.confidence, 0.5);
}

TEST(Pipeline, MixedClipBlackIntervalIsNotDoubleReportedAsFreeze) {
  const std::string clip = mstest::ensure_clip(spec("mixed", 20.0, 24));
  const AnalysisResult r = analyze(clip, 2);
  const auto black = truth_of(clip, "black");
  const auto frozen = truth_of(clip, "frozen");
  ASSERT_EQ(black.size(), 1U);
  ASSERT_EQ(frozen.size(), 1U);
  ASSERT_EQ(r.black_segments.size(), 1U);
  EXPECT_NEAR(r.black_segments[0].start_seconds, black[0].first, 0.21);
  EXPECT_NEAR(r.black_segments[0].end_seconds, black[0].second, 0.25);
  ASSERT_EQ(r.temporal.freezes.size(), 1U);
  EXPECT_NEAR(r.temporal.freezes[0].start_seconds, frozen[0].first, 0.21);
  for (const FreezeInterval& f : r.temporal.freezes) {
    const bool overlaps = f.start_seconds < black[0].second && f.end_seconds > black[0].first;
    EXPECT_FALSE(overlaps) << "black interval was also reported as a freeze";
  }
  EXPECT_EQ(r.temporal.suppressed_black_runs, 1);
  EXPECT_GT(r.heuristic_black_frames, 0);
  // Every defect type of the clip shows up as a classifier segment.
  for (const char* label : {"blurry", "underexposed", "overexposed", "black_frame"}) {
    bool found = false;
    for (const Segment& s : r.segments) found = found || s.label == label;
    EXPECT_TRUE(found) << label;
  }
}

// --- Relative blur check (docs/PREREGISTRATION_RELATIVE_BLUR.md) ---------------------------

std::vector<FrameRecord> sharpness_sequence(const std::vector<double>& laplacian, int label) {
  std::vector<FrameRecord> frames(laplacian.size());
  for (std::size_t i = 0; i < frames.size(); ++i) {
    frames[i].timestamp = 0.2 * static_cast<double>(i);
    frames[i].features[0] = laplacian[i];
    frames[i].prediction.label = label;
  }
  return frames;
}

int class_index(const char* name) {
  const auto& c = model().classes();
  return static_cast<int>(std::find(c.begin(), c.end(), name) - c.begin());
}

TEST(RelativeBlur, SoftStretchIsBlurryAndTheRestUsable) {
  // A real-video-like clip the model calls blurry throughout (Laplacian variance ~30), with a
  // 1 s stretch 10x softer. Only that stretch should end up blurry.
  std::vector<double> lap(50, 30.0);
  for (int i = 20; i < 25; ++i) lap[static_cast<std::size_t>(i)] = 3.0;
  auto frames = sharpness_sequence(lap, class_index("blurry"));
  apply_relative_blur(frames, AnalysisConfig{}, model());
  for (std::size_t i = 0; i < frames.size(); ++i) {
    const bool soft = i >= 20 && i < 25;
    EXPECT_EQ(frames[i].prediction.label, class_index(soft ? "blurry" : "usable")) << i;
    EXPECT_EQ(frames[i].model_label, class_index("blurry"));
    EXPECT_TRUE(frames[i].sharpness_reference);
  }
  EXPECT_NEAR(frames[22].sharpness_drop, std::log1p(3.0) - std::log1p(30.0), 1e-12);
}

TEST(RelativeBlur, DropBelowFactorStaysUsableButFloorAlwaysBlurs) {
  std::vector<double> lap(40, 100.0);
  lap[10] = 30.0;  // 3.3x softer: below the 4x factor, stays usable
  lap[30] = 4.0;   // below the absolute floor of 5
  auto frames = sharpness_sequence(lap, class_index("usable"));
  apply_relative_blur(frames, AnalysisConfig{}, model());
  EXPECT_EQ(frames[10].prediction.label, class_index("usable"));
  EXPECT_EQ(frames[30].prediction.label, class_index("blurry"));
}

TEST(RelativeBlur, ExposureLabelsAreKeptAndExcludedFromTheReference) {
  std::vector<double> lap(30, 50.0);
  auto frames = sharpness_sequence(lap, class_index("usable"));
  for (int i = 0; i < 26; ++i) {  // most frames dark with tiny Laplacian variance
    frames[static_cast<std::size_t>(i)].prediction.label = class_index("underexposed");
    frames[static_cast<std::size_t>(i)].features[0] = 0.5;
  }
  apply_relative_blur(frames, AnalysisConfig{}, model());
  for (int i = 0; i < 26; ++i)
    EXPECT_EQ(frames[static_cast<std::size_t>(i)].prediction.label, class_index("underexposed"));
  // Only 4 usable/blurry frames remain: fewer than the 5 needed, so the model's label stands.
  for (int i = 26; i < 30; ++i) {
    EXPECT_EQ(frames[static_cast<std::size_t>(i)].prediction.label, class_index("usable"));
    EXPECT_FALSE(frames[static_cast<std::size_t>(i)].sharpness_reference);
  }
}

TEST(RelativeBlur, SwitchedOffKeepsTheModelLabels) {
  std::vector<double> lap(50, 30.0);
  lap[5] = 1.0;
  auto frames = sharpness_sequence(lap, class_index("blurry"));
  AnalysisConfig cfg;
  cfg.relative_blur = false;
  apply_relative_blur(frames, cfg, model());
  for (const FrameRecord& f : frames) {
    EXPECT_EQ(f.prediction.label, class_index("blurry"));
    EXPECT_EQ(f.model_label, f.prediction.label);
    EXPECT_FALSE(f.sharpness_reference);
  }
}

TEST(RelativeBlur, MixedClipStillFindsItsBlurredInterval) {
  const std::string clip = mstest::ensure_clip(spec("mixed", 20.0, 24));
  const auto blurred = truth_of(clip, "blurred");
  ASSERT_EQ(blurred.size(), 1U);
  for (bool on : {true, false}) {
    AnalysisConfig cfg;
    cfg.relative_blur = on;
    const AnalysisResult r = analyze(clip, 2, cfg);
    int matched = 0;
    for (const Segment& seg : r.segments)
      if (seg.label == "blurry" && std::abs(seg.start_seconds - blurred[0].first) < 0.25 &&
          std::abs(seg.end_seconds - blurred[0].second) < 0.3)
        ++matched;
    EXPECT_EQ(matched, 1) << "relative_blur=" << on;
  }
}

TEST(Pipeline, ReportsAreIdenticalForAnyThreadCount) {
  for (const auto& s : {spec("mixed", 20.0, 24), spec("frozen", 12.0, 22)}) {
    const std::string clip = mstest::ensure_clip(s);
    AnalysisConfig cfg;
    cfg.threads = 1;
    const nlohmann::ordered_json reference =
        report_without_performance(analyze_video(clip, cfg, model()), cfg, clip);
    ASSERT_TRUE(reference.contains("frame_records"));
    for (int threads : {2, 3, 8}) {
      cfg.threads = threads;
      const AnalysisResult r = analyze_video(clip, cfg, model());
      EXPECT_EQ(r.threads, threads);
      const nlohmann::ordered_json report = report_without_performance(r, cfg, clip);
      EXPECT_EQ(first_difference(reference, report), "") << "threads=" << threads;
    }
  }
}

TEST(Pipeline, EveryFrameSamplingIsDeterministicAndBounded) {
  const std::string clip = mstest::ensure_clip(spec("moving", 6.0, 21));
  AnalysisConfig cfg;
  cfg.every_n = 1;
  cfg.queue_capacity = 2;
  cfg.threads = 1;
  const AnalysisResult one = analyze_video(clip, cfg, model());
  cfg.threads = 4;
  const AnalysisResult four = analyze_video(clip, cfg, model());
  EXPECT_EQ(one.sampled_frames, 180);
  EXPECT_EQ(report_without_performance(one, cfg, clip).dump(),
            report_without_performance(four, cfg, clip).dump());
  // Memory bound: never more frame buffers than the pool holds, never more queued than capacity.
  EXPECT_EQ(four.pool_size, pipeline_pool_size(4, 2));
  EXPECT_LE(four.pool_high_water, four.pool_size);
  EXPECT_LE(four.queue_high_water, 2);
  EXPECT_EQ(four.frame_buffer_bytes, 640 * 360);  // luma fast path: one byte per pixel
}

TEST(Pipeline, TuningSwitchesDoNotChangeResultsExceptScalingPath) {
  const std::string clip = mstest::ensure_clip(spec("mixed", 20.0, 24));
  AnalysisConfig cfg;
  cfg.threads = 2;
  const std::string reference =
      report_without_performance(analyze_video(clip, cfg, model()), cfg, clip).dump();
  PipelineTuning t;
  t.use_frame_pool = false;
  t.convert_sampled_only = false;
  t.limit_opencv_threads = false;
  EXPECT_EQ(report_without_performance(analyze_video(clip, cfg, model(), t), cfg, clip).dump(),
            reference);
  cfg.threads = 1;
  EXPECT_EQ(report_without_performance(analyze_video(clip, cfg, model(), t), cfg, clip).dump(),
            reference);
  // Converting on the decode thread instead of in the workers, at several thread counts.
  PipelineTuning on_decode_thread;
  on_decode_thread.convert_in_workers = false;
  for (int threads : {2, 4}) {
    cfg.threads = threads;
    EXPECT_EQ(report_without_performance(analyze_video(clip, cfg, model(), on_decode_thread), cfg,
                                         clip)
                  .dump(),
              reference)
        << threads;
  }
}

TEST(Pipeline, VfrClipIsSampledByTimestamp) {
  mstest::ClipSpec s = spec("frozen", 12.0, 25);
  s.vfr = true;
  const std::string clip = mstest::ensure_clip(s);
  const auto truth = truth_of(clip, "frozen");
  const AnalysisResult r = analyze(clip, 2);
  // Samples follow media time (about 5 per second), not frame count.
  EXPECT_NEAR(static_cast<double>(r.sampled_frames), 5.0 * r.analyzed_duration_seconds, 6.0);
  // Samples sit on a 0.2 s grid anchored at the first frame: sample k is the first frame at or
  // after grid point k (never before it), and at most one frame period (< 0.054 s here) late.
  const double t0 = r.frames.front().timestamp;
  for (std::size_t i = 1; i < r.frames.size(); ++i) {
    const double rel = r.frames[i].timestamp - t0;
    const double slot = std::floor((rel + 1e-6) / 0.2);
    EXPECT_GE(slot, 1.0);
    EXPECT_LT(rel - slot * 0.2, 0.054 + 1e-6);
    const double prev_slot = std::floor((r.frames[i - 1].timestamp - t0 + 1e-6) / 0.2);
    EXPECT_GT(slot, prev_slot);  // never two samples in one grid cell
  }
  ASSERT_EQ(r.temporal.freezes.size(), truth.size());
  for (std::size_t i = 0; i < truth.size(); ++i)
    EXPECT_NEAR(r.temporal.freezes[i].start_seconds, truth[i].first, 0.35);
}

TEST(Pipeline, MaxFramesStopsEarlyWithWarning) {
  const std::string clip = mstest::ensure_clip(spec("moving", 6.0, 21));
  AnalysisConfig cfg;
  cfg.max_frames = 45;
  for (int threads : {1, 2}) {
    cfg.threads = threads;
    const AnalysisResult r = analyze_video(clip, cfg, model());
    EXPECT_EQ(r.decoded_frames, 45);
    EXPECT_TRUE(r.stopped_at_max_frames);
    EXPECT_NEAR(r.analyzed_duration_seconds, 1.5, 1e-6);
  }
}

TEST(Pipeline, CancellationThrowsInterrupted) {
  const std::string clip = mstest::ensure_clip(spec("moving", 6.0, 21));
  std::atomic<bool> cancel{true};
  for (int threads : {1, 3}) {
    AnalysisConfig cfg;
    cfg.threads = threads;
    try {
      analyze_video(clip, cfg, model(), {}, &cancel);
      FAIL() << "expected Interrupted";
    } catch (const Error& e) {
      EXPECT_EQ(e.category(), ErrorCategory::Interrupted);
    }
  }
  // Cancel in the middle of a threaded run.
  std::atomic<bool> later{false};
  AnalysisConfig cfg;
  cfg.threads = 2;
  cfg.every_n = 1;
  std::thread trigger([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    later = true;
  });
  EXPECT_THROW(
      {
        for (int i = 0; i < 200; ++i) analyze_video(clip, cfg, model(), {}, &later);
      },
      Error);
  trigger.join();
}

TEST(Pipeline, InputErrorsPropagateFromBothPaths) {
  for (int threads : {1, 2}) {
    AnalysisConfig cfg;
    cfg.threads = threads;
    try {
      analyze_video("/nonexistent/clip.mp4", cfg, model());
      FAIL();
    } catch (const Error& e) {
      EXPECT_EQ(e.category(), ErrorCategory::Input);
    }
  }
  AnalysisConfig bad;
  bad.freeze_threshold = 0.0;
  EXPECT_THROW(analyze_video("x.mp4", bad, model()), Error);
}

TEST(Pipeline, DecodeOnlyCountsFrames) {
  const std::string clip = mstest::ensure_clip(spec("moving", 6.0, 21));
  EXPECT_EQ(decode_only(clip, 2).decoded_frames, 180);
  EXPECT_EQ(decode_only(clip, 1, 10).decoded_frames, 10);
}

// --hwaccel videotoolbox: on machines without VideoToolbox (Linux, CI) decoding must fall back
// to software with a warning and identical results. Where VideoToolbox decodes frames (macOS),
// labels must agree with software decoding on at least 99% of sampled frames.
TEST(Pipeline, HwaccelFallsBackToSoftwareOrAgreesWithIt) {
  const std::string clip = mstest::ensure_clip(spec("mixed", 20.0, 24));
  AnalysisConfig cfg;
  cfg.threads = 2;
  const AnalysisResult sw = analyze_video(clip, cfg, model());
  EXPECT_EQ(sw.hwaccel_used, "software");
  EXPECT_EQ(sw.hardware_frames, 0);
  cfg.hwaccel = "videotoolbox";
  const AnalysisResult hw = analyze_video(clip, cfg, model());
  EXPECT_EQ(hw.hwaccel_requested, "videotoolbox");
  ASSERT_EQ(hw.frames.size(), sw.frames.size());
  if (hw.hwaccel_used == "software") {
    EXPECT_EQ(hw.hardware_frames, 0);
    bool warned = false;
    for (const std::string& w : hw.warnings) warned = warned || w.rfind("hwaccel_unavailable", 0) == 0;
    EXPECT_TRUE(warned);
    for (std::size_t i = 0; i < sw.frames.size(); ++i)
      EXPECT_EQ(hw.frames[i].features, sw.frames[i].features) << "frame " << i;
  } else {
    EXPECT_EQ(hw.hwaccel_used, "videotoolbox");
    EXPECT_EQ(hw.hardware_frames, hw.decoded_frames);
    std::size_t agree = 0;
    for (std::size_t i = 0; i < sw.frames.size(); ++i)
      agree += hw.frames[i].prediction.label == sw.frames[i].prediction.label ? 1 : 0;
    EXPECT_GE(static_cast<double>(agree), 0.99 * static_cast<double>(sw.frames.size()));
    std::printf("[ HWACCEL  ] videotoolbox decoded %lld frames; label agreement %zu/%zu\n",
                static_cast<long long>(hw.hardware_frames), agree, sw.frames.size());
  }
  cfg.hwaccel = "vaapi-nonsense";
  EXPECT_THROW(analyze_video(clip, cfg, model()), Error);
}

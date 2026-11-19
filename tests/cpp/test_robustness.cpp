// Robustness corpus: deterministic truncations and byte flips of a valid clip, analyzed
// in-process (so the ASan/UBSan build checks the same inputs). The CLI-level version of this
// test, with exit codes and a per-file timeout, is tests/python/test_cli.py.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>

#include <gtest/gtest.h>

#include "mediasentry/core/error.hpp"
#include "mediasentry/io/video_encoder.hpp"
#include "mediasentry/pipeline/pipeline.hpp"
#include "test_support.hpp"

using namespace mediasentry;

namespace {

struct Outcome {
  int analyzed = 0;
  int input_errors = 0;
  double slowest_seconds = 0.0;
};

void analyze_corrupted(const std::vector<unsigned char>& data, const std::string& name,
                       const Model& model, int threads, Outcome& outcome) {
  const std::string path = mstest::temp_path(name);
  mstest::write_file(path, data);
  AnalysisConfig cfg;
  cfg.threads = threads;
  const auto start = std::chrono::steady_clock::now();
  try {
    const AnalysisResult r = analyze_video(path, cfg, model);
    EXPECT_GT(r.decoded_frames, 0);
    for (const FrameRecord& f : r.frames)
      for (double v : f.features) EXPECT_TRUE(std::isfinite(v));
    ++outcome.analyzed;
  } catch (const Error& e) {
    EXPECT_EQ(e.category(), ErrorCategory::Input) << name << ": " << e.what();
    EXPECT_FALSE(std::string(e.what()).empty());
    ++outcome.input_errors;
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  outcome.slowest_seconds = std::max(outcome.slowest_seconds, seconds);
  EXPECT_LT(seconds, 30.0) << name;
  std::remove(path.c_str());
}

void run_corpus(const std::string& codec, const std::string& extension) {
  if (!mstest::encoder_available(codec)) GTEST_SKIP() << "encoder '" << codec << "' is not available";
  mstest::ClipSpec spec;
  spec.scenario = "moving";
  spec.duration = 3.0;
  spec.codec = codec;
  spec.extension = extension;
  spec.seed = 31;
  const std::vector<unsigned char> original = mstest::read_file(mstest::ensure_clip(spec));
  ASSERT_GT(original.size(), 2000U);
  const Model model = Model::load(mstest::model_path());
  Outcome outcome;
  int cases = 0;

  // 20 truncations, from almost nothing to almost everything.
  for (int i = 0; i < 20; ++i) {
    const std::size_t keep = 1 + (original.size() - 2) * static_cast<std::size_t>(i) / 19;
    std::vector<unsigned char> data(original.begin(),
                                    original.begin() + static_cast<std::ptrdiff_t>(keep));
    analyze_corrupted(data, codec + "_trunc_" + std::to_string(i) + extension, model, 1 + i % 2,
                      outcome);
    ++cases;
  }
  // 40 byte-flip cases: 1 to ~2000 flipped bytes, in the header, the payload or anywhere.
  std::mt19937 rng(20261117);
  for (int i = 0; i < 40; ++i) {
    std::vector<unsigned char> data = original;
    const std::size_t flips = i < 10 ? 1 + static_cast<std::size_t>(i) : std::size_t{1} << (i % 11);
    const std::size_t region_end = i % 3 == 0 ? std::min<std::size_t>(data.size(), 2048)
                                              : data.size();
    const std::size_t region_start = i % 3 == 1 ? data.size() / 2 : 0;
    std::uniform_int_distribution<std::size_t> pos(region_start, region_end - 1);
    std::uniform_int_distribution<int> bit(0, 7);
    for (std::size_t k = 0; k < flips; ++k)
      data[pos(rng)] ^= static_cast<unsigned char>(1U << bit(rng));
    analyze_corrupted(data, codec + "_flip_" + std::to_string(i) + extension, model, 1 + i % 2,
                      outcome);
    ++cases;
  }
  EXPECT_EQ(cases, 60);
  EXPECT_EQ(outcome.analyzed + outcome.input_errors, cases);
  EXPECT_GT(outcome.input_errors, 0);  // e.g. the 1-byte truncation
  std::printf("[ ROBUST   ] %s: %d corrupted files, %d analyzed, %d rejected as input errors, "
              "slowest %.2f s\n",
              codec.c_str(), cases, outcome.analyzed, outcome.input_errors,
              outcome.slowest_seconds);
}

}  // namespace

TEST(Robustness, CorruptedH264Mp4NeverCrashes) { run_corpus("libx264", ".mp4"); }
TEST(Robustness, CorruptedMpeg4AviNeverCrashes) { run_corpus("mpeg4", ".avi"); }
TEST(Robustness, CorruptedMjpegAviNeverCrashes) { run_corpus("mjpeg", ".avi"); }

// Decoder tests: error handling, the generated test media matrix, metadata, timestamps,
// colour range handling, rotation metadata and timestamp-based sampling on VFR input.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>

#include <opencv2/imgproc.hpp>

#include "mediasentry/core/error.hpp"
#include "mediasentry/io/image_io.hpp"
#include "mediasentry/io/video_decoder.hpp"
#include "mediasentry/io/video_encoder.hpp"
#include "mediasentry/pipeline/sampler.hpp"
#include "mediasentry/synth/synth.hpp"
#include "test_support.hpp"

using namespace mediasentry;

namespace {

// Expects VideoDecoder construction to fail with an input error whose message contains `needle`.
void expect_input_error(const std::string& path, const std::string& needle) {
  try {
    VideoDecoder decoder(path);
    FAIL() << "expected an input error for " << path;
  } catch (const Error& e) {
    EXPECT_EQ(e.category(), ErrorCategory::Input) << e.what();
    EXPECT_NE(std::string(e.what()).find(needle), std::string::npos) << e.what();
  }
}

double mean_abs_luma_diff(const cv::Mat& a, const cv::Mat& b) {
  cv::Mat ga, gb, d;
  cv::cvtColor(a, ga, cv::COLOR_BGR2GRAY);
  cv::cvtColor(b, gb, cv::COLOR_BGR2GRAY);
  cv::absdiff(ga, gb, d);
  return cv::mean(d)[0];
}

double mean_luma(const cv::Mat& bgr) {
  cv::Mat g;
  cv::cvtColor(bgr, g, cv::COLOR_BGR2GRAY);
  return cv::mean(g)[0];
}

struct MatrixEntry {
  const char* label;
  const char* encoder;
  const char* extension;
  const char* pixel_format;      // "" = encoder default
  const char* expect_codec;      // decoder codec name
  const char* expect_pix_fmt;
  const char* expect_range;
  int expect_bit_depth;
};

const MatrixEntry kMatrix[] = {
    {"h264_yuv420p_mp4", "libx264", ".mp4", "", "h264", "yuv420p", "tv", 8},
    {"mpeg4_part2_mp4", "mpeg4", ".mp4", "", "mpeg4", "yuv420p", "tv", 8},
    // AVI carries no colour-range tag; the decoder then assumes limited range (checked below
    // by comparing the decoded picture with the rendered source).
    {"mpeg4_part2_avi", "mpeg4", ".avi", "", "mpeg4", "yuv420p", "unknown", 8},
    {"mjpeg_fullrange_avi", "mjpeg", ".avi", "", "mjpeg", "yuvj420p", "pc", 8},
    {"hevc_mp4", "libx265", ".mp4", "", "hevc", "yuv420p", "tv", 8},
    {"h264_10bit_mp4", "libx264", ".mp4", "yuv420p10le", "h264", "yuv420p10le", "tv", 10},
    {"vp9_webm", "libvpx-vp9", ".webm", "", "vp9", "yuv420p", "tv", 8},
};

class MediaMatrix : public ::testing::TestWithParam<MatrixEntry> {};

std::string matrix_name(const ::testing::TestParamInfo<MatrixEntry>& info) {
  return info.param.label;
}

}  // namespace

// ---- Error handling ---------------------------------------------------------------------------

TEST(DecoderErrors, NonexistentPath) {
  expect_input_error(mstest::temp_path("does_not_exist.mp4"), "file not found");
}

TEST(DecoderErrors, DirectoryPath) { expect_input_error(mstest::media_dir(), "is a directory"); }

TEST(DecoderErrors, ZeroByteFile) {
  const std::string path = mstest::temp_path("empty.mp4");
  mstest::write_file(path, {});
  expect_input_error(path, "empty (0 bytes)");
}

TEST(DecoderErrors, TextFileNamedMp4) {
  const std::string path = mstest::temp_path("notes.mp4");
  const std::string text = "This is a plain text file, not a video.\nSecond line.\n";
  mstest::write_file(path, std::vector<unsigned char>(text.begin(), text.end()));
  try {
    VideoDecoder decoder(path);
    FAIL() << "expected an input error";
  } catch (const Error& e) {
    EXPECT_EQ(e.category(), ErrorCategory::Input);
    EXPECT_FALSE(std::string(e.what()).empty());
  }
}

TEST(DecoderErrors, TruncatedMp4) {
  // MP4 keeps its index (moov) at the end of the file, so a truncated file cannot be opened.
  const std::string clip = mstest::ensure_clip({});
  std::vector<unsigned char> data = mstest::read_file(clip);
  data.resize(data.size() / 3);
  const std::string path = mstest::temp_path("truncated.mp4");
  mstest::write_file(path, data);
  expect_input_error(path, "cannot");
}

TEST(DecoderErrors, AudioOnlyFile) {
  // Hand-written 16-bit mono PCM WAV: a valid media file with no video stream.
  std::vector<unsigned char> wav;
  auto put32 = [&](std::uint32_t v) {
    for (int i = 0; i < 4; ++i) wav.push_back(static_cast<unsigned char>((v >> (8 * i)) & 0xFF));
  };
  auto put16 = [&](std::uint16_t v) {
    wav.push_back(static_cast<unsigned char>(v & 0xFF));
    wav.push_back(static_cast<unsigned char>(v >> 8));
  };
  auto tag = [&](const char* t) { wav.insert(wav.end(), t, t + 4); };
  const std::uint32_t samples = 8000;
  tag("RIFF"); put32(36 + samples * 2); tag("WAVE"); tag("fmt "); put32(16);
  put16(1); put16(1); put32(8000); put32(16000); put16(2); put16(16);
  tag("data"); put32(samples * 2);
  for (std::uint32_t i = 0; i < samples; ++i)
    put16(static_cast<std::uint16_t>(static_cast<std::int16_t>(8000 * std::sin(i * 0.3))));
  const std::string path = mstest::temp_path("audio_only.wav");
  mstest::write_file(path, wav);
  expect_input_error(path, "no video stream");
  expect_input_error(path, "audio stream");
}

TEST(DecoderErrors, UnsupportedCodec) {
  if (!mstest::encoder_available("mjpeg")) GTEST_SKIP() << "mjpeg encoder not available";
  // An AVI whose FourCC is rewritten to a codec no decoder knows.
  mstest::ClipSpec spec;
  spec.codec = "mjpeg";
  spec.extension = ".avi";
  std::vector<unsigned char> data = mstest::read_file(mstest::ensure_clip(spec));
  int replaced = 0;
  for (std::size_t i = 0; i + 4 <= data.size() && i < 4096; ++i) {
    if (std::equal(data.begin() + static_cast<long>(i), data.begin() + static_cast<long>(i) + 4, "MJPG") ||
        std::equal(data.begin() + static_cast<long>(i), data.begin() + static_cast<long>(i) + 4, "mjpg")) {
      data[i] = 'Z'; data[i + 1] = 'Q'; data[i + 2] = 'X'; data[i + 3] = '9';
      ++replaced;
    }
  }
  ASSERT_GT(replaced, 0);
  const std::string path = mstest::temp_path("unknown_fourcc.avi");
  mstest::write_file(path, data);
  expect_input_error(path, "unsupported codec");
}

// ---- Test media matrix --------------------------------------------------------------------------

TEST_P(MediaMatrix, DecodesWithCorrectMetadataTimestampsAndContent) {
  const MatrixEntry& e = GetParam();
  if (!mstest::encoder_available(e.encoder))
    GTEST_SKIP() << "encoder '" << e.encoder << "' is not available in this FFmpeg build";
  mstest::ClipSpec spec;
  spec.codec = e.encoder;
  spec.extension = e.extension;
  spec.pixel_format = e.pixel_format;
  spec.seed = 3;
  const std::string clip = mstest::ensure_clip(spec);

  VideoDecoder decoder(clip);
  const MediaInfo& info = decoder.info();
  EXPECT_EQ(info.codec_name, e.expect_codec);
  EXPECT_EQ(info.pixel_format, e.expect_pix_fmt);
  EXPECT_EQ(info.color_range, e.expect_range);
  EXPECT_EQ(info.bit_depth, e.expect_bit_depth);
  EXPECT_EQ(info.width, spec.width);
  EXPECT_EQ(info.height, spec.height);
  EXPECT_EQ(info.rotation_degrees, 0);
  EXPECT_FALSE(info.container_format.empty());
  EXPECT_GT(info.time_base.den, 0);
  EXPECT_NEAR(info.avg_frame_rate.value(), 30.0, 0.5);
  ASSERT_TRUE(info.duration_seconds.has_value());
  EXPECT_NEAR(info.duration_seconds.value_or(-1.0), spec.duration, 0.1);
  EXPECT_GT(info.file_size_bytes, 1000);

  // Documented timestamp precision: one stream time-base tick (1 ms for WebM/Matroska).
  const double tolerance = info.time_base.value() * 1.001 + 1e-9;
  SceneRenderer renderer(spec.width, spec.height, spec.seed, true);
  cv::Mat expected, got;
  std::int64_t frames = 0;
  while (decoder.read_frame()) {
    EXPECT_EQ(decoder.frame_index(), frames);
    EXPECT_FALSE(decoder.timestamp_estimated());
    EXPECT_NEAR(decoder.timestamp_seconds(), static_cast<double>(frames) / spec.fps, tolerance);
    if (frames == 0 || frames == 31) {
      // Decoded picture must match the rendered source: this catches wrong colour range or
      // matrix handling (a range mix-up shifts mean luma by more than 10 levels).
      decoder.convert_current(got, spec.width, true);
      renderer.render(static_cast<double>(frames) / spec.fps, expected);
      ASSERT_EQ(got.size(), expected.size());
      EXPECT_LT(mean_abs_luma_diff(got, expected), 8.0) << "frame " << frames;
      EXPECT_NEAR(mean_luma(got), mean_luma(expected), 2.5) << "frame " << frames;
    }
    ++frames;
  }
  EXPECT_EQ(frames, 60);
  EXPECT_EQ(decoder.decoded_frames(), 60);
  EXPECT_EQ(decoder.decode_errors(), 0);
  EXPECT_TRUE(decoder.warnings().empty());
}

INSTANTIATE_TEST_SUITE_P(Formats, MediaMatrix, ::testing::ValuesIn(kMatrix), matrix_name);

// ---- Conversion ---------------------------------------------------------------------------------

TEST(DecoderConvert, ScalesLongSideToAnalysisResolution) {
  mstest::ClipSpec spec;
  spec.width = 640;
  spec.height = 360;
  spec.duration = 1.0;
  VideoDecoder decoder(mstest::ensure_clip(spec));
  ASSERT_TRUE(decoder.read_frame());
  cv::Mat out;
  decoder.convert_current(out, 320, true);
  EXPECT_EQ(out.size(), cv::Size(320, 180));
  EXPECT_EQ(out.type(), CV_8UC3);
  decoder.convert_current(out, 640, true);
  EXPECT_EQ(out.size(), cv::Size(640, 360));
  // Small sources are scaled up to the same analysis resolution.
  VideoDecoder small(mstest::ensure_clip({}));
  ASSERT_TRUE(small.read_frame());
  small.convert_current(out, 640, true);
  EXPECT_EQ(out.size(), cv::Size(640, 360));
  EXPECT_EQ(analysis_size(1920, 1080, 640), cv::Size(640, 360));
  EXPECT_EQ(analysis_size(1080, 1920, 640), cv::Size(360, 640));
  EXPECT_EQ(analysis_size(4000, 10, 640), cv::Size(640, 2));
}

TEST(DecoderConvert, ReusesDestinationBuffer) {
  VideoDecoder decoder(mstest::ensure_clip({}));
  cv::Mat out;
  ASSERT_TRUE(decoder.read_frame());
  decoder.convert_current(out, 320, true);
  const unsigned char* first = out.data;
  while (decoder.read_frame()) {
    decoder.convert_current(out, 320, true);
    ASSERT_EQ(out.data, first) << "convert_current reallocated the pooled buffer";
  }
}

TEST(DecoderConvert, FusedAndTwoStepPathsAgreeApproximately) {
  mstest::ClipSpec spec;
  spec.width = 640;
  spec.height = 360;
  spec.duration = 1.0;
  VideoDecoder decoder(mstest::ensure_clip(spec));
  ASSERT_TRUE(decoder.read_frame());
  cv::Mat fused, two_step;
  decoder.convert_current(fused, 320, true);
  decoder.convert_current(two_step, 320, false);
  ASSERT_EQ(fused.size(), two_step.size());
  EXPECT_LT(mean_abs_luma_diff(fused, two_step), 3.0);
}

TEST(DecoderConvert, RotationMetadataIsReportedAndApplied) {
  mstest::ClipSpec plain;
  plain.seed = 5;
  mstest::ClipSpec rotated = plain;
  rotated.rotation = 90;
  VideoDecoder a(mstest::ensure_clip(plain));
  VideoDecoder b(mstest::ensure_clip(rotated));
  EXPECT_EQ(a.info().rotation_degrees, 0);
  EXPECT_EQ(b.info().rotation_degrees, 90);
  EXPECT_EQ(b.info().width, 320);
  EXPECT_EQ(b.info().height, 180);
  EXPECT_EQ(b.info().display_width, 180);
  EXPECT_EQ(b.info().display_height, 320);
  ASSERT_TRUE(a.read_frame());
  ASSERT_TRUE(b.read_frame());
  cv::Mat upright, turned, expected;
  a.convert_current(upright, 320, true);
  b.convert_current(turned, 320, true);
  EXPECT_EQ(turned.size(), cv::Size(180, 320));
  cv::rotate(upright, expected, cv::ROTATE_90_CLOCKWISE);
  EXPECT_LT(mean_abs_luma_diff(turned, expected), 1.0);
  for (int rotation : {180, 270}) {
    mstest::ClipSpec spec = plain;
    spec.rotation = rotation;
    VideoDecoder d(mstest::ensure_clip(spec));
    EXPECT_EQ(d.info().rotation_degrees, rotation);
  }
}

// A FrameConverter on a frame reference gives the same bytes as the decoder's own conversion,
// for every path (fused / two-step, BGR / luma) and rotation, and a reference taken earlier
// stays valid while the decoder moves on.
TEST(DecoderConvert, FrameConverterMatchesDecoderExactly) {
  for (int rotation : {0, 90, 180, 270}) {
    mstest::ClipSpec spec;
    spec.seed = 5;
    spec.duration = 1.0;
    spec.rotation = rotation;
    VideoDecoder decoder(mstest::ensure_clip(spec));
    FrameConverter converter(decoder);
    ASSERT_TRUE(decoder.read_frame());
    DecodedFrame first = decoder.ref_current();
    cv::Mat first_direct;
    decoder.convert_current(first_direct, 320, true, true);
    for (int i = 0; i < 5; ++i) ASSERT_TRUE(decoder.read_frame());
    for (bool fused : {true, false}) {
      for (bool luma : {true, false}) {
        cv::Mat direct, via_ref;
        decoder.convert_current(direct, 320, fused, luma);
        DecodedFrame ref = decoder.ref_current();
        converter.convert(ref, via_ref, 320, fused, luma);
        ASSERT_EQ(direct.size(), via_ref.size()) << rotation;
        ASSERT_EQ(direct.type(), via_ref.type()) << rotation;
        EXPECT_EQ(cv::norm(direct, via_ref, cv::NORM_INF), 0.0) << rotation << fused << luma;
      }
    }
    cv::Mat first_later;
    converter.convert(first, first_later, 320, true, true);
    EXPECT_EQ(cv::norm(first_direct, first_later, cv::NORM_INF), 0.0) << rotation;
    first.reset();
    EXPECT_TRUE(first.empty());
  }
}

TEST(DecoderConvert, EmptyFrameReferenceIsRejected) {
  mstest::ClipSpec spec;
  spec.duration = 1.0;
  VideoDecoder decoder(mstest::ensure_clip(spec));
  FrameConverter converter(decoder);
  EXPECT_THROW(decoder.ref_current(), Error);  // nothing decoded yet
  DecodedFrame none;
  cv::Mat out;
  EXPECT_THROW(converter.convert(none, out, 320), Error);
}

// ---- Timestamps and sampling ----------------------------------------------------------------------

TEST(Timestamps, VfrTimestampsMatchGroundTruth) {
  mstest::ClipSpec spec;
  spec.vfr = true;
  spec.duration = 6.0;
  spec.seed = 11;
  const std::string clip = mstest::ensure_clip(spec);
  const nlohmann::json truth = mstest::load_json(mstest::truth_path(clip));
  const std::vector<double> expected = truth.at("frame_timestamps").get<std::vector<double>>();
  VideoDecoder decoder(clip);
  std::vector<double> got;
  while (decoder.read_frame()) got.push_back(decoder.timestamp_seconds());
  ASSERT_EQ(got.size(), expected.size());
  const double tolerance = decoder.info().time_base.value() * 1.001 + 1e-9;
  double min_gap = 1e9, max_gap = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    EXPECT_NEAR(got[i], expected[i], tolerance) << "frame " << i;
    if (i > 0) {
      min_gap = std::min(min_gap, got[i] - got[i - 1]);
      max_gap = std::max(max_gap, got[i] - got[i - 1]);
    }
  }
  EXPECT_GT(max_gap, 2.0 * min_gap) << "clip is not actually variable frame rate";
}

TEST(Sampling, TimestampSamplingIsCorrectOnVfrInput) {
  mstest::ClipSpec spec;
  spec.vfr = true;
  spec.duration = 6.0;
  spec.seed = 11;
  VideoDecoder decoder(mstest::ensure_clip(spec));
  std::vector<double> ts;
  while (decoder.read_frame()) ts.push_back(decoder.timestamp_seconds());
  ASSERT_GT(ts.size(), 100U);

  const double fps = 5.0;
  const double interval = 1.0 / fps;
  FrameSampler sampler(fps, 0);
  std::vector<std::size_t> sampled;
  for (std::size_t i = 0; i < ts.size(); ++i)
    if (sampler.should_sample(static_cast<std::int64_t>(i), ts[i])) sampled.push_back(i);

  // Brute-force expectation: for every grid point t0 + k/fps, the first frame at or after it.
  std::vector<std::size_t> expected;
  const double t0 = ts.front();
  for (int k = 0;; ++k) {
    const double target = t0 + k * interval;
    const auto it = std::find_if(ts.begin(), ts.end(), [&](double t) { return t + 1e-6 >= target; });
    if (it == ts.end()) break;
    const std::size_t idx = static_cast<std::size_t>(it - ts.begin());
    if (expected.empty() || expected.back() != idx) expected.push_back(idx);
  }
  EXPECT_EQ(sampled, expected);

  // Sampled timestamps follow the grid: each lies within one frame gap after its grid point,
  // and the count matches duration * fps even though frame durations vary by a factor of 4.
  const double duration = ts.back() - ts.front();
  EXPECT_NEAR(static_cast<double>(sampled.size()), duration * fps + 1.0, 1.5);
  for (std::size_t k = 1; k < sampled.size(); ++k) {
    const double gap = ts[sampled[k]] - ts[sampled[k - 1]];
    EXPECT_GT(gap, interval * 0.5);
    EXPECT_LT(gap, interval * 1.6);
  }

  // Every-N sampling on the same clip is NOT uniform in time, which is why timestamp sampling
  // is the default.
  FrameSampler every6(0.0, 6);
  std::vector<double> every_ts;
  for (std::size_t i = 0; i < ts.size(); ++i)
    if (every6.should_sample(static_cast<std::int64_t>(i), ts[i])) every_ts.push_back(ts[i]);
  double lo = 1e9, hi = 0;
  for (std::size_t k = 1; k < every_ts.size(); ++k) {
    lo = std::min(lo, every_ts[k] - every_ts[k - 1]);
    hi = std::max(hi, every_ts[k] - every_ts[k - 1]);
  }
  EXPECT_GT(hi - lo, 0.03);
}

TEST(Sampling, ConstantFrameRateGrid) {
  FrameSampler sampler(5.0, 0);
  std::vector<int> sampled;
  for (int i = 0; i < 61; ++i)
    if (sampler.should_sample(i, i / 30.0)) sampled.push_back(i);
  const std::vector<int> expected = {0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60};
  EXPECT_EQ(sampled, expected);

  FrameSampler faster_than_source(120.0, 0);  // asks for more than the source has
  int count = 0;
  for (int i = 0; i < 30; ++i) count += faster_than_source.should_sample(i, i / 30.0) ? 1 : 0;
  EXPECT_EQ(count, 30);

  FrameSampler every(0.0, 4);
  count = 0;
  for (int i = 0; i < 30; ++i) count += every.should_sample(i, 0.0) ? 1 : 0;
  EXPECT_EQ(count, 8);

  FrameSampler offset(5.0, 0);  // timestamps that do not start at zero
  sampled.clear();
  for (int i = 0; i < 13; ++i)
    if (offset.should_sample(i, 100.0 + i / 30.0)) sampled.push_back(i);
  EXPECT_EQ(sampled, (std::vector<int>{0, 6, 12}));
}

TEST(ImageScaler, PassThroughAndScale) {
  ImageScaler scaler;
  cv::Mat img(360, 640, CV_8UC3, cv::Scalar(10, 120, 240)), out;
  scaler.scale(img, 640, out);
  EXPECT_EQ(out.size(), img.size());
  EXPECT_EQ(cv::norm(img, out, cv::NORM_INF), 0.0);
  cv::Mat big(720, 1280, CV_8UC3, cv::Scalar(10, 120, 240));
  scaler.scale(big, 640, out);
  EXPECT_EQ(out.size(), cv::Size(640, 360));
  EXPECT_LE(cv::norm(out, img, cv::NORM_INF), 1.0);
}

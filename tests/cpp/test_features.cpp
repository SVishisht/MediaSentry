#include <gtest/gtest.h>

#include <cmath>
#include <algorithm>
#include <cstdint>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "mediasentry/analysis/feature_extractor.hpp"
#include "mediasentry/analysis/temporal_detector.hpp"
#include "mediasentry/core/error.hpp"
#include "mediasentry/core/version.hpp"
#include "mediasentry/synth/synth.hpp"

using namespace mediasentry;

namespace {

cv::Mat gray_to_bgr(const cv::Mat& gray) {
  cv::Mat bgr;
  cv::cvtColor(gray, bgr, cv::COLOR_GRAY2BGR);
  return bgr;
}

cv::Mat constant(int rows, int cols, int value) {
  return cv::Mat(rows, cols, CV_8UC3, cv::Scalar(value, value, value));
}

// gray(x, y) = x for a 256-column image.
cv::Mat horizontal_ramp(int rows) {
  cv::Mat g(rows, 256, CV_8UC1);
  for (int y = 0; y < rows; ++y)
    for (int x = 0; x < 256; ++x) g.at<std::uint8_t>(y, x) = static_cast<std::uint8_t>(x);
  return g;
}

cv::Mat checkerboard(int rows, int cols) {
  cv::Mat g(rows, cols, CV_8UC1);
  for (int y = 0; y < rows; ++y)
    for (int x = 0; x < cols; ++x)
      g.at<std::uint8_t>(y, x) = static_cast<std::uint8_t>(((x + y) % 2) ? 255 : 0);
  return g;
}

cv::Mat detailed_scene() {
  SceneRenderer renderer(640, 360, 42, true);
  cv::Mat frame;
  renderer.render(0.0, frame);
  return frame;
}

}  // namespace

TEST(FeatureSchema, NamesOrderAndVersion) {
  ASSERT_EQ(kFeatureNames.size(), 10U);
  const char* expected[] = {"laplacian_var", "tenengrad_mean", "luma_mean",        "luma_std",
                            "dark_fraction", "bright_fraction", "black_fraction",
                            "clipped_fraction", "edge_density", "entropy"};
  for (int i = 0; i < kFeatureCount; ++i) EXPECT_STREQ(kFeatureNames[static_cast<size_t>(i)], expected[i]);
  EXPECT_STREQ(kFeatureSchemaVersion, "features/v2");
  EXPECT_EQ(std::tuple_size<FeatureVector>::value, 10U);
}

TEST(FeatureKnownAnswer, ConstantMidGray) {
  FeatureExtractor fx;
  const FeatureVector f = fx.extract(constant(48, 64, 128));
  EXPECT_DOUBLE_EQ(f[kLaplacianVar], 0.0);
  EXPECT_DOUBLE_EQ(f[kTenengradMean], 0.0);
  EXPECT_DOUBLE_EQ(f[kLumaMean], 128.0 / 255.0);
  EXPECT_DOUBLE_EQ(f[kLumaStd], 0.0);
  EXPECT_DOUBLE_EQ(f[kDarkFraction], 0.0);
  EXPECT_DOUBLE_EQ(f[kBrightFraction], 0.0);
  EXPECT_DOUBLE_EQ(f[kBlackFraction], 0.0);
  EXPECT_DOUBLE_EQ(f[kClippedFraction], 0.0);
  EXPECT_DOUBLE_EQ(f[kEdgeDensity], 0.0);
  EXPECT_DOUBLE_EQ(f[kEntropy], 0.0);
}

TEST(FeatureKnownAnswer, ConstantBlackAndWhite) {
  FeatureExtractor fx;
  const FeatureVector black = fx.extract(constant(32, 32, 0));
  EXPECT_DOUBLE_EQ(black[kLumaMean], 0.0);
  EXPECT_DOUBLE_EQ(black[kDarkFraction], 1.0);
  EXPECT_DOUBLE_EQ(black[kBlackFraction], 1.0);
  EXPECT_DOUBLE_EQ(black[kClippedFraction], 1.0);
  EXPECT_DOUBLE_EQ(black[kBrightFraction], 0.0);
  EXPECT_TRUE(heuristic_black(black, 0.98));

  const FeatureVector white = fx.extract(constant(32, 32, 255));
  EXPECT_DOUBLE_EQ(white[kLumaMean], 1.0);
  EXPECT_DOUBLE_EQ(white[kBrightFraction], 1.0);
  EXPECT_DOUBLE_EQ(white[kClippedFraction], 1.0);
  EXPECT_DOUBLE_EQ(white[kBlackFraction], 0.0);
  EXPECT_FALSE(heuristic_black(white, 0.98));
}

TEST(FeatureKnownAnswer, ThresholdBoundariesAreInclusive) {
  FeatureExtractor fx;
  EXPECT_DOUBLE_EQ(fx.extract(constant(8, 8, kBlackLumaThreshold))[kBlackFraction], 1.0);
  EXPECT_DOUBLE_EQ(fx.extract(constant(8, 8, kBlackLumaThreshold + 1))[kBlackFraction], 0.0);
  EXPECT_DOUBLE_EQ(fx.extract(constant(8, 8, kDarkLumaThreshold))[kDarkFraction], 1.0);
  EXPECT_DOUBLE_EQ(fx.extract(constant(8, 8, kDarkLumaThreshold + 1))[kDarkFraction], 0.0);
  EXPECT_DOUBLE_EQ(fx.extract(constant(8, 8, kBrightLumaThreshold))[kBrightFraction], 1.0);
  EXPECT_DOUBLE_EQ(fx.extract(constant(8, 8, kBrightLumaThreshold - 1))[kBrightFraction], 0.0);
}

TEST(FeatureKnownAnswer, HorizontalRamp) {
  // gray = x, x in [0, 255]: the Laplacian is 0 in the interior, the Sobel x-gradient is
  // 8 * slope = 8, and the histogram is uniform over all 256 levels.
  FeatureExtractor fx;
  const FeatureVector f = fx.extract(horizontal_ramp(40));
  EXPECT_DOUBLE_EQ(f[kLaplacianVar], 0.0);
  EXPECT_DOUBLE_EQ(f[kTenengradMean], 64.0);
  EXPECT_NEAR(f[kLumaMean], 127.5 / 255.0, 1e-12);
  EXPECT_NEAR(f[kLumaStd], std::sqrt((256.0 * 256.0 - 1.0) / 12.0) / 255.0, 1e-12);
  EXPECT_NEAR(f[kEntropy], 8.0, 1e-12);
  EXPECT_DOUBLE_EQ(f[kDarkFraction], (kDarkLumaThreshold + 1) / 256.0);
  EXPECT_DOUBLE_EQ(f[kBrightFraction], (255 - kBrightLumaThreshold + 1) / 256.0);
  EXPECT_DOUBLE_EQ(f[kBlackFraction], (kBlackLumaThreshold + 1) / 256.0);
  EXPECT_DOUBLE_EQ(f[kClippedFraction], 2.0 / 256.0);
  EXPECT_DOUBLE_EQ(f[kEdgeDensity], 0.0);  // gradient 8 is far below the Canny thresholds
}

TEST(FeatureKnownAnswer, GrayAndBgrInputAgreeForNeutralColors) {
  FeatureExtractor fx;
  const cv::Mat ramp = horizontal_ramp(40);
  const FeatureVector a = fx.extract(ramp);
  const FeatureVector b = fx.extract(gray_to_bgr(ramp));
  for (int i = 0; i < kFeatureCount; ++i) EXPECT_DOUBLE_EQ(a[static_cast<size_t>(i)], b[static_cast<size_t>(i)]);
}

TEST(FeatureKnownAnswer, OnePixelCheckerboard) {
  // Each interior pixel has four opposite-valued neighbours: Laplacian = +-4*255 = +-1020 with
  // zero mean (62x62 interior, equal counts), so the variance is 1020^2. The Sobel response
  // is zero because pixels two apart are equal.
  FeatureExtractor fx;
  const FeatureVector f = fx.extract(checkerboard(64, 64));
  EXPECT_DOUBLE_EQ(f[kLaplacianVar], 1020.0 * 1020.0);
  EXPECT_DOUBLE_EQ(f[kTenengradMean], 0.0);
  EXPECT_DOUBLE_EQ(f[kLumaMean], 0.5);
  EXPECT_DOUBLE_EQ(f[kLumaStd], 0.5);
  EXPECT_DOUBLE_EQ(f[kEntropy], 1.0);
  EXPECT_DOUBLE_EQ(f[kClippedFraction], 1.0);
  EXPECT_DOUBLE_EQ(f[kDarkFraction], 0.5);
  EXPECT_DOUBLE_EQ(f[kBrightFraction], 0.5);
  EXPECT_DOUBLE_EQ(f[kBlackFraction], 0.5);
}

TEST(FeatureKnownAnswer, VerticalStepEdge) {
  // Left half 0, right half 255: one edge column out of 64, and two luma levels.
  cv::Mat g(32, 64, CV_8UC1, cv::Scalar(0));
  g(cv::Rect(32, 0, 32, 32)).setTo(255);
  FeatureExtractor fx;
  const FeatureVector f = fx.extract(g);
  EXPECT_NEAR(f[kEdgeDensity], 1.0 / 64.0, 0.25 / 64.0);
  EXPECT_DOUBLE_EQ(f[kEntropy], 1.0);
  EXPECT_DOUBLE_EQ(f[kLumaMean], 0.5);
  // Sobel: |gx| = 4*255 on the two columns next to the step, 0 elsewhere (62 interior columns).
  EXPECT_DOUBLE_EQ(f[kTenengradMean], 2.0 * (1020.0 * 1020.0) / 62.0);
}

TEST(FeatureKnownAnswer, MatchesNaiveReferenceOnRealisticFrame) {
  const cv::Mat frame = detailed_scene();
  FeatureExtractor fx;
  const FeatureVector f = fx.extract(frame);
  const cv::Mat& g = fx.gray();
  // Independent reference: direct 4-neighbour Laplacian and 3x3 Sobel on the luma plane.
  double lap_sum = 0, lap_sq = 0, grad = 0;
  const int rows = g.rows, cols = g.cols;
  auto px = [&](int y, int x) { return static_cast<double>(g.at<std::uint8_t>(y, x)); };
  for (int y = 1; y < rows - 1; ++y) {
    for (int x = 1; x < cols - 1; ++x) {
      const double l = px(y - 1, x) + px(y + 1, x) + px(y, x - 1) + px(y, x + 1) - 4 * px(y, x);
      lap_sum += l;
      lap_sq += l * l;
      const double gx = (px(y - 1, x + 1) + 2 * px(y, x + 1) + px(y + 1, x + 1)) -
                        (px(y - 1, x - 1) + 2 * px(y, x - 1) + px(y + 1, x - 1));
      const double gy = (px(y + 1, x - 1) + 2 * px(y + 1, x) + px(y + 1, x + 1)) -
                        (px(y - 1, x - 1) + 2 * px(y - 1, x) + px(y - 1, x + 1));
      grad += gx * gx + gy * gy;
    }
  }
  const double n = static_cast<double>(rows - 2) * (cols - 2);
  const double mean = lap_sum / n;
  EXPECT_NEAR(f[kLaplacianVar], lap_sq / n - mean * mean, 1e-6);
  EXPECT_NEAR(f[kTenengradMean], grad / n, 1e-6);
  EXPECT_GT(f[kEdgeDensity], 0.02);
  EXPECT_GT(f[kLumaMean], 0.3);
  EXPECT_LT(f[kLumaMean], 0.7);
}

TEST(FeatureDirection, BlurReducesSharpnessFeatures) {
  const cv::Mat sharp = detailed_scene();
  cv::Mat blurred;
  cv::GaussianBlur(sharp, blurred, cv::Size(0, 0), 4.0);
  FeatureExtractor fx;
  const FeatureVector a = fx.extract(sharp);
  const FeatureVector b = fx.extract(blurred);
  EXPECT_LT(b[kLaplacianVar], 0.2 * a[kLaplacianVar]);
  EXPECT_LT(b[kTenengradMean], 0.5 * a[kTenengradMean]);
  EXPECT_LT(b[kEdgeDensity], a[kEdgeDensity]);
  EXPECT_NEAR(b[kLumaMean], a[kLumaMean], 0.02);  // blur keeps exposure
}

TEST(FeatureDirection, DarkeningMovesExposureFeatures) {
  cv::Mat frame = detailed_scene();
  FeatureExtractor fx;
  const FeatureVector a = fx.extract(frame);
  apply_synth_defect("dark", frame);
  const FeatureVector b = fx.extract(frame);
  EXPECT_LT(b[kLumaMean], 0.4 * a[kLumaMean]);
  EXPECT_GT(b[kDarkFraction], a[kDarkFraction] + 0.3);
  EXPECT_LT(b[kLumaStd], a[kLumaStd]);
  EXPECT_FALSE(heuristic_black(b, 0.98));
}

TEST(FeatureDirection, BrighteningMovesExposureFeatures) {
  cv::Mat frame = detailed_scene();
  FeatureExtractor fx;
  const FeatureVector a = fx.extract(frame);
  apply_synth_defect("overexposed", frame);
  const FeatureVector b = fx.extract(frame);
  EXPECT_GT(b[kLumaMean], a[kLumaMean] + 0.2);
  EXPECT_GT(b[kBrightFraction], a[kBrightFraction] + 0.3);
  EXPECT_GT(b[kClippedFraction], a[kClippedFraction] + 0.2);
}

TEST(FeatureDirection, BlackFrameSetsBlackFraction) {
  cv::Mat frame = detailed_scene();
  apply_synth_defect("black", frame);
  FeatureExtractor fx;
  const FeatureVector f = fx.extract(frame);
  EXPECT_DOUBLE_EQ(f[kBlackFraction], 1.0);
  EXPECT_DOUBLE_EQ(f[kLaplacianVar], 0.0);
  EXPECT_TRUE(heuristic_black(f, 0.98));
}

TEST(FeatureRobustness, EmptyAndTinyImagesAreFinite) {
  FeatureExtractor fx;
  for (double v : fx.extract(cv::Mat())) EXPECT_EQ(v, 0.0);
  for (const cv::Size size : {cv::Size(1, 1), cv::Size(2, 2), cv::Size(3, 1), cv::Size(1, 5),
                              cv::Size(3, 3), cv::Size(2, 64)}) {
    const cv::Mat img(size, CV_8UC3, cv::Scalar(10, 200, 90));
    const FeatureVector f = fx.extract(img);
    for (double v : f) EXPECT_TRUE(std::isfinite(v)) << size;
  }
}

TEST(FeatureRobustness, RandomImagesAreFiniteAndInRange) {
  cv::RNG rng(1234);
  FeatureExtractor fx;
  for (int i = 0; i < 20; ++i) {
    cv::Mat img(rng.uniform(3, 200), rng.uniform(3, 300), CV_8UC3);
    rng.fill(img, cv::RNG::UNIFORM, cv::Scalar::all(0), cv::Scalar::all(256));
    const FeatureVector f = fx.extract(img);
    for (double v : f) ASSERT_TRUE(std::isfinite(v));
    EXPECT_GE(f[kLaplacianVar], 0.0);
    EXPECT_GE(f[kTenengradMean], 0.0);
    for (int k : {kLumaMean, kLumaStd, kDarkFraction, kBrightFraction, kBlackFraction,
                  kClippedFraction, kEdgeDensity}) {
      EXPECT_GE(f[static_cast<size_t>(k)], 0.0);
      EXPECT_LE(f[static_cast<size_t>(k)], 1.0);
    }
    EXPECT_GE(f[kEntropy], 0.0);
    EXPECT_LE(f[kEntropy], 8.0 + 1e-12);
  }
}

TEST(FeatureRobustness, RejectsUnsupportedPixelTypes) {
  FeatureExtractor fx;
  const cv::Mat f32(8, 8, CV_32FC3, cv::Scalar(0.5, 0.5, 0.5));
  EXPECT_THROW(fx.extract(f32), Error);
}

TEST(FeatureDeterminism, RepeatedAndIndependentExtractionAgree) {
  const cv::Mat frame = detailed_scene();
  FeatureExtractor a, b;
  const FeatureVector first = a.extract(frame);
  a.extract(constant(16, 16, 3));  // dirty the scratch buffers with a different size
  const FeatureVector again = a.extract(frame);
  const FeatureVector other = b.extract(frame);
  for (int i = 0; i < kFeatureCount; ++i) {
    EXPECT_EQ(first[static_cast<size_t>(i)], again[static_cast<size_t>(i)]);
    EXPECT_EQ(first[static_cast<size_t>(i)], other[static_cast<size_t>(i)]);
  }
}

// The pipeline limits OpenCV to one thread only while several workers run, so --threads 1
// and --threads N compute features with different OpenCV thread counts. Reports can only be
// identical if features and signatures do not depend on OpenCV's thread count.
TEST(FeatureDeterminism, IndependentOfOpenCvThreadCount) {
#if defined(MEDIASENTRY_TSAN)
  GTEST_SKIP() << "turns on OpenCV's TBB thread pool, which ThreadSanitizer cannot follow";
#endif
  const int saved = cv::getNumThreads();
  std::vector<cv::Mat> frames;
  SceneRenderer renderer(640, 360, 77, true);
  for (int i = 0; i < 6; ++i) {
    cv::Mat f;
    renderer.render(0.4 * i, f);
    if (i == 1) apply_synth_defect("blurred", f);
    if (i == 2) apply_synth_defect("dark", f);
    if (i == 3) apply_synth_defect("overexposed", f);
    frames.push_back(f);
  }
  auto run = [&](int opencv_threads, std::vector<FeatureVector>& feats,
                 std::vector<Signature>& sigs) {
    cv::setNumThreads(opencv_threads);
    FeatureExtractor fx;
    cv::Mat scratch;
    for (const cv::Mat& f : frames) {
      feats.push_back(fx.extract(f));
      Signature s;
      compute_signature(fx.gray(), s, scratch);
      sigs.push_back(s);
    }
  };
  std::vector<FeatureVector> f1, fn;
  std::vector<Signature> s1, sn;
  run(1, f1, s1);
  run(std::max(4, saved), fn, sn);
  cv::setNumThreads(saved);
  for (std::size_t i = 0; i < frames.size(); ++i) {
    for (int k = 0; k < kFeatureCount; ++k)
      EXPECT_EQ(f1[i][static_cast<std::size_t>(k)], fn[i][static_cast<std::size_t>(k)])
          << "frame " << i << " feature " << kFeatureNames[static_cast<std::size_t>(k)];
    EXPECT_TRUE(s1[i] == sn[i]) << "frame " << i << ": signature differs";
  }
}

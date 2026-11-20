#include "mediasentry/analysis/feature_extractor.hpp"

#include <cmath>
#include <cstdint>

#include <opencv2/imgproc.hpp>

#include "mediasentry/core/error.hpp"

namespace mediasentry {

const std::array<const char*, kFeatureCount> kFeatureNames = {
    "laplacian_var", "tenengrad_mean", "luma_mean",        "luma_std",     "dark_fraction",
    "bright_fraction", "black_fraction", "clipped_fraction", "edge_density", "entropy"};

namespace {

double finite_or_zero(double v) { return std::isfinite(v) ? v : 0.0; }

}  // namespace

FeatureVector FeatureExtractor::extract(const cv::Mat& image) {
  FeatureVector f{};
  if (image.empty()) return f;
  if (image.type() == CV_8UC3) {
    cv::cvtColor(image, gray_, cv::COLOR_BGR2GRAY);
  } else if (image.type() == CV_8UC1) {
    gray_ = image;  // shares the caller's buffer (no copy); only read below
  } else {
    throw Error(ErrorCategory::Internal, "FeatureExtractor expects CV_8UC3 or CV_8UC1 input");
  }
  const int rows = gray_.rows;
  const int cols = gray_.cols;
  const double total = static_cast<double>(rows) * cols;

  // ---- Histogram-based features (exact integer accumulation) -----------------------------
  std::array<std::uint64_t, 256> hist{};
  for (int y = 0; y < rows; ++y) {
    const std::uint8_t* p = gray_.ptr<std::uint8_t>(y);
    for (int x = 0; x < cols; ++x) ++hist[p[x]];
  }
  std::uint64_t sum = 0, sum_sq = 0, dark = 0, bright = 0, black = 0;
  double entropy = 0.0;
  for (int v = 0; v < 256; ++v) {
    const std::uint64_t n = hist[static_cast<std::size_t>(v)];
    if (n == 0) continue;
    sum += n * static_cast<std::uint64_t>(v);
    sum_sq += n * static_cast<std::uint64_t>(v) * static_cast<std::uint64_t>(v);
    if (v <= kDarkLumaThreshold) dark += n;
    if (v >= kBrightLumaThreshold) bright += n;
    if (v <= kBlackLumaThreshold) black += n;
    const double p = static_cast<double>(n) / total;
    entropy -= p * std::log2(p);
  }
  const double mean = static_cast<double>(sum) / total;
  double variance = static_cast<double>(sum_sq) / total - mean * mean;
  if (variance < 0.0) variance = 0.0;  // rounding guard for constant images
  f[kLumaMean] = mean / 255.0;
  f[kLumaStd] = std::sqrt(variance) / 255.0;
  f[kDarkFraction] = static_cast<double>(dark) / total;
  f[kBrightFraction] = static_cast<double>(bright) / total;
  f[kBlackFraction] = static_cast<double>(black) / total;
  f[kClippedFraction] = static_cast<double>(hist[0] + hist[255]) / total;
  f[kEntropy] = entropy < 0.0 ? 0.0 : entropy;

  // ---- Gradient-based features over interior pixels ----------------------------------------
  // The one-pixel border is excluded so the result does not depend on border extrapolation.
  if (rows >= 3 && cols >= 3) {
    cv::Laplacian(gray_, lap_, CV_16S, 1);
    cv::Sobel(gray_, gx_, CV_16S, 1, 0, 3);
    cv::Sobel(gray_, gy_, CV_16S, 0, 1, 3);
    std::int64_t lap_sum = 0, lap_sq = 0, grad_sq = 0;
    for (int y = 1; y < rows - 1; ++y) {
      const std::int16_t* l = lap_.ptr<std::int16_t>(y);
      const std::int16_t* gx = gx_.ptr<std::int16_t>(y);
      const std::int16_t* gy = gy_.ptr<std::int16_t>(y);
      for (int x = 1; x < cols - 1; ++x) {
        const std::int64_t lv = l[x];
        lap_sum += lv;
        lap_sq += lv * lv;
        const std::int64_t a = gx[x];
        const std::int64_t b = gy[x];
        grad_sq += a * a + b * b;
      }
    }
    const double n = static_cast<double>(rows - 2) * (cols - 2);
    const double lap_mean = static_cast<double>(lap_sum) / n;
    double lap_var = static_cast<double>(lap_sq) / n - lap_mean * lap_mean;
    if (lap_var < 0.0) lap_var = 0.0;
    f[kLaplacianVar] = lap_var;
    f[kTenengradMean] = static_cast<double>(grad_sq) / n;

    cv::Canny(gray_, edges_, kCannyLowThreshold, kCannyHighThreshold, 3, false);
    f[kEdgeDensity] = static_cast<double>(cv::countNonZero(edges_)) / total;
  }

  for (double& v : f) v = finite_or_zero(v);
  return f;
}

}  // namespace mediasentry

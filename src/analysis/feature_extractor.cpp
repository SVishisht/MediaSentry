#include "mediasentry/analysis/feature_extractor.hpp"

#include <cmath>
#include <cstdlib>
#include <cstdint>

#include <opencv2/imgproc.hpp>

#include "mediasentry/core/error.hpp"

namespace mediasentry {

const std::array<const char*, kFeatureCount> kFeatureNames = {
    "laplacian_var", "tenengrad_mean", "luma_mean",        "luma_std",     "dark_fraction",
    "bright_fraction", "black_fraction", "clipped_fraction", "edge_density", "entropy",
    "fine_detail_ratio", "blockiness", "noise_sigma"};

namespace {

double finite_or_zero(double v) { return std::isfinite(v) ? v : 0.0; }

// Variance of the 4-neighbour Laplacian over interior pixels (0 if there is no interior).
double laplacian_variance(const cv::Mat& gray, cv::Mat& lap) {
  if (gray.rows < 3 || gray.cols < 3) return 0.0;
  cv::Laplacian(gray, lap, CV_16S, 1);
  std::int64_t sum = 0, sq = 0;
  for (int y = 1; y < gray.rows - 1; ++y) {
    const std::int16_t* l = lap.ptr<std::int16_t>(y);
    for (int x = 1; x < gray.cols - 1; ++x) {
      sum += l[x];
      sq += static_cast<std::int64_t>(l[x]) * l[x];
    }
  }
  const double n = static_cast<double>(gray.rows - 2) * (gray.cols - 2);
  const double mean = static_cast<double>(sum) / n;
  const double var = static_cast<double>(sq) / n - mean * mean;
  return var < 0.0 ? 0.0 : var;
}

// (D_boundary + 1) / (D_inside + 1): mean absolute difference of adjacent pixels that straddle
// a line of the 8-pixel grid, relative to all other adjacent pairs (both directions).
double blockiness(const cv::Mat& gray) {
  std::uint64_t b_sum = 0, b_n = 0, i_sum = 0, i_n = 0;
  for (int y = 0; y < gray.rows; ++y) {
    const std::uint8_t* p = gray.ptr<std::uint8_t>(y);
    const std::uint8_t* below = y + 1 < gray.rows ? gray.ptr<std::uint8_t>(y + 1) : nullptr;
    const bool row_boundary = (y % kBlockGrid) == kBlockGrid - 1;
    for (int x = 0; x < gray.cols; ++x) {
      if (x + 1 < gray.cols) {
        const auto d = static_cast<std::uint64_t>(std::abs(int(p[x + 1]) - int(p[x])));
        if ((x % kBlockGrid) == kBlockGrid - 1) { b_sum += d; ++b_n; }
        else { i_sum += d; ++i_n; }
      }
      if (below) {
        const auto d = static_cast<std::uint64_t>(std::abs(int(below[x]) - int(p[x])));
        if (row_boundary) { b_sum += d; ++b_n; }
        else { i_sum += d; ++i_n; }
      }
    }
  }
  if (b_n == 0 || i_n == 0) return 1.0;
  const double db = static_cast<double>(b_sum) / static_cast<double>(b_n);
  const double di = static_cast<double>(i_sum) / static_cast<double>(i_n);
  return (db + 1.0) / (di + 1.0);
}

// Immerkaer (1996): sigma = sqrt(pi/2) / (6 (W-2)(H-2)) * sum |I * N|, N = [1 -2 1; -2 4 -2;
// 1 -2 1], interior pixels, exact integer accumulation. Returned in units of full scale.
double noise_sigma(const cv::Mat& gray) {
  if (gray.rows < 3 || gray.cols < 3) return 0.0;
  std::uint64_t acc = 0;
  for (int y = 1; y < gray.rows - 1; ++y) {
    const std::uint8_t* a = gray.ptr<std::uint8_t>(y - 1);
    const std::uint8_t* b = gray.ptr<std::uint8_t>(y);
    const std::uint8_t* c = gray.ptr<std::uint8_t>(y + 1);
    for (int x = 1; x < gray.cols - 1; ++x) {
      const int v = a[x - 1] - 2 * a[x] + a[x + 1] - 2 * b[x - 1] + 4 * b[x] - 2 * b[x + 1] +
                    c[x - 1] - 2 * c[x] + c[x + 1];
      acc += static_cast<std::uint64_t>(std::abs(v));
    }
  }
  const double n = static_cast<double>(gray.rows - 2) * (gray.cols - 2);
  const double pi = 3.14159265358979323846;
  return std::sqrt(pi / 2.0) * static_cast<double>(acc) / (6.0 * n) / 255.0;
}

}  // namespace

FeatureVector FeatureExtractor::extract(const cv::Mat& image) {
  FeatureVector f{};
  if (image.empty()) return f;
  if (image.type() == CV_8UC3) {
    cv::cvtColor(image, gray_, cv::COLOR_BGR2GRAY);
  } else if (image.type() == CV_8UC1) {
    gray_ = image;  // shares the caller's buffer; only read below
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
    cv::Sobel(gray_, gx_, CV_16S, 1, 0, 3);
    cv::Sobel(gray_, gy_, CV_16S, 0, 1, 3);
    std::int64_t grad_sq = 0;
    for (int y = 1; y < rows - 1; ++y) {
      const std::int16_t* gx = gx_.ptr<std::int16_t>(y);
      const std::int16_t* gy = gy_.ptr<std::int16_t>(y);
      for (int x = 1; x < cols - 1; ++x) {
        const std::int64_t a = gx[x];
        const std::int64_t b = gy[x];
        grad_sq += a * a + b * b;
      }
    }
    const double n = static_cast<double>(rows - 2) * (cols - 2);
    const double lap_var = laplacian_variance(gray_, lap_);
    f[kLaplacianVar] = lap_var;
    f[kTenengradMean] = static_cast<double>(grad_sq) / n;

    // Fine detail relative to the detail that survives halving the resolution.
    double lap_half = 0.0;
    if (rows >= 6 && cols >= 6) {
      cv::resize(gray_, half_, cv::Size(cols / 2, rows / 2), 0, 0, cv::INTER_AREA);
      lap_half = laplacian_variance(half_, half_lap_);
    }
    f[kFineDetailRatio] = lap_var + lap_half > 0.0 ? lap_var / (lap_var + lap_half) : 0.0;
    f[kNoiseSigma] = noise_sigma(gray_);

    cv::Canny(gray_, edges_, kCannyLowThreshold, kCannyHighThreshold, 3, false);
    f[kEdgeDensity] = static_cast<double>(cv::countNonZero(edges_)) / total;
  }

  f[kBlockiness] = blockiness(gray_);

  for (double& v : f) v = finite_or_zero(v);
  return f;
}

}  // namespace mediasentry

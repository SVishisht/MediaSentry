// Per-frame feature vector, schema "features/v2" (v1 = the first ten features).
//
// This is the single feature implementation in the project: the video pipeline and the
// training-set extraction (`mediasentry extract-features`) both call FeatureExtractor, and the
// Python side never recomputes features. Feature definitions are documented in
// docs/ARCHITECTURE.md; changing order or meaning requires bumping kFeatureSchemaVersion.
#pragma once

#include <array>

#include <opencv2/core.hpp>

namespace mediasentry {

inline constexpr int kFeatureCount = 13;

enum FeatureIndex : int {
  kLaplacianVar = 0,   // variance of the 4-neighbour Laplacian of luma (interior pixels)
  kTenengradMean = 1,  // mean squared 3x3 Sobel gradient magnitude of luma (interior pixels)
  kLumaMean = 2,       // mean luma / 255
  kLumaStd = 3,        // population standard deviation of luma / 255
  kDarkFraction = 4,   // fraction of pixels with luma <= kDarkLumaThreshold
  kBrightFraction = 5, // fraction of pixels with luma >= kBrightLumaThreshold
  kBlackFraction = 6,  // fraction of pixels with luma <= kBlackLumaThreshold
  kClippedFraction = 7,// fraction of pixels with luma exactly 0 or 255
  kEdgeDensity = 8,    // fraction of Canny edge pixels
  kEntropy = 9,        // Shannon entropy of the 256-bin luma histogram, bits
  // ---- added in features/v2 ----
  kFineDetailRatio = 10,  // L_full / (L_full + L_half), L = Laplacian variance (0 if flat)
  kBlockiness = 11,       // (D_boundary + 1) / (D_inside + 1) on the 8-pixel grid
  kNoiseSigma = 12,       // Immerkaer noise estimate / 255
};

extern const std::array<const char*, kFeatureCount> kFeatureNames;

// Thresholds are part of the features/v2 definition, not runtime configuration.
inline constexpr int kDarkLumaThreshold = 48;
inline constexpr int kBrightLumaThreshold = 208;
inline constexpr int kBlackLumaThreshold = 16;
inline constexpr double kCannyLowThreshold = 50.0;
inline constexpr double kCannyHighThreshold = 150.0;
inline constexpr int kBlockGrid = 8;  // block size assumed by the blockiness feature

using FeatureVector = std::array<double, kFeatureCount>;

// Stateful only in that it keeps scratch buffers alive between calls so steady-state
// extraction does not allocate. Use one instance per thread.
class FeatureExtractor {
 public:
  // `image` must be CV_8UC3 (BGR, converted with BT.601 weights) or CV_8UC1 (already luma; used
  // without copying). An empty image yields all zeros.
  // Every returned value is finite. Throws Error(Internal) for other pixel types.
  FeatureVector extract(const cv::Mat& image);
  // Luma plane of the last extract() call (cv::cvtColor BGR->GRAY, or the CV_8UC1 input).
  const cv::Mat& gray() const { return gray_; }

 private:
  cv::Mat gray_, lap_, gx_, gy_, edges_, half_, half_lap_;
};

// Deterministic safety signal, independent of the classifier.
inline bool heuristic_black(const FeatureVector& f, double black_fraction_threshold) {
  return f[kBlackFraction] >= black_fraction_threshold;
}

}  // namespace mediasentry

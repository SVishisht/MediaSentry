// Frame-level value types shared by the decoder, the pipeline and the analysis stages.
#pragma once

#include <cstdint>

#include <opencv2/core.hpp>

namespace mediasentry {

struct Rational {
  int num = 0;
  int den = 1;
  double value() const { return den != 0 ? static_cast<double>(num) / den : 0.0; }
};

// Size of the analysis-resolution image for a (display-oriented) source of width x height:
// the longer side becomes `long_side`, the shorter side keeps the aspect ratio (rounded,
// at least 2 px). Applied to every input, including sources smaller than `long_side`.
cv::Size analysis_size(int width, int height, int long_side);

// A sampled frame converted to BGR at analysis resolution.
struct SampledFrame {
  std::int64_t frame_index = 0;   // index among all decoded frames
  std::int64_t sample_index = 0;  // index among sampled frames
  double timestamp = 0.0;         // seconds (best_effort_timestamp * stream time_base)
  bool timestamp_estimated = false;
  cv::Mat bgr;
};

}  // namespace mediasentry

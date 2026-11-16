// Still-image loading and analysis-resolution scaling for the `extract-features` path.
#pragma once

#include <memory>
#include <string>

#include <opencv2/core.hpp>

namespace mediasentry {

// Loads an image as 8-bit BGR with cv::imread. Throws Error(Input) if it cannot be read.
cv::Mat load_image_bgr(const std::string& path);

// Scales BGR images to analysis resolution with the same libswscale filter the video path
// uses. An image that already has the analysis size is passed through unchanged.
class ImageScaler {
 public:
  ImageScaler();
  ~ImageScaler();
  ImageScaler(const ImageScaler&) = delete;
  ImageScaler& operator=(const ImageScaler&) = delete;
  void scale(const cv::Mat& bgr, int analysis_long_side, cv::Mat& dst);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mediasentry

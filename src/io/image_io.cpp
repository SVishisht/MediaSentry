#include "mediasentry/io/image_io.hpp"

#include <opencv2/imgcodecs.hpp>

#include "mediasentry/core/error.hpp"
#include "mediasentry/core/frame.hpp"
#include "mediasentry/io/ffmpeg_raii.hpp"

namespace mediasentry {

cv::Mat load_image_bgr(const std::string& path) {
  cv::Mat img;
  try {
    img = cv::imread(path, cv::IMREAD_COLOR);
  } catch (const cv::Exception& e) {
    throw Error(ErrorCategory::Input, "cannot read image '" + path + "': " + e.what());
  }
  if (img.empty() || img.type() != CV_8UC3)
    throw Error(ErrorCategory::Input, "cannot read image '" + path + "'");
  return img;
}

struct ImageScaler::Impl {
  ff::SwsPtr sws;
  int src_w = 0, src_h = 0, dst_w = 0, dst_h = 0;
};

ImageScaler::ImageScaler() : impl_(std::make_unique<Impl>()) {}
ImageScaler::~ImageScaler() = default;

void ImageScaler::scale(const cv::Mat& bgr, int analysis_long_side, cv::Mat& dst) {
  if (bgr.empty() || bgr.type() != CV_8UC3)
    throw Error(ErrorCategory::Internal, "ImageScaler expects a non-empty CV_8UC3 image");
  const cv::Size out = analysis_size(bgr.cols, bgr.rows, analysis_long_side);
  if (out == bgr.size()) {
    bgr.copyTo(dst);
    return;
  }
  Impl& s = *impl_;
  if (!s.sws || s.src_w != bgr.cols || s.src_h != bgr.rows || s.dst_w != out.width ||
      s.dst_h != out.height) {
    s.sws.reset(sws_getContext(bgr.cols, bgr.rows, AV_PIX_FMT_BGR24, out.width, out.height,
                               AV_PIX_FMT_BGR24, SWS_BILINEAR | SWS_ACCURATE_RND, nullptr,
                               nullptr, nullptr));
    if (!s.sws) throw Error(ErrorCategory::Internal, "cannot create image scaler");
    s.src_w = bgr.cols;
    s.src_h = bgr.rows;
    s.dst_w = out.width;
    s.dst_h = out.height;
  }
  dst.create(out.height, out.width, CV_8UC3);
  const std::uint8_t* src_data[4] = {bgr.data, nullptr, nullptr, nullptr};
  const int src_linesize[4] = {static_cast<int>(bgr.step), 0, 0, 0};
  std::uint8_t* dst_data[4] = {dst.data, nullptr, nullptr, nullptr};
  int dst_linesize[4] = {static_cast<int>(dst.step), 0, 0, 0};
  sws_scale(s.sws.get(), src_data, src_linesize, 0, bgr.rows, dst_data, dst_linesize);
}

}  // namespace mediasentry

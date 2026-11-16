// Video encoder built directly on libavcodec / libavformat. Used to generate synthetic test
// clips (`mediasentry synth`) and for the codec round trip in `extract-features`.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "mediasentry/core/frame.hpp"

namespace mediasentry {

struct EncoderOptions {
  std::string path;              // container is chosen from the file extension
  std::string codec = "auto";    // "auto" = libx264, else mpeg4, else mjpeg; or an encoder name
  int width = 0;                 // must be even (4:2:0 chroma)
  int height = 0;
  int fps = 30;
  int ticks_per_frame = 1;       // time base = 1 / (fps * ticks_per_frame); > 1 allows VFR
  int quality = -1;              // CRF (libx264/libx265/libvpx-vp9) or qscale (mpeg4/mjpeg);
                                 // -1 = documented per-codec default
  int gop = 30;                  // keyframe interval in frames
  std::string pixel_format;      // "" = codec default (yuv420p; yuvj420p for mjpeg)
  int rotation_degrees = 0;      // written as display-matrix metadata only (0/90/180/270)
};

class VideoEncoder {
 public:
  // Throws Error(Usage) for invalid options (odd size, unknown or unavailable codec) and
  // Error(Output) when the file cannot be created.
  explicit VideoEncoder(const EncoderOptions& options);
  ~VideoEncoder();
  VideoEncoder(const VideoEncoder&) = delete;
  VideoEncoder& operator=(const VideoEncoder&) = delete;

  // Encodes one BGR frame (CV_8UC3, exactly width x height). `pts` is in time-base ticks and
  // must increase strictly.
  void write(const cv::Mat& bgr, std::int64_t pts);
  // Flushes the encoder and finalizes the container. Must be called for a valid file.
  void finish();

  const std::string& codec_name() const;    // resolved encoder name, e.g. "libx264"
  const std::string& pixel_format() const;  // e.g. "yuv420p"
  int quality() const;                      // effective quality value
  std::string rate_control() const;         // human-readable rate-control description
  Rational time_base() const;
  std::int64_t frames_written() const;

  // True when the linked FFmpeg build has an encoder with this name.
  static bool available(const std::string& codec);
  // Encoder chosen for "auto".
  static std::string resolve_auto();
  // Default quality for an encoder name (see docs/ARCHITECTURE.md).
  static int default_quality(const std::string& codec);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mediasentry

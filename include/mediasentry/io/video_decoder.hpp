// Incremental video decoder built directly on libavformat / libavcodec / libswscale.
//
// Every frame of the stream is decoded (inter-frame prediction needs all of them); only the
// frames the caller chooses are converted. Conversion and scaling to analysis resolution
// happen in a single sws_scale call.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "mediasentry/core/frame.hpp"

struct AVFrame;

namespace mediasentry {

struct MediaInfo {
  std::string container_format;  // demuxer short name, e.g. "mov,mp4,m4a,3gp,3g2,mj2"
  std::string codec_name;        // e.g. "h264"
  std::string codec_long_name;
  std::string profile;           // empty when unknown
  std::string pixel_format;      // e.g. "yuv420p"
  std::string color_range;       // "tv", "pc" or "unknown"
  std::string color_space;       // e.g. "bt709" or "unknown"
  int bit_depth = 8;
  int width = 0;                 // coded picture size
  int height = 0;
  int display_width = 0;         // after applying rotation metadata
  int display_height = 0;
  int rotation_degrees = 0;      // clockwise rotation needed for display: 0, 90, 180, 270
  Rational time_base;            // stream time base
  Rational avg_frame_rate;       // 0/1 when unknown
  Rational real_frame_rate;      // r_frame_rate; 0/1 when unknown
  std::optional<double> duration_seconds;
  std::optional<double> start_time_seconds;
  std::optional<std::int64_t> bit_rate;            // bits per second
  std::optional<std::int64_t> header_frame_count;  // nb_frames from the container, if present
  int stream_index = -1;
  int stream_count = 0;
  std::int64_t file_size_bytes = 0;
};

struct DecoderOptions {
  int decoder_threads = 1;  // libavcodec frame/slice threads
  // "none" or a libavutil hardware device type name ("videotoolbox"). If the device cannot be
  // created, or the decoder does not support it for this stream, decoding silently falls back
  // to software and hwaccel_status() / warnings() say why.
  std::string hwaccel = "none";
};

class FrameConverter;
struct ConverterCore;

// A reference to a decoded frame (FFmpeg reference counting, no pixel copy). The decoder can
// keep decoding while the frame is converted on another thread. Move-only.
class DecodedFrame {
 public:
  DecodedFrame() noexcept = default;
  ~DecodedFrame();
  DecodedFrame(DecodedFrame&& other) noexcept;
  DecodedFrame& operator=(DecodedFrame&& other) noexcept;
  DecodedFrame(const DecodedFrame&) = delete;
  DecodedFrame& operator=(const DecodedFrame&) = delete;

  bool empty() const noexcept { return frame_ == nullptr; }
  void reset() noexcept;  // drops the reference

 private:
  friend class VideoDecoder;
  friend class FrameConverter;
  AVFrame* frame_ = nullptr;
};

class VideoDecoder {
 public:
  // Opens `path` and selects the best video stream.
  // Throws Error(Input) for: missing path, directory, empty file, unrecognized or truncated
  // container, no video stream, unsupported codec, invalid dimensions.
  explicit VideoDecoder(const std::string& path, const DecoderOptions& options = {});
  ~VideoDecoder();
  VideoDecoder(const VideoDecoder&) = delete;
  VideoDecoder& operator=(const VideoDecoder&) = delete;

  const MediaInfo& info() const;

  // Decodes the next frame. Returns false at end of stream. Corrupt packets are skipped and
  // counted; decoding stops early (returns false) after too many consecutive failures.
  bool read_frame();

  // Properties of the frame produced by the last successful read_frame().
  std::int64_t frame_index() const;  // 0-based
  // best_effort_timestamp * time_base. When the stream carries no timestamp for the frame
  // the value is frame_index / frame_rate and timestamp_estimated() is true.
  double timestamp_seconds() const;
  bool timestamp_estimated() const;

  std::int64_t decoded_frames() const;
  std::int64_t decode_errors() const;       // packets or frames the decoder rejected
  std::int64_t estimated_timestamps() const;

  // Analysis-resolution size of converted frames (display orientation).
  cv::Size converted_size(int analysis_long_side) const;

  // Converts the current frame to BGR at analysis resolution into `dst` (reallocated only if
  // its size or type differs). `fused` = one sws_scale call for colour conversion + scaling;
  // otherwise convert at native size and cv::resize (kept only as a benchmark baseline).
  // Rotation metadata (90/180/270) is applied.
  // `luma` = true writes 8-bit luma (CV_8UC1) instead: the Y plane, scaled and converted to full
  // range by the same sws_scale call (the "luma fast path"). For RGB sources sws_scale derives
  // luma from RGB.
  void convert_current(cv::Mat& dst, int analysis_long_side, bool fused = true, bool luma = false);

  // A new reference to the current frame, for conversion elsewhere with a FrameConverter.
  DecodedFrame ref_current() const;

  // "software", or the hardware device type that decoded at least one frame.
  std::string hwaccel_status() const;
  // Frames that came out of the hardware decoder (0 for software decoding).
  std::int64_t hardware_frames() const;

  // Non-fatal issues met so far (missing timestamps, skipped packets, ...).
  std::vector<std::string> warnings() const;

 private:
  friend class FrameConverter;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Converts DecodedFrames exactly as VideoDecoder::convert_current converts the current frame
// (same scaling, colour handling and rotation), with its own SwsContext cache. One instance per
// thread; it copies only the stream parameters from the decoder, so the decoder may keep
// decoding meanwhile. Not copyable; movable.
class FrameConverter {
 public:
  explicit FrameConverter(const VideoDecoder& source);
  ~FrameConverter();
  FrameConverter(FrameConverter&&) noexcept;
  FrameConverter& operator=(FrameConverter&&) noexcept;
  FrameConverter(const FrameConverter&) = delete;
  FrameConverter& operator=(const FrameConverter&) = delete;

  void convert(const DecodedFrame& frame, cv::Mat& dst, int analysis_long_side, bool fused = true,
               bool luma = false);

 private:
  std::unique_ptr<ConverterCore> core_;
};

}  // namespace mediasentry

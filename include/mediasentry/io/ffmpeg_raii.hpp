// Owning RAII types for the FFmpeg C objects used by MediaSentry. No code in this project
// calls an FFmpeg free/close function outside these deleters.
#pragma once

#include <memory>
#include <string>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/display.h>
#include <libavutil/hwcontext.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

namespace mediasentry::ff {

struct InputFormatDeleter {
  void operator()(AVFormatContext* ctx) const noexcept {
    if (ctx) avformat_close_input(&ctx);
  }
};
struct OutputFormatDeleter {
  void operator()(AVFormatContext* ctx) const noexcept {
    if (!ctx) return;
    if (ctx->pb && ctx->oformat && !(ctx->oformat->flags & AVFMT_NOFILE)) avio_closep(&ctx->pb);
    avformat_free_context(ctx);
  }
};
struct CodecContextDeleter {
  void operator()(AVCodecContext* ctx) const noexcept {
    if (ctx) avcodec_free_context(&ctx);
  }
};
struct FrameDeleter {
  void operator()(AVFrame* f) const noexcept {
    if (f) av_frame_free(&f);
  }
};
struct PacketDeleter {
  void operator()(AVPacket* p) const noexcept {
    if (p) av_packet_free(&p);
  }
};
struct SwsDeleter {
  void operator()(SwsContext* s) const noexcept {
    if (s) sws_freeContext(s);
  }
};

struct BufferRefDeleter {
  void operator()(AVBufferRef* b) const noexcept { av_buffer_unref(&b); }
};

using BufferRefPtr = std::unique_ptr<AVBufferRef, BufferRefDeleter>;
using InputFormatPtr = std::unique_ptr<AVFormatContext, InputFormatDeleter>;
using OutputFormatPtr = std::unique_ptr<AVFormatContext, OutputFormatDeleter>;
using CodecContextPtr = std::unique_ptr<AVCodecContext, CodecContextDeleter>;
using FramePtr = std::unique_ptr<AVFrame, FrameDeleter>;
using PacketPtr = std::unique_ptr<AVPacket, PacketDeleter>;
using SwsPtr = std::unique_ptr<SwsContext, SwsDeleter>;

// Human-readable text for an AVERROR code.
std::string error_string(int errnum);

// Sets the libav log level once per process (errors only by default) so that corrupt input
// does not flood stderr. `level` is an AV_LOG_* constant.
void set_log_level(int level);
// Called by the decoder and the encoder: lowers the libav log level to fatal-only, once.
void init_logging();

// YUV<->RGB matrix selection shared by the decoder and the encoder.
// Returns an SWS_CS_* constant. Untagged streams follow the common convention: BT.709 for
// height >= 720, BT.601 otherwise; MJPEG is always BT.601 (JFIF).
int sws_colorspace_for(AVColorSpace tagged, AVCodecID codec, int height);

// Maps deprecated full-range "J" pixel formats to their regular equivalents and reports
// whether the format implied full range.
AVPixelFormat normalize_pixel_format(AVPixelFormat fmt, bool* implied_full_range);

}  // namespace mediasentry::ff

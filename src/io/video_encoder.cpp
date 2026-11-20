#include "mediasentry/io/video_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>

#include "mediasentry/core/error.hpp"
#include "mediasentry/io/ffmpeg_raii.hpp"

namespace mediasentry {

namespace {

[[noreturn]] void usage_error(const std::string& msg) { throw Error(ErrorCategory::Usage, msg); }
[[noreturn]] void output_error(const std::string& msg) { throw Error(ErrorCategory::Output, msg); }

bool is_x264(const std::string& c) { return c == "libx264"; }
bool is_x265(const std::string& c) { return c == "libx265"; }
bool is_vpx(const std::string& c) { return c == "libvpx-vp9" || c == "libvpx"; }
bool is_qscale(const std::string& c) { return c == "mpeg4" || c == "mjpeg" || c == "libxvid"; }

}  // namespace

struct VideoEncoder::Impl {
  EncoderOptions opts;
  ff::OutputFormatPtr fmt;
  ff::CodecContextPtr codec;
  ff::FramePtr frame;
  ff::PacketPtr packet;
  ff::SwsPtr sws;
  AVStream* stream = nullptr;
  std::string codec_name;
  std::string pixel_format;
  int quality = 0;
  bool header_written = false;
  bool finished = false;
  std::int64_t frames = 0;
  std::int64_t last_pts = -1;

  void drain(bool flush);
};

bool VideoEncoder::available(const std::string& codec) {
  return avcodec_find_encoder_by_name(codec.c_str()) != nullptr;
}

std::string VideoEncoder::resolve_auto() {
  for (const char* name : {"libx264", "mpeg4", "mjpeg"})
    if (available(name)) return name;
  throw Error(ErrorCategory::Internal, "no usable video encoder (libx264, mpeg4, mjpeg) found");
}

int VideoEncoder::default_quality(const std::string& codec) {
  if (is_x264(codec)) return 23;  // CRF
  if (is_x265(codec)) return 28;  // CRF
  if (is_vpx(codec)) return 32;   // CRF (constant quality, b:v 0)
  if (codec == "mjpeg") return 3; // qscale
  return 4;                       // mpeg4 qscale
}

VideoEncoder::VideoEncoder(const EncoderOptions& options) : impl_(std::make_unique<Impl>()) {
  ff::init_logging();
  Impl& s = *impl_;
  s.opts = options;
  const EncoderOptions& o = s.opts;
  if (o.path.empty()) usage_error("encoder: no output path given");
  if (o.width < 16 || o.height < 16 || o.width > 8192 || o.height > 8192)
    usage_error("width and height must be in [16, 8192]");
  if (o.width % 2 != 0 || o.height % 2 != 0)
    usage_error("width and height must be even for 4:2:0 output, got " + std::to_string(o.width) +
                "x" + std::to_string(o.height));
  if (o.fps < 1 || o.fps > 240) usage_error("fps must be in [1, 240]");
  if (o.ticks_per_frame < 1 || o.ticks_per_frame > 1000) usage_error("invalid ticks_per_frame");
  if (o.gop < 1) usage_error("gop must be >= 1");
  if (o.rotation_degrees % 90 != 0 || o.rotation_degrees < 0 || o.rotation_degrees >= 360)
    usage_error("rotation must be 0, 90, 180 or 270");

  s.codec_name = o.codec == "auto" ? resolve_auto() : o.codec;
  const AVCodec* enc = avcodec_find_encoder_by_name(s.codec_name.c_str());
  if (!enc || enc->type != AVMEDIA_TYPE_VIDEO)
    usage_error("video encoder '" + s.codec_name + "' is not available in this FFmpeg build");
  s.quality = o.quality >= 0 ? o.quality : default_quality(s.codec_name);
  if (is_qscale(s.codec_name) && (s.quality < 1 || s.quality > 31))
    usage_error("quality (qscale) for " + s.codec_name + " must be in [1, 31]");
  if (!is_qscale(s.codec_name) && s.quality > 63) usage_error("quality (CRF) must be in [0, 63]");

  AVPixelFormat pix = s.codec_name == "mjpeg" ? AV_PIX_FMT_YUVJ420P : AV_PIX_FMT_YUV420P;
  if (!o.pixel_format.empty()) {
    pix = av_get_pix_fmt(o.pixel_format.c_str());
    if (pix == AV_PIX_FMT_NONE) usage_error("unknown pixel format '" + o.pixel_format + "'");
  }
  // Pixel formats the encoder accepts. AVCodec::pix_fmts was deprecated in FFmpeg 7.1
  // (libavcodec 61.13.100) in favour of avcodec_get_supported_config() and later removed.
  const AVPixelFormat* supported = nullptr;
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(61, 13, 100)
  {
    const void* configs = nullptr;
    int count = 0;
    if (avcodec_get_supported_config(nullptr, enc, AV_CODEC_CONFIG_PIX_FORMAT, 0, &configs,
                                     &count) >= 0)
      supported = static_cast<const AVPixelFormat*>(configs);  // nullptr: no restriction known
  }
#else
  supported = enc->pix_fmts;
#endif
  if (supported) {
    bool ok = false;
    for (const AVPixelFormat* p = supported; *p != AV_PIX_FMT_NONE; ++p) ok = ok || *p == pix;
    if (!ok)
      usage_error(std::string("encoder '") + s.codec_name + "' does not support pixel format '" +
                  av_get_pix_fmt_name(pix) + "'");
  }
  s.pixel_format = av_get_pix_fmt_name(pix);

  AVFormatContext* raw = nullptr;
  int ret = avformat_alloc_output_context2(&raw, nullptr, nullptr, o.path.c_str());
  if (ret < 0 || !raw)
    usage_error("cannot choose a container for '" + o.path + "' (use .mp4, .avi, .mkv or .webm)");
  s.fmt.reset(raw);

  s.stream = avformat_new_stream(raw, nullptr);
  s.codec.reset(avcodec_alloc_context3(enc));
  if (!s.stream || !s.codec) throw Error(ErrorCategory::Internal, "out of memory (encoder)");
  AVCodecContext* c = s.codec.get();
  c->width = o.width;
  c->height = o.height;
  c->time_base = AVRational{1, o.fps * o.ticks_per_frame};
  c->framerate = AVRational{o.fps, 1};
  c->gop_size = o.gop;
  c->pix_fmt = pix;
  bool implied_full = false;
  const AVPixelFormat sws_pix = ff::normalize_pixel_format(pix, &implied_full);
  const bool full_range = implied_full;
  c->color_range = full_range ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
  const bool bt709 = s.codec_name != "mjpeg" && o.height >= 720;
  c->colorspace = bt709 ? AVCOL_SPC_BT709 : AVCOL_SPC_SMPTE170M;
  c->color_primaries = bt709 ? AVCOL_PRI_BT709 : AVCOL_PRI_SMPTE170M;
  c->color_trc = bt709 ? AVCOL_TRC_BT709 : AVCOL_TRC_SMPTE170M;
  // Thread counts are fixed (never derived from the host) so the bitstream does not depend
  // on the machine's core count.
  c->thread_count = 1;
  if (raw->oformat->flags & AVFMT_GLOBALHEADER) c->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;

  if (is_x264(s.codec_name)) {
    c->thread_count = 4;
    av_opt_set(c->priv_data, "preset", "veryfast", 0);
    av_opt_set_int(c->priv_data, "crf", s.quality, 0);
    // Macroblock-tree rate control is disabled: with it, libx264 (core 164) on an AVX-512 host
    // produced a different first GOP for identical input depending on process heap state
    // (docs/DECISIONS.md D6). Without it, repeated encodes are bit-identical.
    av_opt_set(c->priv_data, "x264-params", "mbtree=0", 0);
  } else if (is_x265(s.codec_name)) {
    av_opt_set(c->priv_data, "preset", "ultrafast", 0);
    av_opt_set_int(c->priv_data, "crf", s.quality, 0);
    av_opt_set(c->priv_data, "x265-params", "log-level=error:pools=1:frame-threads=1", 0);
  } else if (is_vpx(s.codec_name)) {
    c->bit_rate = 0;
    av_opt_set_int(c->priv_data, "crf", s.quality, 0);
    av_opt_set(c->priv_data, "deadline", "realtime", 0);
    av_opt_set_int(c->priv_data, "cpu-used", 8, 0);
  } else {  // mpeg4 / mjpeg: constant quantizer
    c->flags |= AV_CODEC_FLAG_QSCALE;
    c->global_quality = FF_QP2LAMBDA * s.quality;
    c->max_b_frames = 0;
  }

  ret = avcodec_open2(c, enc, nullptr);
  if (ret < 0)
    usage_error("cannot open encoder '" + s.codec_name + "' (" + ff::error_string(ret) + ")");
  ret = avcodec_parameters_from_context(s.stream->codecpar, c);
  if (ret < 0) throw Error(ErrorCategory::Internal, "cannot copy encoder parameters");
  s.stream->time_base = c->time_base;
  s.stream->avg_frame_rate = c->framerate;
  if (o.ticks_per_frame == 1) s.stream->r_frame_rate = c->framerate;

  if (o.rotation_degrees != 0) {
    std::int32_t* matrix = nullptr;
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(60, 31, 100)
    AVPacketSideData* sd = av_packet_side_data_new(
        &s.stream->codecpar->coded_side_data, &s.stream->codecpar->nb_coded_side_data,
        AV_PKT_DATA_DISPLAYMATRIX, 9 * sizeof(std::int32_t), 0);
    if (sd) matrix = reinterpret_cast<std::int32_t*>(sd->data);
#else
    matrix = reinterpret_cast<std::int32_t*>(
        av_stream_new_side_data(s.stream, AV_PKT_DATA_DISPLAYMATRIX, 9 * sizeof(std::int32_t)));
#endif
    if (!matrix) throw Error(ErrorCategory::Internal, "cannot allocate display matrix");
    // The sign convention of av_display_rotation_set differs between FFmpeg releases
    // (clockwise vs counter-clockwise), so set it and verify with av_display_rotation_get,
    // whose result is always counter-clockwise.
    av_display_rotation_set(matrix, -static_cast<double>(o.rotation_degrees));
    long cw = std::lround(-av_display_rotation_get(matrix));
    cw = ((cw % 360) + 360) % 360;
    if (cw != o.rotation_degrees)
      av_display_rotation_set(matrix, static_cast<double>(o.rotation_degrees));
  }

  s.frame.reset(av_frame_alloc());
  s.packet.reset(av_packet_alloc());
  if (!s.frame || !s.packet) throw Error(ErrorCategory::Internal, "out of memory (frame/packet)");
  s.frame->format = pix;
  s.frame->width = o.width;
  s.frame->height = o.height;
  s.frame->color_range = c->color_range;
  s.frame->colorspace = c->colorspace;
  ret = av_frame_get_buffer(s.frame.get(), 0);
  if (ret < 0) throw Error(ErrorCategory::Internal, "cannot allocate encoder frame");

  s.sws.reset(sws_getContext(o.width, o.height, AV_PIX_FMT_BGR24, o.width, o.height, sws_pix,
                             SWS_BILINEAR | SWS_ACCURATE_RND, nullptr, nullptr, nullptr));
  if (!s.sws) throw Error(ErrorCategory::Internal, "cannot create BGR->YUV converter");
  const int cs = bt709 ? SWS_CS_ITU709 : SWS_CS_ITU601;
  sws_setColorspaceDetails(s.sws.get(), sws_getCoefficients(SWS_CS_DEFAULT), 1,
                           sws_getCoefficients(cs), full_range ? 1 : 0, 0, 1 << 16, 1 << 16);

  if (!(raw->oformat->flags & AVFMT_NOFILE)) {
    ret = avio_open(&raw->pb, o.path.c_str(), AVIO_FLAG_WRITE);
    if (ret < 0)
      output_error("cannot create '" + o.path + "' (" + ff::error_string(ret) + ")");
  }
  ret = avformat_write_header(raw, nullptr);
  if (ret < 0)
    output_error("cannot write container header for '" + o.path + "' (" + ff::error_string(ret) +
                 "); codec '" + s.codec_name + "' may not be allowed in this container");
  s.header_written = true;
}

VideoEncoder::~VideoEncoder() {
  if (impl_ && impl_->header_written && !impl_->finished) {
    try {
      finish();
    } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch)
      // Destructors must not throw; an unfinished file is simply left incomplete, and the
      // caller that skipped finish() has already failed with its own error.
    }
  }
}

void VideoEncoder::Impl::drain(bool flush) {
  for (;;) {
    const int ret = avcodec_receive_packet(codec.get(), packet.get());
    if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) return;
    if (ret < 0) output_error("encoding failed (" + ff::error_string(ret) + ")");
    if (packet->duration == 0) packet->duration = opts.ticks_per_frame;
    av_packet_rescale_ts(packet.get(), codec->time_base, stream->time_base);
    packet->stream_index = stream->index;
    const int wret = av_interleaved_write_frame(fmt.get(), packet.get());
    av_packet_unref(packet.get());
    if (wret < 0) output_error("writing '" + opts.path + "' failed (" + ff::error_string(wret) + ")");
  }
  (void)flush;
}

void VideoEncoder::write(const cv::Mat& bgr, std::int64_t pts) {
  Impl& s = *impl_;
  if (s.finished) throw Error(ErrorCategory::Internal, "encoder already finished");
  if (bgr.type() != CV_8UC3 || bgr.cols != s.opts.width || bgr.rows != s.opts.height)
    throw Error(ErrorCategory::Internal, "encoder frame must be CV_8UC3 of the configured size");
  if (pts <= s.last_pts) throw Error(ErrorCategory::Internal, "encoder pts must increase");
  int ret = av_frame_make_writable(s.frame.get());
  if (ret < 0) throw Error(ErrorCategory::Internal, "encoder frame not writable");
  const std::uint8_t* src_data[4] = {bgr.data, nullptr, nullptr, nullptr};
  const int src_linesize[4] = {static_cast<int>(bgr.step), 0, 0, 0};
  sws_scale(s.sws.get(), src_data, src_linesize, 0, s.opts.height, s.frame->data,
            s.frame->linesize);
  s.frame->pts = pts;
  s.frame->pict_type = AV_PICTURE_TYPE_NONE;
  if (s.codec->flags & AV_CODEC_FLAG_QSCALE) s.frame->quality = s.codec->global_quality;
  ret = avcodec_send_frame(s.codec.get(), s.frame.get());
  if (ret < 0) output_error("encoding failed (" + ff::error_string(ret) + ")");
  s.last_pts = pts;
  ++s.frames;
  s.drain(false);
}

void VideoEncoder::finish() {
  Impl& s = *impl_;
  if (s.finished) return;
  s.finished = true;
  int ret = avcodec_send_frame(s.codec.get(), nullptr);
  if (ret < 0 && ret != AVERROR_EOF) output_error("flush failed (" + ff::error_string(ret) + ")");
  s.drain(true);
  ret = av_write_trailer(s.fmt.get());
  if (ret < 0) output_error("cannot finalize '" + s.opts.path + "' (" + ff::error_string(ret) + ")");
  if (s.fmt->pb && !(s.fmt->oformat->flags & AVFMT_NOFILE)) {
    ret = avio_closep(&s.fmt->pb);
    if (ret < 0) output_error("cannot close '" + s.opts.path + "' (" + ff::error_string(ret) + ")");
  }
}

const std::string& VideoEncoder::codec_name() const { return impl_->codec_name; }
const std::string& VideoEncoder::pixel_format() const { return impl_->pixel_format; }
int VideoEncoder::quality() const { return impl_->quality; }
std::int64_t VideoEncoder::frames_written() const { return impl_->frames; }

std::string VideoEncoder::rate_control() const {
  const std::string& c = impl_->codec_name;
  const std::string q = std::to_string(impl_->quality);
  const std::string gop = ", gop=" + std::to_string(impl_->opts.gop);
  if (is_x264(c)) return "crf=" + q + ", preset=veryfast, mbtree=0, threads=4" + gop;
  if (is_x265(c)) return "crf=" + q + ", preset=ultrafast" + gop;
  if (is_vpx(c)) return "crf=" + q + ", b:v=0, deadline=realtime, cpu-used=8" + gop;
  return "qscale=" + q + " (constant quantizer), no B-frames" + gop;
}

Rational VideoEncoder::time_base() const {
  return Rational{1, impl_->opts.fps * impl_->opts.ticks_per_frame};
}

}  // namespace mediasentry

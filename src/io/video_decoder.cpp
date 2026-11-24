#include "mediasentry/io/video_decoder.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <mutex>
#include <system_error>

#include <opencv2/imgproc.hpp>

#include "mediasentry/core/error.hpp"
#include "mediasentry/io/ffmpeg_raii.hpp"

namespace mediasentry {

namespace ff {

std::string error_string(int errnum) {
  char buf[AV_ERROR_MAX_STRING_SIZE] = {0};
  av_strerror(errnum, buf, sizeof(buf));
  return std::string(buf);
}

void set_log_level(int level) { av_log_set_level(level); }

void init_logging() {
  static std::once_flag flag;
  std::call_once(flag, [] { av_log_set_level(AV_LOG_FATAL); });
}

int sws_colorspace_for(AVColorSpace tagged, AVCodecID codec, int height) {
  switch (tagged) {
    case AVCOL_SPC_BT709: return SWS_CS_ITU709;
    case AVCOL_SPC_BT470BG:
    case AVCOL_SPC_SMPTE170M: return SWS_CS_ITU601;
    case AVCOL_SPC_SMPTE240M: return SWS_CS_SMPTE240M;
    case AVCOL_SPC_FCC: return SWS_CS_FCC;
    case AVCOL_SPC_BT2020_NCL:
    case AVCOL_SPC_BT2020_CL: return SWS_CS_BT2020;
    default: break;
  }
  if (codec == AV_CODEC_ID_MJPEG) return SWS_CS_ITU601;
  return height >= 720 ? SWS_CS_ITU709 : SWS_CS_ITU601;
}

AVPixelFormat normalize_pixel_format(AVPixelFormat fmt, bool* implied_full_range) {
  bool full = true;
  AVPixelFormat out = fmt;
  switch (fmt) {
    case AV_PIX_FMT_YUVJ420P: out = AV_PIX_FMT_YUV420P; break;
    case AV_PIX_FMT_YUVJ422P: out = AV_PIX_FMT_YUV422P; break;
    case AV_PIX_FMT_YUVJ444P: out = AV_PIX_FMT_YUV444P; break;
    case AV_PIX_FMT_YUVJ440P: out = AV_PIX_FMT_YUV440P; break;
    case AV_PIX_FMT_YUVJ411P: out = AV_PIX_FMT_YUV411P; break;
    default: full = false; break;
  }
  if (implied_full_range) *implied_full_range = full;
  return out;
}

}  // namespace ff

cv::Size analysis_size(int width, int height, int long_side) {
  if (width <= 0 || height <= 0 || long_side <= 0) return cv::Size(0, 0);
  int w = 0;
  int h = 0;
  if (width >= height) {
    w = long_side;
    h = static_cast<int>(std::lround(static_cast<double>(height) * long_side / width));
  } else {
    h = long_side;
    w = static_cast<int>(std::lround(static_cast<double>(width) * long_side / height));
  }
  return cv::Size(std::max(w, 2), std::max(h, 2));
}

namespace {

constexpr int kMaxDimension = 16384;
constexpr int kMaxConsecutiveErrors = 512;
constexpr int kSwsFlags = SWS_BILINEAR | SWS_ACCURATE_RND;

[[noreturn]] void input_error(const std::string& msg) { throw Error(ErrorCategory::Input, msg); }

int rotation_from_stream(const AVStream* st) {
  const std::uint8_t* data = nullptr;
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(60, 31, 100)
  const AVPacketSideData* sd = av_packet_side_data_get(
      st->codecpar->coded_side_data, st->codecpar->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
  if (sd && sd->size >= 9 * sizeof(std::int32_t)) data = sd->data;
#else
  size_t size = 0;
  const std::uint8_t* raw = av_stream_get_side_data(st, AV_PKT_DATA_DISPLAYMATRIX, &size);
  if (raw && size >= 9 * sizeof(std::int32_t)) data = raw;
#endif
  if (!data) return 0;
  const double ccw = av_display_rotation_get(reinterpret_cast<const std::int32_t*>(data));
  if (!std::isfinite(ccw)) return 0;
  // Display rotation is the clockwise angle; snap to the nearest multiple of 90 degrees.
  long cw = std::lround(-ccw / 90.0) * 90;
  cw %= 360;
  if (cw < 0) cw += 360;
  return static_cast<int>(cw);
}

}  // namespace

// Conversion state: one cached SwsContext and scratch images. VideoDecoder uses one for its own
// current frame; each FrameConverter has its own. A single instance is used by one thread only.
struct ConverterCore {
  AVCodecID codec_id = AV_CODEC_ID_NONE;
  int rotation = 0;
  int display_w = 0, display_h = 0;
  ff::SwsPtr sws;
  // Parameters the cached SwsContext was built for.
  int sws_src_w = 0, sws_src_h = 0, sws_dst_w = 0, sws_dst_h = 0;
  AVPixelFormat sws_src_fmt = AV_PIX_FMT_NONE;
  AVPixelFormat sws_dst_fmt = AV_PIX_FMT_NONE;
  int sws_src_range = -1, sws_cs = -1;
  cv::Mat native_bgr;  // scratch for the two-step path
  cv::Mat unrotated;   // scratch when rotation metadata must be applied

  void ensure_sws(const AVFrame* f, int dst_w, int dst_h, AVPixelFormat dst_fmt);
  void scale_into(const AVFrame* f, cv::Mat& dst, int dst_w, int dst_h, bool luma);
  void convert(const AVFrame* f, cv::Mat& dst, int analysis_long_side, bool fused, bool luma);
};

struct VideoDecoder::Impl {
  ff::InputFormatPtr fmt;
  ff::CodecContextPtr codec;
  ff::FramePtr frame;
  ff::PacketPtr packet;
  ConverterCore conv;

  MediaInfo info;
  AVStream* stream = nullptr;
  double time_base = 0.0;
  double fallback_fps = 25.0;
  bool draining = false;
  bool finished = false;

  std::int64_t frame_index = -1;
  double timestamp = 0.0;
  bool estimated = false;
  std::int64_t decode_errors = 0;
  std::int64_t read_errors = 0;
  std::int64_t estimated_count = 0;
  std::int64_t corrupt_frames = 0;
  int consecutive_errors = 0;
  bool stopped_on_errors = false;

  // Hardware decoding (DecoderOptions::hwaccel).
  ff::BufferRefPtr hw_device;
  AVPixelFormat hw_pix_fmt = AV_PIX_FMT_NONE;
  std::string hw_name;
  std::string hw_fallback;       // why hardware decoding is not used (empty if it is / not asked)
  std::int64_t hw_frames = 0;
  ff::FramePtr sw_frame;         // destination of av_hwframe_transfer_data

  void setup_hwaccel(const AVCodec* decoder, const std::string& name);
  // get_format callback: the hardware format when the decoder offers it, else the first
  // software format.
  static AVPixelFormat pick_format(AVCodecContext* ctx, const AVPixelFormat* formats);
  bool transfer_hw_frame();
};

AVPixelFormat VideoDecoder::Impl::pick_format(AVCodecContext* ctx, const AVPixelFormat* formats) {
  const auto* impl = static_cast<const Impl*>(ctx->opaque);
  for (const AVPixelFormat* p = formats; *p != AV_PIX_FMT_NONE; ++p)
    if (impl && *p == impl->hw_pix_fmt) return *p;
  for (const AVPixelFormat* p = formats; *p != AV_PIX_FMT_NONE; ++p) {
    const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(*p);
    if (d && !(d->flags & AV_PIX_FMT_FLAG_HWACCEL)) return *p;
  }
  return formats[0];
}

void VideoDecoder::Impl::setup_hwaccel(const AVCodec* decoder, const std::string& name) {
  hw_name = name;
  const AVHWDeviceType type = av_hwdevice_find_type_by_name(name.c_str());
  if (type == AV_HWDEVICE_TYPE_NONE) {
    hw_fallback = "this FFmpeg build does not know the '" + name + "' device type";
    return;
  }
  for (int i = 0;; ++i) {
    const AVCodecHWConfig* cfg = avcodec_get_hw_config(decoder, i);
    if (!cfg) break;
    if ((cfg->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) && cfg->device_type == type) {
      hw_pix_fmt = cfg->pix_fmt;
      break;
    }
  }
  if (hw_pix_fmt == AV_PIX_FMT_NONE) {
    hw_fallback = std::string("decoder '") + decoder->name + "' has no " + name + " support";
    return;
  }
  AVBufferRef* device = nullptr;
  const int ret = av_hwdevice_ctx_create(&device, type, nullptr, nullptr, 0);
  if (ret < 0) {
    hw_fallback = "cannot create the " + name + " device (" + ff::error_string(ret) + ")";
    hw_pix_fmt = AV_PIX_FMT_NONE;
    return;
  }
  hw_device.reset(device);
  codec->hw_device_ctx = av_buffer_ref(device);
  codec->opaque = this;
  codec->get_format = pick_format;
  sw_frame.reset(av_frame_alloc());
  if (!sw_frame) throw Error(ErrorCategory::Internal, "out of memory (frame)");
}

// Replaces a hardware frame in `frame` by its system-memory copy. Returns false on failure.
bool VideoDecoder::Impl::transfer_hw_frame() {
  AVFrame* f = frame.get();
  if (hw_pix_fmt == AV_PIX_FMT_NONE || f->format != hw_pix_fmt) return true;  // software frame
  av_frame_unref(sw_frame.get());
  if (av_hwframe_transfer_data(sw_frame.get(), f, 0) < 0) return false;
  if (av_frame_copy_props(sw_frame.get(), f) < 0) return false;
  av_frame_unref(f);
  av_frame_move_ref(f, sw_frame.get());
  ++hw_frames;
  return true;
}

void ConverterCore::ensure_sws(const AVFrame* f, int dst_w, int dst_h, AVPixelFormat dst_fmt) {
  bool implied_full = false;
  const AVPixelFormat src_fmt =
      ff::normalize_pixel_format(static_cast<AVPixelFormat>(f->format), &implied_full);
  const int src_range = (implied_full || f->color_range == AVCOL_RANGE_JPEG) ? 1 : 0;
  const int cs = ff::sws_colorspace_for(f->colorspace, codec_id, f->height);
  if (sws && sws_src_w == f->width && sws_src_h == f->height && sws_src_fmt == src_fmt &&
      sws_dst_w == dst_w && sws_dst_h == dst_h && sws_src_range == src_range && sws_cs == cs &&
      sws_dst_fmt == dst_fmt) {
    return;
  }
  sws.reset(sws_getContext(f->width, f->height, src_fmt, dst_w, dst_h, dst_fmt,
                           kSwsFlags, nullptr, nullptr, nullptr));
  if (!sws) {
    const char* name = av_get_pix_fmt_name(src_fmt);
    input_error(std::string("cannot convert pixel format '") + (name ? name : "unknown") +
                "' to BGR");
  }
  // Source: stream matrix and range. Destination: full-range BGR or full-range luma.
  sws_setColorspaceDetails(sws.get(), sws_getCoefficients(cs), src_range,
                           sws_getCoefficients(SWS_CS_DEFAULT), 1, 0, 1 << 16, 1 << 16);
  sws_src_w = f->width;
  sws_src_h = f->height;
  sws_src_fmt = src_fmt;
  sws_dst_w = dst_w;
  sws_dst_h = dst_h;
  sws_src_range = src_range;
  sws_cs = cs;
  sws_dst_fmt = dst_fmt;
}

void ConverterCore::scale_into(const AVFrame* f, cv::Mat& dst, int dst_w, int dst_h, bool luma) {
  ensure_sws(f, dst_w, dst_h, luma ? AV_PIX_FMT_GRAY8 : AV_PIX_FMT_BGR24);
  dst.create(dst_h, dst_w, luma ? CV_8UC1 : CV_8UC3);  // no-op when the shape already matches
  std::uint8_t* dst_data[4] = {dst.data, nullptr, nullptr, nullptr};
  int dst_linesize[4] = {static_cast<int>(dst.step), 0, 0, 0};
  const int rows = sws_scale(sws.get(), f->data, f->linesize, 0, f->height, dst_data, dst_linesize);
  if (rows != dst_h) input_error("pixel format conversion failed");
}

void ConverterCore::convert(const AVFrame* f, cv::Mat& dst, int analysis_long_side, bool fused,
                            bool luma) {
  const cv::Size out = analysis_size(display_w, display_h, analysis_long_side);
  const bool swap = rotation == 90 || rotation == 270;
  // Size of the picture before rotation is applied.
  const int pre_w = swap ? out.height : out.width;
  const int pre_h = swap ? out.width : out.height;
  cv::Mat& target = rotation == 0 ? dst : unrotated;
  if (fused) {
    scale_into(f, target, pre_w, pre_h, luma);
  } else {
    scale_into(f, native_bgr, f->width, f->height, luma);
    target.create(pre_h, pre_w, luma ? CV_8UC1 : CV_8UC3);
    cv::resize(native_bgr, target, cv::Size(pre_w, pre_h), 0, 0, cv::INTER_AREA);
  }
  if (rotation == 90) cv::rotate(unrotated, dst, cv::ROTATE_90_CLOCKWISE);
  else if (rotation == 180) cv::rotate(unrotated, dst, cv::ROTATE_180);
  else if (rotation == 270) cv::rotate(unrotated, dst, cv::ROTATE_90_COUNTERCLOCKWISE);
}

VideoDecoder::VideoDecoder(const std::string& path, const DecoderOptions& options)
    : impl_(std::make_unique<Impl>()) {
  ff::init_logging();
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path p(path);
  if (path.empty()) input_error("no input path given");
  if (!fs::exists(p, ec) || ec) input_error("file not found: '" + path + "'");
  if (fs::is_directory(p, ec)) input_error("'" + path + "' is a directory, expected a video file");
  if (!fs::is_regular_file(p, ec)) input_error("'" + path + "' is not a regular file");
  const auto size = fs::file_size(p, ec);
  if (ec) input_error("cannot read '" + path + "': " + ec.message());
  if (size == 0) input_error("'" + path + "' is empty (0 bytes)");

  AVFormatContext* raw = nullptr;
  int ret = avformat_open_input(&raw, path.c_str(), nullptr, nullptr);
  if (ret < 0) {
    input_error("cannot open '" + path + "' as a media file (" + ff::error_string(ret) +
                "); the file may be truncated, corrupt, or not a video");
  }
  impl_->fmt.reset(raw);
  ret = avformat_find_stream_info(raw, nullptr);
  if (ret < 0) {
    input_error("cannot read stream information from '" + path + "' (" + ff::error_string(ret) +
                ")");
  }

  const AVCodec* decoder = nullptr;
  const int stream_index = av_find_best_stream(raw, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  if (stream_index < 0) {
    int audio = 0;
    for (unsigned i = 0; i < raw->nb_streams; ++i)
      if (raw->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) ++audio;
    std::string msg = "no video stream found in '" + path + "'";
    if (audio > 0) msg += " (it has " + std::to_string(audio) + " audio stream(s) only)";
    input_error(msg);
  }
  AVStream* st = raw->streams[stream_index];
  impl_->stream = st;
  const AVCodecParameters* par = st->codecpar;
  decoder = avcodec_find_decoder(par->codec_id);
  if (!decoder) {
    input_error(std::string("unsupported codec '") + avcodec_get_name(par->codec_id) + "' in '" +
                path + "' (no decoder in the linked FFmpeg build)");
  }
  if (par->width <= 0 || par->height <= 0 || par->width > kMaxDimension ||
      par->height > kMaxDimension) {
    input_error("invalid video dimensions " + std::to_string(par->width) + "x" +
                std::to_string(par->height) + " in '" + path + "'");
  }

  impl_->codec.reset(avcodec_alloc_context3(decoder));
  if (!impl_->codec) throw Error(ErrorCategory::Internal, "out of memory (codec context)");
  ret = avcodec_parameters_to_context(impl_->codec.get(), par);
  if (ret < 0) input_error("invalid codec parameters (" + ff::error_string(ret) + ")");
  impl_->codec->pkt_timebase = st->time_base;
  impl_->codec->thread_count = std::max(1, options.decoder_threads);
  impl_->codec->thread_type = FF_THREAD_FRAME | FF_THREAD_SLICE;
  if (!options.hwaccel.empty() && options.hwaccel != "none") impl_->setup_hwaccel(decoder, options.hwaccel);
  ret = avcodec_open2(impl_->codec.get(), decoder, nullptr);
  if (ret < 0) {
    input_error(std::string("cannot open decoder for codec '") + decoder->name + "' (" +
                ff::error_string(ret) + ")");
  }

  impl_->frame.reset(av_frame_alloc());
  impl_->packet.reset(av_packet_alloc());
  if (!impl_->frame || !impl_->packet)
    throw Error(ErrorCategory::Internal, "out of memory (frame/packet)");

  MediaInfo& info = impl_->info;
  info.container_format = raw->iformat && raw->iformat->name ? raw->iformat->name : "unknown";
  info.codec_name = avcodec_get_name(par->codec_id);
  info.codec_long_name = decoder->long_name ? decoder->long_name : "";
  if (const char* prof = avcodec_profile_name(par->codec_id, par->profile)) info.profile = prof;
  const AVPixelFormat pix = impl_->codec->pix_fmt;
  if (const char* pix_name = av_get_pix_fmt_name(pix)) info.pixel_format = pix_name;
  else info.pixel_format = "unknown";
  if (const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(pix)) info.bit_depth = desc->comp[0].depth;
  bool implied_full = false;
  ff::normalize_pixel_format(pix, &implied_full);
  const AVColorRange range = implied_full ? AVCOL_RANGE_JPEG : impl_->codec->color_range;
  const char* range_name = range == AVCOL_RANGE_UNSPECIFIED ? nullptr : av_color_range_name(range);
  info.color_range = range_name ? range_name : "unknown";
  const AVColorSpace space = impl_->codec->colorspace;
  const char* space_name = space == AVCOL_SPC_UNSPECIFIED ? nullptr : av_color_space_name(space);
  info.color_space = space_name ? space_name : "unknown";
  info.width = par->width;
  info.height = par->height;
  info.rotation_degrees = rotation_from_stream(st);
  const bool swap = info.rotation_degrees == 90 || info.rotation_degrees == 270;
  info.display_width = swap ? info.height : info.width;
  info.display_height = swap ? info.width : info.height;
  info.time_base = Rational{st->time_base.num, st->time_base.den};
  if (st->avg_frame_rate.num > 0 && st->avg_frame_rate.den > 0)
    info.avg_frame_rate = Rational{st->avg_frame_rate.num, st->avg_frame_rate.den};
  if (st->r_frame_rate.num > 0 && st->r_frame_rate.den > 0)
    info.real_frame_rate = Rational{st->r_frame_rate.num, st->r_frame_rate.den};
  impl_->time_base = av_q2d(st->time_base);
  if (st->duration != AV_NOPTS_VALUE && st->duration > 0)
    info.duration_seconds = static_cast<double>(st->duration) * impl_->time_base;
  else if (raw->duration != AV_NOPTS_VALUE && raw->duration > 0)
    info.duration_seconds = static_cast<double>(raw->duration) / AV_TIME_BASE;
  if (st->start_time != AV_NOPTS_VALUE)
    info.start_time_seconds = static_cast<double>(st->start_time) * impl_->time_base;
  if (par->bit_rate > 0) info.bit_rate = par->bit_rate;
  else if (raw->bit_rate > 0) info.bit_rate = raw->bit_rate;
  if (st->nb_frames > 0) info.header_frame_count = st->nb_frames;
  info.stream_index = stream_index;
  info.stream_count = static_cast<int>(raw->nb_streams);
  info.file_size_bytes = static_cast<std::int64_t>(size);

  if (info.avg_frame_rate.num > 0) impl_->fallback_fps = info.avg_frame_rate.value();
  else if (info.real_frame_rate.num > 0) impl_->fallback_fps = info.real_frame_rate.value();
  if (!(impl_->fallback_fps > 0.0) || !std::isfinite(impl_->fallback_fps))
    impl_->fallback_fps = 25.0;
  impl_->conv.codec_id = par->codec_id;
  impl_->conv.rotation = info.rotation_degrees;
  impl_->conv.display_w = info.display_width;
  impl_->conv.display_h = info.display_height;
}

VideoDecoder::~VideoDecoder() = default;

const MediaInfo& VideoDecoder::info() const { return impl_->info; }

bool VideoDecoder::read_frame() {
  Impl& s = *impl_;
  if (s.finished) return false;
  for (;;) {
    int ret = avcodec_receive_frame(s.codec.get(), s.frame.get());
    if (ret == 0 && !s.transfer_hw_frame()) {
      ++s.decode_errors;
      av_frame_unref(s.frame.get());
      continue;
    }
    if (ret == 0) {
      AVFrame* f = s.frame.get();
      if (f->width <= 0 || f->height <= 0 || !f->data[0] || f->width > kMaxDimension ||
          f->height > kMaxDimension) {
        ++s.decode_errors;
        av_frame_unref(f);
        continue;
      }
      s.consecutive_errors = 0;
      ++s.frame_index;
      if ((f->flags & AV_FRAME_FLAG_CORRUPT) || f->decode_error_flags != 0) ++s.corrupt_frames;
      const std::int64_t ts = f->best_effort_timestamp;
      if (ts == AV_NOPTS_VALUE) {
        s.timestamp = static_cast<double>(s.frame_index) / s.fallback_fps;
        s.estimated = true;
        ++s.estimated_count;
      } else {
        s.timestamp = static_cast<double>(ts) * s.time_base;
        s.estimated = false;
      }
      return true;
    }
    if (ret == AVERROR_EOF) {
      s.finished = true;
      return false;
    }
    if (ret != AVERROR(EAGAIN)) {
      ++s.decode_errors;
      if (++s.consecutive_errors > kMaxConsecutiveErrors) {
        s.stopped_on_errors = true;
        s.finished = true;
        return false;
      }
      if (s.draining) {
        s.finished = true;
        return false;
      }
      continue;
    }
    if (s.draining) {  // EAGAIN while draining: nothing more will come
      s.finished = true;
      return false;
    }
    // The decoder needs more input.
    ret = av_read_frame(s.fmt.get(), s.packet.get());
    if (ret < 0) {
      if (ret != AVERROR_EOF) ++s.read_errors;
      s.draining = true;
      avcodec_send_packet(s.codec.get(), nullptr);
      continue;
    }
    if (s.packet->stream_index == s.info.stream_index) {
      ret = avcodec_send_packet(s.codec.get(), s.packet.get());
      if (ret < 0 && ret != AVERROR(EAGAIN) && ret != AVERROR_EOF) {
        ++s.decode_errors;
        if (++s.consecutive_errors > kMaxConsecutiveErrors) {
          av_packet_unref(s.packet.get());
          s.stopped_on_errors = true;
          s.finished = true;
          return false;
        }
      }
    }
    av_packet_unref(s.packet.get());
  }
}

std::int64_t VideoDecoder::frame_index() const { return impl_->frame_index; }
double VideoDecoder::timestamp_seconds() const { return impl_->timestamp; }
bool VideoDecoder::timestamp_estimated() const { return impl_->estimated; }
std::int64_t VideoDecoder::decoded_frames() const { return impl_->frame_index + 1; }
std::int64_t VideoDecoder::decode_errors() const { return impl_->decode_errors; }
std::int64_t VideoDecoder::estimated_timestamps() const { return impl_->estimated_count; }

cv::Size VideoDecoder::converted_size(int analysis_long_side) const {
  return analysis_size(impl_->info.display_width, impl_->info.display_height, analysis_long_side);
}

void VideoDecoder::convert_current(cv::Mat& dst, int analysis_long_side, bool fused, bool luma) {
  Impl& s = *impl_;
  const AVFrame* f = s.frame.get();
  if (s.frame_index < 0 || !f->data[0])
    throw Error(ErrorCategory::Internal, "convert_current called without a decoded frame");
  s.conv.convert(f, dst, analysis_long_side, fused, luma);
}

DecodedFrame VideoDecoder::ref_current() const {
  const Impl& s = *impl_;
  const AVFrame* f = s.frame.get();
  if (s.frame_index < 0 || !f->data[0])
    throw Error(ErrorCategory::Internal, "ref_current called without a decoded frame");
  DecodedFrame out;
  out.frame_ = av_frame_alloc();
  if (out.frame_ == nullptr || av_frame_ref(out.frame_, f) < 0)
    throw Error(ErrorCategory::Internal, "cannot reference a decoded frame (out of memory)");
  return out;
}

DecodedFrame::~DecodedFrame() { reset(); }

DecodedFrame::DecodedFrame(DecodedFrame&& other) noexcept : frame_(other.frame_) {
  other.frame_ = nullptr;
}

DecodedFrame& DecodedFrame::operator=(DecodedFrame&& other) noexcept {
  if (this != &other) {
    reset();
    frame_ = other.frame_;
    other.frame_ = nullptr;
  }
  return *this;
}

void DecodedFrame::reset() noexcept {
  if (frame_ != nullptr) av_frame_free(&frame_);
}

FrameConverter::FrameConverter(const VideoDecoder& source) : core_(std::make_unique<ConverterCore>()) {
  const ConverterCore& from = source.impl_->conv;
  core_->codec_id = from.codec_id;
  core_->rotation = from.rotation;
  core_->display_w = from.display_w;
  core_->display_h = from.display_h;
}

FrameConverter::~FrameConverter() = default;
FrameConverter::FrameConverter(FrameConverter&&) noexcept = default;
FrameConverter& FrameConverter::operator=(FrameConverter&&) noexcept = default;

void FrameConverter::convert(const DecodedFrame& frame, cv::Mat& dst, int analysis_long_side,
                             bool fused, bool luma) {
  if (frame.empty() || !frame.frame_->data[0])
    throw Error(ErrorCategory::Internal, "FrameConverter::convert called with an empty frame");
  core_->convert(frame.frame_, dst, analysis_long_side, fused, luma);
}

std::string VideoDecoder::hwaccel_status() const {
  return impl_->hw_frames > 0 ? impl_->hw_name : std::string("software");
}

std::int64_t VideoDecoder::hardware_frames() const { return impl_->hw_frames; }

std::vector<std::string> VideoDecoder::warnings() const {
  const Impl& s = *impl_;
  std::vector<std::string> out;
  if (!s.hw_name.empty() && s.hw_frames == 0) {
    out.push_back("hwaccel_unavailable: " + s.hw_name + " was requested but not used (" +
                  (s.hw_fallback.empty() ? std::string("the decoder chose a software format")
                                         : s.hw_fallback) +
                  "); software decoding was used");
  }
  if (s.estimated_count > 0) {
    out.push_back("missing_timestamps: " + std::to_string(s.estimated_count) +
                  " frame(s) had no timestamp; frame_index / frame_rate was used instead");
  }
  if (s.decode_errors > 0) {
    out.push_back("decode_errors: " + std::to_string(s.decode_errors) +
                  " packet(s)/frame(s) were rejected by the decoder and skipped");
  }
  if (s.corrupt_frames > 0) {
    out.push_back("corrupt_frames: " + std::to_string(s.corrupt_frames) +
                  " decoded frame(s) were flagged as damaged by the decoder");
  }
  if (s.read_errors > 0) {
    out.push_back("read_error: the container reported an error before a clean end of stream; "
                  "the file may be truncated");
  }
  if (s.stopped_on_errors) {
    out.push_back("decode_aborted: decoding stopped early after too many consecutive errors");
  }
  return out;
}

}  // namespace mediasentry

#include "mediasentry/synth/synth.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>

#include <opencv2/imgproc.hpp>

#include "mediasentry/core/error.hpp"
#include "mediasentry/core/version.hpp"
#include "mediasentry/io/video_encoder.hpp"
#include "mediasentry/report/report.hpp"

namespace mediasentry {

namespace {

[[noreturn]] void usage_error(const std::string& msg) { throw Error(ErrorCategory::Usage, msg); }

constexpr int kBaseWidth = 640;       // detail is authored at analysis scale
constexpr int kVfrTicksPerFrame = 100;
constexpr double kPi = 3.14159265358979323846;

cv::Scalar random_color(cv::RNG& rng, int lo, int hi) {
  return cv::Scalar(rng.uniform(lo, hi), rng.uniform(lo, hi), rng.uniform(lo, hi));
}

// Detailed, mid-exposure background: gradient, shapes, grid lines, text and fine texture.
cv::Mat make_background(int width, int height, std::uint64_t seed) {
  cv::RNG rng(seed * 0x9E3779B97F4A7C15ULL + 17);
  const int bw = std::min(width, kBaseWidth);
  const int bh = std::max(2, static_cast<int>(std::lround(static_cast<double>(height) * bw / width)));
  const double s = static_cast<double>(bw) / kBaseWidth;  // <= 1 for small clips
  cv::Mat img(bh, bw, CV_8UC3);

  const cv::Scalar top = random_color(rng, 90, 170);
  const cv::Scalar bottom = random_color(rng, 90, 170);
  for (int y = 0; y < bh; ++y) {
    const double a = static_cast<double>(y) / std::max(1, bh - 1);
    cv::Vec3b row_color;
    for (int c = 0; c < 3; ++c)
      row_color[c] = cv::saturate_cast<uchar>(top[c] * (1.0 - a) + bottom[c] * a);
    img.row(y).setTo(row_color);
  }

  const int shapes = 70;
  for (int i = 0; i < shapes; ++i) {
    const cv::Scalar fill = random_color(rng, 30, 226);
    const cv::Scalar outline = random_color(rng, 0, 80);
    const int x = rng.uniform(0, bw);
    const int y = rng.uniform(0, bh);
    const int w = std::max(4, static_cast<int>(rng.uniform(14, 90) * s));
    const int h = std::max(4, static_cast<int>(rng.uniform(10, 70) * s));
    if (rng.uniform(0, 3) == 0) {
      cv::circle(img, cv::Point(x, y), w / 2, fill, cv::FILLED, cv::LINE_AA);
      cv::circle(img, cv::Point(x, y), w / 2, outline, 1, cv::LINE_AA);
    } else {
      const cv::Rect r(x - w / 2, y - h / 2, w, h);
      cv::rectangle(img, r, fill, cv::FILLED);
      cv::rectangle(img, r, outline, 1);
    }
  }

  const int step = std::max(8, static_cast<int>(48 * s));
  for (int x = step / 2; x < bw; x += step)
    cv::line(img, cv::Point(x, 0), cv::Point(x, bh - 1), random_color(rng, 20, 235), 1);
  for (int y = step / 2; y < bh; y += step)
    cv::line(img, cv::Point(0, y), cv::Point(bw - 1, y), random_color(rng, 20, 235), 1);

  static const char* const kWords[] = {"MEDIA", "SENTRY", "FRAME", "0123456789", "QUALITY",
                                       "SYNTH", "PIXEL",  "LUMA",  "CODEC",      "TEST"};
  for (int i = 0; i < 16; ++i) {
    const char* word = kWords[rng.uniform(0, 10)];
    const double scale = rng.uniform(0.45, 1.3) * std::max(s, 0.5);
    const cv::Point org(rng.uniform(0, std::max(1, bw - 60)), rng.uniform(12, std::max(13, bh)));
    const cv::Scalar color =
        rng.uniform(0, 2) == 0 ? random_color(rng, 0, 60) : random_color(rng, 200, 256);
    cv::putText(img, word, org, cv::FONT_HERSHEY_SIMPLEX, scale, color, scale > 0.9 ? 2 : 1,
                cv::LINE_AA);
  }

  cv::Mat noise(bh, bw, CV_16SC3);
  rng.fill(noise, cv::RNG::NORMAL, cv::Scalar::all(0.0), cv::Scalar::all(9.0));
  cv::Mat img16;
  img.convertTo(img16, CV_16SC3);
  img16 += noise;
  img16.convertTo(img, CV_8UC3);

  // Normalize exposure to a mid-range mean so clean frames are unambiguously "usable".
  cv::Mat gray;
  cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
  const double mean = cv::mean(gray)[0];
  if (mean > 1.0) img.convertTo(img, CV_8UC3, 120.0 / mean);

  if (bw != width || bh != height) {
    cv::Mat full;
    cv::resize(img, full, cv::Size(width, height), 0, 0, cv::INTER_CUBIC);
    return full;
  }
  return img;
}

struct Timeline {
  std::vector<TruthInterval> intervals;  // frame ranges only; seconds are filled in later
};

std::int64_t irand(cv::RNG& rng, std::int64_t lo, std::int64_t hi) {  // inclusive bounds
  if (hi <= lo) return lo;
  return lo + static_cast<std::int64_t>(rng.uniform(0, static_cast<int>(hi - lo + 1)));
}

Timeline make_timeline(const std::string& scenario, std::int64_t frames, int fps,
                       std::uint64_t seed) {
  Timeline tl;
  cv::RNG rng(seed * 0xD1B54A32D192ED03ULL + 101);
  if (scenario == "frozen") {
    const double duration = static_cast<double>(frames) / fps;
    const int count = std::clamp(static_cast<int>(duration / 6.0), 1, 4);
    const std::int64_t slot = frames / count;
    for (int k = 0; k < count; ++k) {
      const std::int64_t slot_start = k * slot;
      const std::int64_t max_len = std::min<std::int64_t>(std::int64_t{3} * fps, slot / 2);
      const std::int64_t min_len = std::min<std::int64_t>(std::int64_t{3} * fps / 2, max_len);
      const std::int64_t len = irand(rng, min_len, max_len);
      const std::int64_t lo = slot_start + slot / 4;
      const std::int64_t hi = slot_start + slot - len - slot / 10;
      const std::int64_t start = irand(rng, lo, std::max(lo, hi));
      tl.intervals.push_back(TruthInterval{"frozen", start, start + len, 0.0, 0.0});
    }
  } else if (scenario == "mixed") {
    std::vector<std::string> types = {"frozen", "black", "blurred", "dark", "overexposed"};
    for (std::size_t i = types.size() - 1; i > 0; --i)
      std::swap(types[i], types[static_cast<std::size_t>(rng.uniform(0, static_cast<int>(i) + 1))]);
    const std::int64_t slot = frames / static_cast<std::int64_t>(types.size());
    for (std::size_t k = 0; k < types.size(); ++k) {
      const std::int64_t slot_start = static_cast<std::int64_t>(k) * slot;
      const std::int64_t len = std::min<std::int64_t>(
          std::int64_t{4} * fps, irand(rng, slot * 35 / 100, slot * 50 / 100));
      const std::int64_t start = slot_start + irand(rng, slot * 25 / 100, slot * 45 / 100);
      tl.intervals.push_back(TruthInterval{types[k], start, start + len, 0.0, 0.0});
    }
  }
  return tl;
}

}  // namespace

SceneRenderer::SceneRenderer(int width, int height, std::uint64_t seed, bool moving)
    : width_(width), height_(height), moving_(moving), seed_(seed) {
  background_ = make_background(width, height, seed);
  cv::RNG rng(seed * 0xA24BAED4963EE407ULL + 5);
  const double s = static_cast<double>(width) / kBaseWidth;
  scroll_speed_ = (55.0 + rng.uniform(0.0, 30.0)) * s;  // px/s
  for (int i = 0; i < 3; ++i) {
    Mover m;
    m.cx = width * rng.uniform(0.25, 0.75);
    m.cy = height * rng.uniform(0.3, 0.7);
    m.ax = width * rng.uniform(0.15, 0.3);
    m.ay = height * rng.uniform(0.1, 0.25);
    m.fx = rng.uniform(0.15, 0.45);
    m.fy = rng.uniform(0.2, 0.6);
    m.phase = rng.uniform(0.0, 2.0 * kPi);
    m.radius = std::max(4, static_cast<int>(rng.uniform(14, 34) * s));
    m.color = random_color(rng, 20, 236);
    m.circle = i % 2 == 0;
    movers_.push_back(m);
  }
  if (!moving_) {
    // Small bank of noise fields; each frame uses one of them at a pseudo-random shift.
    cv::RNG noise_rng(seed * 0x9FB21C651E98DF25ULL + 3);
    for (int i = 0; i < 4; ++i) {
      cv::Mat n(height, width, CV_16SC3);
      noise_rng.fill(n, cv::RNG::NORMAL, cv::Scalar::all(0.0), cv::Scalar::all(2.2));
      noise_bank_.push_back(n);
    }
  }
}

void SceneRenderer::render(double t, cv::Mat& out) {
  out.create(height_, width_, CV_8UC3);
  if (!moving_) {
    background_.copyTo(out);
    return;
  }
  // Horizontal scroll with wrap-around.
  const int shift = static_cast<int>(std::llround(scroll_speed_ * t)) % width_;
  if (shift == 0) {
    background_.copyTo(out);
  } else {
    background_(cv::Rect(shift, 0, width_ - shift, height_))
        .copyTo(out(cv::Rect(0, 0, width_ - shift, height_)));
    background_(cv::Rect(0, 0, shift, height_))
        .copyTo(out(cv::Rect(width_ - shift, 0, shift, height_)));
  }
  for (const Mover& m : movers_) {
    const int x = static_cast<int>(std::lround(m.cx + m.ax * std::sin(2.0 * kPi * m.fx * t + m.phase)));
    const int y = static_cast<int>(std::lround(m.cy + m.ay * std::cos(2.0 * kPi * m.fy * t + m.phase)));
    if (m.circle) {
      cv::circle(out, cv::Point(x, y), m.radius, m.color, cv::FILLED, cv::LINE_AA);
      cv::circle(out, cv::Point(x, y), m.radius, cv::Scalar(10, 10, 10), 2, cv::LINE_AA);
    } else {
      const cv::Rect r(x - m.radius, y - m.radius, 2 * m.radius, 2 * m.radius);
      cv::rectangle(out, r, m.color, cv::FILLED);
      cv::rectangle(out, r, cv::Scalar(245, 245, 245), 2);
    }
  }
}

void SceneRenderer::add_sensor_noise(cv::Mat& frame, std::int64_t frame_index) {
  if (noise_bank_.empty()) return;
  cv::RNG rng((seed_ + 1) * 0x2545F4914F6CDD1DULL + static_cast<std::uint64_t>(frame_index) * 7919);
  const cv::Mat& bank = noise_bank_[static_cast<std::size_t>(rng.uniform(0, 4))];
  const int dx = rng.uniform(0, width_);
  const int dy = rng.uniform(0, height_);
  // Roll the noise field by (dx, dy) while adding, so consecutive frames are uncorrelated.
  cv::Mat f16;
  frame.convertTo(f16, CV_16SC3);
  const int w1 = width_ - dx, h1 = height_ - dy;
  auto add = [&](const cv::Rect& dst, const cv::Rect& src) {
    if (dst.width <= 0 || dst.height <= 0) return;
    cv::Mat d = f16(dst);
    d += bank(src);
  };
  add(cv::Rect(0, 0, w1, h1), cv::Rect(dx, dy, w1, h1));
  add(cv::Rect(w1, 0, dx, h1), cv::Rect(0, dy, dx, h1));
  add(cv::Rect(0, h1, w1, dy), cv::Rect(dx, 0, w1, dy));
  add(cv::Rect(w1, h1, dx, dy), cv::Rect(0, 0, dx, dy));
  f16.convertTo(frame, CV_8UC3);
}

void apply_synth_defect(const std::string& type, cv::Mat& frame) {
  if (type == "black") {
    frame.setTo(cv::Scalar(0, 0, 0));
  } else if (type == "dark") {
    frame.convertTo(frame, CV_8UC3, 0.18);
  } else if (type == "overexposed") {
    frame.convertTo(frame, CV_8UC3, 2.6, 70.0);
  } else if (type == "blurred") {
    // Blur strength is defined at analysis scale (sigma 5 px at 640 px width).
    if (frame.cols > kBaseWidth) {
      const cv::Size full = frame.size();
      const int bh = std::max(2, static_cast<int>(std::lround(
                                     static_cast<double>(frame.rows) * kBaseWidth / frame.cols)));
      cv::Mat small;
      cv::resize(frame, small, cv::Size(kBaseWidth, bh), 0, 0, cv::INTER_AREA);
      cv::GaussianBlur(small, small, cv::Size(0, 0), 5.0);
      cv::resize(small, frame, full, 0, 0, cv::INTER_LINEAR);
    } else {
      const double sigma = std::max(1.5, 5.0 * frame.cols / kBaseWidth);
      cv::GaussianBlur(frame, frame, cv::Size(0, 0), sigma);
    }
  } else if (type != "frozen") {
    throw Error(ErrorCategory::Internal, "unknown synthetic defect '" + type + "'");
  }
}

SynthResult generate_synth_clip(const SynthOptions& o) {
  static const char* const kScenarios[] = {"moving", "frozen", "mixed", "static"};
  if (std::find(std::begin(kScenarios), std::end(kScenarios), o.scenario) == std::end(kScenarios))
    usage_error("--scenario must be one of moving, frozen, mixed, static (got '" + o.scenario +
                "')");
  if (o.output.empty()) usage_error("--output is required");
  if (o.truth_path.empty()) usage_error("--truth is required");
  if (o.width % 2 != 0 || o.height % 2 != 0)
    usage_error("width and height must be even for 4:2:0 output, got " + std::to_string(o.width) +
                "x" + std::to_string(o.height));
  if (o.width < 32 || o.height < 32 || o.width > 8192 || o.height > 8192)
    usage_error("--width and --height must be in [32, 8192]");
  if (o.fps < 1 || o.fps > 240) usage_error("--fps must be in [1, 240]");
  if (!(o.duration > 0.0 && o.duration <= 3600.0)) usage_error("--duration must be in (0, 3600]");
  if (o.scenario == "mixed" && o.duration < 10.0)
    usage_error("--scenario mixed needs --duration >= 10 so every defect interval is long enough");
  if (o.scenario == "frozen" && o.duration < 4.0)
    usage_error("--scenario frozen needs --duration >= 4");
  const std::int64_t frames = static_cast<std::int64_t>(std::llround(o.duration * o.fps));
  if (frames < 2) usage_error("--duration is too short for --fps (need at least 2 frames)");
  const std::string ext = std::filesystem::path(o.output).extension().string();
  if (o.vfr && ext == ".avi") usage_error("--vfr is not supported with the AVI container");

  EncoderOptions eo;
  eo.path = o.output;
  eo.codec = o.codec;
  eo.width = o.width;
  eo.height = o.height;
  eo.fps = o.fps;
  eo.ticks_per_frame = o.vfr ? kVfrTicksPerFrame : 1;
  eo.quality = o.quality;
  eo.gop = o.fps;  // one keyframe per second
  eo.pixel_format = o.pixel_format;
  eo.rotation_degrees = o.rotation;
  VideoEncoder encoder(eo);

  // Frame timestamps in encoder ticks.
  std::vector<std::int64_t> pts(static_cast<std::size_t>(frames) + 1);
  {
    cv::RNG rng(o.seed * 0xC2B2AE3D27D4EB4FULL + 29);
    std::int64_t t = 0;
    for (std::int64_t i = 0; i <= frames; ++i) {
      pts[static_cast<std::size_t>(i)] = t;
      t += o.vfr ? rng.uniform(40, 161) : 1;  // irregular durations, mean one frame period
    }
  }
  const double tick = 1.0 / (static_cast<double>(o.fps) * eo.ticks_per_frame);

  Timeline timeline = make_timeline(o.scenario, frames, o.fps, o.seed);
  for (TruthInterval& iv : timeline.intervals) {
    iv.end_frame = std::min(iv.end_frame, frames);
    iv.start_seconds = static_cast<double>(pts[static_cast<std::size_t>(iv.start_frame)]) * tick;
    iv.end_seconds = static_cast<double>(pts[static_cast<std::size_t>(iv.end_frame)]) * tick;
  }

  const bool moving = o.scenario != "static";
  SceneRenderer renderer(o.width, o.height, o.seed, moving);
  cv::Mat frame, held;
  std::int64_t held_for = -1;  // index of the interval whose first frame is held
  for (std::int64_t i = 0; i < frames; ++i) {
    const double t = static_cast<double>(pts[static_cast<std::size_t>(i)]) * tick;
    const TruthInterval* active = nullptr;
    std::int64_t active_index = -1;
    for (std::size_t k = 0; k < timeline.intervals.size(); ++k) {
      const TruthInterval& iv = timeline.intervals[k];
      if (i >= iv.start_frame && i < iv.end_frame) {
        active = &iv;
        active_index = static_cast<std::int64_t>(k);
      }
    }
    if (active && active->type == "frozen") {
      if (held_for != active_index) {
        renderer.render(t, held);
        held_for = active_index;
      }
      held.copyTo(frame);
    } else {
      renderer.render(t, frame);
      if (!moving) renderer.add_sensor_noise(frame, i);
      if (active) apply_synth_defect(active->type, frame);
    }
    encoder.write(frame, pts[static_cast<std::size_t>(i)]);
  }
  encoder.finish();

  SynthResult result;
  result.codec = encoder.codec_name();
  result.pixel_format = encoder.pixel_format();
  result.rate_control = encoder.rate_control();
  result.frame_count = frames;
  result.duration_seconds = static_cast<double>(pts[static_cast<std::size_t>(frames)]) * tick;
  result.intervals = timeline.intervals;
  result.frame_timestamps.reserve(static_cast<std::size_t>(frames));
  for (std::int64_t i = 0; i < frames; ++i)
    result.frame_timestamps.push_back(static_cast<double>(pts[static_cast<std::size_t>(i)]) * tick);

  nlohmann::ordered_json j;
  j["schema"] = kTruthSchemaVersion;
  j["generator_version"] = kSynthGeneratorVersion;
  j["scenario"] = o.scenario;
  j["parameters"] = {{"width", o.width},       {"height", o.height},
                     {"fps", o.fps},           {"duration_seconds", o.duration},
                     {"seed", o.seed},         {"vfr", o.vfr},
                     {"codec_requested", o.codec}, {"rotation_degrees", o.rotation}};
  j["encoder"] = {{"codec", result.codec},
                  {"pixel_format", result.pixel_format},
                  {"rate_control", result.rate_control},
                  {"ffmpeg", ffmpeg_versions()}};
  j["frame_count"] = frames;
  j["duration_seconds"] = result.duration_seconds;
  j["intervals"] = nlohmann::ordered_json::array();
  for (const TruthInterval& iv : result.intervals) {
    j["intervals"].push_back({{"type", iv.type},
                              {"start_frame", iv.start_frame},
                              {"end_frame", iv.end_frame},
                              {"start_seconds", iv.start_seconds},
                              {"end_seconds", iv.end_seconds}});
  }
  if (o.vfr) j["frame_timestamps"] = result.frame_timestamps;
  write_json_atomic(j, o.truth_path);
  result.truth = j;
  return result;
}

}  // namespace mediasentry

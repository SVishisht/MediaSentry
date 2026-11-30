#include "test_support.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <unistd.h>

#include "mediasentry/io/video_encoder.hpp"
#include "mediasentry/synth/synth.hpp"

namespace mstest {

namespace fs = std::filesystem;

std::string source_dir() { return MEDIASENTRY_SOURCE_DIR; }

std::string media_dir() {
  const std::string dir = MEDIASENTRY_TEST_MEDIA_DIR;
  fs::create_directories(dir);
  return dir;
}

std::string model_path() { return source_dir() + "/models/model.json"; }

std::string truth_path(const std::string& clip_path) { return clip_path + ".truth.json"; }

std::string ensure_clip(const ClipSpec& s) {
  std::ostringstream name;
  name << s.scenario << "_" << s.width << "x" << s.height << "_" << s.fps << "fps_"
       << static_cast<int>(s.duration * 1000) << "ms_" << s.codec << "_seed" << s.seed
       << (s.vfr ? "_vfr" : "") << (s.pixel_format.empty() ? "" : "_" + s.pixel_format)
       << (s.rotation ? "_rot" + std::to_string(s.rotation) : "") << "_"
       << mediasentry::kSynthGeneratorVersion[6];
  const std::string final_clip = media_dir() + "/" + name.str() + s.extension;
  const std::string final_truth = truth_path(final_clip);
  if (fs::exists(final_clip) && fs::exists(final_truth)) return final_clip;

  // Generate under a process-unique name, then rename, so parallel test processes never see
  // a half-written file.
  const std::string tmp_clip =
      media_dir() + "/" + name.str() + ".gen" + std::to_string(getpid()) + s.extension;
  const std::string tmp_truth = tmp_clip + ".truth.json";
  mediasentry::SynthOptions o;
  o.scenario = s.scenario;
  o.output = tmp_clip;
  o.truth_path = tmp_truth;
  o.width = s.width;
  o.height = s.height;
  o.fps = s.fps;
  o.duration = s.duration;
  o.codec = s.codec;
  o.seed = s.seed;
  o.vfr = s.vfr;
  o.pixel_format = s.pixel_format;
  o.rotation = s.rotation;
  mediasentry::generate_synth_clip(o);
  fs::rename(tmp_truth, final_truth);
  fs::rename(tmp_clip, final_clip);
  return final_clip;
}

nlohmann::json load_json(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  nlohmann::json j;
  in >> j;
  return j;
}

std::vector<unsigned char> read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  return std::vector<unsigned char>((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
}

void write_file(const std::string& path, const std::vector<unsigned char>& data) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write " + path);
  out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

std::string temp_path(const std::string& name) {
  const std::string dir = media_dir() + "/tmp";
  fs::create_directories(dir);
  return dir + "/" + std::to_string(getpid()) + "_" + name;
}

}  // namespace mstest

namespace mstest {

bool encoder_available(const std::string& name) {
  if (const char* hidden = std::getenv("MEDIASENTRY_TEST_HIDE_ENCODERS")) {
    const std::string list = std::string(",") + hidden + ",";
    if (list.find("," + name + ",") != std::string::npos) return false;
  }
  return mediasentry::VideoEncoder::available(name);
}

}  // namespace mstest

#if defined(MEDIASENTRY_SANITIZE)
// Sanitizer defaults for the test binary (asan preset). They are compiled in, so they apply
// however the tests are started (ctest, directly, or under a debugger).
extern "C" {
// libx265 3.5 (Ubuntu 24.04) does not free the SAO buffers it allocates in
// x265_encoder_open() when the encoder is closed. Allocation and missing free are both inside
// libx265.so; MediaSentry releases the AVCodecContext through its RAII deleter. Only leaks
// whose stack passes through libx265 are suppressed (docs/DECISIONS.md, D13).
const char* __lsan_default_suppressions() { return "leak:libx265\n"; }
const char* __lsan_default_options() { return "print_suppressions=0"; }
const char* __ubsan_default_options() { return "print_stacktrace=1"; }
}
#endif

#if defined(MEDIASENTRY_TSAN)
// ThreadSanitizer build (tsan preset). OpenCV's parallel_for runs on TBB, which is not
// instrumented, so TSan cannot see its synchronization and reports races inside OpenCV
// functions. OpenCV's own threading is switched off for the test binary instead of suppressing
// OpenCV frames, so that every thread TSan sees is one MediaSentry or libavcodec started.
#include <opencv2/core.hpp>
namespace {
const bool kOpenCvSingleThreaded = [] {
  cv::setNumThreads(1);
  return true;
}();
}  // namespace
// FFmpeg is not instrumented either: libavcodec's frame threads and libavutil's atomic buffer
// reference counts synchronize in code TSan cannot see, so reports whose stack passes through
// those libraries are suppressed, as is a lock-order report inside GDAL (OpenCV's reader for
// some image formats). libx265 (used when a test writes an HEVC clip) runs its own worker
// threads, which TSan cannot follow either; reports whose stack passes through it are
// suppressed too. MediaSentry's own queues, pool, frame hand-off (held[] in pipeline.cpp) and
// result buffers are still checked.
extern "C" const char* __tsan_default_suppressions() {
  return "race:libavutil.so\nrace:libavcodec.so\nrace:libswscale.so\nrace:libx265.so\n"
         "deadlock:libgdal.so\n";
}
#endif

#include "mediasentry/core/version.hpp"

#include <sstream>

#include <opencv2/core/version.hpp>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libswscale/swscale.h>
}

#include "git_commit.inc"  // generated at build time by cmake/git_commit.cmake

#ifndef MEDIASENTRY_GIT_COMMIT
#define MEDIASENTRY_GIT_COMMIT "unknown"
#endif
#ifndef MEDIASENTRY_BUILD_TYPE
#define MEDIASENTRY_BUILD_TYPE "unknown"
#endif

namespace mediasentry {

std::string git_commit() { return MEDIASENTRY_GIT_COMMIT; }
std::string build_type() { return MEDIASENTRY_BUILD_TYPE; }

std::string compiler_string() {
  std::ostringstream os;
#if defined(__clang__)
  os << "Clang " << __clang_major__ << "." << __clang_minor__ << "." << __clang_patchlevel__;
#elif defined(__GNUC__)
  os << "GNU " << __GNUC__ << "." << __GNUC_MINOR__ << "." << __GNUC_PATCHLEVEL__;
#else
  os << "unknown";
#endif
  return os.str();
}

namespace {
std::string lib_version(const char* name, unsigned v) {
  std::ostringstream os;
  os << name << " " << AV_VERSION_MAJOR(v) << "." << AV_VERSION_MINOR(v) << "."
     << AV_VERSION_MICRO(v);
  return os.str();
}
}  // namespace

std::string ffmpeg_versions() {
  return lib_version("libavformat", avformat_version()) + ", " +
         lib_version("libavcodec", avcodec_version()) + ", " +
         lib_version("libavutil", avutil_version()) + ", " +
         lib_version("libswscale", swscale_version());
}

std::string opencv_version() { return CV_VERSION; }

}  // namespace mediasentry

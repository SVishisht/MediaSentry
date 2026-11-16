// Version strings for the tool and for every versioned interface it reads or writes.
#pragma once

#include <string>

namespace mediasentry {

inline constexpr const char* kToolName = "mediasentry";
inline constexpr const char* kToolVersion = "1.0.0";
// Any change to feature order or meaning must bump this string.
inline constexpr const char* kFeatureSchemaVersion = "features/v1";
inline constexpr const char* kModelSchemaVersion = "mediasentry.model/1";
inline constexpr const char* kReportSchemaVersion = "mediasentry.report/1";
inline constexpr const char* kTruthSchemaVersion = "mediasentry.truth/1";
inline constexpr const char* kBenchSchemaVersion = "mediasentry.bench/1";

// Git commit the binary was configured from ("unknown" outside a git checkout).
std::string git_commit();
// CMAKE_BUILD_TYPE the binary was built with.
std::string build_type();
// Compiler identification, e.g. "GNU 13.3.0".
std::string compiler_string();
// Linked FFmpeg library versions, e.g. "libavformat 60.16.100, libavcodec ...".
std::string ffmpeg_versions();
std::string opencv_version();

}  // namespace mediasentry

// Peak resident set size of the current process.
#pragma once

#include <cstdint>

namespace mediasentry {

// Whole-process peak RSS in bytes from getrusage(RUSAGE_SELF); 0 when not measurable.
// getrusage reports ru_maxrss in bytes on macOS and in kilobytes on Linux; this function
// normalizes both to bytes.
std::int64_t peak_rss_bytes();

}  // namespace mediasentry

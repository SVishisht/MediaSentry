#include "mediasentry/util/memory_usage.hpp"

#include <sys/resource.h>

namespace mediasentry {

std::int64_t peak_rss_bytes() {
  struct rusage usage {};
  if (getrusage(RUSAGE_SELF, &usage) != 0) return 0;
#if defined(__APPLE__)
  return static_cast<std::int64_t>(usage.ru_maxrss);  // bytes
#else
  return static_cast<std::int64_t>(usage.ru_maxrss) * 1024;  // kilobytes -> bytes
#endif
}

}  // namespace mediasentry

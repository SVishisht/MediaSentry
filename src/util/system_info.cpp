#include "mediasentry/util/system_info.hpp"

#include <fstream>
#include <string>
#include <thread>

#include <sys/utsname.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

#include "mediasentry/core/version.hpp"

namespace mediasentry {

namespace {

std::string trim(const std::string& s) {
  const auto a = s.find_first_not_of(" \t\"\n\r");
  if (a == std::string::npos) return "";
  const auto b = s.find_last_not_of(" \t\"\n\r");
  return s.substr(a, b - a + 1);
}

#if !defined(__APPLE__)
// Returns the value of the first "key<sep>value" line in a /proc or /etc text file.
std::string first_value(const char* path, const std::string& key, char sep) {
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    if (line.compare(0, key.size(), key) != 0) continue;
    const auto pos = line.find(sep);
    if (pos == std::string::npos) continue;
    return trim(line.substr(pos + 1));
  }
  return "";
}
#endif

}  // namespace

SystemInfo collect_system_info() {
  SystemInfo info;
  struct utsname u {};
  if (uname(&u) == 0) {
    info.kernel = std::string(u.sysname) + " " + u.release;
    info.machine = u.machine;
  }
  info.logical_cores = static_cast<int>(std::thread::hardware_concurrency());
#if defined(__APPLE__)
  char buf[256];
  size_t len = sizeof(buf);
  if (sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) == 0)
    info.cpu_model = std::string(buf);
  std::int64_t mem = 0;
  len = sizeof(mem);
  if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0) info.ram_bytes = mem;
  len = sizeof(buf);
  if (sysctlbyname("kern.osproductversion", buf, &len, nullptr, 0) == 0)
    info.os = std::string("macOS ") + buf;
  else
    info.os = "macOS";
#else
  info.cpu_model = first_value("/proc/cpuinfo", "model name", ':');
  const std::string mem = first_value("/proc/meminfo", "MemTotal", ':');  // "8123456 kB"
  if (!mem.empty()) {
    try {
      info.ram_bytes = std::stoll(mem) * 1024;
    } catch (const std::exception&) {
      info.ram_bytes = 0;
    }
  }
  info.os = first_value("/etc/os-release", "PRETTY_NAME", '=');
  if (info.os.empty()) info.os = "Linux";
#endif
  info.compiler = compiler_string();
  info.build_type = build_type();
  info.ffmpeg = ffmpeg_versions();
  info.opencv = opencv_version();
  return info;
}

nlohmann::ordered_json to_json(const SystemInfo& info) {
  nlohmann::ordered_json j;
  j["os"] = info.os;
  j["kernel"] = info.kernel;
  j["machine"] = info.machine;
  j["cpu_model"] = info.cpu_model;
  j["logical_cores"] = info.logical_cores;
  j["ram_bytes"] = info.ram_bytes;
  j["compiler"] = info.compiler;
  j["build_type"] = info.build_type;
  j["ffmpeg"] = info.ffmpeg;
  j["opencv"] = info.opencv;
  return j;
}

}  // namespace mediasentry

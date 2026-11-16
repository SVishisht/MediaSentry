// Host description recorded next to benchmark results.
#pragma once

#include <cstdint>
#include <string>

#include <nlohmann/json.hpp>

namespace mediasentry {

struct SystemInfo {
  std::string os;          // e.g. "Ubuntu 24.04.5 LTS" or "macOS 15.1"
  std::string kernel;      // uname sysname + release
  std::string machine;     // uname machine, e.g. "x86_64", "arm64"
  std::string cpu_model;
  int logical_cores = 0;
  std::int64_t ram_bytes = 0;
  std::string compiler;
  std::string build_type;
  std::string ffmpeg;
  std::string opencv;
};

SystemInfo collect_system_info();
nlohmann::ordered_json to_json(const SystemInfo& info);

}  // namespace mediasentry

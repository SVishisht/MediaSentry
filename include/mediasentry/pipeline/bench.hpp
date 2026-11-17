// Benchmark harness behind `mediasentry bench`.
//
// Every configuration (thread count) runs in its own child process so that the peak RSS
// reported by getrusage belongs to that configuration alone. The parent only spawns children
// and aggregates their JSON output.
#pragma once

#include <atomic>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "mediasentry/core/config.hpp"

namespace mediasentry {

struct BenchOptions {
  std::string video;
  std::string model;
  std::vector<int> threads = {1};   // one child process per entry
  int repeat = 5;                   // measured repetitions per configuration
  int warmup = 1;                   // unmeasured repetitions before them
  AnalysisConfig config;            // sampling and analysis settings (threads are overridden)
  PipelineTuning tuning;            // optimization switches (before/after measurements)
  std::vector<std::string> tuning_args;  // the same switches as "key=value" strings
  std::string label;                // free-text label stored in the result
  std::string command_line;         // the command that started the benchmark, for the record
};

// Runs one configuration in the current process: `warmup` + `repeat` full analyses (including
// building and writing the report to a temporary file) followed by the same number of
// decode-only passes. Returns the JSON object for the configuration.
nlohmann::ordered_json run_bench_configuration(const BenchOptions& options, int threads,
                                               const std::atomic<bool>* cancel = nullptr);

// Parent side: spawns `self_executable bench-run ...` once per thread count and returns the
// complete mediasentry.bench/1 document.
nlohmann::ordered_json run_bench(const BenchOptions& options, const std::string& self_executable,
                                 const std::atomic<bool>* cancel = nullptr);

// Path of the running executable (/proc/self/exe on Linux, _NSGetExecutablePath on macOS);
// falls back to `argv0`.
std::string self_executable_path(const std::string& argv0);

// median / min / max of a non-empty list.
nlohmann::ordered_json summarize(std::vector<double> values);

}  // namespace mediasentry

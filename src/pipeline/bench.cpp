#include "mediasentry/pipeline/bench.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include "mediasentry/core/error.hpp"
#include "mediasentry/core/version.hpp"
#include "mediasentry/ml/model.hpp"
#include "mediasentry/pipeline/pipeline.hpp"
#include "mediasentry/report/report.hpp"
#include "mediasentry/util/memory_usage.hpp"
#include "mediasentry/util/system_info.hpp"
#include "mediasentry/util/timer.hpp"

namespace mediasentry {

nlohmann::ordered_json summarize(std::vector<double> values) {
  nlohmann::ordered_json j;
  if (values.empty()) throw Error(ErrorCategory::Internal, "summarize: no values");
  std::sort(values.begin(), values.end());
  const std::size_t n = values.size();
  j["median"] = n % 2 == 1 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
  j["min"] = values.front();
  j["max"] = values.back();
  return j;
}

std::string self_executable_path(const std::string& argv0) {
  namespace fs = std::filesystem;
  std::error_code ec;
#if defined(__APPLE__)
  char buf[4096];
  std::uint32_t size = sizeof(buf);
  if (_NSGetExecutablePath(buf, &size) == 0) {
    const fs::path p = fs::canonical(buf, ec);
    if (!ec) return p.string();
  }
#else
  const fs::path p = fs::read_symlink("/proc/self/exe", ec);
  if (!ec && !p.empty()) return p.string();
#endif
  return argv0;
}

nlohmann::ordered_json run_bench_configuration(const BenchOptions& options, int threads,
                                               const std::atomic<bool>* cancel) {
  namespace fs = std::filesystem;
  if (options.repeat < 1) throw Error(ErrorCategory::Usage, "--repeat must be >= 1");
  const Model model = Model::load(options.model);
  AnalysisConfig config = options.config;
  config.threads = threads;
  config.decoder_threads = threads;
  config.validate();

  std::error_code ec;
  fs::path tmp_dir = fs::temp_directory_path(ec);
  if (ec) tmp_dir = ".";
  const std::string report_path =
      (tmp_dir / ("mediasentry_bench_" + std::to_string(static_cast<long>(getpid())) + ".json"))
          .string();

  std::vector<double> wall, fps, sampled_fps, realtime, decode_fps;
  std::vector<double> st_decode, st_convert, st_features, st_inference, st_temporal, st_report;
  nlohmann::ordered_json j;
  std::int64_t decoded = 0, sampled = 0;
  AnalysisResult last;
  for (int i = 0; i < options.warmup + options.repeat; ++i) {
    AnalysisResult r = analyze_video(options.video, config, model, options.tuning, cancel);
    const ReportWriteInfo w =
        write_analysis_report(r, config, model, options.video, report_path);
    fs::remove(report_path, ec);
    if (i < options.warmup) continue;
    // End-to-end time: open + decode + analysis + report build + file write.
    const double total = r.wall_seconds + w.total_seconds;
    wall.push_back(total);
    fps.push_back(static_cast<double>(r.decoded_frames) / total);
    sampled_fps.push_back(static_cast<double>(r.sampled_frames) / total);
    realtime.push_back(r.analyzed_duration_seconds / total);
    st_decode.push_back(r.timings.decode_seconds);
    st_convert.push_back(r.timings.convert_seconds);
    st_features.push_back(r.timings.feature_seconds);
    st_inference.push_back(r.timings.inference_seconds);
    st_temporal.push_back(r.timings.temporal_seconds);
    st_report.push_back(w.total_seconds);
    decoded = r.decoded_frames;
    sampled = r.sampled_frames;
    last = std::move(r);
  }
  // Peak RSS of the analysis runs, read before the decode-only passes.
  const std::int64_t rss = peak_rss_bytes();
  for (int i = 0; i < options.warmup + options.repeat; ++i) {
    const DecodeOnlyResult d =
        decode_only(options.video, threads, config.max_frames, cancel, config.hwaccel);
    if (i < options.warmup) continue;
    decode_fps.push_back(static_cast<double>(d.decoded_frames) / d.wall_seconds);
  }

  j["threads"] = threads;
  j["decoder_threads"] = threads;
  j["opencv_threads"] = last.opencv_threads;
  j["hwaccel_requested"] = config.hwaccel;
  j["hwaccel_used"] = last.hwaccel_used;
  j["decoded_frames"] = decoded;
  j["sampled_frames"] = sampled;
  j["analyzed_duration_seconds"] = last.analyzed_duration_seconds;
  j["wall_seconds"] = summarize(wall);
  j["processing_fps"] = summarize(fps);
  j["sampled_fps"] = summarize(sampled_fps);
  j["realtime_factor"] = summarize(realtime);
  j["decode_only_fps"] = summarize(decode_fps);
  nlohmann::ordered_json st;
  st["decode"] = summarize(st_decode)["median"];
  st["convert_scale"] = summarize(st_convert)["median"];
  st["features"] = summarize(st_features)["median"];
  st["inference"] = summarize(st_inference)["median"];
  st["temporal"] = summarize(st_temporal)["median"];
  st["report_write"] = summarize(st_report)["median"];
  j["stage_seconds_median"] = st;
  j["frame_pool_size"] = last.pool_size;
  j["frame_buffer_bytes"] = last.frame_buffer_bytes;
  if (rss > 0) j["peak_rss_bytes"] = rss;
  else j["peak_rss_bytes"] = nullptr;
  j["wall_seconds_runs"] = wall;
  return j;
}

namespace {

// Runs `argv` and returns its stdout. Throws on spawn failure or a non-zero exit status.
std::string run_child(const std::vector<std::string>& argv) {
  int fds[2];
  if (pipe(fds) != 0)
    throw Error(ErrorCategory::Internal, std::string("pipe failed: ") + std::strerror(errno));
  const pid_t pid = fork();
  if (pid < 0) {
    close(fds[0]);
    close(fds[1]);
    throw Error(ErrorCategory::Internal, std::string("fork failed: ") + std::strerror(errno));
  }
  if (pid == 0) {
    dup2(fds[1], STDOUT_FILENO);
    close(fds[0]);
    close(fds[1]);
    std::vector<char*> args;
    args.reserve(argv.size() + 1);
    for (const std::string& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);
    execv(argv[0].c_str(), args.data());
    _exit(127);
  }
  close(fds[1]);
  std::string out;
  char buf[4096];
  for (;;) {
    const ssize_t n = read(fds[0], buf, sizeof(buf));
    if (n > 0) out.append(buf, static_cast<std::size_t>(n));
    else if (n == 0 || errno != EINTR) break;  // end of output, or a real read error
  }
  close(fds[0]);
  int status = 0;
  while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
  if (WIFSIGNALED(status)) {
    if (WTERMSIG(status) == SIGINT)
      throw Error(ErrorCategory::Interrupted, "benchmark interrupted");
    throw Error(ErrorCategory::Internal,
                "benchmark child was killed by signal " + std::to_string(WTERMSIG(status)));
  }
  const int code = WIFEXITED(status) ? WEXITSTATUS(status) : 1;
  if (code == kExitInterrupted) throw Error(ErrorCategory::Interrupted, "benchmark interrupted");
  if (code == kExitInput) throw Error(ErrorCategory::Input, "benchmark child could not read the video");
  if (code == kExitModel) throw Error(ErrorCategory::Model, "benchmark child could not load the model");
  if (code == kExitUsage) throw Error(ErrorCategory::Usage, "benchmark child rejected its arguments");
  if (code != 0)
    throw Error(ErrorCategory::Internal,
                "benchmark child exited with code " + std::to_string(code));
  return out;
}

}  // namespace

nlohmann::ordered_json run_bench(const BenchOptions& options, const std::string& self_executable,
                                 const std::atomic<bool>* cancel) {
  namespace fs = std::filesystem;
  if (options.threads.empty()) throw Error(ErrorCategory::Usage, "--threads list is empty");
  // Fail early in the parent with a proper error category.
  const Model model = Model::load(options.model);
  const DecodeOnlyResult probe = decode_only(options.video, 1, 1);

  nlohmann::ordered_json j;
  j["schema"] = kBenchSchemaVersion;
  {
    nlohmann::ordered_json tool;
    tool["name"] = kToolName;
    tool["version"] = kToolVersion;
    tool["git_commit"] = git_commit();
    j["tool"] = tool;
  }
  j["label"] = options.label;
  j["command"] = options.command_line;
  j["system"] = to_json(collect_system_info());
  {
    nlohmann::ordered_json in;
    in["file_name"] = sanitize_utf8(fs::path(options.video).filename().string());
    in["size_bytes"] = probe.media.file_size_bytes;
    in["media"] = media_info_json(probe.media);
    j["input"] = in;
  }
  j["model_version"] = model.model_version();
  j["config"] = options.config.to_json();
  j["tuning"] = options.tuning.to_json();
  j["repeat"] = options.repeat;
  j["warmup"] = options.warmup;
  j["method"] =
      "Each configuration runs in its own process: warmup + repeat full analyses (open, decode, "
      "sample, convert, features, inference, temporal, report build and write), then warmup + "
      "repeat decode-only passes. processing_fps = decoded frames / end-to-end wall time; "
      "sampled_fps = analyzed frames / wall time; realtime_factor = media duration / wall "
      "time; stage_seconds_median are thread-time sums (they can exceed wall time with "
      "several threads); peak_rss_bytes is the child's getrusage peak after the analysis runs.";
  j["configurations"] = nlohmann::ordered_json::array();

  for (int threads : options.threads) {
    if (cancel != nullptr && cancel->load())
      throw Error(ErrorCategory::Interrupted, "benchmark interrupted");
    std::vector<std::string> argv = {self_executable, "bench-run", options.video,
                                     "--model", options.model,
                                     "--threads", std::to_string(threads),
                                     "--repeat", std::to_string(options.repeat),
                                     "--warmup", std::to_string(options.warmup),
                                     "--analysis-long-side",
                                     std::to_string(options.config.analysis_long_side)};
    if (options.config.every_n > 0) {
      argv.push_back("--every-n");
      argv.push_back(std::to_string(options.config.every_n));
    } else {
      argv.push_back("--sample-fps");
      argv.push_back(nlohmann::json(options.config.sample_fps).dump());
    }
    if (options.config.max_frames > 0) {
      argv.push_back("--max-frames");
      argv.push_back(std::to_string(options.config.max_frames));
    }
    if (options.config.hwaccel != "none") {
      argv.push_back("--hwaccel");
      argv.push_back(options.config.hwaccel);
    }
    for (const std::string& t : options.tuning_args) {
      argv.push_back("--tuning");
      argv.push_back(t);
    }
    const std::string out = run_child(argv);
    try {
      j["configurations"].push_back(nlohmann::ordered_json::parse(out));
    } catch (const nlohmann::json::exception& e) {
      throw Error(ErrorCategory::Internal,
                  std::string("benchmark child produced invalid JSON: ") + e.what());
    }
  }
  return j;
}

}  // namespace mediasentry

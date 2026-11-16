// Synthetic test-clip generation with ground truth (`mediasentry synth`).
//
// Clips are rendered procedurally and encoded with the project's own VideoEncoder, so tests
// and benchmarks need no external media. Every labeled interval is written to a sidecar JSON.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

namespace mediasentry {

inline constexpr const char* kSynthGeneratorVersion = "synth/1";

struct SynthOptions {
  std::string scenario;     // moving | frozen | mixed | static
  std::string output;       // clip path; extension selects the container
  std::string truth_path;   // ground-truth sidecar JSON
  int width = 640;
  int height = 360;
  int fps = 30;
  double duration = 10.0;   // seconds
  std::string codec = "auto";
  std::uint64_t seed = 1;
  bool vfr = false;         // irregular frame timestamps
  int quality = -1;         // encoder quality, -1 = codec default
  std::string pixel_format; // "" = codec default
  int rotation = 0;         // display-matrix metadata (0/90/180/270)
};

struct TruthInterval {
  std::string type;             // frozen | black | blurred | dark | overexposed
  std::int64_t start_frame = 0; // first affected frame
  std::int64_t end_frame = 0;   // one past the last affected frame
  double start_seconds = 0.0;
  double end_seconds = 0.0;
};

struct SynthResult {
  std::string codec;
  std::string pixel_format;
  std::string rate_control;
  std::int64_t frame_count = 0;
  double duration_seconds = 0.0;
  std::vector<TruthInterval> intervals;
  std::vector<double> frame_timestamps;  // seconds, one per frame
  nlohmann::ordered_json truth;          // exactly what was written to the sidecar
};

// Validates options (Error(Usage)), renders and encodes the clip, writes the sidecar.
SynthResult generate_synth_clip(const SynthOptions& options);

// Deterministic procedural scene. render(t) depends only on (width, height, seed, scenario, t).
class SceneRenderer {
 public:
  SceneRenderer(int width, int height, std::uint64_t seed, bool moving);
  // Renders the clean scene at media time `t` seconds into `out` (CV_8UC3 BGR).
  void render(double t, cv::Mat& out);
  // Adds one frame of sensor-like noise (used by the `static` scenario).
  void add_sensor_noise(cv::Mat& frame, std::int64_t frame_index);

 private:
  int width_, height_;
  bool moving_;
  cv::Mat background_;
  struct Mover {
    double cx, cy, ax, ay, fx, fy, phase;
    int radius;
    cv::Scalar color;
    bool circle;
  };
  std::vector<Mover> movers_;
  std::vector<cv::Mat> noise_bank_;
  double scroll_speed_;  // pixels per second
  std::uint64_t seed_;
};

// Frame-level defect transforms used by the `mixed` scenario (in place).
void apply_synth_defect(const std::string& type, cv::Mat& frame);

}  // namespace mediasentry

// Temporal analysis over sampled frames: frame signatures and frozen-frame detection.
//
// Each sampled frame is reduced to a 64x36 area-averaged luma signature. The difference
// between consecutive signatures is the mean absolute difference normalized to [0, 1].
// A freeze is a run of sampled frames whose consecutive differences all stay below
// `freeze_threshold`, lasting at least `min_freeze_seconds` and `min_freeze_frames` frames.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

namespace mediasentry {

inline constexpr int kSignatureWidth = 64;
inline constexpr int kSignatureHeight = 36;
using Signature =
    std::array<std::uint8_t, static_cast<std::size_t>(kSignatureWidth) * kSignatureHeight>;

// Area-downscales an 8-bit luma image to the signature size. `scratch` is reused between calls.
void compute_signature(const cv::Mat& gray, Signature& out, cv::Mat& scratch);

// Mean absolute difference of two signatures divided by 255: 0 = identical, 1 = black vs white.
double signature_difference(const Signature& a, const Signature& b);

struct TemporalObservation {
  double timestamp = 0.0;          // seconds
  std::int64_t frame_index = 0;    // decoded-frame index of the sample
  bool black = false;              // heuristic black flag of the frame
  double diff_prev = -1.0;         // signature difference to the previous sample; < 0 for the first
};

struct TemporalConfig {
  double freeze_threshold = 0.003;
  double min_freeze_seconds = 1.0;
  int min_freeze_frames = 3;
  double static_scene_threshold = 0.006;
};

struct FreezeInterval {
  double start_seconds = 0.0;        // timestamp of the first unchanged sample
  double end_seconds = 0.0;          // timestamp of the last unchanged sample
  double duration_seconds = 0.0;     // end - start
  std::int64_t start_frame_index = 0;
  std::int64_t end_frame_index = 0;
  std::int64_t start_sample = 0;     // index into the observation list
  std::int64_t end_sample = 0;
  int frame_count = 0;               // sampled frames in the run
  double mean_difference = 0.0;      // over the run's consecutive pairs
  double max_difference = 0.0;
  double confidence = 0.0;           // see detect_freezes()
  bool overlaps_black = false;       // some (but fewer than half) of the frames are black
};

struct TemporalResult {
  std::vector<FreezeInterval> freezes;
  // Unchanged runs that met the freeze criteria but consist mostly of black frames. They are
  // covered by the black segments and deliberately not reported as freezes.
  int suppressed_black_runs = 0;
  std::int64_t compared_pairs = 0;          // consecutive pairs where not both frames are black
  double median_difference = 0.0;           // over compared_pairs (0 when there are none)
  std::int64_t pairs_outside_freezes = 0;   // compared pairs not inside any unchanged run
  double median_difference_outside_freezes = 0.0;
  // True when the video shows little motion apart from the detected freezes, in which case a
  // "freeze" may just be a static scene.
  bool static_scene_risk = false;
};

// Black rule: a qualifying run in which at least half of the frames carry the heuristic black
// flag is counted in suppressed_black_runs instead of being reported; a run with fewer black
// frames is reported with overlaps_black = true.
//
// Confidence = stillness * persistence * context, capped at 0.99 (never certain):
//   stillness   = 1 - mean_difference / freeze_threshold               in [0, 1]
//   persistence = min(1, frame_count / (2 * min_freeze_frames))
//   context     = 0.5 if static_scene_risk else 1.0
//
// static_scene_risk is set when the median difference of the pairs outside unchanged runs is
// below static_scene_threshold, or when freezes were found but no pair lies outside them.
TemporalResult detect_freezes(const std::vector<TemporalObservation>& observations,
                              const TemporalConfig& config);

}  // namespace mediasentry

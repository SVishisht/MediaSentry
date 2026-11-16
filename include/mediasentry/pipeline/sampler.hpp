// Decides which decoded frames are analyzed.
#pragma once

#include <cmath>
#include <cstdint>

namespace mediasentry {

// Timestamp mode (every_n == 0): the first frame is sampled and defines the origin t0 of a
// grid with spacing 1/sample_fps. A frame is sampled when its timestamp reaches the next
// unvisited grid point; grid points that fall between two frames are skipped, so the sampled
// rate never exceeds sample_fps. Because the decision uses presentation timestamps and not
// frame counts, it is correct for variable-frame-rate input.
//
// Every-N mode (every_n > 0): frames 0, N, 2N, ... are sampled regardless of timestamps.
class FrameSampler {
 public:
  FrameSampler(double sample_fps, int every_n)
      : interval_(sample_fps > 0.0 ? 1.0 / sample_fps : 0.0), every_n_(every_n) {}

  // Must be called once per decoded frame, in decode order.
  bool should_sample(std::int64_t frame_index, double timestamp) {
    if (every_n_ > 0) return frame_index % every_n_ == 0;
    if (!started_) {
      started_ = true;
      origin_ = timestamp;
      next_slot_ = 1;
      return true;
    }
    const double rel = timestamp - origin_;
    if (rel + kEpsilon < static_cast<double>(next_slot_) * interval_) return false;
    next_slot_ = static_cast<std::int64_t>(std::floor((rel + kEpsilon) / interval_)) + 1;
    return true;
  }

  // Nominal spacing between samples in seconds (0 in every-N mode).
  double interval() const { return every_n_ > 0 ? 0.0 : interval_; }

 private:
  static constexpr double kEpsilon = 1e-6;  // absorbs time-base rounding
  double interval_;
  int every_n_;
  bool started_ = false;
  double origin_ = 0.0;
  std::int64_t next_slot_ = 0;
};

}  // namespace mediasentry

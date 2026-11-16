// Monotonic stopwatch helpers used for stage-level timing.
#pragma once

#include <chrono>

namespace mediasentry {

class Stopwatch {
 public:
  Stopwatch() : start_(Clock::now()) {}
  void reset() { start_ = Clock::now(); }
  double seconds() const {
    return std::chrono::duration<double>(Clock::now() - start_).count();
  }

 private:
  using Clock = std::chrono::steady_clock;
  Clock::time_point start_;
};

// Adds the lifetime of the object to `accumulator` (seconds).
class ScopedTimer {
 public:
  explicit ScopedTimer(double& accumulator) : acc_(accumulator) {}
  ~ScopedTimer() { acc_ += sw_.seconds(); }
  ScopedTimer(const ScopedTimer&) = delete;
  ScopedTimer& operator=(const ScopedTimer&) = delete;

 private:
  double& acc_;
  Stopwatch sw_;
};

}  // namespace mediasentry

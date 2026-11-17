// Fixed-size pool of analysis-resolution frame buffers.
//
// The pool is the pipeline's memory bound: a sampled frame can only be converted once a slot
// is free, and a slot is returned when the frame's result has been emitted in order. At most
// size() frame buffers therefore exist at any time, whatever the video length.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <vector>

#include <opencv2/core.hpp>

namespace mediasentry {

class FramePool {
 public:
  // `reuse_buffers = false` keeps the same slot accounting (and so the same back-pressure) but
  // frees each buffer on release, so every frame allocates. It exists only as the "before"
  // side of the buffer-pooling benchmark.
  explicit FramePool(std::size_t size, bool reuse_buffers = true)
      : slots_(size == 0 ? 1 : size), reuse_(reuse_buffers) {
    free_.reserve(slots_.size());
    for (std::size_t i = slots_.size(); i > 0; --i) free_.push_back(static_cast<int>(i - 1));
  }
  FramePool(const FramePool&) = delete;
  FramePool& operator=(const FramePool&) = delete;

  // Blocks until a slot is free. Returns -1 if the pool was aborted.
  int acquire() {
    std::unique_lock<std::mutex> lock(mutex_);
    available_.wait(lock, [&] { return !free_.empty() || aborted_; });
    if (aborted_) return -1;
    const int slot = free_.back();
    free_.pop_back();
    const std::size_t in_use = slots_.size() - free_.size();
    if (in_use > high_water_) high_water_ = in_use;
    return slot;
  }

  void release(int slot) {
    if (slot < 0) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!reuse_) slots_[static_cast<std::size_t>(slot)].release();
      free_.push_back(slot);
    }
    available_.notify_one();
  }

  // The buffer of an acquired slot. Only the slot's current owner may touch it.
  cv::Mat& buffer(int slot) { return slots_[static_cast<std::size_t>(slot)]; }

  void abort() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      aborted_ = true;
    }
    available_.notify_all();
  }

  std::size_t size() const { return slots_.size(); }
  std::size_t high_water() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return high_water_;
  }

 private:
  std::vector<cv::Mat> slots_;
  std::vector<int> free_;
  const bool reuse_;
  mutable std::mutex mutex_;
  std::condition_variable available_;
  std::size_t high_water_ = 0;
  bool aborted_ = false;
};

}  // namespace mediasentry

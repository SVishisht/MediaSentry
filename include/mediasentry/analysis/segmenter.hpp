// Merges per-frame decisions into time segments with hysteresis.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mediasentry {

struct Segment {
  std::string label;                 // class name, or "black" for heuristic black segments
  double start_seconds = 0.0;        // timestamp of the first member frame
  double end_seconds = 0.0;          // timestamp of the last member frame
  double duration_seconds = 0.0;     // end - start
  std::int64_t start_frame_index = 0;
  std::int64_t end_frame_index = 0;
  std::int64_t start_sample = 0;
  std::int64_t end_sample = 0;
  int frame_count = 0;               // sampled frames in [start, end], bridged frames included
  int member_count = 0;              // frames that carried the label
  double mean_score = 0.0;           // mean of `scores` over frame_count frames
};

struct SegmenterConfig {
  double min_seconds = 0.4;  // segments shorter than this are dropped
  double gap_seconds = 0.5;  // member frames at most this far apart are joined
};

// `member[i]` says whether sampled frame i carries the label; `scores[i]` is the per-frame
// score averaged into mean_score (the class probability for defect segments).
//
// Two member frames are joined into one segment when they are adjacent samples or when their
// timestamps are at most gap_seconds apart (non-member frames in between are bridged). A
// segment is kept when end - start >= min_seconds. All vectors must have the same length.
std::vector<Segment> build_segments(const std::string& label,
                                    const std::vector<double>& timestamps,
                                    const std::vector<std::int64_t>& frame_indices,
                                    const std::vector<char>& member,
                                    const std::vector<double>& scores,
                                    const SegmenterConfig& config);

}  // namespace mediasentry

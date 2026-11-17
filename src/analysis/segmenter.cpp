#include "mediasentry/analysis/segmenter.hpp"

#include <algorithm>

#include "mediasentry/core/error.hpp"

namespace mediasentry {

std::vector<Segment> build_segments(const std::string& label,
                                    const std::vector<double>& timestamps,
                                    const std::vector<std::int64_t>& frame_indices,
                                    const std::vector<char>& member,
                                    const std::vector<double>& scores,
                                    const SegmenterConfig& config) {
  const std::size_t n = timestamps.size();
  if (frame_indices.size() != n || member.size() != n || scores.size() != n)
    throw Error(ErrorCategory::Internal, "build_segments: input vectors differ in length");
  std::vector<Segment> out;
  bool open = false;
  std::size_t first = 0, last = 0;
  int members = 0;

  auto close = [&]() {
    if (!open) return;
    open = false;
    const double duration = std::max(0.0, timestamps[last] - timestamps[first]);
    if (duration < config.min_seconds) return;
    Segment s;
    s.label = label;
    s.start_seconds = timestamps[first];
    s.end_seconds = timestamps[last];
    s.duration_seconds = duration;
    s.start_frame_index = frame_indices[first];
    s.end_frame_index = frame_indices[last];
    s.start_sample = static_cast<std::int64_t>(first);
    s.end_sample = static_cast<std::int64_t>(last);
    s.frame_count = static_cast<int>(last - first + 1);
    s.member_count = members;
    double sum = 0.0;
    for (std::size_t k = first; k <= last; ++k) sum += scores[k];
    s.mean_score = sum / static_cast<double>(s.frame_count);
    out.push_back(s);
  };

  for (std::size_t i = 0; i < n; ++i) {
    if (!member[i]) continue;
    if (open && (i == last + 1 || timestamps[i] - timestamps[last] <= config.gap_seconds)) {
      last = i;
      ++members;
      continue;
    }
    close();
    open = true;
    first = last = i;
    members = 1;
  }
  close();
  return out;
}

}  // namespace mediasentry

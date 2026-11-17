#include "mediasentry/analysis/temporal_detector.hpp"

#include <algorithm>
#include <cstdlib>

#include <opencv2/imgproc.hpp>

#include "mediasentry/core/error.hpp"

namespace mediasentry {

void compute_signature(const cv::Mat& gray, Signature& out, cv::Mat& scratch) {
  if (gray.empty()) {
    out.fill(0);
    return;
  }
  if (gray.type() != CV_8UC1)
    throw Error(ErrorCategory::Internal, "compute_signature expects an 8-bit luma image");
  cv::resize(gray, scratch, cv::Size(kSignatureWidth, kSignatureHeight), 0, 0, cv::INTER_AREA);
  for (int y = 0; y < kSignatureHeight; ++y) {
    const std::uint8_t* row = scratch.ptr<std::uint8_t>(y);
    std::copy(row, row + kSignatureWidth,
              out.begin() + static_cast<std::ptrdiff_t>(y) * kSignatureWidth);
  }
}

double signature_difference(const Signature& a, const Signature& b) {
  std::uint64_t sum = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    sum += static_cast<std::uint64_t>(std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i])));
  return static_cast<double>(sum) / (255.0 * static_cast<double>(a.size()));
}

namespace {

double median_of(std::vector<double>& v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  return n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

}  // namespace

TemporalResult detect_freezes(const std::vector<TemporalObservation>& obs,
                              const TemporalConfig& config) {
  TemporalResult result;
  const std::size_t n = obs.size();
  if (n < 2) return result;

  // unchanged[i] = frame i is indistinguishable from frame i-1.
  std::vector<char> unchanged(n, 0);
  for (std::size_t i = 1; i < n; ++i)
    unchanged[i] = obs[i].diff_prev >= 0.0 && obs[i].diff_prev < config.freeze_threshold ? 1 : 0;

  // in_run[i] = pair (i-1, i) lies inside an unchanged run that qualified as a freeze or as
  // a suppressed black run. Used for the "motion outside freezes" statistic.
  std::vector<char> in_qualifying_run(n, 0);

  std::size_t i = 1;
  while (i < n) {
    if (!unchanged[i]) {
      ++i;
      continue;
    }
    const std::size_t first = i - 1;  // the run starts at the frame before the first small diff
    std::size_t last = i;
    while (last + 1 < n && unchanged[last + 1]) ++last;
    const int frames = static_cast<int>(last - first + 1);
    const double duration = std::max(0.0, obs[last].timestamp - obs[first].timestamp);
    if (frames >= config.min_freeze_frames && duration >= config.min_freeze_seconds) {
      double sum = 0.0, max_diff = 0.0;
      int black = 0;
      for (std::size_t k = first; k <= last; ++k) {
        if (obs[k].black) ++black;
        if (k > first) {
          sum += obs[k].diff_prev;
          max_diff = std::max(max_diff, obs[k].diff_prev);
          in_qualifying_run[k] = 1;
        }
      }
      if (2 * black >= frames) {
        ++result.suppressed_black_runs;
      } else {
        FreezeInterval iv;
        iv.start_seconds = obs[first].timestamp;
        iv.end_seconds = obs[last].timestamp;
        iv.duration_seconds = duration;
        iv.start_frame_index = obs[first].frame_index;
        iv.end_frame_index = obs[last].frame_index;
        iv.start_sample = static_cast<std::int64_t>(first);
        iv.end_sample = static_cast<std::int64_t>(last);
        iv.frame_count = frames;
        iv.mean_difference = sum / static_cast<double>(frames - 1);
        iv.max_difference = max_diff;
        iv.overlaps_black = black > 0;
        result.freezes.push_back(iv);
      }
    }
    i = last + 1;
  }

  std::vector<double> all, outside;
  for (std::size_t k = 1; k < n; ++k) {
    if (obs[k].diff_prev < 0.0) continue;
    if (obs[k].black && obs[k - 1].black) continue;  // black runs say nothing about motion
    all.push_back(obs[k].diff_prev);
    if (!in_qualifying_run[k]) outside.push_back(obs[k].diff_prev);
  }
  result.compared_pairs = static_cast<std::int64_t>(all.size());
  result.pairs_outside_freezes = static_cast<std::int64_t>(outside.size());
  result.median_difference = median_of(all);
  result.median_difference_outside_freezes = median_of(outside);
  if (!outside.empty())
    result.static_scene_risk =
        result.median_difference_outside_freezes < config.static_scene_threshold;
  else
    result.static_scene_risk = !result.freezes.empty();

  for (FreezeInterval& iv : result.freezes) {
    const double stillness =
        std::clamp(1.0 - iv.mean_difference / config.freeze_threshold, 0.0, 1.0);
    const double persistence =
        std::min(1.0, static_cast<double>(iv.frame_count) / (2.0 * config.min_freeze_frames));
    const double context = result.static_scene_risk ? 0.5 : 1.0;
    iv.confidence = std::min(0.99, stillness * persistence * context);
  }
  return result;
}

}  // namespace mediasentry

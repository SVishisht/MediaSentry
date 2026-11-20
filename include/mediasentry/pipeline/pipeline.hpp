// Analysis pipeline: decode -> sample -> convert/scale -> features -> inference -> signature ->
// ordered temporal stage (freeze detection, segmentation).
//
// threads == 1 runs every stage in the calling thread and is the reference path.
// threads  > 1 runs:  decode thread -> BoundedQueue -> N workers (features + inference +
//                     signature) -> reorder buffer (by sample index) -> temporal stage in the
//                     calling thread.
// Both paths produce identical results; only the "performance" data differs.
#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "mediasentry/analysis/feature_extractor.hpp"
#include "mediasentry/analysis/segmenter.hpp"
#include "mediasentry/analysis/temporal_detector.hpp"
#include "mediasentry/core/config.hpp"
#include "mediasentry/io/video_decoder.hpp"
#include "mediasentry/ml/model.hpp"

namespace mediasentry {

struct FrameRecord {
  std::int64_t frame_index = 0;    // index among decoded frames
  std::int64_t sample_index = 0;   // index among sampled frames
  double timestamp = 0.0;          // seconds
  bool timestamp_estimated = false;
  FeatureVector features{};
  Prediction prediction;
  bool black = false;              // heuristic black flag
  double signature_diff = -1.0;    // difference to the previous sample; < 0 for the first
  int model_label = 0;             // the classifier's own label (prediction.label is final)
  bool sharpness_reference = false;  // true when the relative blur check had a reference
  double sharpness_drop = 0.0;     // log1p(lap) minus the neighbours' median (if reference)
};

// Thread time spent in each stage, summed over all threads (so the total can exceed wall time
// when threads > 1).
struct StageTimings {
  double decode_seconds = 0.0;     // demux + decode of every frame
  double convert_seconds = 0.0;    // pixel-format conversion + scaling of sampled frames
  double feature_seconds = 0.0;    // FeatureExtractor
  double inference_seconds = 0.0;  // Model::predict
  double temporal_seconds = 0.0;   // signatures, freeze detection, segmentation
};

struct AnalysisResult {
  MediaInfo media;
  std::int64_t decoded_frames = 0;
  std::int64_t sampled_frames = 0;
  double first_timestamp = 0.0;
  double last_timestamp = 0.0;
  // Media time covered by the analysis: the stream duration, or the span of the decoded
  // frames when the duration is unknown or decoding stopped early (--max-frames).
  double analyzed_duration_seconds = 0.0;
  bool stopped_at_max_frames = false;

  std::vector<FrameRecord> frames;
  std::vector<std::int64_t> class_counts;   // per Model::classes() index
  std::int64_t heuristic_black_frames = 0;
  std::vector<Segment> segments;            // classifier defect segments, sorted by start
  std::vector<Segment> black_segments;      // runs of heuristic-black frames
  TemporalResult temporal;
  std::vector<std::string> warnings;

  // Execution details (never affect the fields above).
  StageTimings timings;
  double wall_seconds = 0.0;
  int threads = 1;
  int decoder_threads = 1;
  std::string hwaccel_requested = "none";
  std::string hwaccel_used = "software";  // "software" or the device type that decoded frames
  std::int64_t hardware_frames = 0;
  int queue_capacity = 0;          // 0 on the single-threaded path
  int pool_size = 1;               // frame buffers that can exist at once
  int pool_high_water = 1;
  int queue_high_water = 0;
  std::int64_t frame_buffer_bytes = 0;  // bytes of one analysis-resolution BGR frame
  int opencv_threads = 0;          // cv::getNumThreads() during the run
};

// Runs the full analysis. `cancel` (optional) is polled once per decoded frame; when it becomes
// true the pipeline stops and Error(Interrupted) is thrown.
// Throws Error(Input) when the file cannot be opened or no frame can be decoded.
AnalysisResult analyze_video(const std::string& path, const AnalysisConfig& config,
                             const Model& model, const PipelineTuning& tuning = {},
                             const std::atomic<bool>* cancel = nullptr);

struct DecodeOnlyResult {
  MediaInfo media;
  std::int64_t decoded_frames = 0;
  double wall_seconds = 0.0;
};

// Demux + decode only (no conversion), used by the benchmark as the decode ceiling.
DecodeOnlyResult decode_only(const std::string& path, int decoder_threads,
                             std::int64_t max_frames = 0,
                             const std::atomic<bool>* cancel = nullptr,
                             const std::string& hwaccel = "none");

// Number of frame buffers the threaded pipeline may hold: queue_capacity + threads + 1
// (queued frames, one per busy worker, one being converted by the decode thread).
int pipeline_pool_size(int threads, int queue_capacity);

// Relative blur check for video (docs/PREREGISTRATION_RELATIVE_BLUR.md). Sets model_label on
// every frame; when config.relative_blur is on, re-decides usable vs blurry for frames the model
// called usable or blurry, from their sharpness relative to neighbours within the window.
// Frames must be in timestamp order. Called by analyze(); exposed for tests.
void apply_relative_blur(std::vector<FrameRecord>& frames, const AnalysisConfig& config,
                         const Model& model);

}  // namespace mediasentry

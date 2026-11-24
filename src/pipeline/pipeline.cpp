#include "mediasentry/pipeline/pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "mediasentry/core/error.hpp"
#include "mediasentry/pipeline/bounded_queue.hpp"
#include "mediasentry/pipeline/frame_pool.hpp"
#include "mediasentry/pipeline/sampler.hpp"
#include "mediasentry/util/timer.hpp"

namespace mediasentry {

namespace {

// Limits OpenCV's internal thread pool for the lifetime of the object and restores it after.
class OpenCvThreadLimit {
 public:
  explicit OpenCvThreadLimit(bool limit) : previous_(cv::getNumThreads()), active_(limit) {
    if (active_) cv::setNumThreads(1);
  }
  ~OpenCvThreadLimit() {
    if (active_) cv::setNumThreads(previous_);
  }
  OpenCvThreadLimit(const OpenCvThreadLimit&) = delete;
  OpenCvThreadLimit& operator=(const OpenCvThreadLimit&) = delete;

 private:
  int previous_;
  bool active_;
};

// Per-thread analysis state: feature extraction, inference and signature for one frame.
struct FrameAnalyzer {
  FeatureExtractor extractor;
  cv::Mat signature_scratch;
  double feature_seconds = 0.0;
  double inference_seconds = 0.0;
  double signature_seconds = 0.0;

  void process(const cv::Mat& bgr, const Model& model, double black_threshold, FrameRecord& rec,
               Signature& signature) {
    Stopwatch sw;
    rec.features = extractor.extract(bgr);
    const double t1 = sw.seconds();
    rec.prediction = model.predict(rec.features);
    rec.black = heuristic_black(rec.features, black_threshold);
    const double t2 = sw.seconds();
    compute_signature(extractor.gray(), signature, signature_scratch);
    const double t3 = sw.seconds();
    feature_seconds += t1;
    inference_seconds += t2 - t1;
    signature_seconds += t3 - t2;
  }
};

// Ordered sink: receives frames strictly in sample order and computes signature differences.
struct OrderedSink {
  std::vector<FrameRecord>& frames;
  Signature previous{};
  bool have_previous = false;

  void add(const FrameRecord& rec, const Signature& signature) {
    frames.push_back(rec);  // FrameRecord is trivially copyable
    frames.back().signature_diff =
        have_previous ? signature_difference(previous, signature) : -1.0;
    previous = signature;
    have_previous = true;
  }
};

struct DecodeStats {
  double decode_seconds = 0.0;
  double convert_seconds = 0.0;
  bool stopped_at_max_frames = false;
  bool interrupted = false;
};

bool cancelled(const std::atomic<bool>* cancel) {
  return cancel != nullptr && cancel->load(std::memory_order_relaxed);
}

// Decodes the next frame, honouring cancellation and --max-frames. Returns false when done.
bool next_frame(VideoDecoder& decoder, const AnalysisConfig& config,
                const std::atomic<bool>* cancel, DecodeStats& stats) {
  if (cancelled(cancel)) {
    stats.interrupted = true;
    return false;
  }
  if (config.max_frames > 0 && decoder.decoded_frames() >= config.max_frames) {
    stats.stopped_at_max_frames = true;
    return false;
  }
  ScopedTimer timer(stats.decode_seconds);
  return decoder.read_frame();
}

void run_sequential(VideoDecoder& decoder, const AnalysisConfig& config, const Model& model,
                    const PipelineTuning& tuning, const std::atomic<bool>* cancel,
                    AnalysisResult& result, DecodeStats& stats) {
  FrameSampler sampler(config.sample_fps, config.every_n);
  FrameAnalyzer analyzer;
  OrderedSink sink{result.frames};
  cv::Mat buffer, discard;
  std::int64_t sample_index = 0;
  while (next_frame(decoder, config, cancel, stats)) {
    if (!sampler.should_sample(decoder.frame_index(), decoder.timestamp_seconds())) {
      if (!tuning.convert_sampled_only) {
        ScopedTimer timer(stats.convert_seconds);
        decoder.convert_current(discard, config.analysis_long_side, tuning.fused_convert,
                                tuning.luma_fast_path);
      }
      continue;
    }
    cv::Mat fresh;
    cv::Mat& target = tuning.use_frame_pool ? buffer : fresh;
    {
      ScopedTimer timer(stats.convert_seconds);
      decoder.convert_current(target, config.analysis_long_side, tuning.fused_convert,
                                tuning.luma_fast_path);
    }
    FrameRecord rec;
    rec.frame_index = decoder.frame_index();
    rec.sample_index = sample_index++;
    rec.timestamp = decoder.timestamp_seconds();
    rec.timestamp_estimated = decoder.timestamp_estimated();
    Signature signature;
    analyzer.process(target, model, config.black_fraction_threshold, rec, signature);
    sink.add(rec, signature);
  }
  result.timings.feature_seconds = analyzer.feature_seconds;
  result.timings.inference_seconds = analyzer.inference_seconds;
  result.timings.temporal_seconds = analyzer.signature_seconds;
  result.pool_size = 1;
  result.pool_high_water = 1;
}

struct Job {
  int slot = -1;
  std::int64_t frame_index = 0;
  std::int64_t sample_index = 0;
  double timestamp = 0.0;
  bool timestamp_estimated = false;
};

struct WorkResult {
  int slot = -1;
  FrameRecord record;
  Signature signature{};
};

void run_threaded(VideoDecoder& decoder, const AnalysisConfig& config, const Model& model,
                  const PipelineTuning& tuning, const std::atomic<bool>* cancel, int threads,
                  AnalysisResult& result, DecodeStats& stats) {
  const int pool_size = pipeline_pool_size(threads, config.queue_capacity);
  FramePool pool(static_cast<std::size_t>(pool_size), tuning.use_frame_pool);
  BoundedQueue<Job> jobs(static_cast<std::size_t>(config.queue_capacity));

  // With convert_in_workers the decode thread only takes a reference to each sampled frame
  // (held[slot], owned with the pool slot) and the worker that pops the job converts it into the
  // slot's buffer, so conversion runs in parallel instead of on the decode thread. Each worker
  // has its own converter (its own SwsContext). Declared before the threads so that they outlive
  // them.
  const bool convert_in_workers = tuning.convert_in_workers;
  std::vector<DecodedFrame> held(convert_in_workers ? static_cast<std::size_t>(pool_size) : 0);
  std::vector<FrameConverter> converters;
  if (convert_in_workers) {
    converters.reserve(static_cast<std::size_t>(threads));
    for (int w = 0; w < threads; ++w) converters.emplace_back(decoder);
  }
  double worker_convert_seconds = 0.0;

  std::mutex results_mutex;
  std::condition_variable results_ready;
  std::deque<WorkResult> results;
  int active_workers = threads;
  double feature_seconds = 0.0, inference_seconds = 0.0, signature_seconds = 0.0;
  // worker_convert_seconds (above) is also guarded by results_mutex.

  std::mutex error_mutex;
  std::exception_ptr error;
  std::atomic<bool> aborted{false};
  auto fail = [&](const std::exception_ptr& e) {
    {
      std::lock_guard<std::mutex> lock(error_mutex);
      if (!error) error = e;
    }
    aborted.store(true);
    jobs.abort();
    pool.abort();
    results_ready.notify_all();
  };

  // Joins every thread on scope exit; on an exception in this thread it first aborts the
  // queues so that no thread stays blocked.
  struct ThreadGroup {
    std::vector<std::thread> threads;
    std::function<void()> unblock;
    ~ThreadGroup() {
      bool any = false;
      for (std::thread& t : threads) any = any || t.joinable();
      if (!any) return;
      unblock();
      for (std::thread& t : threads)
        if (t.joinable()) t.join();
    }
    void join_all() {
      for (std::thread& t : threads)
        if (t.joinable()) t.join();
    }
  } group;
  group.unblock = [&] {
    aborted.store(true);
    jobs.abort();
    pool.abort();
  };

  // ---- Decode thread: demux, decode, sample, then convert/scale into a pooled buffer (or hand
  //      a frame reference to the workers) ---------------------------------------------------
  group.threads.emplace_back([&] {
    try {
      FrameSampler sampler(config.sample_fps, config.every_n);
      cv::Mat discard;
      std::int64_t sample_index = 0;
      while (!aborted.load() && next_frame(decoder, config, cancel, stats)) {
        if (!sampler.should_sample(decoder.frame_index(), decoder.timestamp_seconds())) {
          if (!tuning.convert_sampled_only) {
            ScopedTimer timer(stats.convert_seconds);
            decoder.convert_current(discard, config.analysis_long_side, tuning.fused_convert,
                                tuning.luma_fast_path);
          }
          continue;
        }
        const int slot = pool.acquire();  // blocks: this is the back-pressure point
        if (slot < 0) break;
        if (convert_in_workers) {
          held[static_cast<std::size_t>(slot)] = decoder.ref_current();
        } else {
          ScopedTimer timer(stats.convert_seconds);
          decoder.convert_current(pool.buffer(slot), config.analysis_long_side,
                                  tuning.fused_convert, tuning.luma_fast_path);
        }
        Job job;
        job.slot = slot;
        job.frame_index = decoder.frame_index();
        job.sample_index = sample_index++;
        job.timestamp = decoder.timestamp_seconds();
        job.timestamp_estimated = decoder.timestamp_estimated();
        if (!jobs.push(job)) break;
      }
    } catch (...) {
      fail(std::current_exception());
    }
    jobs.close();
  });

  // ---- Workers: (conversion +) features + inference + signature --------------------------
  for (int w = 0; w < threads; ++w) {
    group.threads.emplace_back([&, w] {
      FrameAnalyzer analyzer;
      double convert_seconds = 0.0;
      try {
        Job job;
        while (jobs.pop(job)) {
          if (convert_in_workers) {
            ScopedTimer timer(convert_seconds);
            DecodedFrame& frame = held[static_cast<std::size_t>(job.slot)];
            converters[static_cast<std::size_t>(w)].convert(
                frame, pool.buffer(job.slot), config.analysis_long_side, tuning.fused_convert,
                tuning.luma_fast_path);
            frame.reset();  // the decoder's buffer can be reused as soon as it is converted
          }
          WorkResult res;
          res.slot = job.slot;
          res.record.frame_index = job.frame_index;
          res.record.sample_index = job.sample_index;
          res.record.timestamp = job.timestamp;
          res.record.timestamp_estimated = job.timestamp_estimated;
          analyzer.process(pool.buffer(job.slot), model, config.black_fraction_threshold,
                           res.record, res.signature);
          {
            std::lock_guard<std::mutex> lock(results_mutex);
            results.push_back(res);  // trivially copyable
          }
          results_ready.notify_one();
        }
      } catch (...) {
        fail(std::current_exception());
      }
      {
        std::lock_guard<std::mutex> lock(results_mutex);
        --active_workers;
        worker_convert_seconds += convert_seconds;
        feature_seconds += analyzer.feature_seconds;
        inference_seconds += analyzer.inference_seconds;
        signature_seconds += analyzer.signature_seconds;
      }
      results_ready.notify_all();
    });
  }

  // ---- This thread: reorder by sample index and feed the ordered sink --------------------
  OrderedSink sink{result.frames};
  std::map<std::int64_t, WorkResult> pending;
  std::int64_t next_sample = 0;
  std::deque<WorkResult> batch;
  for (;;) {
    bool workers_done = false;
    {
      std::unique_lock<std::mutex> lock(results_mutex);
      results_ready.wait(lock, [&] {
        return !results.empty() || active_workers == 0 || aborted.load();
      });
      batch.swap(results);
      workers_done = active_workers == 0;
    }
    for (const WorkResult& res : batch) pending.emplace(res.record.sample_index, res);
    batch.clear();
    while (!pending.empty() && pending.begin()->first == next_sample) {
      WorkResult& res = pending.begin()->second;
      sink.add(res.record, res.signature);
      pool.release(res.slot);  // the buffer goes back only once its result is in order
      pending.erase(pending.begin());
      ++next_sample;
    }
    if (aborted.load()) break;
    if (workers_done) {
      std::lock_guard<std::mutex> lock(results_mutex);
      if (results.empty()) break;
    }
  }
  group.unblock = [] {};
  if (aborted.load()) {
    jobs.abort();
    pool.abort();
  }
  group.join_all();
  if (error) std::rethrow_exception(error);
  stats.convert_seconds += worker_convert_seconds;

  result.timings.feature_seconds = feature_seconds;
  result.timings.inference_seconds = inference_seconds;
  result.timings.temporal_seconds = signature_seconds;
  result.queue_capacity = config.queue_capacity;
  result.pool_size = pool_size;
  result.pool_high_water = static_cast<int>(pool.high_water());
  result.queue_high_water = static_cast<int>(jobs.high_water());
}

}  // namespace

// Relative blur check (docs/PREREGISTRATION_RELATIVE_BLUR.md): for frames the model calls
// usable or blurry, blur is decided against the clip's own neighbouring frames. Runs after
// reordering, so the result does not depend on the thread count.
void apply_relative_blur(std::vector<FrameRecord>& frames, const AnalysisConfig& config,
                         const Model& model) {
  for (FrameRecord& f : frames) f.model_label = f.prediction.label;
  if (!config.relative_blur) return;
  const auto& classes = model.classes();
  const auto blurry_it = std::find(classes.begin(), classes.end(), "blurry");
  if (blurry_it == classes.end()) return;
  const int usable = model.usable_index();
  const int blurry = static_cast<int>(blurry_it - classes.begin());
  const std::size_t n = frames.size();
  std::vector<double> s(n);
  std::vector<char> ref(n);
  for (std::size_t i = 0; i < n; ++i) {
    s[i] = std::log1p(std::max(0.0, frames[i].features[0]));  // feature 0: laplacian_var
    const int l = frames[i].model_label;
    ref[i] = (l == usable || l == blurry) && !frames[i].black ? 1 : 0;
  }
  const double drop = std::log(config.relative_blur_drop_factor);
  const double floor = std::log1p(config.relative_blur_floor_laplacian);
  const double w = config.relative_blur_window_seconds;
  std::vector<double> window;
  std::size_t lo = 0;
  std::size_t hi = 0;  // frames [lo, hi) lie within +-w of frame i (timestamps are ordered)
  for (std::size_t i = 0; i < n; ++i) {
    const double t = frames[i].timestamp;
    while (lo < n && frames[lo].timestamp < t - w) ++lo;
    while (hi < n && frames[hi].timestamp <= t + w) ++hi;
    const int l = frames[i].model_label;
    if (l != usable && l != blurry) continue;
    window.clear();
    for (std::size_t j = lo; j < hi; ++j)
      if (ref[j] != 0) window.push_back(s[j]);
    if (static_cast<int>(window.size()) < config.relative_blur_min_reference) continue;
    const std::size_t mid = window.size() / 2;
    std::nth_element(window.begin(), window.begin() + static_cast<std::ptrdiff_t>(mid), window.end());
    double median = window[mid];
    if (window.size() % 2 == 0) {
      const double below = *std::max_element(window.begin(), window.begin() + static_cast<std::ptrdiff_t>(mid));
      median = 0.5 * (median + below);
    }
    frames[i].sharpness_reference = true;
    frames[i].sharpness_drop = s[i] - median;
    frames[i].prediction.label = (s[i] < median - drop || s[i] < floor) ? blurry : usable;
  }
}

namespace {

void finalize(AnalysisResult& r, const AnalysisConfig& config, const Model& model) {
  apply_relative_blur(r.frames, config, model);
  const std::size_t n = r.frames.size();
  r.sampled_frames = static_cast<std::int64_t>(n);
  r.class_counts.assign(model.classes().size(), 0);

  std::vector<double> timestamps(n);
  std::vector<std::int64_t> frame_indices(n);
  std::vector<TemporalObservation> observations(n);
  for (std::size_t i = 0; i < n; ++i) {
    const FrameRecord& f = r.frames[i];
    ++r.class_counts[static_cast<std::size_t>(f.prediction.label)];
    if (f.black) ++r.heuristic_black_frames;
    timestamps[i] = f.timestamp;
    frame_indices[i] = f.frame_index;
    observations[i] = TemporalObservation{f.timestamp, f.frame_index, f.black, f.signature_diff};
  }

  TemporalConfig tc;
  tc.freeze_threshold = config.freeze_threshold;
  tc.min_freeze_seconds = config.min_freeze_seconds;
  tc.min_freeze_frames = config.min_freeze_frames;
  tc.static_scene_threshold = config.static_scene_threshold;
  r.temporal = detect_freezes(observations, tc);

  SegmenterConfig sc;
  sc.min_seconds = config.segment_min_seconds;
  sc.gap_seconds = config.segment_gap_seconds;
  std::vector<char> member(n);
  std::vector<double> scores(n);
  for (std::size_t c = 0; c < model.classes().size(); ++c) {
    if (static_cast<int>(c) == model.usable_index()) continue;
    for (std::size_t i = 0; i < n; ++i) {
      member[i] = r.frames[i].prediction.label == static_cast<int>(c) ? 1 : 0;
      scores[i] = r.frames[i].prediction.probabilities[c];
    }
    std::vector<Segment> segs =
        build_segments(model.classes()[c], timestamps, frame_indices, member, scores, sc);
    r.segments.insert(r.segments.end(), segs.begin(), segs.end());
  }
  std::stable_sort(r.segments.begin(), r.segments.end(), [](const Segment& a, const Segment& b) {
    return a.start_sample < b.start_sample;
  });
  for (std::size_t i = 0; i < n; ++i) {
    member[i] = r.frames[i].black ? 1 : 0;
    scores[i] = r.frames[i].features[kBlackFraction];
  }
  r.black_segments = build_segments("black", timestamps, frame_indices, member, scores, sc);
}

}  // namespace

int pipeline_pool_size(int threads, int queue_capacity) {
  return std::max(1, queue_capacity) + std::max(1, threads) + 1;
}

AnalysisResult analyze_video(const std::string& path, const AnalysisConfig& config,
                             const Model& model, const PipelineTuning& tuning,
                             const std::atomic<bool>* cancel) {
  config.validate();
  Stopwatch wall;
  AnalysisResult result;
  const int threads = config.effective_threads();
  DecoderOptions dopt;
  dopt.decoder_threads = config.effective_decoder_threads();
  dopt.hwaccel = config.hwaccel;
  VideoDecoder decoder(path, dopt);
  result.media = decoder.info();
  result.threads = threads;
  result.decoder_threads = dopt.decoder_threads;
  result.hwaccel_requested = config.hwaccel;
  const cv::Size frame_size = decoder.converted_size(config.analysis_long_side);
  result.frame_buffer_bytes =
      static_cast<std::int64_t>(frame_size.width) * frame_size.height * (tuning.luma_fast_path ? 1 : 3);

  DecodeStats stats;
  {
    // With several workers, OpenCV's own thread pool would compete with them for the same
    // cores, so it is limited to one thread for the duration of the run.
    OpenCvThreadLimit limit(threads > 1 && tuning.limit_opencv_threads);
    result.opencv_threads = cv::getNumThreads();
    if (threads <= 1) run_sequential(decoder, config, model, tuning, cancel, result, stats);
    else run_threaded(decoder, config, model, tuning, cancel, threads, result, stats);
  }
  if (stats.interrupted || cancelled(cancel))
    throw Error(ErrorCategory::Interrupted, "interrupted; no report was written");

  result.decoded_frames = decoder.decoded_frames();
  result.hwaccel_used = decoder.hwaccel_status();
  result.hardware_frames = decoder.hardware_frames();
  result.stopped_at_max_frames = stats.stopped_at_max_frames;
  result.timings.decode_seconds = stats.decode_seconds;
  result.timings.convert_seconds = stats.convert_seconds;
  if (result.decoded_frames == 0 || result.frames.empty()) {
    std::string why;
    for (const std::string& w : decoder.warnings()) why += (why.empty() ? " (" : "; ") + w;
    if (!why.empty()) why += ")";
    throw Error(ErrorCategory::Input, "no video frame could be decoded from '" + path + "'" + why);
  }

  {
    ScopedTimer timer(result.timings.temporal_seconds);
    finalize(result, config, model);
  }

  result.first_timestamp = result.frames.front().timestamp;
  result.last_timestamp = result.frames.back().timestamp;
  // Media time covered by the decoded frames: span of the timestamps plus one frame period.
  double period = 0.0;
  if (result.media.avg_frame_rate.num > 0) period = 1.0 / result.media.avg_frame_rate.value();
  else if (result.media.real_frame_rate.num > 0) period = 1.0 / result.media.real_frame_rate.value();
  const double span = std::max(0.0, decoder.timestamp_seconds() - result.first_timestamp);
  result.analyzed_duration_seconds = span + period;

  result.warnings = decoder.warnings();
  if (result.temporal.static_scene_risk) {
    result.warnings.push_back(
        "static_scene_risk: little motion was measured outside the detected freeze intervals; "
        "a naturally static scene cannot be told apart from a frozen video, so freeze "
        "intervals are reported with reduced confidence");
  }
  if (std::max(result.media.display_width, result.media.display_height) <
      config.analysis_long_side) {
    result.warnings.push_back(
        "upscaled_input: the video is smaller than the analysis resolution (" +
        std::to_string(config.analysis_long_side) +
        " px); sharpness features are computed after upscaling and may read as blurry");
  }
  if (result.stopped_at_max_frames) {
    result.warnings.push_back("max_frames: analysis stopped after " +
                              std::to_string(result.decoded_frames) +
                              " decoded frames as requested");
  }
  result.wall_seconds = wall.seconds();
  return result;
}

DecodeOnlyResult decode_only(const std::string& path, int decoder_threads,
                             std::int64_t max_frames, const std::atomic<bool>* cancel,
                             const std::string& hwaccel) {
  Stopwatch wall;
  DecoderOptions dopt;
  dopt.decoder_threads = std::max(1, decoder_threads);
  dopt.hwaccel = hwaccel;
  VideoDecoder decoder(path, dopt);
  while (true) {
    if (cancelled(cancel))
      throw Error(ErrorCategory::Interrupted, "interrupted during decode-only pass");
    if (max_frames > 0 && decoder.decoded_frames() >= max_frames) break;
    if (!decoder.read_frame()) break;
  }
  DecodeOnlyResult r;
  r.media = decoder.info();
  r.decoded_frames = decoder.decoded_frames();
  r.wall_seconds = wall.seconds();
  if (r.decoded_frames == 0)
    throw Error(ErrorCategory::Input, "no video frame could be decoded from '" + path + "'");
  return r;
}

}  // namespace mediasentry

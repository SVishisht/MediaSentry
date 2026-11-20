#include "mediasentry/analysis/feature_table.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <system_error>

#include <unistd.h>

#include "mediasentry/analysis/feature_extractor.hpp"
#include "mediasentry/core/error.hpp"
#include "mediasentry/core/version.hpp"
#include "mediasentry/io/image_io.hpp"
#include "mediasentry/io/video_decoder.hpp"
#include "mediasentry/io/video_encoder.hpp"

namespace mediasentry {

namespace fs = std::filesystem;

std::vector<std::string> split_csv_line(const std::string& line) {
  std::vector<std::string> out;
  std::string cur;
  bool quoted = false;
  for (std::size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (quoted) {
      if (c == '"') {
        if (i + 1 < line.size() && line[i + 1] == '"') {
          cur.push_back('"');
          ++i;
        } else {
          quoted = false;
        }
      } else {
        cur.push_back(c);
      }
    } else if (c == '"') {
      quoted = true;
    } else if (c == ',') {
      out.push_back(cur);
      cur.clear();
    } else if (c != '\r') {
      cur.push_back(c);
    }
  }
  out.push_back(cur);
  return out;
}

std::string csv_escape(const std::string& field) {
  if (field.find_first_of(",\"\n\r") == std::string::npos) return field;
  std::string out = "\"";
  for (char c : field) {
    if (c == '"') out.push_back('"');
    out.push_back(c);
  }
  out.push_back('"');
  return out;
}

namespace {

struct Manifest {
  std::vector<std::string> header;
  std::vector<std::vector<std::string>> rows;
  std::size_t path_column = 0;
  fs::path base_dir;
};

Manifest read_manifest(const std::string& path) {
  std::error_code ec;
  if (!fs::is_regular_file(path, ec))
    throw Error(ErrorCategory::Input, "manifest not found: '" + path + "'");
  std::ifstream in(path);
  if (!in) throw Error(ErrorCategory::Input, "cannot open manifest '" + path + "'");
  Manifest m;
  m.base_dir = fs::path(path).parent_path();
  std::string line;
  if (!std::getline(in, line) || line.empty())
    throw Error(ErrorCategory::Input, "manifest '" + path + "' is empty");
  m.header = split_csv_line(line);
  const auto it = std::find(m.header.begin(), m.header.end(), "image_path");
  if (it == m.header.end())
    throw Error(ErrorCategory::Input, "manifest '" + path + "' has no 'image_path' column");
  m.path_column = static_cast<std::size_t>(it - m.header.begin());
  for (const char* name : kFeatureNames) {
    if (std::find(m.header.begin(), m.header.end(), name) != m.header.end())
      throw Error(ErrorCategory::Input,
                  std::string("manifest already has a feature column '") + name + "'");
  }
  std::size_t line_no = 1;
  while (std::getline(in, line)) {
    ++line_no;
    if (line.empty() || line == "\r") continue;
    auto fields = split_csv_line(line);
    if (fields.size() != m.header.size())
      throw Error(ErrorCategory::Input,
                  "manifest '" + path + "' line " + std::to_string(line_no) + " has " +
                      std::to_string(fields.size()) + " fields, expected " +
                      std::to_string(m.header.size()));
    m.rows.push_back(std::move(fields));
  }
  if (m.rows.empty()) throw Error(ErrorCategory::Input, "manifest '" + path + "' has no rows");
  return m;
}

std::string image_path(const Manifest& m, std::size_t row) {
  const fs::path p(m.rows[row][m.path_column]);
  return p.is_absolute() ? p.string() : (m.base_dir / p).string();
}

std::string format_double(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", v);  // round-trips an IEEE double exactly
  return std::string(buf);
}

// Removes a temporary file when it goes out of scope.
struct TempFile {
  fs::path path;
  ~TempFile() {
    std::error_code ec;
    if (!path.empty()) fs::remove(path, ec);
  }
};

std::string container_extension(const std::string& codec) {
  if (codec == "libvpx-vp9" || codec == "libvpx") return ".webm";
  if (codec == "mjpeg") return ".avi";
  return ".mp4";
}

}  // namespace

ExtractSummary extract_features_from_manifest(const ExtractOptions& options) {
  if (options.manifest.empty()) throw Error(ErrorCategory::Usage, "--manifest is required");
  if (options.output.empty()) throw Error(ErrorCategory::Usage, "--output is required");
  if (options.analysis_long_side < 16 || options.analysis_long_side > 4096)
    throw Error(ErrorCategory::Usage, "--analysis-long-side must be in [16, 4096]");
  const bool roundtrip = !options.roundtrip_codec.empty();
  if (!roundtrip && options.roundtrip_quality >= 0)
    throw Error(ErrorCategory::Usage, "--roundtrip-quality requires --roundtrip-codec");

  const Manifest manifest = read_manifest(options.manifest);
  const std::size_t n = manifest.rows.size();
  std::vector<FeatureVector> features(n);
  ExtractSummary summary;
  summary.rows = static_cast<std::int64_t>(n);

  FeatureExtractor extractor;
  ImageScaler scaler;
  cv::Mat scaled;

  if (!roundtrip) {
    for (std::size_t i = 0; i < n; ++i) {
      const cv::Mat img = load_image_bgr(image_path(manifest, i));
      scaler.scale(img, options.analysis_long_side, scaled);
      features[i] = extractor.extract(scaled);
    }
  } else {
    const std::string codec =
        options.roundtrip_codec == "auto" ? VideoEncoder::resolve_auto() : options.roundtrip_codec;
    if (!VideoEncoder::available(codec))
      throw Error(ErrorCategory::Usage,
                  "round-trip encoder '" + codec + "' is not available in this FFmpeg build");
    TempFile clip;
    clip.path = fs::path(options.output + ".roundtrip." +
                         std::to_string(static_cast<long>(getpid())) +
                         container_extension(codec));
    {
      std::unique_ptr<VideoEncoder> encoder;
      cv::Size first_size;
      for (std::size_t i = 0; i < n; ++i) {
        const std::string path = image_path(manifest, i);
        const cv::Mat img = load_image_bgr(path);
        if (!encoder) {
          first_size = img.size();
          EncoderOptions eo;
          eo.path = clip.path.string();
          eo.codec = codec;
          eo.width = img.cols;
          eo.height = img.rows;
          eo.fps = kRoundtripFps;
          eo.gop = kRoundtripGop;
          eo.quality = options.roundtrip_quality;
          encoder = std::make_unique<VideoEncoder>(eo);
          summary.roundtrip_codec = encoder->codec_name();
          summary.roundtrip_rate_control = encoder->rate_control();
        } else if (img.size() != first_size) {
          throw Error(ErrorCategory::Input,
                      "round trip needs images of one size; '" + path + "' is " +
                          std::to_string(img.cols) + "x" + std::to_string(img.rows) +
                          ", expected " + std::to_string(first_size.width) + "x" +
                          std::to_string(first_size.height));
        }
        encoder->write(img, static_cast<std::int64_t>(i));
      }
      encoder->finish();
    }
    VideoDecoder decoder(clip.path.string());
    std::size_t decoded = 0;
    while (decoder.read_frame()) {
      if (decoded < n) {
        // Same conversion as the video analyzer (luma fast path, features/v2).
        decoder.convert_current(scaled, options.analysis_long_side, true, true);
        features[decoded] = extractor.extract(scaled);
      }
      ++decoded;
    }
    if (decoded != n)
      throw Error(ErrorCategory::Internal,
                  "round trip decoded " + std::to_string(decoded) + " frames for " +
                      std::to_string(n) + " images");
  }

  // ---- Write the CSV atomically -------------------------------------------------------------
  std::error_code ec;
  const fs::path dest(options.output);
  const fs::path dir = dest.has_parent_path() ? dest.parent_path() : fs::path(".");
  if (!fs::is_directory(dir, ec))
    throw Error(ErrorCategory::Output, "output directory '" + dir.string() + "' does not exist");
  const fs::path tmp =
      dir / (dest.filename().string() + ".tmp." + std::to_string(static_cast<long>(getpid())));
  {
    std::ofstream out(tmp, std::ios::trunc);
    if (!out) throw Error(ErrorCategory::Output, "cannot create '" + tmp.string() + "'");
    for (std::size_t c = 0; c < manifest.header.size(); ++c)
      out << (c ? "," : "") << csv_escape(manifest.header[c]);
    out << ",feature_schema";
    for (const char* name : kFeatureNames) out << "," << name;
    if (roundtrip) out << ",roundtrip_codec,roundtrip_quality";
    out << "\n";
    const std::string quality =
        roundtrip ? std::to_string(options.roundtrip_quality >= 0
                                       ? options.roundtrip_quality
                                       : VideoEncoder::default_quality(summary.roundtrip_codec))
                  : "";
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t c = 0; c < manifest.rows[i].size(); ++c)
        out << (c ? "," : "") << csv_escape(manifest.rows[i][c]);
      out << "," << kFeatureSchemaVersion;
      for (double v : features[i]) out << "," << format_double(v);
      if (roundtrip) out << "," << summary.roundtrip_codec << "," << quality;
      out << "\n";
    }
    out.flush();
    if (!out) {
      out.close();
      fs::remove(tmp, ec);
      throw Error(ErrorCategory::Output, "failed to write '" + tmp.string() + "'");
    }
  }
  fs::rename(tmp, dest, ec);
  if (ec) {
    const std::string why = ec.message();
    fs::remove(tmp, ec);
    throw Error(ErrorCategory::Output, "cannot write '" + options.output + "': " + why);
  }
  return summary;
}

}  // namespace mediasentry

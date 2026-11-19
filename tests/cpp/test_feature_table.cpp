// `extract-features`: manifest handling, column preservation, codec round trip.
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <sstream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "mediasentry/analysis/feature_extractor.hpp"
#include "mediasentry/analysis/feature_table.hpp"
#include "mediasentry/core/error.hpp"
#include "mediasentry/io/video_encoder.hpp"
#include "mediasentry/synth/synth.hpp"
#include "test_support.hpp"

using namespace mediasentry;
namespace fs = std::filesystem;

namespace {

struct Table {
  std::vector<std::string> header;
  std::vector<std::vector<std::string>> rows;
  std::string cell(std::size_t row, const std::string& column) const {
    const auto it = std::find(header.begin(), header.end(), column);
    if (it == header.end()) throw std::runtime_error("no column " + column);
    return rows[row][static_cast<std::size_t>(it - header.begin())];
  }
};

Table read_table(const std::string& path) {
  std::ifstream in(path);
  Table t;
  std::string line;
  std::getline(in, line);
  t.header = split_csv_line(line);
  while (std::getline(in, line))
    if (!line.empty()) t.rows.push_back(split_csv_line(line));
  return t;
}

// Writes four 320x180 images (clean, blurred, dark, black) and a manifest; returns its path.
std::string make_manifest(const std::string& tag) {
  const std::string dir = mstest::temp_path("ft_" + tag);
  fs::create_directories(dir);
  SceneRenderer renderer(320, 180, 8, true);
  cv::Mat clean;
  renderer.render(0.0, clean);
  std::ofstream manifest(dir + "/manifest.csv");
  manifest << "image_path,scene_id,family,label,severity,seed\n";
  const char* labels[] = {"usable", "blurry", "underexposed", "black_frame"};
  const char* defects[] = {"", "blurred", "dark", "black"};
  for (int i = 0; i < 4; ++i) {
    cv::Mat img = clean.clone();
    if (defects[i][0] != '\0') apply_synth_defect(defects[i], img);
    const std::string name = std::string("img_") + std::to_string(i) + ".png";
    cv::imwrite(dir + "/" + name, img);
    manifest << name << ",scene_0007,\"shapes, mixed\"," << labels[i] << ",0." << i << "," << 100 + i
             << "\n";
  }
  return dir + "/manifest.csv";
}

}  // namespace

TEST(Csv, SplitAndEscapeRoundTrip) {
  EXPECT_EQ(split_csv_line("a,b,,d"), (std::vector<std::string>{"a", "b", "", "d"}));
  EXPECT_EQ(split_csv_line("\"x, y\",\"he said \"\"hi\"\"\",z\r"),
            (std::vector<std::string>{"x, y", "he said \"hi\"", "z"}));
  EXPECT_EQ(csv_escape("plain"), "plain");
  EXPECT_EQ(csv_escape("a,b"), "\"a,b\"");
  EXPECT_EQ(split_csv_line(csv_escape("q\"uote,d")), (std::vector<std::string>{"q\"uote,d"}));
}

TEST(ExtractFeatures, PreservesManifestColumnsAndAppendsFeaturesInSchemaOrder) {
  ExtractOptions o;
  o.manifest = make_manifest("plain");
  o.output = mstest::temp_path("ft_plain.csv");
  o.analysis_long_side = 320;
  const ExtractSummary s = extract_features_from_manifest(o);
  EXPECT_EQ(s.rows, 4);
  const Table t = read_table(o.output);
  ASSERT_EQ(t.rows.size(), 4U);
  const std::vector<std::string> expected_header = {
      "image_path", "scene_id", "family", "label", "severity", "seed", "feature_schema",
      "laplacian_var", "tenengrad_mean", "luma_mean", "luma_std", "dark_fraction",
      "bright_fraction", "black_fraction", "clipped_fraction", "edge_density", "entropy"};
  EXPECT_EQ(t.header, expected_header);
  EXPECT_EQ(t.cell(0, "family"), "shapes, mixed");  // quoted field survives
  EXPECT_EQ(t.cell(2, "label"), "underexposed");
  EXPECT_EQ(t.cell(3, "seed"), "103");
  EXPECT_EQ(t.cell(1, "feature_schema"), "features/v1");

  // Values equal a direct FeatureExtractor call bit-for-bit (%.17g round-trips doubles).
  FeatureExtractor fx;
  const cv::Mat img =
      cv::imread(fs::path(o.manifest).parent_path().string() + "/img_0.png", cv::IMREAD_COLOR);
  const FeatureVector direct = fx.extract(img);
  for (int k = 0; k < kFeatureCount; ++k)
    EXPECT_EQ(std::stod(t.cell(0, kFeatureNames[static_cast<size_t>(k)])), direct[static_cast<size_t>(k)]);

  EXPECT_LT(std::stod(t.cell(1, "laplacian_var")), std::stod(t.cell(0, "laplacian_var")));
  EXPECT_LT(std::stod(t.cell(2, "luma_mean")), std::stod(t.cell(0, "luma_mean")));
  EXPECT_EQ(std::stod(t.cell(3, "black_fraction")), 1.0);
}

TEST(ExtractFeatures, ScalesImagesToAnalysisResolution) {
  // The same picture stored at 2x size gives nearly the same features after scaling.
  const std::string dir = mstest::temp_path("ft_scale");
  fs::create_directories(dir);
  SceneRenderer renderer(640, 360, 8, true);
  cv::Mat base, big;
  renderer.render(0.0, base);
  cv::resize(base, big, cv::Size(1280, 720), 0, 0, cv::INTER_CUBIC);
  cv::imwrite(dir + "/base.png", base);
  cv::imwrite(dir + "/big.png", big);
  std::ofstream(dir + "/manifest.csv") << "image_path\nbase.png\nbig.png\n";
  ExtractOptions o;
  o.manifest = dir + "/manifest.csv";
  o.output = mstest::temp_path("ft_scale.csv");
  extract_features_from_manifest(o);
  const Table t = read_table(o.output);
  EXPECT_NEAR(std::stod(t.cell(0, "luma_mean")), std::stod(t.cell(1, "luma_mean")), 0.01);
  EXPECT_NEAR(std::stod(t.cell(0, "edge_density")), std::stod(t.cell(1, "edge_density")), 0.05);
}

TEST(ExtractFeatures, CodecRoundTripKeepsOrderAndStaysClose) {
  if (!mstest::encoder_available("libx264") && !mstest::encoder_available("mpeg4"))
    GTEST_SKIP() << "no round-trip encoder available";
  ExtractOptions plain;
  plain.manifest = make_manifest("rt");
  plain.output = mstest::temp_path("ft_rt_plain.csv");
  plain.analysis_long_side = 320;
  extract_features_from_manifest(plain);
  ExtractOptions rt = plain;
  rt.output = mstest::temp_path("ft_rt_codec.csv");
  rt.roundtrip_codec = "auto";
  rt.roundtrip_quality = VideoEncoder::resolve_auto() == "libx264" ? 23 : 4;
  const ExtractSummary s = extract_features_from_manifest(rt);
  EXPECT_FALSE(s.roundtrip_codec.empty());
  EXPECT_NE(s.roundtrip_rate_control.find("gop=12"), std::string::npos);
  const Table a = read_table(plain.output);
  const Table b = read_table(rt.output);
  ASSERT_EQ(b.rows.size(), 4U);
  EXPECT_EQ(b.header.back(), "roundtrip_quality");
  EXPECT_EQ(b.cell(0, "roundtrip_codec"), s.roundtrip_codec);
  for (std::size_t r = 0; r < 4; ++r) {
    EXPECT_EQ(a.cell(r, "label"), b.cell(r, "label"));
    EXPECT_NEAR(std::stod(a.cell(r, "luma_mean")), std::stod(b.cell(r, "luma_mean")), 0.03) << r;
  }
  EXPECT_GT(std::stod(b.cell(3, "black_fraction")), 0.98);
  // No temporary clip is left next to the output.
  for (const auto& entry : fs::directory_iterator(fs::path(rt.output).parent_path()))
    EXPECT_EQ(entry.path().string().find(".roundtrip."), std::string::npos) << entry.path();
}

TEST(ExtractFeatures, ReportsManifestProblems) {
  auto expect = [](const ExtractOptions& o, ErrorCategory category) {
    try {
      extract_features_from_manifest(o);
      FAIL() << "expected an error";
    } catch (const Error& e) {
      EXPECT_EQ(e.category(), category) << e.what();
    }
  };
  ExtractOptions o;
  o.manifest = mstest::temp_path("missing_manifest.csv");
  o.output = mstest::temp_path("x.csv");
  expect(o, ErrorCategory::Input);

  const std::string dir = mstest::temp_path("ft_bad");
  fs::create_directories(dir);
  std::ofstream(dir + "/no_column.csv") << "path,label\nfoo.png,usable\n";
  o.manifest = dir + "/no_column.csv";
  expect(o, ErrorCategory::Input);

  std::ofstream(dir + "/missing_image.csv") << "image_path,label\nnot_there.png,usable\n";
  o.manifest = dir + "/missing_image.csv";
  expect(o, ErrorCategory::Input);

  std::ofstream(dir + "/ragged.csv") << "image_path,label\nfoo.png\n";
  o.manifest = dir + "/ragged.csv";
  expect(o, ErrorCategory::Input);

  std::ofstream(dir + "/empty.csv") << "image_path,label\n";
  o.manifest = dir + "/empty.csv";
  expect(o, ErrorCategory::Input);

  o.manifest = make_manifest("bad_out");
  o.output = "/nonexistent_dir_for_mediasentry_tests/out.csv";
  expect(o, ErrorCategory::Output);

  o.output = mstest::temp_path("x.csv");
  o.roundtrip_quality = 20;  // without --roundtrip-codec
  expect(o, ErrorCategory::Usage);
}

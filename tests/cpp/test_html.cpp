// Static HTML rendering of analysis reports.
#include <filesystem>
#include <fstream>

#include <gtest/gtest.h>

#include "mediasentry/core/error.hpp"
#include "mediasentry/ml/model.hpp"
#include "mediasentry/pipeline/pipeline.hpp"
#include "mediasentry/report/html_report.hpp"
#include "mediasentry/report/report.hpp"
#include "test_support.hpp"

using namespace mediasentry;

namespace {

nlohmann::json mixed_report() {
  static const nlohmann::json report = [] {
    mstest::ClipSpec s;
    s.scenario = "mixed";
    s.width = 640;
    s.height = 360;
    s.duration = 20.0;
    s.seed = 24;
    const std::string clip = mstest::ensure_clip(s);
    const Model model = Model::load(mstest::model_path());
    AnalysisConfig cfg;
    cfg.threads = 2;
    const AnalysisResult r = analyze_video(clip, cfg, model);
    return nlohmann::json::parse(build_report(r, cfg, model, clip).dump());
  }();
  return report;
}

std::size_t count(const std::string& text, const std::string& needle) {
  std::size_t n = 0;
  for (std::size_t pos = text.find(needle); pos != std::string::npos;
       pos = text.find(needle, pos + needle.size()))
    ++n;
  return n;
}

}  // namespace

TEST(Html, EscapesSpecialCharacters) {
  EXPECT_EQ(html_escape("a<b>&\"c'"), "a&lt;b&gt;&amp;&quot;c&#39;");
  EXPECT_EQ(html_escape("plain"), "plain");
}

TEST(Html, PageIsSelfContainedAndListsEveryInterval) {
  const nlohmann::json r = mixed_report();
  const std::string html = render_html_report(r);
  EXPECT_EQ(html.rfind("<!DOCTYPE html>", 0), 0U);
  EXPECT_NE(html.find("</html>"), std::string::npos);
  // No scripts and no external resources.
  EXPECT_EQ(html.find("<script"), std::string::npos);
  EXPECT_EQ(html.find("http://"), std::string::npos);
  EXPECT_EQ(html.find("https://"), std::string::npos);
  EXPECT_EQ(html.find("src="), std::string::npos);
  // One tooltip per segment, black segment and freeze; one tick per sampled frame.
  for (const auto& s : r.at("segments"))
    EXPECT_NE(html.find("<title>" + s.at("label").get<std::string>() + " "), std::string::npos);
  EXPECT_EQ(count(html, "<title>freeze "), r.at("freeze_intervals").size());
  EXPECT_EQ(count(html, "<title>black "), r.at("black_segments").size());
  EXPECT_EQ(count(html, " s: "), r.at("frame_records").size());
  EXPECT_NE(html.find("synthetic images only"), std::string::npos);
  EXPECT_NE(html.find("a motionless scene looks frozen"), std::string::npos);
}

TEST(Html, HostileFileNameIsEscaped) {
  nlohmann::json r = mixed_report();
  r["input"]["file_name"] = "<img src=x onerror=alert(1)>.mp4";
  r["warnings"] = {"<b>warning</b>"};
  const std::string html = render_html_report(r);
  EXPECT_EQ(html.find("<img"), std::string::npos);
  EXPECT_EQ(html.find("<b>warning"), std::string::npos);
  EXPECT_NE(html.find("&lt;img src=x onerror=alert(1)&gt;.mp4"), std::string::npos);
}

TEST(Html, WorksWithoutFrameRecords) {
  nlohmann::json r = mixed_report();
  r.erase("frame_records");
  const std::string html = render_html_report(r);
  EXPECT_EQ(html.find("frame label"), std::string::npos);
  EXPECT_NE(html.find("Timeline"), std::string::npos);
}

TEST(Html, RejectsDocumentsThatAreNotReports) {
  for (const nlohmann::json& bad :
       {nlohmann::json::array(), nlohmann::json{{"schema", "something/1"}},
        nlohmann::json{{"schema", "mediasentry.report/1"}}}) {
    try {
      render_html_report(bad);
      FAIL() << bad.dump();
    } catch (const Error& e) {
      EXPECT_EQ(e.category(), ErrorCategory::Input) << e.what();
    }
  }
}

TEST(Html, FileWritingIsAtomicAndReportsErrors) {
  const std::string report = mstest::temp_path("html_input.json");
  std::ofstream(report) << mixed_report().dump();
  const std::string page = mstest::temp_path("page.html");
  write_html_report_file(report, page);
  EXPECT_TRUE(std::filesystem::is_regular_file(page));
  EXPECT_GT(std::filesystem::file_size(page), 2000U);
  EXPECT_THROW(write_html_report_file("/nonexistent/report.json", page), Error);
  try {
    write_html_report_file(report, "/nonexistent_dir/page.html");
    FAIL();
  } catch (const Error& e) {
    EXPECT_EQ(e.category(), ErrorCategory::Output);
  }
}

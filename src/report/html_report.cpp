#include "mediasentry/report/html_report.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <vector>

#include <unistd.h>

#include "mediasentry/core/error.hpp"
#include "mediasentry/core/version.hpp"

namespace mediasentry {

std::string html_escape(const std::string& text) {
  std::string out;
  out.reserve(text.size());
  for (char c : text) {
    switch (c) {
      case '&': out += "&amp;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      case '"': out += "&quot;"; break;
      case '\'': out += "&#39;"; break;
      default: out += c;
    }
  }
  return out;
}

namespace {

// Fixed colours per lane (also used in the legend).
const std::map<std::string, std::string> kColors = {
    {"usable", "#4caf7a"},       {"blurry", "#e0a030"},      {"underexposed", "#5b6fd6"},
    {"overexposed", "#e8d84a"},  {"black_frame", "#3a3a3a"}, {"black", "#111111"},
    {"freeze", "#d6455d"},
};

std::string color_of(const std::string& label) {
  const auto it = kColors.find(label);
  return it == kColors.end() ? "#999999" : it->second;
}

std::string num(double v, int digits = 3) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.*f", digits, v);
  return buf;
}

std::string text_of(const nlohmann::json& j) {
  if (j.is_null()) return "n/a";
  if (j.is_string()) return j.get<std::string>();
  if (j.is_number_float()) return num(j.get<double>());
  return j.dump();
}

std::string get_text(const nlohmann::json& obj, const char* key) {
  const auto it = obj.find(key);
  return it == obj.end() ? "n/a" : text_of(*it);
}

double get_num(const nlohmann::json& obj, const char* key, double fallback = 0.0) {
  const auto it = obj.find(key);
  return it != obj.end() && it->is_number() ? it->get<double>() : fallback;
}

struct Interval {
  double start;
  double end;
  std::string tooltip;
};

// One timeline lane as SVG rects. x is media time scaled to `width`.
void lane(std::ostringstream& svg, const std::string& name, const std::vector<Interval>& items,
          double duration, int y, int width, int label_w) {
  svg << "<text x='0' y='" << y + 13 << "' class='lane'>" << html_escape(name) << "</text>";
  svg << "<rect x='" << label_w << "' y='" << y << "' width='" << width << "' height='18' "
      << "fill='#f1f1f1'/>";
  for (const Interval& iv : items) {
    const double x0 = label_w + width * std::max(0.0, iv.start) / duration;
    // At least 2 px so single-sample segments stay visible.
    const double w = std::max(2.0, width * std::max(0.0, iv.end - iv.start) / duration);
    svg << "<rect x='" << num(x0, 1) << "' y='" << y << "' width='" << num(w, 1)
        << "' height='18' fill='" << color_of(name) << "'><title>" << html_escape(iv.tooltip)
        << "</title></rect>";
  }
}

std::string timeline(const nlohmann::json& r) {
  const double duration =
      std::max(1e-3, get_num(r.at("frames"), "analyzed_duration_seconds", 1.0));
  const int label_w = 110, width = 760;
  // Lanes in class order (a std::map would sort them alphabetically).
  const std::vector<std::string> order = {"blurry", "underexposed", "overexposed", "black_frame"};
  std::map<std::string, std::vector<Interval>> lanes;
  for (const auto& s : r.at("segments")) {
    const std::string label = s.at("label").get<std::string>();
    lanes[label].push_back({s.at("start_seconds").get<double>(), s.at("end_seconds").get<double>(),
                            label + " " + num(s.at("start_seconds").get<double>(), 2) + "-" +
                                num(s.at("end_seconds").get<double>(), 2) + " s, mean p " +
                                num(s.at("mean_probability").get<double>(), 2)});
  }
  std::vector<Interval> black, freeze;
  for (const auto& s : r.at("black_segments"))
    black.push_back({s.at("start_seconds").get<double>(), s.at("end_seconds").get<double>(),
                     "black " + num(s.at("start_seconds").get<double>(), 2) + "-" +
                         num(s.at("end_seconds").get<double>(), 2) + " s"});
  for (const auto& f : r.at("freeze_intervals"))
    freeze.push_back({f.at("start_seconds").get<double>(), f.at("end_seconds").get<double>(),
                      "freeze " + num(f.at("start_seconds").get<double>(), 2) + "-" +
                          num(f.at("end_seconds").get<double>(), 2) + " s, confidence " +
                          num(f.at("confidence").get<double>(), 2)});

  std::ostringstream svg;
  int y = 4;
  const int lanes_total = 6 + (r.contains("frame_records") ? 1 : 0);
  svg << "<svg role='img' aria-label='Timeline of detected intervals' viewBox='0 0 "
      << label_w + width + 16 << " " << 26 * lanes_total + 26 << "' class='timeline'>";
  if (r.contains("frame_records")) {
    // Per-frame label strip: one tick per sampled frame.
    svg << "<text x='0' y='" << y + 13 << "' class='lane'>frame label</text>";
    for (const auto& fr : r.at("frame_records")) {
      const double t = fr.at("timestamp_seconds").get<double>() -
                       r.at("frames").at("first_timestamp_seconds").get<double>();
      const std::string label = fr.at("label").get<std::string>();
      svg << "<rect x='" << num(label_w + width * std::max(0.0, t) / duration, 1) << "' y='" << y
          << "' width='2' height='18' fill='" << color_of(label) << "'><title>"
          << num(fr.at("timestamp_seconds").get<double>(), 2) << " s: " << html_escape(label)
          << "</title></rect>";
    }
    y += 26;
  }
  for (const std::string& name : order) {
    lane(svg, name, lanes[name], duration, y, width, label_w);
    y += 26;
  }
  lane(svg, "black", black, duration, y, width, label_w);
  y += 26;
  lane(svg, "freeze", freeze, duration, y, width, label_w);
  y += 26;
  // Time axis.
  for (int k = 0; k <= 10; ++k) {
    const double x = label_w + width * k / 10.0;
    svg << "<line x1='" << num(x, 1) << "' x2='" << num(x, 1) << "' y1='" << y - 4 << "' y2='"
        << y << "' stroke='#888'/>";
    svg << "<text x='" << num(x, 1) << "' y='" << y + 14 << "' class='tick'>"
        << num(duration * k / 10.0, 1) << "</text>";
  }
  svg << "</svg>";
  return svg.str();
}

std::string kv_table(const std::vector<std::pair<std::string, std::string>>& rows) {
  std::ostringstream t;
  t << "<table class='kv'>";
  for (const auto& kv : rows)
    t << "<tr><th>" << html_escape(kv.first) << "</th><td>" << html_escape(kv.second)
      << "</td></tr>";
  t << "</table>";
  return t.str();
}

const char* const kStyle = R"(
body{font-family:-apple-system,"Segoe UI",Helvetica,Arial,sans-serif;margin:24px auto;max-width:960px;color:#1d1d1f;padding:0 16px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px;border-bottom:1px solid #ddd;padding-bottom:4px}
.sub{color:#666;font-size:13px}.note{background:#fff7e0;border:1px solid #f0d890;padding:8px 12px;border-radius:6px;font-size:13px}
table{border-collapse:collapse;font-size:13px;margin:6px 0}th,td{padding:4px 10px;border-bottom:1px solid #eee;text-align:left}
table.kv th{color:#555;font-weight:600;width:210px}.num{text-align:right;font-variant-numeric:tabular-nums}
.bar{display:inline-block;height:12px;vertical-align:middle;border-radius:2px}
.timeline{width:100%;height:auto}.lane{font-size:12px;fill:#333}.tick{font-size:10px;fill:#666;text-anchor:middle}
.legend span{display:inline-block;margin-right:14px;font-size:12px}.legend i{display:inline-block;width:10px;height:10px;margin-right:4px;border-radius:2px}
ul{font-size:13px}
)";

}  // namespace

std::string render_html_report(const nlohmann::json& r) {
  if (!r.is_object() || r.value("schema", "") != kReportSchemaVersion)
    throw Error(ErrorCategory::Input,
                std::string("not a ") + kReportSchemaVersion + " document");
  try {
    const nlohmann::json& media = r.at("media");
    const nlohmann::json& frames = r.at("frames");
    const nlohmann::json& summary = r.at("summary");
    const nlohmann::json& perf = r.at("performance");
    std::ostringstream h;
    h << "<!DOCTYPE html>\n<html lang='en'><head><meta charset='utf-8'>"
      << "<meta name='viewport' content='width=device-width, initial-scale=1'>"
      << "<title>MediaSentry report: " << html_escape(r.at("input").at("file_name").get<std::string>())
      << "</title><style>" << kStyle << "</style></head><body>";
    h << "<h1>MediaSentry report: " << html_escape(r.at("input").at("file_name").get<std::string>())
      << "</h1><div class='sub'>" << html_escape(r.at("schema").get<std::string>()) << " &middot; "
      << html_escape(get_text(r.at("tool"), "name")) << " " << html_escape(get_text(r.at("tool"), "version"))
      << " &middot; model " << html_escape(get_text(r.at("model"), "model_version")) << " &middot; "
      << html_escape(get_text(r.at("model"), "feature_schema")) << "</div>";
    h << "<p class='note'>The classifier was trained on synthetic images only and tested on real "
         "video with defects added by code; defects from a real camera are not yet measured. Freeze "
         "intervals are candidates, not certainties: a motionless scene looks frozen.</p>";

    // Summary.
    h << "<h2>Summary</h2><table><tr><th>class</th><th class='num'>frames</th><th class='num'>"
         "percent</th><th></th></tr>";
    for (const auto& c : summary.at("classes")) {
      const std::string label = c.at("label").get<std::string>();
      const double pct = c.at("percent").get<double>();
      h << "<tr><td>" << html_escape(label) << "</td><td class='num'>" << c.at("count").dump()
        << "</td><td class='num'>" << num(pct, 1) << "%</td><td><span class='bar' style='width:"
        << num(std::max(1.0, 3.0 * pct), 0) << "px;background:" << color_of(label)
        << "'></span></td></tr>";
    }
    h << "</table>";
    h << kv_table({{"sampled frames", text_of(frames.at("sampled"))},
                   {"decoded frames", text_of(frames.at("decoded"))},
                   {"defect frames", text_of(summary.at("defect_frames")) + " (" +
                                         num(summary.at("defect_percent").get<double>(), 1) + "%)"},
                   {"heuristic black frames", text_of(summary.at("heuristic_black_frames"))},
                   {"freeze intervals", std::to_string(r.at("freeze_intervals").size())},
                   {"static scene risk", r.at("temporal").at("static_scene_risk").get<bool>() ? "yes" : "no"}});

    // Timeline.
    h << "<h2>Timeline</h2><div class='legend'>";
    for (const char* k : {"usable", "blurry", "underexposed", "overexposed", "black_frame", "black", "freeze"})
      h << "<span><i style='background:" << color_of(k) << "'></i>" << k << "</span>";
    h << "</div>" << timeline(r) << "<div class='sub'>seconds; hover a bar for details</div>";

    // Intervals.
    h << "<h2>Defect segments</h2>";
    if (r.at("segments").empty()) h << "<p>None.</p>";
    else {
      h << "<table><tr><th>label</th><th class='num'>start s</th><th class='num'>end s</th>"
           "<th class='num'>duration s</th><th class='num'>frames</th><th class='num'>mean p</th></tr>";
      for (const auto& s : r.at("segments"))
        h << "<tr><td>" << html_escape(s.at("label").get<std::string>()) << "</td><td class='num'>"
          << num(s.at("start_seconds").get<double>()) << "</td><td class='num'>"
          << num(s.at("end_seconds").get<double>()) << "</td><td class='num'>"
          << num(s.at("duration_seconds").get<double>()) << "</td><td class='num'>"
          << s.at("frame_count").dump() << "</td><td class='num'>"
          << num(s.at("mean_probability").get<double>()) << "</td></tr>";
      h << "</table>";
    }
    h << "<h2>Freeze intervals</h2>";
    if (r.at("freeze_intervals").empty()) h << "<p>None.</p>";
    else {
      h << "<table><tr><th class='num'>start s</th><th class='num'>end s</th><th class='num'>"
           "duration s</th><th class='num'>frames</th><th class='num'>confidence</th><th>"
           "overlaps black</th></tr>";
      for (const auto& f : r.at("freeze_intervals"))
        h << "<tr><td class='num'>" << num(f.at("start_seconds").get<double>())
          << "</td><td class='num'>" << num(f.at("end_seconds").get<double>())
          << "</td><td class='num'>" << num(f.at("duration_seconds").get<double>())
          << "</td><td class='num'>" << f.at("frame_count").dump() << "</td><td class='num'>"
          << num(f.at("confidence").get<double>(), 2) << "</td><td>"
          << (f.at("overlaps_black").get<bool>() ? "yes" : "no") << "</td></tr>";
      h << "</table>";
    }

    // Media.
    h << "<h2>Media</h2>"
      << kv_table({{"container", get_text(media, "container_format")},
                   {"codec", get_text(media, "codec") + " (" + get_text(media, "profile") + ")"},
                   {"pixel format", get_text(media, "pixel_format")},
                   {"colour range / space", get_text(media, "color_range") + " / " + get_text(media, "color_space")},
                   {"size", get_text(media, "width") + " x " + get_text(media, "height")},
                   {"rotation", get_text(media, "rotation_degrees") + " degrees"},
                   {"duration", get_text(media, "duration_seconds") + " s"},
                   {"file size", get_text(r.at("input"), "size_bytes") + " bytes"}});

    // Performance.
    const nlohmann::json& st = perf.at("stage_seconds");
    h << "<h2>Performance</h2>"
      << kv_table({{"threads", text_of(perf.at("threads"))},
                   {"wall time", num(perf.at("wall_seconds").get<double>()) + " s"},
                   {"processing", num(perf.at("processing_fps").get<double>(), 1) + " decoded frames/s"},
                   {"media duration / wall time", num(perf.at("realtime_factor").get<double>(), 2) + "x"},
                   {"stage seconds (thread time)",
                    "decode " + num(st.at("decode").get<double>()) + ", convert " +
                        num(st.at("convert_scale").get<double>()) + ", features " +
                        num(st.at("features").get<double>()) + ", inference " +
                        num(st.at("inference").get<double>(), 4) + ", temporal " +
                        num(st.at("temporal").get<double>())},
                   {"peak RSS", perf.at("peak_rss_bytes").is_null()
                                    ? std::string("n/a")
                                    : num(perf.at("peak_rss_bytes").get<double>() / 1048576.0, 1) + " MiB"}});

    h << "<h2>Warnings</h2>";
    if (r.at("warnings").empty()) h << "<p>None.</p>";
    else {
      h << "<ul>";
      for (const auto& w : r.at("warnings")) h << "<li>" << html_escape(w.get<std::string>()) << "</li>";
      h << "</ul>";
    }
    h << "<h2>Limitations</h2><ul>";
    for (const auto& l : r.at("limitations")) h << "<li>" << html_escape(l.get<std::string>()) << "</li>";
    h << "</ul></body></html>\n";
    return h.str();
  } catch (const nlohmann::json::exception& e) {
    throw Error(ErrorCategory::Input, std::string("report is missing expected fields: ") + e.what());
  }
}

void write_text_atomic(const std::string& text, const std::string& path) {
  namespace fs = std::filesystem;
  const fs::path dest(path);
  const fs::path tmp = dest.parent_path() / (dest.filename().string() + ".tmp" +
                                             std::to_string(static_cast<long>(getpid())));
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw Error(ErrorCategory::Output, "cannot write '" + tmp.string() + "'");
    out << text;
    out.flush();
    if (!out) {
      std::error_code ec;
      fs::remove(tmp, ec);
      throw Error(ErrorCategory::Output, "cannot write '" + tmp.string() + "'");
    }
  }
  std::error_code ec;
  fs::rename(tmp, dest, ec);
  if (ec) {
    fs::remove(tmp, ec);
    throw Error(ErrorCategory::Output, "cannot rename into '" + path + "'");
  }
}

void write_html_report_file(const std::string& report_path, const std::string& html_path) {
  std::ifstream in(report_path, std::ios::binary);
  if (!in) throw Error(ErrorCategory::Input, "cannot read report '" + report_path + "'");
  nlohmann::json j;
  try {
    in >> j;
  } catch (const nlohmann::json::exception& e) {
    throw Error(ErrorCategory::Input, "'" + report_path + "' is not valid JSON (" + e.what() + ")");
  }
  write_text_atomic(render_html_report(j), html_path);
}

}  // namespace mediasentry

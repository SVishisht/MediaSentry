// Static, self-contained HTML rendering of a mediasentry.report/1 document.
//
// The page uses no scripts, fonts, images or other external resources: one file with inline CSS
// and inline SVG. Every string taken from the report is HTML-escaped.
#pragma once

#include <string>

#include <nlohmann/json.hpp>

namespace mediasentry {

// Renders the page. Throws Error(Input) if `report` is not a mediasentry.report/1 document.
std::string render_html_report(const nlohmann::json& report);

// Reads a report file (Error(Input) if missing or invalid) and writes the page atomically to
// `html_path` (Error(Output) on failure).
void write_html_report_file(const std::string& report_path, const std::string& html_path);

// Writes `html` atomically (temporary file + rename). Error(Output) on failure.
void write_text_atomic(const std::string& text, const std::string& path);

// Escapes &, <, >, " and ' for use in HTML text and attribute values.
std::string html_escape(const std::string& text);

}  // namespace mediasentry

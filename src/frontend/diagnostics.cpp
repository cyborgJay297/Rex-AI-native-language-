#include "frontend/diagnostics.hpp"

#include <algorithm>
#include <sstream>

namespace rex {

void DiagnosticEngine::set_source(const std::string& file, const std::string& source) {
    current_file_ = file;
    auto& lines = file_lines_[file];
    lines.clear();
    std::stringstream ss(source);
    std::string line;
    while (std::getline(ss, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        lines.push_back(line);
    }
    if (lines.empty()) {
        lines.push_back("");
    }
}

void DiagnosticEngine::report(DiagLevel level, const std::string& code, const std::string& message, const SourceSpan& span) {
    diagnostics_.push_back(Diagnostic{level, code, message, span});
    if (level == DiagLevel::Error) {
        ++error_count_;
    }
}

void DiagnosticEngine::error(const std::string& code, const std::string& message, const SourceSpan& span) {
    report(DiagLevel::Error, code, message, span);
}

void DiagnosticEngine::warning(const std::string& code, const std::string& message, const SourceSpan& span) {
    report(DiagLevel::Warning, code, message, span);
}

std::string DiagnosticEngine::format_one(const Diagnostic& d) const {
    std::ostringstream out;
    const char* level_str = "error";
    if (d.level == DiagLevel::Warning) level_str = "warning";
    else if (d.level == DiagLevel::Note) level_str = "note";

    out << level_str << "[" << d.code << "]: " << d.message << "\n";
    out << "  --> " << (d.span.file.empty() ? "<input>" : d.span.file)
        << ":" << d.span.line << ":" << d.span.column << "\n";

    auto it = file_lines_.find(d.span.file);
    if (it == file_lines_.end() && !current_file_.empty()) {
        it = file_lines_.find(current_file_);
    }
    if (it != file_lines_.end() && d.span.line >= 1 && d.span.line <= static_cast<int>(it->second.size())) {
        const std::string& src_line = it->second[d.span.line - 1];
        std::string line_num = std::to_string(d.span.line);
        std::string pad(line_num.size(), ' ');
        out << "   " << pad << " |\n";
        out << "   " << line_num << " | " << src_line << "\n";
        out << "   " << pad << " | ";
        int col = std::max(1, d.span.column);
        for (int i = 1; i < col; ++i) {
            out << ' ';
        }
        int len = std::max(1, d.span.length);
        for (int i = 0; i < len; ++i) {
            out << '^';
        }
        out << "\n";
    }
    return out.str();
}

std::string DiagnosticEngine::format_all() const {
    std::ostringstream out;
    for (const auto& d : diagnostics_) {
        out << format_one(d);
    }
    return out.str();
}

void DiagnosticEngine::clear() {
    diagnostics_.clear();
    error_count_ = 0;
}

} // namespace rex

#pragma once

#include <string>
#include <unordered_map>
#include <vector>

namespace rex {

struct SourceSpan {
    std::string file;
    int line = 1;
    int column = 1;
    int length = 1;
};

enum class DiagLevel {
    Error,
    Warning,
    Note
};

struct Diagnostic {
    DiagLevel level;
    std::string code;
    std::string message;
    SourceSpan span;
};

class DiagnosticEngine {
public:
    void set_source(const std::string& file, const std::string& source);
    void report(DiagLevel level, const std::string& code, const std::string& message, const SourceSpan& span);
    void error(const std::string& code, const std::string& message, const SourceSpan& span);
    void warning(const std::string& code, const std::string& message, const SourceSpan& span);

    bool has_errors() const { return error_count_ > 0; }
    int error_count() const { return error_count_; }
    const std::vector<Diagnostic>& diagnostics() const { return diagnostics_; }
    std::string format_all() const;
    std::string format_one(const Diagnostic& d) const;
    void clear();

private:
    std::string current_file_;
    std::unordered_map<std::string, std::vector<std::string>> file_lines_;
    std::vector<Diagnostic> diagnostics_;
    int error_count_ = 0;
};

} // namespace rex

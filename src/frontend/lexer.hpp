#pragma once

#include "frontend/diagnostics.hpp"
#include "frontend/token.hpp"
#include <string>
#include <vector>

namespace rex {

class Lexer {
public:
    Lexer(std::string file, std::string source, DiagnosticEngine& diags);
    std::vector<Token> tokenize();

private:
    bool is_at_end() const;
    char peek(int offset = 0) const;
    char advance();
    bool match(char expected);

    void skip_whitespace_and_comments();
    Token scan_token();
    Token scan_identifier_or_keyword();
    Token scan_number();
    Token scan_string();
    Token scan_raw_string();

    SourceSpan make_span(int start_line, int start_col, int length) const;

    std::string file_;
    std::string source_;
    DiagnosticEngine& diags_;
    size_t pos_ = 0;
    int line_ = 1;
    int col_ = 1;
};

} // namespace rex

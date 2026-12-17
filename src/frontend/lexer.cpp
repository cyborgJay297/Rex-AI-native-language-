#include "frontend/lexer.hpp"

#include <cctype>
#include <cstdint>
#include <unordered_map>

namespace rex {

namespace {

const std::unordered_map<std::string, TokenKind>& keywords() {
    static const std::unordered_map<std::string, TokenKind> kw = {
        {"let", TokenKind::KwLet},
        {"const", TokenKind::KwConst},
        {"var", TokenKind::KwVar},
        {"fn", TokenKind::KwFn},
        {"return", TokenKind::KwReturn},
        {"if", TokenKind::KwIf},
        {"else", TokenKind::KwElse},
        {"while", TokenKind::KwWhile},
        {"for", TokenKind::KwFor},
        {"in", TokenKind::KwIn},
        {"true", TokenKind::KwTrue},
        {"false", TokenKind::KwFalse},
        {"null", TokenKind::KwNull},
        {"print", TokenKind::KwPrint},
        {"import", TokenKind::KwImport},
        {"type", TokenKind::KwType},
        {"struct", TokenKind::KwStruct},
        {"enum", TokenKind::KwEnum},
        {"match", TokenKind::KwMatch},
        {"case", TokenKind::KwCase},
        {"try", TokenKind::KwTry},
        {"catch", TokenKind::KwCatch},
        {"throw", TokenKind::KwThrow},
        {"break", TokenKind::KwBreak},
        {"continue", TokenKind::KwContinue},
        {"model", TokenKind::KwModel},
        {"dataset", TokenKind::KwDataset},
        {"train", TokenKind::KwTrain},
        {"infer", TokenKind::KwInfer},
        {"agent", TokenKind::KwAgent},
        {"swarm", TokenKind::KwSwarm},
        {"layers", TokenKind::KwLayers},
        {"using", TokenKind::KwUsing},
        {"on", TokenKind::KwOn},
        {"flow", TokenKind::KwFlow},
        {"tensor", TokenKind::KwTensor},
    };
    return kw;
}

bool is_ident_start(char c) {
    return std::isalpha(static_cast<unsigned char>(c)) || c == '_';
}

bool is_ident_continue(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

} // namespace

Lexer::Lexer(std::string file, std::string source, DiagnosticEngine& diags)
    : file_(std::move(file)), source_(std::move(source)), diags_(diags) {
    // Tolerate a UTF-8 BOM. v4.0.0 rejected it with "E0006 Unexpected
    // character", which made any file saved by Notepad unusable.
    if (source_.size() >= 3 &&
        static_cast<unsigned char>(source_[0]) == 0xEF &&
        static_cast<unsigned char>(source_[1]) == 0xBB &&
        static_cast<unsigned char>(source_[2]) == 0xBF) {
        source_.erase(0, 3);
    }
    // Normalise CRLF/CR line endings so \r never reaches the token scanner.
    // This keeps Windows-authored sources working on every platform.
    std::string normalised;
    normalised.reserve(source_.size());
    for (size_t i = 0; i < source_.size(); ++i) {
        if (source_[i] == '\r') {
            normalised.push_back('\n');
            if (i + 1 < source_.size() && source_[i + 1] == '\n') ++i;
        } else {
            normalised.push_back(source_[i]);
        }
    }
    source_ = std::move(normalised);
}

bool Lexer::is_at_end() const {
    return pos_ >= source_.size();
}

char Lexer::peek(int offset) const {
    size_t idx = pos_ + static_cast<size_t>(offset);
    if (idx >= source_.size()) return '\0';
    return source_[idx];
}

char Lexer::advance() {
    char c = source_[pos_++];
    if (c == '\n') {
        ++line_;
        col_ = 1;
    } else {
        ++col_;
    }
    return c;
}

bool Lexer::match(char expected) {
    if (is_at_end() || source_[pos_] != expected) return false;
    advance();
    return true;
}

SourceSpan Lexer::make_span(int start_line, int start_col, int length) const {
    return SourceSpan{file_, start_line, start_col, length};
}

void Lexer::skip_whitespace_and_comments() {
    while (!is_at_end()) {
        char c = peek();
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            advance();
        } else if (c == '-' && peek(1) == '-') {
            // Line comment: -- ...
            while (!is_at_end() && peek() != '\n') {
                advance();
            }
        } else if (c == '/' && peek(1) == '*') {
            // Nested block comment: /* ... */
            int start_line = line_;
            int start_col = col_;
            advance(); // /
            advance(); // *
            int depth = 1;
            while (!is_at_end() && depth > 0) {
                if (peek() == '/' && peek(1) == '*') {
                    advance();
                    advance();
                    ++depth;
                } else if (peek() == '*' && peek(1) == '/') {
                    advance();
                    advance();
                    --depth;
                } else {
                    advance();
                }
            }
            if (depth > 0) {
                diags_.error("E0001", "Unterminated block comment", make_span(start_line, start_col, 2));
            }
        } else {
            break;
        }
    }
}

Token Lexer::scan_identifier_or_keyword() {
    int start_line = line_;
    int start_col = col_;
    size_t start_pos = pos_;

    while (!is_at_end() && is_ident_continue(peek())) {
        advance();
    }

    std::string text = source_.substr(start_pos, pos_ - start_pos);
    const auto& kw = keywords();
    auto it = kw.find(text);
    TokenKind kind = (it != kw.end()) ? it->second : TokenKind::Ident;
    return Token{kind, text, make_span(start_line, start_col, static_cast<int>(text.size()))};
}

Token Lexer::scan_number() {
    int start_line = line_;
    int start_col = col_;
    std::string raw;
    bool is_float = false;

    while (!is_at_end() && (std::isdigit(static_cast<unsigned char>(peek())) || peek() == '_')) {
        char c = advance();
        if (c != '_') raw.push_back(c);
    }

    if (peek() == '.' && std::isdigit(static_cast<unsigned char>(peek(1)))) {
        is_float = true;
        raw.push_back(advance()); // '.'
        while (!is_at_end() && (std::isdigit(static_cast<unsigned char>(peek())) || peek() == '_')) {
            char c = advance();
            if (c != '_') raw.push_back(c);
        }
    }

    if (peek() == 'e' || peek() == 'E') {
        is_float = true;
        raw.push_back(advance());
        if (peek() == '+' || peek() == '-') {
            raw.push_back(advance());
        }
        if (!std::isdigit(static_cast<unsigned char>(peek()))) {
            diags_.error("E0002", "Invalid exponent in numeric literal", make_span(start_line, start_col, static_cast<int>(raw.size())));
            return Token{TokenKind::Invalid, raw, make_span(start_line, start_col, static_cast<int>(raw.size()))};
        }
        while (!is_at_end() && std::isdigit(static_cast<unsigned char>(peek()))) {
            raw.push_back(advance());
        }
    }

    return Token{
        is_float ? TokenKind::FloatLit : TokenKind::IntLit,
        raw,
        make_span(start_line, start_col, static_cast<int>(raw.size()))
    };
}

namespace {

// Appends `cp` to `out` as UTF-8. Used by the string literal \u/\U escapes.
void append_utf8(std::string& out, uint32_t cp) {
    if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
        // Surrogates and out-of-range code points are not valid scalar values.
        cp = 0xFFFD;
    }
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

} // namespace

// Raw string literal: r"..." or r'...'. No escape processing happens at all, so
// Windows paths such as r"C:\Users\me" survive verbatim. This is the fix for
// the v4.0.0 gap where a backslash path could not be written in REX source.
Token Lexer::scan_raw_string() {
    int start_line = line_;
    int start_col = col_;
    advance(); // 'r'
    if (is_at_end() || (peek() != '"' && peek() != '\'')) {
        diags_.error("E0004", "Raw string literal must be r\"...\" or r'...'",
                     make_span(start_line, start_col, 1));
        return Token{TokenKind::Invalid, "", make_span(start_line, start_col, 1)};
    }
    char quote = advance(); // opening quote
    std::string value;
    int raw_len = 2;

    while (!is_at_end() && peek() != quote) {
        char c = advance();
        ++raw_len;
        // A raw literal may span lines: Windows paths and multi-line snippets
        // are both legitimate, and there is nothing to interpret.
        if (c == '\n') {
            if (line_ > start_line) {
                // keep counting: advance() already handled line_/col_
            }
        }
        value.push_back(c);
    }

    if (is_at_end()) {
        diags_.error("E0003", "Unterminated raw string literal",
                     make_span(start_line, start_col, raw_len));
        return Token{TokenKind::Invalid, value, make_span(start_line, start_col, raw_len)};
    }

    advance(); // closing quote
    ++raw_len;
    return Token{TokenKind::StringLit, value, make_span(start_line, start_col, raw_len)};
}

Token Lexer::scan_string() {
    int start_line = line_;
    int start_col = col_;
    advance(); // opening '"'
    std::string value;
    int raw_len = 1;

    while (!is_at_end() && peek() != '"') {
        if (peek() == '\n') {
            diags_.error("E0003", "Unterminated string literal", make_span(start_line, start_col, raw_len));
            return Token{TokenKind::Invalid, value, make_span(start_line, start_col, raw_len)};
        }
        char c = advance();
        ++raw_len;
        if (c == '\\' && !is_at_end()) {
            char esc = advance();
            ++raw_len;
            switch (esc) {
                case 'n': value.push_back('\n'); break;
                case 't': value.push_back('\t'); break;
                case 'r': value.push_back('\r'); break;
                case '0': value.push_back('\0'); break;
                case '"': value.push_back('"'); break;
                case '\'': value.push_back('\''); break;
                case '\\': value.push_back('\\'); break;
                case 'x': {
                    // \xNN - exactly two hex digits.
                    int v = 0;
                    bool ok = true;
                    for (int i = 0; i < 2; ++i) {
                        if (is_at_end() || !std::isxdigit(static_cast<unsigned char>(peek()))) { ok = false; break; }
                        char h = advance();
                        ++raw_len;
                        v = v * 16 + (std::isdigit(static_cast<unsigned char>(h))
                                          ? h - '0'
                                          : (std::tolower(static_cast<unsigned char>(h)) - 'a' + 10));
                    }
                    if (!ok) {
                        diags_.error("E0004", "Escape sequence \\x expects two hex digits",
                                     make_span(line_, col_ - 2, 2));
                    } else {
                        value.push_back(static_cast<char>(v));
                    }
                    break;
                }
                case 'u':
                case 'U': {
                    // \uXXXX or \UXXXXXXXX - a Unicode scalar value.
                    int digits = (esc == 'u') ? 4 : 8;
                    uint32_t cp = 0;
                    bool ok = true;
                    for (int i = 0; i < digits; ++i) {
                        if (is_at_end() || !std::isxdigit(static_cast<unsigned char>(peek()))) { ok = false; break; }
                        char h = advance();
                        ++raw_len;
                        cp = cp * 16 + static_cast<uint32_t>(std::isdigit(static_cast<unsigned char>(h))
                                                                ? h - '0'
                                                                : (std::tolower(static_cast<unsigned char>(h)) - 'a' + 10));
                    }
                    if (!ok) {
                        diags_.error("E0004", std::string("Escape sequence \\") + esc + " expects " +
                                                  std::to_string(digits) + " hex digits",
                                     make_span(line_, col_ - 2, 2));
                    } else {
                        if (esc == 'u' && cp >= 0xD800 && cp <= 0xDBFF &&
                            peek() == '\\' && peek(1) == 'u') {
                            uint32_t lo = 0;
                            bool lo_ok = true;
                            for (int i = 0; i < 4; ++i) {
                                char h = peek(2 + i);
                                if (!std::isxdigit(static_cast<unsigned char>(h))) { lo_ok = false; break; }
                                lo = lo * 16 + static_cast<uint32_t>(std::isdigit(static_cast<unsigned char>(h))
                                                                        ? h - '0'
                                                                        : (std::tolower(static_cast<unsigned char>(h)) - 'a' + 10));
                            }
                            if (lo_ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                                for (int i = 0; i < 6; ++i) advance();
                                raw_len += 6;
                                cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                            }
                        }
                        append_utf8(value, cp);
                    }
                    break;
                }
                default:
                    diags_.error("E0004", std::string("Unknown escape sequence '\\") + esc + "'", make_span(line_, col_ - 2, 2));
                    value.push_back(esc);
                    break;
            }
        } else {
            value.push_back(c);
        }
    }

    if (is_at_end()) {
        diags_.error("E0003", "Unterminated string literal", make_span(start_line, start_col, raw_len));
        return Token{TokenKind::Invalid, value, make_span(start_line, start_col, raw_len)};
    }

    advance(); // closing '"'
    ++raw_len;
    return Token{TokenKind::StringLit, value, make_span(start_line, start_col, raw_len)};
}

Token Lexer::scan_token() {
    int start_line = line_;
    int start_col = col_;
    char c = peek();

    // Raw strings must be tested BEFORE the identifier rule, otherwise the 'r'
    // is swallowed as an identifier and the quote starts a plain string.
    if (c == 'r' && (peek(1) == '"' || peek(1) == '\'')) return scan_raw_string();
    if (is_ident_start(c)) return scan_identifier_or_keyword();
    if (std::isdigit(static_cast<unsigned char>(c))) return scan_number();
    if (c == '"') return scan_string();

    advance();
    switch (c) {
        case '+': return Token{TokenKind::Plus, "+", make_span(start_line, start_col, 1)};
        case '*': return Token{TokenKind::Star, "*", make_span(start_line, start_col, 1)};
        case '/': return Token{TokenKind::Slash, "/", make_span(start_line, start_col, 1)};
        case '%': return Token{TokenKind::Percent, "%", make_span(start_line, start_col, 1)};
        case '(': return Token{TokenKind::LParen, "(", make_span(start_line, start_col, 1)};
        case ')': return Token{TokenKind::RParen, ")", make_span(start_line, start_col, 1)};
        case '{': return Token{TokenKind::LBrace, "{", make_span(start_line, start_col, 1)};
        case '}': return Token{TokenKind::RBrace, "}", make_span(start_line, start_col, 1)};
        case '[': return Token{TokenKind::LBracket, "[", make_span(start_line, start_col, 1)};
        case ']': return Token{TokenKind::RBracket, "]", make_span(start_line, start_col, 1)};
        case ':': return Token{TokenKind::Colon, ":", make_span(start_line, start_col, 1)};
        case ',': return Token{TokenKind::Comma, ",", make_span(start_line, start_col, 1)};
        case '.': return Token{TokenKind::Dot, ".", make_span(start_line, start_col, 1)};
        case ';': return Token{TokenKind::Semicolon, ";", make_span(start_line, start_col, 1)};
        case '-':
            if (match('>')) return Token{TokenKind::Arrow, "->", make_span(start_line, start_col, 2)};
            return Token{TokenKind::Minus, "-", make_span(start_line, start_col, 1)};
        case '=':
            if (match('=')) return Token{TokenKind::EqEq, "==", make_span(start_line, start_col, 2)};
            if (match('>')) return Token{TokenKind::FatArrow, "=>", make_span(start_line, start_col, 2)};
            return Token{TokenKind::Equal, "=", make_span(start_line, start_col, 1)};
        case '!':
            if (match('=')) return Token{TokenKind::BangEq, "!=", make_span(start_line, start_col, 2)};
            return Token{TokenKind::Bang, "!", make_span(start_line, start_col, 1)};
        case '<':
            if (match('=')) return Token{TokenKind::LessEq, "<=", make_span(start_line, start_col, 2)};
            return Token{TokenKind::Less, "<", make_span(start_line, start_col, 1)};
        case '>':
            if (match('=')) return Token{TokenKind::GreaterEq, ">=", make_span(start_line, start_col, 2)};
            return Token{TokenKind::Greater, ">", make_span(start_line, start_col, 1)};
        case '&':
            if (match('&')) return Token{TokenKind::AndAnd, "&&", make_span(start_line, start_col, 2)};
            diags_.error("E0005", "Unexpected character '&' (did you mean '&&'?)", make_span(start_line, start_col, 1));
            return Token{TokenKind::Invalid, "&", make_span(start_line, start_col, 1)};
        case '|':
            if (match('>')) return Token{TokenKind::PipeGt, "|>", make_span(start_line, start_col, 2)};
            if (match('|')) return Token{TokenKind::OrOr, "||", make_span(start_line, start_col, 2)};
            diags_.error("E0005", "Unexpected character '|' (did you mean '|>' or '||'?)", make_span(start_line, start_col, 1));
            return Token{TokenKind::Invalid, "|", make_span(start_line, start_col, 1)};
        default:
            diags_.error("E0006", std::string("Unexpected character '") + c + "'", make_span(start_line, start_col, 1));
            return Token{TokenKind::Invalid, std::string(1, c), make_span(start_line, start_col, 1)};
    }
}

std::vector<Token> Lexer::tokenize() {
    std::vector<Token> tokens;
    while (true) {
        skip_whitespace_and_comments();
        if (is_at_end()) {
            tokens.push_back(Token{TokenKind::Eof, "", make_span(line_, col_, 1)});
            break;
        }
        tokens.push_back(scan_token());
    }
    return tokens;
}

} // namespace rex

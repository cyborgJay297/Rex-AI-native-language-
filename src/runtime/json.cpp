#include "runtime/json.hpp"
#include "runtime/int_math.hpp"

#include <cctype>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace rex {

namespace {

constexpr size_t kMaxJsonDepth = 256;

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : src_(src) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value();
        skip_ws();
        if (pos_ != src_.size()) {
            throw std::runtime_error("JSON parse error: trailing characters at position " + std::to_string(pos_));
        }
        return v;
    }

private:
    const std::string& src_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\n' || src_[pos_] == '\r')) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= src_.size()) throw std::runtime_error("JSON parse error: unexpected end of input");
        return src_[pos_];
    }

    char get() {
        char c = peek();
        ++pos_;
        return c;
    }

    JsonValue parse_value(size_t depth = 0) {
        if (depth >= kMaxJsonDepth) {
            throw std::runtime_error("JSON parse error: maximum nesting depth exceeded");
        }
        skip_ws();
        char c = peek();
        if (c == 'n') return parse_null();
        if (c == 't' || c == 'f') return parse_bool();
        if (c == '"') return JsonValue(parse_string());
        if (c == '[') return parse_array(depth);
        if (c == '{') return parse_object(depth);
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
        throw std::runtime_error(std::string("JSON parse error: unexpected character '") + c + "'");
    }

    JsonValue parse_null() {
        if (src_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            return JsonValue(nullptr);
        }
        throw std::runtime_error("JSON parse error: invalid literal");
    }

    JsonValue parse_bool() {
        if (src_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            return JsonValue(true);
        }
        if (src_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            return JsonValue(false);
        }
        throw std::runtime_error("JSON parse error: invalid boolean literal");
    }

    std::string parse_string() {
        if (get() != '"') throw std::runtime_error("JSON parse error: expected '\"'");
        std::string out;
        while (pos_ < src_.size()) {
            char c = get();
            if (c == '"') return out;
            if (c == '\\') {
                char esc = get();
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        auto parse_hex4 = [&](size_t err_pos) -> uint32_t {
                            if (pos_ + 4 > src_.size()) {
                                throw std::runtime_error("JSON parse error: incomplete \\u escape at position " + std::to_string(err_pos));
                            }
                            uint32_t v = 0;
                            for (int i = 0; i < 4; ++i) {
                                unsigned char h = static_cast<unsigned char>(src_[pos_ + i]);
                                if (!std::isxdigit(h)) {
                                    throw std::runtime_error("JSON parse error: invalid \\u hex escape at position " + std::to_string(err_pos));
                                }
                                v <<= 4;
                                if (h >= '0' && h <= '9') v |= static_cast<uint32_t>(h - '0');
                                else if (h >= 'a' && h <= 'f') v |= static_cast<uint32_t>(h - 'a' + 10);
                                else v |= static_cast<uint32_t>(h - 'A' + 10);
                            }
                            pos_ += 4;
                            return v;
                        };
                        const size_t esc_pos = pos_ >= 2 ? pos_ - 2 : 0;
                        uint32_t cp = parse_hex4(esc_pos);
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos_ + 2 > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1] != 'u') {
                                throw std::runtime_error("JSON parse error: unpaired high surrogate at position " + std::to_string(esc_pos));
                            }
                            pos_ += 2;
                            uint32_t lo = parse_hex4(esc_pos);
                            if (lo < 0xDC00 || lo > 0xDFFF) {
                                throw std::runtime_error("JSON parse error: invalid low surrogate at position " + std::to_string(esc_pos));
                            }
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            throw std::runtime_error("JSON parse error: unpaired low surrogate at position " + std::to_string(esc_pos));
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
                        break;
                    }
                    default: throw std::runtime_error("JSON parse error: invalid escape sequence");
                }
            } else {
                if (static_cast<unsigned char>(c) < 0x20) {
                    const size_t bad_pos = pos_ > 0 ? pos_ - 1 : 0;
                    throw std::runtime_error("JSON parse error: unescaped control character in string at position " +
                                             std::to_string(bad_pos));
                }
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON parse error: unterminated string");
    }

    JsonValue parse_number() {
        size_t start = pos_;
        bool is_float = false;
        if (src_[pos_] == '-') ++pos_;
        size_t int_start = pos_;
        while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        if (pos_ == int_start) {
            throw std::runtime_error("JSON parse error: invalid number at position " + std::to_string(start));
        }
        if (pos_ - int_start > 1 && src_[int_start] == '0') {
            throw std::runtime_error("JSON parse error: leading zeros are not allowed at position " + std::to_string(start));
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            size_t frac_start = pos_;
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
            if (pos_ == frac_start) {
                throw std::runtime_error("JSON parse error: invalid fractional number at position " + std::to_string(start));
            }
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            size_t exp_start = pos_;
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
            if (pos_ == exp_start) {
                throw std::runtime_error("JSON parse error: invalid exponent at position " + std::to_string(start));
            }
        }
        std::string num_str = src_.substr(start, pos_ - start);
        auto parse_double_checked = [&]() -> JsonValue {
            double d = 0.0;
            const ParseNumStatus st = parse_decimal_f64(num_str, d);
            if (st == ParseNumStatus::OutOfRange) {
                throw std::runtime_error("JSON parse error: number out of range at position " + std::to_string(start));
            }
            if (st != ParseNumStatus::Ok) {
                throw std::runtime_error("JSON parse error: invalid number at position " + std::to_string(start));
            }
            return JsonValue(d);
        };
        if (is_float) return parse_double_checked();
        try {
            return JsonValue(static_cast<int64_t>(std::stoll(num_str)));
        } catch (const std::out_of_range&) {
            return parse_double_checked();
        } catch (const std::invalid_argument&) {
            throw std::runtime_error("JSON parse error: invalid number at position " + std::to_string(start));
        }
    }

    JsonValue parse_array(size_t depth) {
        get(); // '['
        JsonArray arr;
        skip_ws();
        if (peek() == ']') {
            get();
            return JsonValue(std::move(arr));
        }
        while (true) {
            arr.push_back(parse_value(depth + 1));
            skip_ws();
            char c = get();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("JSON parse error: expected ',' or ']' in array");
        }
        return JsonValue(std::move(arr));
    }

    JsonValue parse_object(size_t depth) {
        get(); // '{'
        JsonObject obj;
        skip_ws();
        if (peek() == '}') {
            get();
            return JsonValue(std::move(obj));
        }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (get() != ':') throw std::runtime_error("JSON parse error: expected ':' after object key");
            obj[std::move(key)] = parse_value(depth + 1);
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("JSON parse error: expected ',' or '}' in object");
        }
        return JsonValue(std::move(obj));
    }
};

void write_escaped(std::ostringstream& oss, const std::string& s) {
    oss << '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\b': oss << "\\b"; break;
            case '\f': oss << "\\f"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default:
                if (c < 0x20) {
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec;
                } else {
                    oss << static_cast<char>(c);
                }
        }
    }
    oss << '"';
}

void stringify_impl(const JsonValue& v, std::ostringstream& oss, int indent, int depth) {
    if (v.is_null()) { oss << "null"; return; }
    if (v.is_bool()) { oss << (std::get<bool>(v.data) ? "true" : "false"); return; }
    if (v.is_int()) { oss << std::get<int64_t>(v.data); return; }
    if (v.is_double()) {
        double d = std::get<double>(v.data);
        if (!std::isfinite(d)) {
            throw std::runtime_error("JSON stringify error: non-finite floating-point value");
        }
        std::ostringstream num;
        num << d;
        std::string s = num.str();
        if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
            s += ".0";
        }
        oss << s;
        return;
    }
    if (v.is_string()) { write_escaped(oss, std::get<std::string>(v.data)); return; }

    auto pad = [&](int d) {
        if (indent >= 0) oss << "\n" << std::string(static_cast<size_t>(d * indent), ' ');
    };

    if (v.is_array()) {
        const auto& arr = std::get<JsonArray>(v.data);
        oss << '[';
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) oss << ',';
            pad(depth + 1);
            stringify_impl(arr[i], oss, indent, depth + 1);
        }
        if (!arr.empty()) pad(depth);
        oss << ']';
        return;
    }

    const auto& obj = std::get<JsonObject>(v.data);
    oss << '{';
    size_t idx = 0;
    for (const auto& [k, val] : obj) {
        if (idx++ > 0) oss << ',';
        pad(depth + 1);
        write_escaped(oss, k);
        oss << (indent >= 0 ? ": " : ":");
        stringify_impl(val, oss, indent, depth + 1);
    }
    if (!obj.empty()) pad(depth);
    oss << '}';
}

} // namespace

JsonValue JsonValue::parse(const std::string& text) {
    JsonParser p(text);
    return p.parse();
}

std::string JsonValue::stringify(int indent) const {
    std::ostringstream oss;
    stringify_impl(*this, oss, indent, 0);
    return oss.str();
}

} // namespace rex

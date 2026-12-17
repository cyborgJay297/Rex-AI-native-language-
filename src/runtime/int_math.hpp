#pragma once

#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>

namespace rex {

inline bool checked_i64_add(int64_t a, int64_t b, int64_t& out) noexcept {
    constexpr int64_t min = std::numeric_limits<int64_t>::min();
    constexpr int64_t max = std::numeric_limits<int64_t>::max();
    if ((b > 0 && a > max - b) || (b < 0 && a < min - b)) return false;
    out = a + b;
    return true;
}

inline bool checked_i64_sub(int64_t a, int64_t b, int64_t& out) noexcept {
    constexpr int64_t min = std::numeric_limits<int64_t>::min();
    constexpr int64_t max = std::numeric_limits<int64_t>::max();
    if ((b < 0 && a > max + b) || (b > 0 && a < min + b)) return false;
    out = a - b;
    return true;
}

inline bool checked_i64_mul(int64_t a, int64_t b, int64_t& out) noexcept {
    constexpr int64_t min = std::numeric_limits<int64_t>::min();
    constexpr int64_t max = std::numeric_limits<int64_t>::max();
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if ((a == -1 && b == min) || (b == -1 && a == min)) return false;
    if (a > 0) {
        if ((b > 0 && a > max / b) || (b < 0 && b < min / a)) return false;
    } else {
        if ((b > 0 && a < min / b) || (b < 0 && a < max / b)) return false;
    }
    out = a * b;
    return true;
}

inline bool checked_i64_div(int64_t a, int64_t b, int64_t& out) noexcept {
    constexpr int64_t min = std::numeric_limits<int64_t>::min();
    if (b == 0 || (a == min && b == -1)) return false;
    out = a / b;
    return true;
}

inline bool checked_i64_mod(int64_t a, int64_t b, int64_t& out) noexcept {
    constexpr int64_t min = std::numeric_limits<int64_t>::min();
    if (b == 0) return false;
    out = (a == min && b == -1) ? 0 : a % b;
    return true;
}

inline bool checked_i64_neg(int64_t a, int64_t& out) noexcept {
    constexpr int64_t min = std::numeric_limits<int64_t>::min();
    if (a == min) return false;
    out = -a;
    return true;
}

inline bool checked_i64_abs(int64_t a, int64_t& out) noexcept {
    if (a == std::numeric_limits<int64_t>::min()) return false;
    out = a < 0 ? -a : a;
    return true;
}

inline bool checked_double_to_i64(double v, int64_t& out) noexcept {
    if (!std::isfinite(v)) return false;
    double t = std::trunc(v);
    // -2^63 and +2^63 are exact in IEEE-754 double; INT64_MAX (2^63 - 1) is not.
    constexpr double kMin = -9223372036854775808.0;
    constexpr double kMaxExclusive = 9223372036854775808.0;
    if (t < kMin || t >= kMaxExclusive) return false;
    out = static_cast<int64_t>(t);
    return true;
}

inline bool checked_double_to_u64(double v, uint64_t& out) noexcept {
    if (!std::isfinite(v)) return false;
    double t = std::trunc(v);
    constexpr double kMaxExclusive = 18446744073709551616.0;
    if (t < 0.0 || t >= kMaxExclusive) return false;
    out = static_cast<uint64_t>(t);
    return true;
}

inline bool checked_u64_add(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

inline bool checked_u64_sub(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > a) return false;
    out = a - b;
    return true;
}

inline bool checked_u64_mul(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

enum class ParseNumStatus { Ok, Invalid, OutOfRange };

inline std::string_view trim_ascii_ws(std::string_view s) noexcept {
    auto is_ws = [](char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
    };
    while (!s.empty() && is_ws(s.front())) s.remove_prefix(1);
    while (!s.empty() && is_ws(s.back())) s.remove_suffix(1);
    return s;
}

// Strict decimal i64 parser (optional leading/trailing ASCII whitespace and sign).
// Rejects trailing characters, hex prefixes (0x), floats, and exponents.
inline ParseNumStatus parse_decimal_i64(std::string_view s, int64_t& out) noexcept {
    s = trim_ascii_ws(s);
    if (s.empty()) return ParseNumStatus::Invalid;
    size_t digit_start = 0;
    if (s[0] == '+' || s[0] == '-') {
        digit_start = 1;
        if (s.size() == 1) return ParseNumStatus::Invalid;
    }
    for (size_t i = digit_start; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') return ParseNumStatus::Invalid;
    }
    if (s[0] == '+') s.remove_prefix(1);
    int64_t val = 0;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), val, 10);
    if (ec == std::errc::result_out_of_range) return ParseNumStatus::OutOfRange;
    if (ec != std::errc{} || end != s.data() + s.size()) return ParseNumStatus::Invalid;
    out = val;
    return ParseNumStatus::Ok;
}

// Strict decimal f64 parser (optional leading/trailing ASCII whitespace and sign).
// Accepts IEEE-754 subnormals (unlike libstdc++ std::stod, which throws on ERANGE
// underflow) while rejecting hex floats, inf/nan, trailing garbage, and overflow.
inline ParseNumStatus parse_decimal_f64(std::string_view s, double& out) {
    s = trim_ascii_ws(s);
    if (s.empty()) return ParseNumStatus::Invalid;
    size_t i = 0;
    if (s[i] == '+' || s[i] == '-') ++i;
    size_t int_digits = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') { ++i; ++int_digits; }
    size_t frac_digits = 0;
    if (i < s.size() && s[i] == '.') {
        ++i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') { ++i; ++frac_digits; }
    }
    if (int_digits == 0 && frac_digits == 0) return ParseNumStatus::Invalid;
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        size_t exp_digits = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') { ++i; ++exp_digits; }
        if (exp_digits == 0) return ParseNumStatus::Invalid;
    }
    if (i != s.size()) return ParseNumStatus::Invalid;

    std::string buf(s);
    errno = 0;
    char* end = nullptr;
    double val = std::strtod(buf.c_str(), &end);
    if (end != buf.c_str() + buf.size()) return ParseNumStatus::Invalid;
    if ((errno == ERANGE && (val == HUGE_VAL || val == -HUGE_VAL)) || !std::isfinite(val)) {
        return ParseNumStatus::OutOfRange;
    }
    out = val;
    return ParseNumStatus::Ok;
}

} // namespace rex

#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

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

} // namespace rex

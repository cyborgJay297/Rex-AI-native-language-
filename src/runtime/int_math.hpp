#pragma once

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

} // namespace rex

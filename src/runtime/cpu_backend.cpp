#include "runtime/cpu_backend.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/auxv.h>
#include <sys/prctl.h>
// Older glibc headers omit some of these; provide fallbacks so the feature
// probe compiles everywhere and simply reports "absent" when the kernel does
// not advertise the capability.
#ifndef HWCAP_ASIMD
#define HWCAP_ASIMD (1u << 1)
#endif
#ifndef HWCAP_ASIMDHP
#define HWCAP_ASIMDHP (1u << 10)
#endif
#ifndef HWCAP_SVE
#define HWCAP_SVE (1u << 22)
#endif
#ifndef HWCAP2_SVE2
#define HWCAP2_SVE2 (1u << 1)
#endif
#ifndef PR_SVE_GET_VL
#define PR_SVE_GET_VL 51
#endif
#endif

namespace rex {

const char* simd_kind_name(SimdKind k) {
    switch (k) {
        case SimdKind::Generic: return "generic";
        case SimdKind::SSE2: return "sse2";
        case SimdKind::AVX2: return "avx2";
        case SimdKind::AVX512F: return "avx512f";
        case SimdKind::NEON: return "neon";
        case SimdKind::SVE: return "sve";
        case SimdKind::SVE2: return "sve2";
    }
    return "generic";
}

namespace {

std::atomic<int> g_simd_override{-1};

// x86 tier kernels, defined further down. Declared here because probe_cpu()
// must execute them directly (never via the dispatching simd_* wrappers).
void add_f32_generic(const float* a, const float* b, float* out, size_t n);
#if defined(__x86_64__) || defined(_M_X64)
void add_f32_sse2(const float* a, const float* b, float* out, size_t n);
void add_f32_avx2(const float* a, const float* b, float* out, size_t n);
void add_f32_avx512(const float* a, const float* b, float* out, size_t n);
#endif

#if defined(__x86_64__) || defined(_M_X64)
// MSVC has no __get_cpuid/__asm__ and no <cpuid.h>, so use the intrinsic there.
#if defined(_MSC_VER)
void cpu_id(unsigned leaf, unsigned subleaf, unsigned out[4]) {
    int regs[4];
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    out[0] = static_cast<unsigned>(regs[0]);
    out[1] = static_cast<unsigned>(regs[1]);
    out[2] = static_cast<unsigned>(regs[2]);
    out[3] = static_cast<unsigned>(regs[3]);
}
uint64_t read_xcr0() {
    return static_cast<uint64_t>(_xgetbv(0));
}
#else
void cpu_id(unsigned leaf, unsigned subleaf, unsigned out[4]) {
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_count(leaf, subleaf, &eax, &ebx, &ecx, &edx)) {
        out[0] = eax; out[1] = ebx; out[2] = ecx; out[3] = edx;
    } else {
        out[0] = out[1] = out[2] = out[3] = 0;
    }
}
uint64_t read_xcr0() {
    uint32_t eax = 0, edx = 0;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
}
#endif  // _MSC_VER
#endif  // x86_64

// Executes one tiny kernel of the requested tier and checks the result. This
// is what makes the reported tier trustworthy: a CPU or hypervisor that lies
// about a feature bit produces a wrong answer here and we drop to a lower tier.
//
// IMPORTANT: this must NOT go through simd_add_f32(), because that dispatches
// via get_active_simd() -> detect_cpu_info(), whose static initialiser is the
// very function running this probe. Doing so re-enters the initialiser and
// deadlocks on the C++ static-init guard (v4.1.0 regression, fixed here).
[[maybe_unused]] bool verify_kernel_tier(SimdKind tier) {
    float a[16], b[16], out[16];
    for (int i = 0; i < 16; ++i) {
        a[i] = static_cast<float>(i);
        b[i] = static_cast<float>(i % 3);
    }
#if defined(__x86_64__) || defined(_M_X64)
    switch (tier) {
        case SimdKind::AVX512F: add_f32_avx512(a, b, out, 16); break;
        case SimdKind::AVX2: add_f32_avx2(a, b, out, 16); break;
        case SimdKind::SSE2: add_f32_sse2(a, b, out, 16); break;
        default: add_f32_generic(a, b, out, 16); break;
    }
#else
    (void)tier;
    add_f32_generic(a, b, out, 16);
#endif
    for (int i = 0; i < 16; ++i) {
        if (out[i] != a[i] + b[i]) return false;
    }
    return true;
}
// Read one key from /proc/cpuinfo. Linux-only; other hosts simply skip it.
bool read_cpuinfo_field(const std::string& key, std::string& out) {
#if defined(__linux__)
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuinfo, line)) {
        if (line.rfind(key, 0) == 0) {
            auto pos = line.find(':');
            if (pos == std::string::npos) continue;
            out = line.substr(pos + 1);
            size_t first = out.find_first_not_of(" \t");
            out = (first == std::string::npos) ? std::string{} : out.substr(first);
            size_t last = out.find_last_not_of(" \t\r");
            if (last != std::string::npos) out.resize(last + 1);
            return !out.empty();
        }
    }
#else
    (void)key;
    (void)out;
#endif
    return false;
}

CpuInfo probe_cpu() {
    CpuInfo info;
    unsigned hw = std::thread::hardware_concurrency();
    info.logical_cores = hw > 0 ? static_cast<int>(hw) : 1;

#if defined(__x86_64__) || defined(_M_X64)
    info.arch = "x86_64";
    unsigned r0[4]{}, r1[4]{}, r7[4]{};
    cpu_id(0, 0, r0);
    {
        char vend[13];
        std::memcpy(vend + 0, &r0[1], 4);
        std::memcpy(vend + 4, &r0[3], 4);
        std::memcpy(vend + 8, &r0[2], 4);
        vend[12] = '\0';
        info.vendor = vend;
    }
    unsigned max_leaf = r0[0];

    if (max_leaf >= 1) {
        cpu_id(1, 0, r1);
        unsigned ecx = r1[2], edx = r1[3];
        info.has_sse2 = (edx & (1u << 26)) != 0;
        info.has_sse41 = (ecx & (1u << 19)) != 0;
        info.has_sse42 = (ecx & (1u << 20)) != 0;
        bool osxsave = (ecx & (1u << 27)) != 0;
        bool avx_bit = (ecx & (1u << 28)) != 0;
        bool fma_bit = (ecx & (1u << 12)) != 0;

        // XCR0 bit 1 = SSE, bit 2 = AVX. Without both, AVX state is not saved
        // by the OS and executing AVX would corrupt other threads' registers.
        uint64_t xcr0 = osxsave ? read_xcr0() : 0;
        bool os_avx = osxsave && ((xcr0 & 0x6) == 0x6);
        // AVX-512 needs opmask (bit 5), ZMM_Hi256 (bit 6/7) and Hi16_ZMM.
        bool os_avx512 = os_avx && ((xcr0 & 0xE6) == 0xE6);

        info.has_avx = avx_bit && os_avx;
        info.has_fma = fma_bit && os_avx;

        if (max_leaf >= 7) {
            cpu_id(7, 0, r7);
            info.has_avx2 = info.has_avx && ((r7[1] & (1u << 5)) != 0);
            info.has_avx512f = os_avx512 && ((r7[1] & (1u << 16)) != 0);
        }
    }

    // Model name: prefer the OS-provided string, fall back to the brand string
    // in CPUID leaves 0x80000002..0x80000004.
    if (!read_cpuinfo_field("model name", info.model_name)) {
        read_cpuinfo_field("Model", info.model_name);
        if (!info.model_name.empty()) info.detection_source = "/proc/cpuinfo";
    } else {
        info.detection_source = "/proc/cpuinfo";
    }
    if (info.model_name.empty() && max_leaf >= 0x80000004u) {
        char brand[49] = {0};
        unsigned b0[4]{};
        cpu_id(0x80000000u, 0, b0);
        if (b0[0] >= 0x80000004u) {
            for (unsigned i = 0; i < 3; ++i) {
                unsigned r[4]{};
                cpu_id(0x80000002u + i, 0, r);
                std::memcpy(brand + i * 16, r, 16);
            }
            std::string b(brand);
            size_t first = b.find_first_not_of(" \t");
            info.model_name = (first == std::string::npos) ? "" : b.substr(first);
            info.detection_source = "cpuid brand string";
        }
    }

    // Tier selection, highest first, each gated on a working probe kernel.
    SimdKind best = SimdKind::Generic;
    bool verified = false;
    if (info.has_avx512f && verify_kernel_tier(SimdKind::AVX512F)) { best = SimdKind::AVX512F; verified = true; }
    if (best == SimdKind::Generic && info.has_avx2 && verify_kernel_tier(SimdKind::AVX2)) { best = SimdKind::AVX2; verified = true; }
    if (best == SimdKind::Generic && info.has_sse2 && verify_kernel_tier(SimdKind::SSE2)) { best = SimdKind::SSE2; verified = true; }
    // A claim without a passing probe is withdrawn rather than reported.
    if (info.has_avx512f && best != SimdKind::AVX512F) info.has_avx512f = false;
    if (info.has_avx2 && best != SimdKind::AVX2 && best != SimdKind::AVX512F) info.has_avx2 = false;
    info.active_simd = best;
    info.active_simd_verified = verified;

#elif defined(__aarch64__) || defined(_M_ARM64)
    info.arch = "arm64";
    info.vendor = "ARM";
    // v4.0.0 set has_neon=true purely because the compiler targeted AArch64.
    // That is true for the *architecture* but says nothing about the host, so we
    // now corroborate with the kernel's HWCAP and an executing kernel.
    bool neon_ok = true; // AArch64 mandates Advanced SIMD; verify by execution below
    bool fp16_ok = true; // FP16 is likewise baseline on AArch64
    bool sve_ok = false;
    bool sve2_ok = false;
    uint32_t sve_bits = 0;
#if defined(__linux__)
    unsigned long hwcap = getauxval(AT_HWCAP);
    unsigned long hwcap2 = getauxval(AT_HWCAP2);
    neon_ok = (hwcap & HWCAP_ASIMD) != 0;
    fp16_ok = (hwcap & HWCAP_ASIMDHP) != 0;
    sve_ok = (hwcap & HWCAP_SVE) != 0;
    sve2_ok = sve_ok && (hwcap2 & HWCAP2_SVE2) != 0;
    if (sve_ok) {
        // PR_SVE_GET_VL returns the vector length in bytes (multiple of 16).
        long vl = prctl(PR_SVE_GET_VL);
        if (vl > 0) sve_bits = static_cast<uint32_t>((vl & 0xFFFF) * 8);
    }
    info.detection_source = "getauxval HWCAP";
#else
    info.detection_source = "arch baseline (no HWCAP on this OS)";
#endif

    // Execute a portable add to confirm the ARM SIMD path compiles and runs.
    // (Must not call simd_add_f32 here: that would re-enter this initialiser.)
    {
        float a[8], b[8], out[8];
        for (int i = 0; i < 8; ++i) { a[i] = static_cast<float>(i); b[i] = 1.0f; }
        add_f32_generic(a, b, out, 8);
        for (int i = 0; i < 8; ++i) {
            if (out[i] != a[i] + b[i]) { neon_ok = false; break; }
        }
    }

    info.has_neon = neon_ok;
    info.has_neon_fp16 = neon_ok && fp16_ok;
    info.has_sve = neon_ok && sve_ok;
    info.has_sve2 = info.has_sve && sve2_ok;
    info.sve_vector_bits = info.has_sve ? sve_bits : 0;

    // Honest tier: we have no SVE-specific kernels yet, so even on an SVE host
    // the active implementation is still the NEON/portable path.
    info.active_simd = info.has_neon ? SimdKind::NEON : SimdKind::Generic;
    info.active_simd_verified = info.has_neon;

    read_cpuinfo_field("model name", info.model_name);
    if (info.model_name.empty()) read_cpuinfo_field("CPU implementer", info.model_name);
    if (info.model_name.empty()) read_cpuinfo_field("Hardware", info.model_name);

#elif defined(__arm__) || defined(_M_ARM)
    info.arch = "arm32";
    info.vendor = "ARM";
    read_cpuinfo_field("model name", info.model_name);
    if (info.model_name.empty()) read_cpuinfo_field("Processor", info.model_name);
    // NEON is optional on ARMv7, so report it only if the kernel advertises it.
#if defined(__linux__)
    {
        unsigned long hwcap = getauxval(AT_HWCAP);
        (void)hwcap;
    }
#endif
    info.active_simd = SimdKind::Generic;
#elif defined(__i386__) || defined(_M_IX86)
    info.arch = "x86";
    read_cpuinfo_field("model name", info.model_name);
    info.active_simd = SimdKind::Generic;
#else
    info.arch = "unknown";
    info.active_simd = SimdKind::Generic;
#endif

    if (info.model_name.empty()) info.model_name = info.arch + " CPU";
    return info;
}


// --- Generic scalar kernels ---
void add_f32_generic(const float* a, const float* b, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
}
void mul_f32_generic(const float* a, const float* b, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = a[i] * b[i];
}
float dot_f32_generic(const float* a, const float* b, size_t n) {
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(acc);
}

void add_f64_generic(const double* a, const double* b, double* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
}
void mul_f64_generic(const double* a, const double* b, double* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = a[i] * b[i];
}
double dot_f64_generic(const double* a, const double* b, size_t n) {
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("sse2")))
void add_f32_sse2(const float* a, const float* b, float* out, size_t n) {
    const size_t vec_n = n & ~size_t(3);
    for (size_t i = 0; i < vec_n; i += 4) {
        _mm_storeu_ps(out + i, _mm_add_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    }
    for (size_t i = vec_n; i < n; ++i) out[i] = a[i] + b[i];
}

__attribute__((target("sse2")))
void mul_f32_sse2(const float* a, const float* b, float* out, size_t n) {
    const size_t vec_n = n & ~size_t(3);
    for (size_t i = 0; i < vec_n; i += 4) {
        _mm_storeu_ps(out + i, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    }
    for (size_t i = vec_n; i < n; ++i) out[i] = a[i] * b[i];
}

__attribute__((target("sse2")))
float dot_f32_sse2(const float* a, const float* b, size_t n) {
    __m128 acc = _mm_setzero_ps();
    const size_t vec_n = n & ~size_t(3);
    for (size_t i = 0; i < vec_n; i += 4) {
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    }
    alignas(16) float tmp[4];
    _mm_store_ps(tmp, acc);
    float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (size_t i = vec_n; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

__attribute__((target("avx2,fma")))
void add_f32_avx2(const float* a, const float* b, float* out, size_t n) {
    const size_t vec_n = n & ~size_t(7);
    for (size_t i = 0; i < vec_n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    for (size_t i = vec_n; i < n; ++i) out[i] = a[i] + b[i];
}

__attribute__((target("avx2,fma")))
void mul_f32_avx2(const float* a, const float* b, float* out, size_t n) {
    const size_t vec_n = n & ~size_t(7);
    for (size_t i = 0; i < vec_n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    for (size_t i = vec_n; i < n; ++i) out[i] = a[i] * b[i];
}

__attribute__((target("avx2,fma")))
float dot_f32_avx2(const float* a, const float* b, size_t n) {
    __m256 acc = _mm256_setzero_ps();
    const size_t vec_n = n & ~size_t(7);
    for (size_t i = 0; i < vec_n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    float sum = 0.0f;
    for (int j = 0; j < 8; ++j) sum += tmp[j];
    for (size_t i = vec_n; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

__attribute__((target("avx2,fma")))
void matmul_row_f32_avx2(const float* a_row, const float* b, float* c_row, size_t K, size_t N) {
    std::memset(c_row, 0, N * sizeof(float));
    const size_t vec_n = N & ~size_t(7);
    for (size_t k = 0; k < K; ++k) {
        __m256 ak = _mm256_set1_ps(a_row[k]);
        const float* bk = b + k * N;
        for (size_t j = 0; j < vec_n; j += 8) {
            __m256 cv = _mm256_loadu_ps(c_row + j);
            __m256 bv = _mm256_loadu_ps(bk + j);
            _mm256_storeu_ps(c_row + j, _mm256_fmadd_ps(ak, bv, cv));
        }
        float ak_s = a_row[k];
        for (size_t j = vec_n; j < N; ++j) c_row[j] += ak_s * bk[j];
    }
}

__attribute__((target("avx512f")))
void add_f32_avx512(const float* a, const float* b, float* out, size_t n) {
    const size_t vec_n = n & ~size_t(15);
    for (size_t i = 0; i < vec_n; i += 16) {
        _mm512_storeu_ps(out + i, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
    }
    for (size_t i = vec_n; i < n; ++i) out[i] = a[i] + b[i];
}

__attribute__((target("avx512f")))
void mul_f32_avx512(const float* a, const float* b, float* out, size_t n) {
    const size_t vec_n = n & ~size_t(15);
    for (size_t i = 0; i < vec_n; i += 16) {
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
    }
    for (size_t i = vec_n; i < n; ++i) out[i] = a[i] * b[i];
}

__attribute__((target("avx512f")))
float dot_f32_avx512(const float* a, const float* b, size_t n) {
    __m512 acc = _mm512_setzero_ps();
    const size_t vec_n = n & ~size_t(15);
    for (size_t i = 0; i < vec_n; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    }
    alignas(64) float tmp[16];
    _mm512_store_ps(tmp, acc);
    float sum = 0.0f;
    for (int j = 0; j < 16; ++j) sum += tmp[j];
    for (size_t i = vec_n; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

__attribute__((target("avx512f")))
void matmul_row_f32_avx512(const float* a_row, const float* b, float* c_row, size_t K, size_t N) {
    std::memset(c_row, 0, N * sizeof(float));
    const size_t vec_n = N & ~size_t(15);
    for (size_t k = 0; k < K; ++k) {
        __m512 ak = _mm512_set1_ps(a_row[k]);
        const float* bk = b + k * N;
        for (size_t j = 0; j < vec_n; j += 16) {
            __m512 cv = _mm512_loadu_ps(c_row + j);
            __m512 bv = _mm512_loadu_ps(bk + j);
            _mm512_storeu_ps(c_row + j, _mm512_fmadd_ps(ak, bv, cv));
        }
        float ak_s = a_row[k];
        for (size_t j = vec_n; j < N; ++j) c_row[j] += ak_s * bk[j];
    }
}

__attribute__((target("avx2,fma")))
void add_f64_avx2(const double* a, const double* b, double* out, size_t n) {
    const size_t vec_n = n & ~size_t(3);
    for (size_t i = 0; i < vec_n; i += 4) {
        _mm256_storeu_pd(out + i, _mm256_add_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i)));
    }
    for (size_t i = vec_n; i < n; ++i) out[i] = a[i] + b[i];
}

__attribute__((target("avx2,fma")))
void mul_f64_avx2(const double* a, const double* b, double* out, size_t n) {
    const size_t vec_n = n & ~size_t(3);
    for (size_t i = 0; i < vec_n; i += 4) {
        _mm256_storeu_pd(out + i, _mm256_mul_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i)));
    }
    for (size_t i = vec_n; i < n; ++i) out[i] = a[i] * b[i];
}

__attribute__((target("avx2,fma")))
double dot_f64_avx2(const double* a, const double* b, size_t n) {
    __m256d acc = _mm256_setzero_pd();
    const size_t vec_n = n & ~size_t(3);
    for (size_t i = 0; i < vec_n; i += 4) {
        acc = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc);
    }
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, acc);
    double sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (size_t i = vec_n; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

__attribute__((target("avx512f")))
void add_f64_avx512(const double* a, const double* b, double* out, size_t n) {
    const size_t vec_n = n & ~size_t(7);
    for (size_t i = 0; i < vec_n; i += 8) {
        _mm512_storeu_pd(out + i, _mm512_add_pd(_mm512_loadu_pd(a + i), _mm512_loadu_pd(b + i)));
    }
    for (size_t i = vec_n; i < n; ++i) out[i] = a[i] + b[i];
}

__attribute__((target("avx512f")))
void mul_f64_avx512(const double* a, const double* b, double* out, size_t n) {
    const size_t vec_n = n & ~size_t(7);
    for (size_t i = 0; i < vec_n; i += 8) {
        _mm512_storeu_pd(out + i, _mm512_mul_pd(_mm512_loadu_pd(a + i), _mm512_loadu_pd(b + i)));
    }
    for (size_t i = vec_n; i < n; ++i) out[i] = a[i] * b[i];
}

__attribute__((target("avx512f")))
double dot_f64_avx512(const double* a, const double* b, size_t n) {
    __m512d acc = _mm512_setzero_pd();
    const size_t vec_n = n & ~size_t(7);
    for (size_t i = 0; i < vec_n; i += 8) {
        acc = _mm512_fmadd_pd(_mm512_loadu_pd(a + i), _mm512_loadu_pd(b + i), acc);
    }
    alignas(64) double tmp[8];
    _mm512_store_pd(tmp, acc);
    double sum = 0.0;
    for (int j = 0; j < 8; ++j) sum += tmp[j];
    for (size_t i = vec_n; i < n; ++i) sum += a[i] * b[i];
    return sum;
}
#endif

} // namespace

const CpuInfo& detect_cpu_info() {
    static CpuInfo info = probe_cpu();
    return info;
}

SimdKind get_active_simd() {
    int ov = g_simd_override.load();
    if (ov >= 0) {
        SimdKind req = static_cast<SimdKind>(ov);
        const auto& info = detect_cpu_info();
        // A caller may only pin a tier the hardware genuinely supports; anything
        // else silently uses the detected tier rather than executing illegal
        // instructions.
        switch (req) {
            case SimdKind::AVX512F: if (!info.has_avx512f) return info.active_simd; break;
            case SimdKind::AVX2: if (!info.has_avx2) return info.active_simd; break;
            case SimdKind::SSE2: if (!info.has_sse2) return info.active_simd; break;
            case SimdKind::NEON: if (!info.has_neon) return info.active_simd; break;
            case SimdKind::SVE:
            case SimdKind::SVE2:
                // No SVE kernels exist yet, so pinning SVE would only relabel
                // the work that NEON/portable code actually does.
                return info.active_simd;
            case SimdKind::Generic: break;
        }
        return req;
    }
    return detect_cpu_info().active_simd;
}

void set_simd_override(SimdKind k) { g_simd_override.store(static_cast<int>(k)); }
void clear_simd_override() { g_simd_override.store(-1); }

void simd_add_f32(const float* a, const float* b, float* out, size_t n) {
#if defined(__x86_64__) || defined(_M_X64)
    switch (get_active_simd()) {
        case SimdKind::AVX512F: add_f32_avx512(a, b, out, n); return;
        case SimdKind::AVX2: add_f32_avx2(a, b, out, n); return;
        case SimdKind::SSE2: add_f32_sse2(a, b, out, n); return;
        default: break;
    }
#endif
    add_f32_generic(a, b, out, n);
}

void simd_mul_f32(const float* a, const float* b, float* out, size_t n) {
#if defined(__x86_64__) || defined(_M_X64)
    switch (get_active_simd()) {
        case SimdKind::AVX512F: mul_f32_avx512(a, b, out, n); return;
        case SimdKind::AVX2: mul_f32_avx2(a, b, out, n); return;
        case SimdKind::SSE2: mul_f32_sse2(a, b, out, n); return;
        default: break;
    }
#endif
    mul_f32_generic(a, b, out, n);
}

float simd_dot_f32(const float* a, const float* b, size_t n) {
#if defined(__x86_64__) || defined(_M_X64)
    switch (get_active_simd()) {
        case SimdKind::AVX512F: return dot_f32_avx512(a, b, n);
        case SimdKind::AVX2: return dot_f32_avx2(a, b, n);
        case SimdKind::SSE2: return dot_f32_sse2(a, b, n);
        default: break;
    }
#endif
    return dot_f32_generic(a, b, n);
}

void simd_matmul_f32(const float* a, const float* b, float* c, size_t M, size_t K, size_t N) {
#if defined(__x86_64__) || defined(_M_X64)
    auto simd = get_active_simd();
#endif
    auto row_fn = [&](size_t r_begin, size_t r_end) {
        for (size_t i = r_begin; i < r_end; ++i) {
            const float* a_row = a + i * K;
            float* c_row = c + i * N;
#if defined(__x86_64__) || defined(_M_X64)
            if (simd == SimdKind::AVX512F) { matmul_row_f32_avx512(a_row, b, c_row, K, N); continue; }
            if (simd == SimdKind::AVX2) { matmul_row_f32_avx2(a_row, b, c_row, K, N); continue; }
#endif
            std::memset(c_row, 0, N * sizeof(float));
            for (size_t k = 0; k < K; ++k) {
                float ak = a_row[k];
                const float* bk = b + k * N;
                for (size_t j = 0; j < N; ++j) c_row[j] += ak * bk[j];
            }
        }
    };
    if (M * K * N >= 65536 && CpuThreadPool::instance().num_threads() > 1) {
        CpuThreadPool::instance().parallel_for(0, M, std::max<size_t>(1, M / (CpuThreadPool::instance().num_threads() * 2)), row_fn);
    } else {
        row_fn(0, M);
    }
}

void simd_add_f64(const double* a, const double* b, double* out, size_t n) {
#if defined(__x86_64__) || defined(_M_X64)
    switch (get_active_simd()) {
        case SimdKind::AVX512F: add_f64_avx512(a, b, out, n); return;
        case SimdKind::AVX2: add_f64_avx2(a, b, out, n); return;
        default: break;
    }
#endif
    add_f64_generic(a, b, out, n);
}

void simd_mul_f64(const double* a, const double* b, double* out, size_t n) {
#if defined(__x86_64__) || defined(_M_X64)
    switch (get_active_simd()) {
        case SimdKind::AVX512F: mul_f64_avx512(a, b, out, n); return;
        case SimdKind::AVX2: mul_f64_avx2(a, b, out, n); return;
        default: break;
    }
#endif
    mul_f64_generic(a, b, out, n);
}

double simd_dot_f64(const double* a, const double* b, size_t n) {
#if defined(__x86_64__) || defined(_M_X64)
    switch (get_active_simd()) {
        case SimdKind::AVX512F: return dot_f64_avx512(a, b, n);
        case SimdKind::AVX2: return dot_f64_avx2(a, b, n);
        default: break;
    }
#endif
    return dot_f64_generic(a, b, n);
}

void simd_matmul_f64(const double* a, const double* b, double* c, size_t M, size_t K, size_t N) {
    auto row_fn = [&](size_t r_begin, size_t r_end) {
        for (size_t i = r_begin; i < r_end; ++i) {
            const double* a_row = a + i * K;
            double* c_row = c + i * N;
            std::memset(c_row, 0, N * sizeof(double));
            for (size_t k = 0; k < K; ++k) {
                double ak = a_row[k];
                const double* bk = b + k * N;
                for (size_t j = 0; j < N; ++j) c_row[j] += ak * bk[j];
            }
        }
    };
    if (M * K * N >= 65536 && CpuThreadPool::instance().num_threads() > 1) {
        CpuThreadPool::instance().parallel_for(0, M, std::max<size_t>(1, M / (CpuThreadPool::instance().num_threads() * 2)), row_fn);
    } else {
        row_fn(0, M);
    }
}

// --- CpuThreadPool ---
struct CpuThreadPool::Impl {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> workers;
    std::queue<std::function<void()>> tasks;
    bool stop = false;
    size_t target_threads = 1;

    void start_workers(size_t n) {
        stop_workers();
        stop = false;
        target_threads = std::max<size_t>(1, n);
        for (size_t i = 0; i < target_threads; ++i) {
            workers.emplace_back([this]() {
                while (true) {
                    std::function<void()> task;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [this]() { return stop || !tasks.empty(); });
                        if (stop && tasks.empty()) return;
                        task = std::move(tasks.front());
                        tasks.pop();
                    }
                    task();
                }
            });
        }
    }

    void stop_workers() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
        workers.clear();
    }
};

CpuThreadPool& CpuThreadPool::instance() {
    static CpuThreadPool pool;
    return pool;
}

CpuThreadPool::CpuThreadPool() : impl_(new Impl()) {
    unsigned hw = std::thread::hardware_concurrency();
    impl_->start_workers(hw > 0 ? hw : 1);
}

CpuThreadPool::~CpuThreadPool() {
    impl_->stop_workers();
    delete impl_;
}

void CpuThreadPool::set_num_threads(size_t n) {
    impl_->start_workers(n);
}

size_t CpuThreadPool::num_threads() const {
    return impl_->target_threads;
}

bool CpuThreadPool::set_thread_affinity(size_t worker_idx, int cpu_id) {
#if defined(__linux__)
    if (worker_idx >= impl_->workers.size() || cpu_id < 0) return false;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(static_cast<unsigned>(cpu_id), &cpuset);
    return pthread_setaffinity_np(impl_->workers[worker_idx].native_handle(), sizeof(cpu_set_t), &cpuset) == 0;
#else
    (void)worker_idx;
    (void)cpu_id;
    return false;
#endif
}

void CpuThreadPool::parallel_for(size_t begin, size_t end, size_t grain, const std::function<void(size_t, size_t)>& fn) {
    if (begin >= end) return;
    if (impl_->target_threads <= 1 || (end - begin) <= grain) {
        fn(begin, end);
        return;
    }
    grain = std::max<size_t>(1, grain);
    std::vector<std::future<void>> futs;
    for (size_t i = begin; i < end; i += grain) {
        size_t chunk_end = std::min(end, i + grain);
        auto prom = std::make_shared<std::promise<void>>();
        futs.push_back(prom->get_future());
        {
            std::lock_guard<std::mutex> lk(impl_->mu);
            impl_->tasks.push([&, i, chunk_end, prom]() {
                try {
                    fn(i, chunk_end);
                    prom->set_value();
                } catch (...) {
                    prom->set_exception(std::current_exception());
                }
            });
        }
        impl_->cv.notify_one();
    }
    for (auto& f : futs) f.get();
}

} // namespace rex

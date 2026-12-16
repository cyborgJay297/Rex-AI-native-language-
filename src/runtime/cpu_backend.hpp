#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace rex {

enum class SimdKind : uint8_t {
    Generic = 0,
    SSE2 = 1,
    AVX2 = 2,
    AVX512F = 3,
    NEON = 4,
    SVE = 5,
    SVE2 = 6
};

const char* simd_kind_name(SimdKind k);

struct CpuInfo {
    std::string arch;
    std::string vendor;
    std::string model_name;
    int logical_cores = 1;
    int numa_nodes = 1;
    bool has_sse2 = false;
    bool has_sse41 = false;
    bool has_sse42 = false;
    bool has_avx = false;
    bool has_avx2 = false;
    bool has_fma = false;
    bool has_avx512f = false;
    bool has_neon = false;
    bool has_neon_fp16 = false;
    bool has_sve = false;
    bool has_sve2 = false;
    uint32_t sve_vector_bits = 0; // 0 when unavailable
    SimdKind active_simd = SimdKind::Generic;
    // True when the reported ISA tier was established by executing a probe
    // kernel rather than by trusting a compile-time macro alone.
    bool active_simd_verified = false;
    std::string detection_source; // where the vendor/model strings came from
};

const CpuInfo& detect_cpu_info();
SimdKind get_active_simd();
void set_simd_override(SimdKind k); // For testing/benchmarking specific ISA tiers safely
void clear_simd_override();

// Multi-ISA dispatched kernels
void simd_add_f32(const float* a, const float* b, float* out, size_t n);
void simd_mul_f32(const float* a, const float* b, float* out, size_t n);
float simd_dot_f32(const float* a, const float* b, size_t n);
void simd_matmul_f32(const float* a, const float* b, float* c, size_t M, size_t K, size_t N);

void simd_add_f64(const double* a, const double* b, double* out, size_t n);
void simd_mul_f64(const double* a, const double* b, double* out, size_t n);
double simd_dot_f64(const double* a, const double* b, size_t n);
void simd_matmul_f64(const double* a, const double* b, double* c, size_t M, size_t K, size_t N);

// Configurable CPU ThreadPool
class CpuThreadPool {
public:
    static CpuThreadPool& instance();

    void set_num_threads(size_t n);
    size_t num_threads() const;
    bool set_thread_affinity(size_t worker_idx, int cpu_id);
    void parallel_for(size_t begin, size_t end, size_t grain, const std::function<void(size_t, size_t)>& fn);

private:
    CpuThreadPool();
    ~CpuThreadPool();
    struct Impl;
    Impl* impl_;
};

} // namespace rex

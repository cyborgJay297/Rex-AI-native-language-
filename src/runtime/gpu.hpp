#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rex {

enum class BackendKind {
    CPU,
    CUDA,
    ROCm,
    Vulkan,
    SYCL,
    OpenCL
};

std::string backend_name(BackendKind kind);
BackendKind parse_backend(const std::string& name);

struct DeviceSpec {
    BackendKind backend = BackendKind::CPU;
    int device_id = 0;

    bool operator==(const DeviceSpec& other) const {
        return backend == other.backend && device_id == other.device_id;
    }
    bool operator!=(const DeviceSpec& other) const { return !(*this == other); }
    std::string to_string() const;
};

struct DeviceInfo {
    BackendKind backend = BackendKind::CPU;
    int device_id = 0;
    std::string name;
    std::string vendor;
    size_t total_memory_bytes = 0;
    size_t free_memory_bytes = 0;
    bool available = false;
    bool compute_ready = false;
    std::string driver_or_status;
};

struct BackendCapability {
    BackendKind backend = BackendKind::CPU;
    std::string backend_str;
    std::string vendor;
    std::string device_name;
    bool runtime_detected = false;
    bool allocation_ok = false;
    bool kernels_ok = false;
    bool compute_ready = false;
    std::string status_detail;
};

struct GpuMemoryStats {
    size_t allocated_bytes = 0;
    size_t peak_bytes = 0;
    size_t active_allocations = 0;
};

struct GpuBuffer {
    BackendKind backend = BackendKind::CPU;
    int device_id = 0;
    void* device_ptr = nullptr;
    size_t size_bytes = 0;

    ~GpuBuffer();
};

class GpuRuntime {
public:
    static GpuRuntime& instance();

    std::vector<DeviceInfo> discover_devices() const;
    std::vector<BackendCapability> capability_matrix() const;
    bool is_backend_available(BackendKind kind) const;
    int device_count(BackendKind kind) const;
    DeviceSpec auto_select_device() const;

    std::shared_ptr<GpuBuffer> allocate(BackendKind kind, int device_id, size_t bytes);
    void copy_h2d(const std::shared_ptr<GpuBuffer>& dst, const void* src_host, size_t bytes);
    void copy_d2h(void* dst_host, const std::shared_ptr<GpuBuffer>& src, size_t bytes);
    void copy_d2d(const std::shared_ptr<GpuBuffer>& dst, const std::shared_ptr<GpuBuffer>& src, size_t bytes);
    void synchronize(BackendKind kind, int device_id);

    // GPU compute kernels (return false if backend unavailable or op unsupported on device)
    bool supports_gpu_op(BackendKind kind) const;
    void add_f32(const std::shared_ptr<GpuBuffer>& a, const std::shared_ptr<GpuBuffer>& b,
                 const std::shared_ptr<GpuBuffer>& out, size_t n, int device_id, BackendKind kind);
    void mul_f32(const std::shared_ptr<GpuBuffer>& a, const std::shared_ptr<GpuBuffer>& b,
                 const std::shared_ptr<GpuBuffer>& out, size_t n, int device_id, BackendKind kind);
    void matmul_f32(const std::shared_ptr<GpuBuffer>& a, const std::shared_ptr<GpuBuffer>& b,
                    const std::shared_ptr<GpuBuffer>& out, int64_t M, int64_t K, int64_t N,
                    int device_id, BackendKind kind);
    double sum_f32(const std::shared_ptr<GpuBuffer>& a, size_t n, int device_id, BackendKind kind);

    GpuMemoryStats memory_stats() const;
    void record_free(size_t bytes);

private:
    GpuRuntime() = default;
    size_t allocated_bytes_ = 0;
    size_t peak_bytes_ = 0;
    size_t active_allocations_ = 0;
};

} // namespace rex

#include "runtime/gpu.hpp"
#include "platform/platform.hpp"
#include "runtime/cpu_backend.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>

#ifdef REX_ENABLE_CUDA
#include <cuda_runtime.h>
extern "C" {
void rex_cuda_add_f32(const float* a, const float* b, float* out, size_t n);
void rex_cuda_mul_f32(const float* a, const float* b, float* out, size_t n);
void rex_cuda_matmul_f32(const float* a, const float* b, float* out, int64_t M, int64_t K, int64_t N);
double rex_cuda_sum_f32(const float* a, size_t n);
}
#endif

#ifdef REX_ENABLE_VULKAN
#include <vulkan/vulkan.h>
#endif

namespace rex {

namespace {
// v4.0.0 hard-coded POSIX sonames ("libcudart.so") and compiled the whole probe
// to false on Windows. The platform layer expands a logical name into every
// candidate file name for the host OS (libfoo.so.N on Linux, foo.dll on Windows).
bool probe_shared_lib(const char* logical_name) {
    return platform::probe_library(logical_name);
}
} // namespace

std::string backend_name(BackendKind kind) {
    switch (kind) {
        case BackendKind::CPU: return "cpu";
        case BackendKind::CUDA: return "cuda";
        case BackendKind::ROCm: return "rocm";
        case BackendKind::Vulkan: return "vulkan";
        case BackendKind::SYCL: return "sycl";
        case BackendKind::OpenCL: return "opencl";
    }
    return "cpu";
}

BackendKind parse_backend(const std::string& name) {
    std::string lower = name;
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lower == "cpu") return BackendKind::CPU;
    if (lower == "cuda") return BackendKind::CUDA;
    if (lower == "rocm" || lower == "hip") return BackendKind::ROCm;
    if (lower == "vulkan") return BackendKind::Vulkan;
    if (lower == "sycl" || lower == "oneapi") return BackendKind::SYCL;
    if (lower == "opencl" || lower == "cl") return BackendKind::OpenCL;
    throw std::runtime_error("Unknown backend/device '" + name +
                             "' (expected 'cpu', 'cuda', 'rocm', 'vulkan', 'sycl', or 'opencl')");
}

std::string DeviceSpec::to_string() const {
    if (backend == BackendKind::CPU) return "cpu";
    return backend_name(backend) + ":" + std::to_string(device_id);
}

GpuBuffer::~GpuBuffer() {
    if (device_ptr) {
#ifdef REX_ENABLE_CUDA
        if (backend == BackendKind::CUDA) {
            cudaSetDevice(device_id);
            cudaFree(device_ptr);
        }
#endif
        device_ptr = nullptr;
        GpuRuntime::instance().record_free(size_bytes);
    }
}

GpuRuntime& GpuRuntime::instance() {
    static GpuRuntime inst;
    return inst;
}

std::vector<DeviceInfo> GpuRuntime::discover_devices() const {
    std::vector<DeviceInfo> out;

    const auto& cpu_hw = detect_cpu_info();
    DeviceInfo cpu;
    cpu.backend = BackendKind::CPU;
    cpu.device_id = 0;
    cpu.name = cpu_hw.model_name;
    cpu.vendor = cpu_hw.vendor.empty() ? "Host" : cpu_hw.vendor;
    cpu.available = true;
    cpu.compute_ready = true;
    cpu.driver_or_status = std::string("active (C++20, SIMD=") + simd_kind_name(get_active_simd()) + ")";
    out.push_back(cpu);

#ifdef REX_ENABLE_CUDA
    int cuda_cnt = 0;
    if (cudaGetDeviceCount(&cuda_cnt) == cudaSuccess && cuda_cnt > 0) {
        for (int i = 0; i < cuda_cnt; ++i) {
            cudaDeviceProp prop{};
            cudaGetDeviceProperties(&prop, i);
            size_t free_b = 0, total_b = 0;
            cudaSetDevice(i);
            cudaMemGetInfo(&free_b, &total_b);
            DeviceInfo info;
            info.backend = BackendKind::CUDA;
            info.device_id = i;
            info.name = prop.name;
            info.vendor = "NVIDIA";
            info.total_memory_bytes = total_b;
            info.free_memory_bytes = free_b;
            info.available = true;
            info.compute_ready = true;
            info.driver_or_status = "CUDA compute " + std::to_string(prop.major) + "." + std::to_string(prop.minor);
            out.push_back(info);
        }
    }
#else
    DeviceInfo cuda_stub;
    cuda_stub.backend = BackendKind::CUDA;
    cuda_stub.device_id = 0;
    cuda_stub.name = "NVIDIA CUDA";
    cuda_stub.vendor = "NVIDIA";
    cuda_stub.available = false;
    cuda_stub.compute_ready = false;
    cuda_stub.driver_or_status = probe_shared_lib("cudart")
        ? "CUDA runtime library present on host, but REX was built without REX_ENABLE_CUDA"
        : "CUDA runtime library (cudart) not found on host and REX built without REX_ENABLE_CUDA";
    out.push_back(cuda_stub);
#endif

    // AMD ROCm / HIP
    DeviceInfo rocm_stub;
    rocm_stub.backend = BackendKind::ROCm;
    rocm_stub.device_id = 0;
    rocm_stub.name = "AMD ROCm / HIP";
    rocm_stub.vendor = "AMD";
    rocm_stub.available = false;
    rocm_stub.compute_ready = false;
    rocm_stub.driver_or_status = probe_shared_lib("amdhip64")
        ? "ROCm/HIP runtime library detected, but REX has no ROCm compute kernels (report-only)"
        : "ROCm/HIP runtime library not found on host and no REX ROCm kernels exist";
    out.push_back(rocm_stub);

#ifdef REX_ENABLE_VULKAN
    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "REX";
    app_info.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    create_info.pApplicationInfo = &app_info;
    VkInstance vk_inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&create_info, nullptr, &vk_inst) == VK_SUCCESS) {
        uint32_t dev_cnt = 0;
        vkEnumeratePhysicalDevices(vk_inst, &dev_cnt, nullptr);
        std::vector<VkPhysicalDevice> devs(dev_cnt);
        if (dev_cnt > 0) {
            vkEnumeratePhysicalDevices(vk_inst, &dev_cnt, devs.data());
            for (uint32_t i = 0; i < dev_cnt; ++i) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(devs[i], &props);
                DeviceInfo info;
                info.backend = BackendKind::Vulkan;
                info.device_id = static_cast<int>(i);
                info.name = props.deviceName;
                info.vendor = "Vulkan";
                info.available = false;
                info.compute_ready = false;
                info.driver_or_status = "Vulkan " + std::to_string(VK_VERSION_MAJOR(props.apiVersion)) +
                                        "." + std::to_string(VK_VERSION_MINOR(props.apiVersion)) +
                                        " detected (SPIR-V compute pipeline not active)";
                out.push_back(info);
            }
        }
        vkDestroyInstance(vk_inst, nullptr);
    }
#else
    DeviceInfo vk_stub;
    vk_stub.backend = BackendKind::Vulkan;
    vk_stub.device_id = 0;
    vk_stub.name = "Vulkan Compute";
    vk_stub.vendor = "Khronos";
    vk_stub.available = false;
    vk_stub.compute_ready = false;
    vk_stub.driver_or_status = probe_shared_lib("vulkan-1")
        ? "Vulkan loader present, but REX was built without REX_ENABLE_VULKAN (no SPIR-V compute)"
        : "Vulkan loader not found on host and REX built without REX_ENABLE_VULKAN";
    out.push_back(vk_stub);
#endif

    // Intel oneAPI / SYCL
    DeviceInfo sycl_stub;
    sycl_stub.backend = BackendKind::SYCL;
    sycl_stub.device_id = 0;
    sycl_stub.name = "Intel oneAPI / SYCL";
    sycl_stub.vendor = "Intel";
    sycl_stub.available = false;
    sycl_stub.compute_ready = false;
    sycl_stub.driver_or_status = probe_shared_lib("sycl")
        ? "oneAPI/SYCL runtime library detected, but REX has no SYCL kernels (report-only)"
        : "oneAPI/SYCL runtime library not found on host and REX has no SYCL kernels";
    out.push_back(sycl_stub);

    // OpenCL
    DeviceInfo cl_stub;
    cl_stub.backend = BackendKind::OpenCL;
    cl_stub.device_id = 0;
    cl_stub.name = "OpenCL Compute";
    cl_stub.vendor = "Khronos";
    cl_stub.available = false;
    cl_stub.compute_ready = false;
    cl_stub.driver_or_status = probe_shared_lib("OpenCL")
        ? "OpenCL ICD loader detected, but REX has no compute-ready OpenCL kernels (report-only)"
        : "OpenCL ICD loader not found on host and REX has no OpenCL kernels";
    out.push_back(cl_stub);

    return out;
}

std::vector<BackendCapability> GpuRuntime::capability_matrix() const {
    std::vector<BackendCapability> mat;
    for (const auto& d : discover_devices()) {
        BackendCapability cap;
        cap.backend = d.backend;
        cap.backend_str = backend_name(d.backend);
        cap.vendor = d.vendor;
        cap.device_name = d.name;
        cap.runtime_detected = (d.backend == BackendKind::CPU) || d.available;
        cap.allocation_ok = d.compute_ready;
        cap.kernels_ok = d.compute_ready;
        cap.compute_ready = d.compute_ready;
        cap.status_detail = d.driver_or_status;
        mat.push_back(cap);
    }
    return mat;
}

bool GpuRuntime::is_backend_available(BackendKind kind) const {
    if (kind == BackendKind::CPU) return true;
    auto devs = discover_devices();
    for (const auto& d : devs) {
        if (d.backend == kind && d.compute_ready) return true;
    }
    return false;
}

int GpuRuntime::device_count(BackendKind kind) const {
    int cnt = 0;
    for (const auto& d : discover_devices()) {
        if (d.backend == kind && d.compute_ready) ++cnt;
    }
    return cnt;
}

DeviceSpec GpuRuntime::auto_select_device() const {
    if (is_backend_available(BackendKind::CUDA)) return {BackendKind::CUDA, 0};
    return {BackendKind::CPU, 0};
}

std::shared_ptr<GpuBuffer> GpuRuntime::allocate(BackendKind kind, int device_id, size_t bytes) {
    if (kind == BackendKind::CPU) {
        throw std::runtime_error("GpuRuntime::allocate called with CPU backend");
    }
#ifdef REX_ENABLE_CUDA
    if (kind == BackendKind::CUDA) {
        if (!is_backend_available(BackendKind::CUDA)) {
            throw std::runtime_error("CUDA backend is compiled in, but no CUDA-capable GPU was detected");
        }
        cudaSetDevice(device_id);
        void* ptr = nullptr;
        cudaError_t err = cudaMalloc(&ptr, bytes);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
        }
        auto buf = std::make_shared<GpuBuffer>();
        buf->backend = BackendKind::CUDA;
        buf->device_id = device_id;
        buf->device_ptr = ptr;
        buf->size_bytes = bytes;
        allocated_bytes_ += bytes;
        peak_bytes_ = std::max(peak_bytes_, allocated_bytes_);
        ++active_allocations_;
        return buf;
    }
#endif
    (void)device_id;
    (void)bytes;
    throw std::runtime_error(
        "GPU backend '" + backend_name(kind) + "' is not compute-ready on this build/host. "
        "Explicitly refusing to silently fall back to CPU when GPU execution was requested."
    );
}

void GpuRuntime::copy_h2d(const std::shared_ptr<GpuBuffer>& dst, const void* src_host, size_t bytes) {
    if (!dst || !dst->device_ptr) throw std::runtime_error("Invalid GPU destination buffer");
    if (bytes > dst->size_bytes) throw std::runtime_error("H2D copy exceeds GPU buffer size");
#ifdef REX_ENABLE_CUDA
    if (dst->backend == BackendKind::CUDA) {
        cudaSetDevice(dst->device_id);
        cudaError_t err = cudaMemcpy(dst->device_ptr, src_host, bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("cudaMemcpy H2D failed: ") + cudaGetErrorString(err));
        }
        return;
    }
#endif
    (void)src_host;
    throw std::runtime_error("GPU H2D copy unsupported for backend '" + backend_name(dst->backend) + "'");
}

void GpuRuntime::copy_d2h(void* dst_host, const std::shared_ptr<GpuBuffer>& src, size_t bytes) {
    if (!src || !src->device_ptr) throw std::runtime_error("Invalid GPU source buffer");
    if (bytes > src->size_bytes) throw std::runtime_error("D2H copy exceeds GPU buffer size");
#ifdef REX_ENABLE_CUDA
    if (src->backend == BackendKind::CUDA) {
        cudaSetDevice(src->device_id);
        cudaError_t err = cudaMemcpy(dst_host, src->device_ptr, bytes, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("cudaMemcpy D2H failed: ") + cudaGetErrorString(err));
        }
        return;
    }
#endif
    (void)dst_host;
    throw std::runtime_error("GPU D2H copy unsupported for backend '" + backend_name(src->backend) + "'");
}

void GpuRuntime::copy_d2d(const std::shared_ptr<GpuBuffer>& dst, const std::shared_ptr<GpuBuffer>& src, size_t bytes) {
    if (!dst || !dst->device_ptr || !src || !src->device_ptr) throw std::runtime_error("Invalid GPU buffer for D2D copy");
    if (bytes > dst->size_bytes || bytes > src->size_bytes) throw std::runtime_error("D2D copy exceeds GPU buffer size");
#ifdef REX_ENABLE_CUDA
    if (dst->backend == BackendKind::CUDA && src->backend == BackendKind::CUDA) {
        cudaSetDevice(dst->device_id);
        cudaError_t err = cudaMemcpy(dst->device_ptr, src->device_ptr, bytes, cudaMemcpyDeviceToDevice);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("cudaMemcpy D2D failed: ") + cudaGetErrorString(err));
        }
        return;
    }
#endif
    throw std::runtime_error("GPU D2D copy unsupported for backend '" + backend_name(dst->backend) + "'");
}

void GpuRuntime::synchronize(BackendKind kind, int device_id) {
    if (kind == BackendKind::CPU) return;
#ifdef REX_ENABLE_CUDA
    if (kind == BackendKind::CUDA) {
        cudaSetDevice(device_id);
        cudaDeviceSynchronize();
        return;
    }
#endif
    (void)device_id;
    throw std::runtime_error("GPU synchronize unsupported for backend '" + backend_name(kind) + "'");
}

bool GpuRuntime::supports_gpu_op(BackendKind kind) const {
#ifdef REX_ENABLE_CUDA
    if (kind == BackendKind::CUDA) return is_backend_available(BackendKind::CUDA);
#endif
    (void)kind;
    return false;
}

void GpuRuntime::add_f32(const std::shared_ptr<GpuBuffer>& a, const std::shared_ptr<GpuBuffer>& b,
                         const std::shared_ptr<GpuBuffer>& out, size_t n, int device_id, BackendKind kind) {
#ifdef REX_ENABLE_CUDA
    if (kind == BackendKind::CUDA) {
        cudaSetDevice(device_id);
        rex_cuda_add_f32(static_cast<const float*>(a->device_ptr),
                         static_cast<const float*>(b->device_ptr),
                         static_cast<float*>(out->device_ptr), n);
        return;
    }
#endif
    (void)a; (void)b; (void)out; (void)n; (void)device_id;
    throw std::runtime_error("GPU add_f32 not available on backend '" + backend_name(kind) + "'");
}

void GpuRuntime::mul_f32(const std::shared_ptr<GpuBuffer>& a, const std::shared_ptr<GpuBuffer>& b,
                         const std::shared_ptr<GpuBuffer>& out, size_t n, int device_id, BackendKind kind) {
#ifdef REX_ENABLE_CUDA
    if (kind == BackendKind::CUDA) {
        cudaSetDevice(device_id);
        rex_cuda_mul_f32(static_cast<const float*>(a->device_ptr),
                         static_cast<const float*>(b->device_ptr),
                         static_cast<float*>(out->device_ptr), n);
        return;
    }
#endif
    (void)a; (void)b; (void)out; (void)n; (void)device_id;
    throw std::runtime_error("GPU mul_f32 not available on backend '" + backend_name(kind) + "'");
}

void GpuRuntime::matmul_f32(const std::shared_ptr<GpuBuffer>& a, const std::shared_ptr<GpuBuffer>& b,
                            const std::shared_ptr<GpuBuffer>& out, int64_t M, int64_t K, int64_t N,
                            int device_id, BackendKind kind) {
#ifdef REX_ENABLE_CUDA
    if (kind == BackendKind::CUDA) {
        cudaSetDevice(device_id);
        rex_cuda_matmul_f32(static_cast<const float*>(a->device_ptr),
                            static_cast<const float*>(b->device_ptr),
                            static_cast<float*>(out->device_ptr), M, K, N);
        return;
    }
#endif
    (void)a; (void)b; (void)out; (void)M; (void)K; (void)N; (void)device_id;
    throw std::runtime_error("GPU matmul_f32 not available on backend '" + backend_name(kind) + "'");
}

double GpuRuntime::sum_f32(const std::shared_ptr<GpuBuffer>& a, size_t n, int device_id, BackendKind kind) {
#ifdef REX_ENABLE_CUDA
    if (kind == BackendKind::CUDA) {
        cudaSetDevice(device_id);
        return rex_cuda_sum_f32(static_cast<const float*>(a->device_ptr), n);
    }
#endif
    (void)a; (void)n; (void)device_id;
    throw std::runtime_error("GPU sum_f32 not available on backend '" + backend_name(kind) + "'");
}

GpuMemoryStats GpuRuntime::memory_stats() const {
    return {allocated_bytes_, peak_bytes_, active_allocations_};
}

void GpuRuntime::record_free(size_t bytes) {
    if (allocated_bytes_ >= bytes) allocated_bytes_ -= bytes;
    else allocated_bytes_ = 0;
    if (active_allocations_ > 0) --active_allocations_;
}

} // namespace rex

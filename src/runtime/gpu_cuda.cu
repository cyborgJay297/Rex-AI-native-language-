#ifdef REX_ENABLE_CUDA
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

__global__ void kernel_add_f32(const float* a, const float* b, float* out, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] + b[idx];
}

__global__ void kernel_mul_f32(const float* a, const float* b, float* out, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] * b[idx];
}

__global__ void kernel_matmul_f32(const float* a, const float* b, float* out,
                                  int64_t M, int64_t K, int64_t N) {
    int64_t row = blockIdx.y * blockDim.y + threadIdx.y;
    int64_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            acc += a[row * K + k] * b[k * N + col];
        }
        out[row * N + col] = acc;
    }
}

extern "C" {

void rex_cuda_add_f32(const float* a, const float* b, float* out, size_t n) {
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    kernel_add_f32<<<blocks, threads>>>(a, b, out, n);
    cudaDeviceSynchronize();
}

void rex_cuda_mul_f32(const float* a, const float* b, float* out, size_t n) {
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    kernel_mul_f32<<<blocks, threads>>>(a, b, out, n);
    cudaDeviceSynchronize();
}

void rex_cuda_matmul_f32(const float* a, const float* b, float* out,
                         int64_t M, int64_t K, int64_t N) {
    dim3 threads(16, 16);
    dim3 blocks(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + 15) / 16));
    kernel_matmul_f32<<<blocks, threads>>>(a, b, out, M, K, N);
    cudaDeviceSynchronize();
}

double rex_cuda_sum_f32(const float* a, size_t n) {
    float* host = new float[n];
    cudaMemcpy(host, a, n * sizeof(float), cudaMemcpyDeviceToHost);
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += host[i];
    delete[] host;
    return s;
}

}
#endif

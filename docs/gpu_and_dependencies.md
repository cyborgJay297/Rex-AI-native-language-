# GPU Backends & Dependencies (REX v2.0.0)

## Third-Party Dependencies
- **OpenSSL 3 (`libssl`, `libcrypto`)**: Required for TLS/HTTPS networking (`src/runtime/net.cpp`) and SHA-256 hashing (`EVP_sha256`). Licensed under the **Apache License 2.0**.
- **POSIX Threads (`-lpthread`)**: Standard system threading library.

## Building with Optional GPU Backends
By default, `make` builds REX for CPU execution (`cpu:0` active, `cuda:0` and `vulkan:0` marked `UNAVAILABLE`).

### NVIDIA CUDA
Requires NVIDIA CUDA Toolkit (`nvcc` and `libcudart`):
```bash
make clean
make CUDA=1
```

### Vulkan Compute
Requires Vulkan SDK headers and `libvulkan`:
```bash
make clean
make VULKAN=1
```

## Runtime Device Semantics
- Check device availability from REX with `gpu_devices()`, `gpu_is_available("cuda")`, and `gpu_memory_info()`.
- REX **never** silently falls back to CPU when you explicitly request `tensor_to_device(t, "cuda")` or `tensor_to_device(t, "vulkan")` on a host without that backend; it throws an explicit runtime error so device placement is always truthful.

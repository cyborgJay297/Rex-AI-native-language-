# GPU Backends & Dependencies (REX v4.1.0)

## Third-Party Dependencies
- **OpenSSL**: Required by CMake for TLS/HTTPS and SHA-256 support.
- **Threads**: Required by CMake for runtime threading.
- **Windows system libraries**: Winsock and the Win32 APIs are linked by the
  Windows build.

See [`getting_started.md`](getting_started.md) for Windows build prerequisites
and commands.

## Building with Optional GPU Backends
CPU is the default backend. Optional CUDA and Vulkan builds are disabled unless
explicitly enabled during CMake configuration.

### NVIDIA CUDA
CUDA kernels are present and require the NVIDIA CUDA Toolkit (`nvcc`):
```bash
cmake -S . -B build-cuda -DREX_ENABLE_CUDA=ON
cmake --build build-cuda
```

### Vulkan Compute
Requires the Vulkan SDK:
```bash
cmake -S . -B build-vulkan -DREX_ENABLE_VULKAN=ON
cmake --build build-vulkan
```

## Current capability boundaries

- `rex version` reports what is available in the specific build and machine.
- CUDA has optional kernels, but has not been enabled or runtime-tested in the
  standard Windows build.
- Vulkan can be enabled and detected, but its SPIR-V compute path is not active.
- ROCm, SYCL, and OpenCL are capability-reporting backends only; do not assume
  they execute tensor workloads.
- A backend being detected does not by itself mean that its compute path is
  ready. Treat the runtime status as authoritative.

# REX Testing, Fuzzing & Hardware Matrix

> The host and assertion counts below are a historical v4.0.0 Linux snapshot.
> Newer Windows and hosted CI evidence is recorded in [`checked.md`](../checked.md).

## Automated Test Suite (`make test`)
- **Total:** 137 assertions (`tests/test_main.cpp` + `tests/test_v2.cpp` + `tests/test_v4.cpp`)
- **Status:** 137 passed, 0 failed (verified on `Linux x86_64`, `g++ 12.2.0`, `-std=c++20 -Wall -Wextra -Wpedantic -O2`, 0 warnings).

## Fuzzing Suite (`make fuzz`)
- **Total:** 10,000 deterministic mutated inputs (`tests/fuzz_v4.cpp`, seed `0x524558343030`) across 5 targets (2,000 each):
  1. Lexer + Parser (`Lexer::tokenize`, `Parser::parse`)
  2. JSON Parser (`JsonValue::parse`)
  3. Bytecode Validator (`validate_bytecode`)
  4. Binary Loaders (`load_rexc`, `load_model_binary`)
  5. Package Manifest Parser (`PackageManager` `rex.toml`)
- **Status:** 0 crashes, 0 hangs.

## Hardware & Platform Matrix
| Target / Backend | Build / Runtime Status on Reference Host | Test Status |
| :--- | :--- | :--- |
| Linux `x86_64` CPU (`Generic`, `SSE2`, `AVX2`, `AVX-512F`) | Active (`Intel Xeon Platinum 8481C`, 2 vCPUs) | **PASSED** (137/137 tests + benchmarks) |
| Linux `arm64` / `NEON` / `SVE` | Code implemented (`cpu_backend.cpp`), not available on host | **NOT RUN** (no ARM64 hardware) |
| NVIDIA CUDA (`CUDA=1`) | Disabled at build time (`nvcc` / `libcudart.so` absent) | **NOT RUN** (`compute_ready=false`) |
| AMD ROCm / HIP | `libamdhip64.so` absent on host | **NOT RUN** (`compute_ready=false`) |
| Vulkan Compute (`VULKAN=1`) | `libvulkan.so.1` present, SPIR-V compute disabled at build | **NOT RUN** (`compute_ready=false`) |
| Intel oneAPI / SYCL | `libsycl.so` absent on host | **NOT RUN** (`compute_ready=false`) |
| OpenCL Compute | `libOpenCL.so.1` present, no compute-ready device/kernel backend enabled | **NOT RUN** (`compute_ready=false`) |
| macOS / Windows | Cross-platform POSIX/Win32 guards in place | **NOT RUN** (Linux-only host) |

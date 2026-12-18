# REX Testing, Fuzzing & Hardware Matrix

## Current Baseline (`v4.2.1`)

- **Automated Test Suite (`rex_tests`):** 255 checks (`tests/test_main.cpp`,
  `tests/test_v2.cpp`, `tests/test_v4.cpp`) covering frontend, interpreter,
  `.rexc` v1–v3 bytecode VM, parity, Bacon-Rajan cycle collector, VM fuel limits
  (`--max-steps`), dynamic `model` layer args, ONNX/REXD/PPM/WAV/WS/HTTP hardening,
  exact `i64`/`u64` tensors, strict numeric/JSON/CSV parsing, iterative deep-container
  handling, autograd continuity (`clone`/`to_dtype`/`tensor_to_device`/`tensor_scatter`),
  concurrency/mutex ownership, package manager, and standalone `rex build`.
- **Example Suite (`examples/run_all.sh`):** 28 `.rex` files (3 check-only
  library modules + 24 exact `rex run` ↔ `rex vm` stdout matches + 1 exit-status
  match for `cnn_and_schedulers.rex`).
- **Fuzzing Suite (`rex_fuzz`):** 12,000 default deterministic rounds across 6
  targets (or `--duration-seconds N`, `5..3600`, with millisecond phase slicing
  and optional `--seed U64` logged on completion):
  1. Lexer + Parser (`Lexer::tokenize`, `Parser::parse`)
  2. JSON Parser (`JsonValue::parse`)
  3. Bytecode Validator + bounded-fuel VM execution (`validate_bytecode` + `BytecodeVM::execute` with `set_max_instructions`, opcodes `0..63`)
  4. Binary Loaders (`load_rexc_from_memory`, `load_model_binary`, seeded with checksum-valid `.rexc` v3 / `.rexm` v2 inputs and periodic FNV-1a trailer refresh)
  5. Package Manifest Parser (`PackageManager` `rex.toml`)
  6. ONNX Protobuf, REXD, PPM, WAV & JSONL loaders
- **Hosted CI (`.github/workflows/ci.yml`):** 6 jobs on every PR/push (`-DREX_WERROR=ON` on Linux/macOS/Windows):
  - `ubuntu-latest` (Release, `ctest` + `examples/run_all.sh`)
  - `macos-latest` (Release, `ctest` + `examples/run_all.sh`)
  - `windows-latest` (MSYS2 UCRT64, `ctest` + `examples/run_all.sh`)
  - `AddressSanitizer and UndefinedBehaviorSanitizer` (Linux, `ctest` + `examples/run_all.sh`)
  - `ThreadSanitizer` (Linux, `ctest`)
  - `Timed fuzz run (60 seconds)` (`rex_fuzz --duration-seconds 60 --seed "${{ github.run_id }}"`)
- **GPU & ARM64 Hardware:** Hosted CI runners are CPU-only (`CUDA`, `ROCm`, `Vulkan`, `SYCL`, `OpenCL` compute backends remain **NOT RUN** in CI).

---

## Historical v4.0.0 Linux Snapshot

> The host and assertion counts below are preserved as a historical v4.0.0 Linux
> snapshot. Newer Windows and hosted CI evidence is also recorded in
> [`checked.md`](../checked.md).

### Automated Test Suite (`make test`)
- **Total:** 137 assertions (`tests/test_main.cpp` + `tests/test_v2.cpp` + `tests/test_v4.cpp`)
- **Status:** 137 passed, 0 failed (verified on `Linux x86_64`, `g++ 12.2.0`, `-std=c++20 -Wall -Wextra -Wpedantic -O2`, 0 warnings).

### Fuzzing Suite (`make fuzz`)
- **Total:** 10,000 deterministic mutated inputs (`tests/fuzz_v4.cpp`, seed `0x524558343030`) across 5 targets (2,000 each):
  1. Lexer + Parser (`Lexer::tokenize`, `Parser::parse`)
  2. JSON Parser (`JsonValue::parse`)
  3. Bytecode Validator (`validate_bytecode`)
  4. Binary Loaders (`load_rexc`, `load_model_binary`)
  5. Package Manifest Parser (`PackageManager` `rex.toml`)
- **Status:** 0 crashes, 0 hangs.

### Hardware & Platform Matrix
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

# REX Repository Verification Report

This report records concrete checks run in the stated environment. Passing tests support the specific behaviors exercised; they do not formally prove that every possible bug or edge case is absent.

Verified on Windows x86_64 with MSYS2 UCRT64 GCC 16.2.0, CMake/Ninja, C++20, OpenSSL 4.1.0.

## Bugs and Errors Fixed

- Fixed the Windows stack-exhaustion crash caused by unbounded interpreter recursion. The default call-depth guard is now 64, and deeper calls return a diagnostic instead of faulting.
- Added `MODEL_DECL` support to the bytecode compiler and VM, including model names and layer definitions.
- Added model serialization/deserialization to `.rexc` bytecode files.
- Removed the missing `MODEL_DECL` opcode handling in `opcode_name`, validation, and VM execution.
- Hardened `.rexc` string and payload length reads against overflow and truncated input.
- Hardened ONNX protobuf varint and byte-string parsing against overflow and out-of-bounds lengths.
- Replaced GNU-incompatible `__int128` REXD element multiplication with overflow-safe integer checks.
- Added checked REXD write flushing and close/error reporting.
- Fixed HTTP redirect URL resolution for relative paths, root paths, and bracketed IPv6 hosts.
- Added cross-origin redirect protection for Authorization, Proxy-Authorization, and Cookie headers.
- Added cookie redaction to HTTP request logging.
- Hardened LSP `Content-Length` parsing against malformed and oversized values.
- Hardened package SemVer parsing against negative, overflow, and non-numeric components.
- Added TOML escaping for generated package manifests and dependency keys.
- Fixed HTTP-relative package source resolution.
- Replaced shared native-build temporary filenames with unique build directories.
- Updated native builds to prefer CMake `librex_core.a` and use absolute source/include paths, retaining object-layout fallback.
- Removed the redundant Windows `#pragma comment(lib, "ws2_32.lib")` warning.
- Registered the fuzz executable with CTest.

## Unfinished Code and Remaining Boundaries

- **GPU:** The current verification build has `REX_ENABLE_CUDA=OFF` and `REX_ENABLE_VULKAN=OFF`. `rex version` reports CPU as compute-ready and all GPU backends as unavailable. CUDA kernels for add, multiply, matrix multiply, and sum exist behind the optional CUDA build (`src/runtime/gpu_cuda.cu`); they were not built or runtime-tested here. ROCm, SYCL, and OpenCL are report-only, and Vulkan detection reports that its SPIR-V compute pipeline is inactive (`src/runtime/gpu.cpp`).
- **LSP:** Code inspection of `cmd_lsp` in `src/cli/main.cpp` confirms handlers for `initialize`, `shutdown`, and `exit`; other methods are ignored. Full editor features are not implemented.
- **Publishing:** `cmd_publish` in `src/cli/main.cpp` hashes `rex.toml` and writes `dist/package.sha256`. This is an unsigned checksum, not a package signature; it does not create an uploadable package or contact a remote registry.
- **Native linking:** `cmd_build_native` invokes `g++`, links OpenSSL, and adds platform libraries. CMake requires OpenSSL and, on Windows, links Winsock and Win32 libraries. The native-build integration passed in this environment; other toolchains/platforms are not covered by that result.
- **Hardware coverage:** This machine did not build or exercise CUDA/Vulkan compute. The runtime capability report and source paths establish the current build status, not that GPU execution works on other hardware.

These are verified implementation boundaries, not claims that the incomplete features are fully tested or complete.

## Missing Items Improved

- Added a focused BytecodeVM model-declaration regression.
- Updated the recursion regression to cover a safe in-limit call and reject deeper calls.
- Added fuzz suite registration in CTest.
- Verified the native-build integration test under CMake.
- Verified warning-clean compilation with `REX_WERROR=ON`.
- Added Windows installer packaging through CPack/NSIS and a tag-triggered GitHub release workflow.
- Added Windows getting-started instructions, a tutorial path, and a CLI/language cheat sheet.

## Improvements and Verification

### Final verification

- CMake configure: passed.
- Warning-clean build with `REX_WERROR=ON`: passed.
- `rex_unit_suite`: passed.
- `rex_fuzz_suite`: passed, 10,000 deterministic fuzz inputs.
- CTest result: 2/2 tests passed.
- Latest CTest rerun: 2/2 passed in 121.76 seconds (`rex_unit_suite`: 26.95 s; `rex_fuzz_suite`: 94.70 s).
- Build configuration confirmed `REX_WERROR=ON`; the latest build was up to date.
- Native executable integration: passed.
- CLI `rex version`: passed.
- CLI `rex run examples\hello.rex`: passed.
- CLI `rex check examples\v4_transformer_attention.rex`: passed.
- CLI `rex vm examples\v4_bytecode_simd_concurrency.rex`: passed.
- CLI `rex check` and `rex run examples\hello.rex`: passed.
- CLI `rex run examples\language_features.rex`: passed.
- CLI bytecode compile and VM execution of `examples\hello.rex`: passed.
- Mini XOR model via `rex run examples\train_xor.rex`: passed.
  Initial loss: `0.256097`
  Final loss: `0.000167776`
  Loaded predictions: `[0.00786192, 0.986646, 0.986029, 0.0153547]`

### Reproducible Iris model demonstration

- Added `examples/train_iris.rex` and `examples/iris_150.csv`, attributed to the UCI Iris dataset (CC BY 4.0): <https://archive.ics.uci.edu/dataset/53/iris>.
- Command: `build-cmake\rex.exe run examples\train_iris.rex`.
- Observed: 150 rows; 120 training rows; 30 held-out rows; held-out accuracy `1.0` (30/30).
- Save/reload check: predicted probe classes `[0, 1, 2]`; probe accuracy `1.0` (3/3).
- A timed run of the complete training, evaluation, save, and reload example took 6.284 seconds.
- Scope: this is one seeded split of a small, well-known dataset. It demonstrates that this REX workflow ran successfully; it is not evidence of production readiness or general language understanding.

### Documentation and Windows installer

- Added `docs/getting_started.md`, `docs/tutorials.md`, and `docs/cheat_sheet.md`, and linked them from the README.
- Added a top-level `NOTICE` for Apache-licensed REX/OpenSSL and the CC BY 4.0 Iris dataset; the Windows package includes upstream OpenSSL and MinGW runtime license files when supplied by the toolchain.
- Updated the GPU/dependency guide to use the current CMake options and state the implemented backend boundaries.
- Added CMake install/CPack rules that include REX, the docs, examples, and Windows runtime DLL dependencies. The staged executable ran successfully with the staged DLLs.
- CPack ZIP packaging succeeded; the extracted package's `rex.exe version` ran successfully. The archive includes `NOTICE` and third-party license texts, and excludes the user-provided `examples/testm.json`.
- Added `.github/workflows/release-windows.yml`: it builds/tests Windows x64, creates an NSIS installer, and attaches it to matching `v<project-version>` releases.
- NSIS installer generation was not run locally: NSIS was absent, and the Chocolatey install attempt could not write to its machine-wide install directory. The hosted release workflow has an NSIS installation step, but has not yet run or published an installer.

### Remaining repository state

- Source changes are present in the worktree.
- Build products are in `build-cmake/`.
- No CTest failure remains in the verified Windows configuration. The actual NSIS installer and hosted release workflow still need their first CI run.

## Evidence Limits

- The 10,000-input fuzz run is bounded and deterministic; it does not cover every possible input.
- CTest results are evidence for the registered tests only. Optional GPU compute backends were not exercised on hardware.
- The Iris score is from a single 30-row test split and should not be generalized beyond this demo.

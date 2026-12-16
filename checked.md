# REX Repository Verification Report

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

- GPU CUDA, ROCm, Vulkan, SYCL, and OpenCL backends remain capability-reporting layers without compute kernels; the build correctly reports these as unavailable.
- The LSP currently implements initialize, shutdown, and exit only.
- Package publishing creates a signed manifest/digest but does not upload to a live registry.
- Native linking still requires the complete OpenSSL, Winsock, and platform toolchain.
- Optional hardware backends cannot be runtime-tested on hardware that is not present.

## Missing Items Improved

- Added a focused BytecodeVM model-declaration regression.
- Updated the recursion regression to cover a safe in-limit call and reject deeper calls.
- Added fuzz suite registration in CTest.
- Verified the native-build integration test under CMake.
- Verified warning-clean compilation with `REX_WERROR=ON`.

## Improvements and Verification

### Final verification

- CMake configure: passed.
- Warning-clean build with `REX_WERROR=ON`: passed.
- `rex_unit_suite`: passed.
- `rex_fuzz_suite`: passed, 10,000 deterministic fuzz inputs.
- CTest result: 2/2 tests passed.
- Native executable integration: passed.
- CLI `rex version`: passed.
- CLI `rex run examples\hello.rex`: passed.
- CLI `rex check examples\v4_transformer_attention.rex`: passed.
- CLI `rex vm examples\v4_bytecode_simd_concurrency.rex`: passed.
- Mini XOR model via `rex run examples\train_xor.rex`: passed.
  Initial loss: `0.256097`
  Final loss: `0.000167776`
  Loaded predictions: `[0.00786192, 0.986646, 0.986029, 0.0153547]`

### Remaining repository state

- Source changes are present in the worktree.
- Build products are in `build-cmake/`.
- No known build or test failure remains in the verified Windows configuration.

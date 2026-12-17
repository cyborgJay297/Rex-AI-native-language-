# Changelog

## [Unreleased]
### Fixed
- **Equality & pattern matching (#1):** Implemented cycle-safe structural `==` / `!=` for tensors (dtype, shape, and logical elements including transposed views), arrays, maps, and `Option`/`Result` values across both the interpreter and bytecode VM, as well as `match` patterns.
- **Bytecode VM closures (#2):** Added `.rexc` v2 with `MAKE_CLOSURE`, `PUSH_SCOPE`, and `POP_SCOPE` opcodes (retaining v1 fallback), `topo_order` multi-module compilation (rejecting unsupported aliased imports at compile time), and `Environment::clear()` teardown so escaping closures do not leak reference cycles under LSan.
- **VM tensor-scalar arithmetic (#3):** Added tensor-scalar `+`, `-`, `*`, `/` (both operand orders) and unary `-tensor` in `BytecodeVM` matching the interpreter.
- **Checked integer tensors & promotion (#4, #5):** Added overflow, underflow, and division-by-zero checks for integer tensor arithmetic and stores. Updated `promote_dtype` so `float + i64/u64` promotes to `f64` and narrower `int + float` (and `f16 + bf16`) promotes to `f32`, avoiding silent `f16` overflow to `inf`.
- **HTTP/WS request validation (#6, #9):** Rejected CR/LF and control characters in URLs, WebSocket URLs, HTTP methods, and header names/values (allowing `\t` in values). Rejected caller-supplied `Host`, `Content-Length`, and `Transfer-Encoding` headers before connecting; emitted computed `Host` (with bracketed IPv6 literals) and body `Content-Length`; stripped `Authorization`, `Proxy-Authorization`, and `Cookie` case-insensitively on cross-origin redirects.
- **ONNX export & import (#7):** Rejected empty models in `export_onnx_binary`, emitted `ValueInfoProto.type.tensor_type` (`FLOAT` and `TensorShapeProto` dimensions), and encoded `INTS` attributes on protobuf field 8 (`AttributeProto.ints`) for `Conv`, `MaxPool`, and `AveragePool` so exported models pass `onnx.checker` and `onnxruntime`. Updated `import_onnx_binary` to decode `AttributeProto` (`Gemm` `transB`, `alpha`, `beta`, rejecting `transA != 0` and unknown attributes; `Softmax` last-axis `axis`), fuse `MatMul` + `Add` bias nodes, read `TensorProto.float_data` (packed and unpacked) alongside `raw_data` using endian-independent little-endian helpers, filter IR < 4 duplicated initializers from `graph.input`, and strictly validate `FLOAT` dtype, element counts/overflow, external data rejection, directory rejection, and sequential graph wiring.
- **Standalone native builds (#8, #8b, #27):** Embedded and loaded `.rexc` directly from memory via `load_rexc_from_memory` (no runtime `TMPDIR` files), used a unique temporary directory during compilation, rejected VM-incompatible programs before linking, wrapped the generated stub in `try/catch` (printing `runtime error: ...` and exiting `1` instead of aborting), forwarded CMake sanitizer flags (`REX_NATIVE_SANITIZER_FLAGS`), and honored `REX_CXX`.
- **`train` config validation (#10):** Rejected unknown keys and unsupported `optimizer` / `loss` values in both semantic analysis and the interpreter (accepted: `optimizer` = `"adam"` / `"sgd"`, `loss` = `"mse"` / `"cross_entropy"`, `epochs`, `lr`, `batch`).
- **Package manager atomicity & init (#11, #12, #19):** Staged and SHA-256-verified package artifacts before atomically updating `rex.toml`, `rex.lock`, and the cache; rejected directory-valued local package sources with a clear error without mutating project state; derived the default name in `rex init` from the canonical directory basename instead of `"."` (falling back to `"my_rex_app"`).
- **Runtime conversions & JSON (#13, #14, #23, #24, #25):** Range-checked `to_int()` doubles before casting to `i64`; decoded JSON UTF-16 surrogate pairs to 4-byte UTF-8 and rejected lone/mismatched surrogates; added boolean array support to `tensor_from` (defaulting to `bool`); preserved trailing `.0` for integral JSON floats and serialized `none()` as `null`, `some(x)` as `x`, `ok(x)` as `{"ok":x}`, and `err(e)` as `{"err":e}` without leaking `_kind`; replaced raw `stod` overflow messages with `JSON parse error: number out of range at position N`.
- **Debugger (#15):** Fixed breakpoints inside functions so they hit repeatedly via `(line, call_depth)` tracking, validated `b <line>` against executable lines, and fixed `s` / `p` handling.
- **Recursion depth parity (#16):** Unified default call depth at `64` (max `256`) with matching frame counts across the interpreter and bytecode VM, and honored `--max-depth` (before or after the path) in `run`, `profile`, `vm`, and `debug` (exit `2` on invalid values).
- **GCC 12 `-DREX_WERROR=ON` (#17):** Resolved `-Wrestrict`, `-Warray-bounds`, `-Waggressive-loop-optimizations`, and `-Wstringop-overflow` failures at `-O2`, `-O3`, and under ASan+UBSan.
- **Directory input rejection (#18):** Enforced `is_regular_file` across module loading, `.rexc` loading, `rex doc`, `rex publish`, and `compile_frontend` so directories are rejected with a non-zero exit.
- **Version consistency (#20):** Added `src/version.hpp` (`rex::kRexVersion`, populated from `CMakeLists.txt`) and aligned the CLI banners, HTTP `User-Agent` (`REX/4.1.1`), ONNX `producer_version`, persistence, tests, benchmarks, and docs.
- **Type annotations & diagnostics (#21, #22, #26):** Expanded `tensor<DType>` annotations to all 13 runtime dtypes and updated `E2006`; added `Option<T>` and `Result<T, E>` type annotations plus `E2017` and runtime hints pointing `.unwrap()`-style method calls to function form (`unwrap(value)`); fixed `const` reassignment diagnostics to report `'const'` instead of `'let'`.
- **Tensor mask broadcasting & `range()` (#28):** Added mask broadcasting to `masked_fill` and bounded eager `range()` to `10,000,000` elements with a clear `RuntimeError` instead of raw `std::bad_alloc`.
- **CMake `ctest` & install:** Set `WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}` on `rex_unit_suite` so out-of-tree `ctest --test-dir` passes the `rex build` tests, and added `USE_SOURCE_PERMISSIONS` when installing `examples/` so `examples/run_all.sh` stays executable.
- **Tests:** Added 43 regression checks in `tests/test_v4.cpp` (225 total passing across Release, RelWithDebInfo, and ASan+UBSan+LSan).

### Documentation
- Expanded `docs/cheat_sheet.md` into a full quick reference covering all CLI/debugger commands, syntax, types, operators, builtins, networking/security rules, and VM compatibility.
- Rewrote `docs/tutorials.md` as a hands-on 11-lesson walkthrough with runnable code snippets, expected outputs, and exercises.
- Updated `docs/language_spec.md` and `docs/onnx_compatibility.md` to match current syntax, execution modes, and ONNX export/import support (including detailed export/import limitations).
- Expanded `docs/getting_started.md` with Linux (Ubuntu/Debian), macOS (Homebrew), Windows (MSYS2 UCRT64), and Windows (MSVC) source-build instructions, `ctest` / `rex vm` / `rex build` / `examples/run_all.sh` steps, and release artifact limitations.
- Refreshed `README.md` with a runnable snippet, feature highlights table, updated build/sanitizer instructions, project layout, and examples overview (fixing stale `capability_matrix()` reference to `gpu_capability_matrix()`).
- Reorganized `examples/` into topic folders (`01_basics/`, `02_modules/`, `03_tensors_and_ml/`, `04_data_and_interop/`, `05_vm_and_systems/`, `06_playground/`, `data/`), added `examples/README.md` and `examples/run_all.sh` (check + run + VM parity), expanded `02_modules/` with reusable `math_ops.rex`, `stats.rex`, `assert_utils.rex`, and `aliased_main.rex`, and added new learning/playground/experiment examples.

## [4.1.1] - 2026-12-16
### Fixed
- Hardened integer arithmetic, numeric literal parsing, parser depth limits, and CLI path handling.
- Corrected bytecode VM scoping, comparison errors, and call-frame limits.
- Restored tensor/autograd gradients through views, reductions, concatenation, stacking, and related operations.
- Hardened HTTP response framing and chunk decoding, WAV bounds, JSON serialization cycles, and dataset/tensor argument validation.
- Improved portable native builds and added regression coverage for the reported fixes.

## [4.0.0] - 2026-12-15
### Added
- **Language & Error Handling:** `const` declarations enforced by `sema`, `Result`/`Option` constructors and helpers (`ok`, `err`, `some`, `none`, `is_ok`, `is_err`, `is_some`, `is_none`, `unwrap`, `unwrap_or`).
- **Bytecode Compiler, VM, Debugger & Native Build:** `BytecodeProgram` IR (`src/vm/bytecode.*`), optimizing `BytecodeCompiler` with constant folding & dead-code elimination (`src/vm/compiler.*`), `BytecodeVM` + interactive debugger (`src/vm/vm.*`), `.rexc` binary serialization with FNV-1a checksums, `rex compile`, `rex vm`, `rex debug`, `rex build` (native C++20 binary emitter).
- **Tooling:** `rex lint` static style/safety checker and `rex lsp` JSON-RPC 2.0 Language Server over stdio.
- **Universal CPU Backend:** `src/runtime/cpu_backend.*` with runtime CPUID + OSXSAVE detection, multi-ISA SIMD kernels (`Generic`, `SSE2`, `AVX2`, `AVX-512F`), runtime ISA override for testing/benchmarking, and `CpuThreadPool`.
- **Universal GPU Architecture:** Expanded `src/runtime/gpu.*` to 6 backends (`CPU`, `CUDA`, `ROCm`, `Vulkan`, `SYCL`, `OpenCL`) with `dlopen` probing and honest `capability_matrix()` (`compute_ready=false` when hardware/driver/kernels are unavailable).
- **Tensor & Autograd v4:** Compact dtypes (`f16`, `bf16`, `i8`, `u8`, `i16`, `u16`, `u32`, `u64`, `bool`), `tensor_cat`, `tensor_stack`, `bmm`, `layer_norm`, `masked_fill`, `tensor_is_finite`, `tensor_gather`, `tensor_scatter`, `set_grad_enabled`/`is_grad_enabled`, `tensor_jvp_fd`.
- **Deep Learning & Distributed v4:** `positional_encoding`, `multi_head_attention`, `TransformerBlock`, `LSTMCell`, `GRUCell`, `EarlyStopping`, `distributed_all_reduce_grads`.
- **Data, WebSocket, Concurrency, FFI & ONNX:** `dataset_load_jsonl`, `dataset_save_rexd`, `dataset_load_rexd`, `load_ppm`, `load_wav`, RFC 6455 WebSocket client (`ws_connect`, `ws_send`, `ws_recv`, `ws_close`), `chan_*`, `mutex_*`, `atomic_*`, `dlopen`/`dlsym` C ABI FFI (`ffi_open`, `ffi_close`, `ffi_call_i64`, `ffi_call_f64`), and native binary Protobuf ONNX (`export_onnx`, `import_onnx`).
- **Testing, Fuzzing & Benchmarks:** `tests/test_v4.cpp` (137 total tests passing), `tests/fuzz_v4.cpp` (10,000 inputs across 5 targets, 0 crashes), `benchmarks/bench_v4.cpp`, `examples/v4_*.rex`, `docs/`, and `LICENSE`.

### Fixed
- Fixed `LetStmt` vs `VarStmt` mutability flag inversion in `BytecodeCompiler`.
- Fixed `-o <output>` CLI flag parsing in `rex compile` and `rex build`.

## [2.0.0] - 2026-12-14
- Added package manager (`rex pkg`), HTTP/TLS networking (`net.cpp`), JSON parser, streaming datasets, Conv2D/Pool2D/BatchNorm/Dropout/Embedding layers, AdamW/RMSprop optimizers, REXM binary checkpoints, ONNX-JSON export, and 103 passing tests.

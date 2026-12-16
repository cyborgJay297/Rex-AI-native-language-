# Changelog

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

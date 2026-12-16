

# UNFINISH PROJECT PLEASE USE IF  YOU WANT AND PUSH ISSUES IF YOU FOUND 


# REX Programming Language (v4.0.0)

**REX** (`.rex`) is an independent, AI-native programming language, optimizing bytecode compiler, stack VM, tensor engine, deep learning framework, and package ecosystem implemented in **C++20** with zero Python dependencies.

## Features in v4.0.0
- **Compiler & Execution:** Lexer, recursive-descent parser, module loader, static semantic analyzer (`const`, `let`, `var`, types, mutability), tree-walk interpreter, optimizing bytecode compiler (constant folding + dead-code elimination), `.rexc` binary format with FNV-1a checksums, stack `BytecodeVM`, interactive debugger (`rex debug`), and native executable builder (`rex build`).
- **Universal CPU Backend:** Runtime CPUID + OSXSAVE detection (`Generic`, `SSE2`, `AVX2`, `AVX-512F`, `NEON` guards), multi-ISA SIMD kernels (`simd_add_f32`, `simd_matmul_f32`, etc.), and `CpuThreadPool`.
- **Honest Multi-Backend GPU Architecture:** Probes `CPU`, `CUDA`, `ROCm`, `Vulkan`, `SYCL`, and `OpenCL` via `capability_matrix()` and `dlopen`; never reports a GPU backend as `compute_ready` unless runtime, driver, allocation, and kernels all succeed.
- **Tensor & Autograd:** Compact dtypes (`f16`, `bf16`, `i8`, `u8`, `i16`, `u16`, `u32`, `u64`, `bool`, `f32`, `f64`), `tensor_cat`, `tensor_stack`, `bmm`, `layer_norm`, `masked_fill`, `tensor_is_finite`, `tensor_gather`, `tensor_scatter`, `set_grad_enabled(false)` (`no_grad`), and `tensor_jvp_fd`.
- **Deep Learning & Distributed:** `positional_encoding`, `multi_head_attention`, `TransformerBlock`, `LSTMCell`, `GRUCell`, `EarlyStopping`, and `distributed_all_reduce_grads`.
- **Data, Networking, Concurrency & Interop:** JSONL & `REXD` binary datasets, `PPM` image & `WAV` audio loaders, RFC 6455 WebSocket client (`ws_connect`, `ws_send`, `ws_recv`, `ws_close`), concurrency primitives (`chan_*`, `mutex_*`, `atomic_*`), C ABI FFI (`ffi_open`, `ffi_call_i64`, `ffi_call_f64`, `ffi_close`), and native binary Protobuf ONNX (`export_onnx`, `import_onnx`).
- **Developer Tooling:** `rex lint`, `rex lsp` (JSON-RPC 2.0 over stdio), `rex pkg` (`init`, `add`, `install`, `list`, `publish`).

## Build & Test
```bash
make clean && make -j2
make test    # 137 automated tests (v1/v2/v4)
make fuzz    # 10,000 deterministic fuzz inputs across 5 targets
make bench   # CPU SIMD, VM vs Interpreter, Transformer, REXD, ONNX benchmarks
```

## Quick CLI Usage
```bash
./bin/rex version
./bin/rex check examples/v4_transformer_attention.rex
./bin/rex run examples/v4_transformer_attention.rex
./bin/rex vm examples/v4_bytecode_simd_concurrency.rex
./bin/rex compile examples/v4_onnx_and_rexd.rex -o out.rexc
./bin/rex build examples/v4_bytecode_simd_concurrency.rex -o my_app
./bin/rex lint examples/v4_transformer_attention.rex
```

## Documentation
- `docs/language_spec.md`
- `docs/onnx_compatibility.md`
- `docs/testing_matrix.md`
- `docs/migration_v2_to_v4.md`
- `docs/architecture.md`
- `docs/gpu_and_dependencies.md`

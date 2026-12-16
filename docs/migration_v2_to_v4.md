# Migration Guide: REX v2.0.0 to v4.0.0

REX v4.0.0 is backward-compatible with all REX v2.0.0 programs and packages (all 103 v1/v2 tests pass unchanged).

## New Capabilities in v4.0.0
1. **Bytecode VM & Native Build:**
   - Run scripts faster with `./bin/rex vm script.rex` (23x speedup on `fib(22)`).
   - Compile to `.rexc` with `./bin/rex compile script.rex -o script.rexc`.
   - Build standalone native binaries with `./bin/rex build script.rex -o app`.
   - Step-debug with `./bin/rex debug script.rex`.
2. **Developer Tooling:**
   - Lint code with `./bin/rex lint script.rex`.
   - Start Language Server Protocol over stdio with `./bin/rex lsp`.
3. **Constants & Error Handling:**
   - Use `const NAME: Type = expr` for immutable constants enforced by `sema`.
   - Use `ok(v)`, `err(e)`, `some(v)`, `none()`, `is_ok`, `is_err`, `is_some`, `is_none`, `unwrap`, `unwrap_or`.
4. **CPU SIMD & ThreadPool:**
   - Runtime CPUID + OSXSAVE detection selects `AVX-512F`, `AVX2`, `SSE2`, or `Generic`.
   - Inspect via `cpu_info()`, configure threads via `cpu_set_threads(n)`.
5. **Tensor, Deep Learning & Data Upgrades:**
   - Compact dtypes: `f16`, `bf16`, `i8`, `u8`, `i16`, `u16`, `u32`, `u64`, `bool`.
   - New ops: `tensor_cat`, `tensor_stack`, `bmm`, `layer_norm`, `masked_fill`, `tensor_is_finite`, `tensor_gather`, `tensor_scatter`, `set_grad_enabled(false)`.
   - Attention & sequences: `positional_encoding`, `multi_head_attention`, plus C++ `TransformerBlock`, `LSTMCell`, `GRUCell`, `EarlyStopping`, `distributed_all_reduce_grads`.
   - Loaders: `dataset_load_jsonl`, `dataset_save_rexd`, `dataset_load_rexd`, `load_ppm`, `load_wav`.
   - Networking & FFI: RFC 6455 WebSocket (`ws_connect`, `ws_send`, `ws_recv`, `ws_close`), C ABI FFI (`ffi_open`, `ffi_call_i64`, `ffi_call_f64`, `ffi_close`), and binary Protobuf ONNX (`export_onnx`, `import_onnx`).

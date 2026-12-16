

# REX Programming Language (v4.1.1)

> **Status:** Early-stage, single-maintainer research language; not production-ready. The compiler, VM, tensor stack, and tests are implemented. GPU compute, full LSP support, and a remote package registry are partial or planned. See [the capability status](docs/status.md).

**REX** (`.rex`) is an AI-native programming language, optimizing bytecode compiler, stack VM, tensor engine, deep learning framework, and package ecosystem implemented in **C++20**. Python is not required to build or run REX; the optional local HTTP/HTTPS integration tests use Python when available.

**License:** Apache-2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for third-party and dataset attributions.

## Disclaimer

REX is early-stage software provided under the terms of the Apache License 2.0.
It is provided "AS IS," without warranties or conditions; see sections 7 and 8
of [`LICENSE`](LICENSE). To the extent permitted by applicable law, contributors
are not liable for damages arising from use of, or inability to use, REX.
Nothing in this README limits rights or liabilities that cannot legally be
limited or changes the terms of the license.

You are responsible for evaluating, testing, securing, and monitoring REX
before use; validating its outputs (including AI/model outputs); protecting
your data and backups; and complying with applicable laws and third-party
licenses. REX is not represented as production-ready. Do not rely on it for
safety-critical or other high-impact decisions without appropriate independent
review. No guarantee is made about accuracy, security, availability, support,
or compatibility. This notice is informational and does not guarantee
protection from legal claims; seek qualified legal advice about your situation.

## v4.1.1 maintenance release

This patch release focuses on correctness and robustness across the CLI,
compiler, bytecode VM, tensors/autograd, and runtime input handling. See the
[changelog](CHANGELOG.md) for details.

## Features in v4.1.0
- **Compiler & Execution:** Lexer, recursive-descent parser, module loader, static semantic analyzer (`const`, `let`, `var`, types, mutability), tree-walk interpreter, optimizing bytecode compiler (constant folding + dead-code elimination), `.rexc` binary format with FNV-1a checksums, stack `BytecodeVM`, interactive debugger (`rex debug`), and native executable builder (`rex build`).
- **Language and VM:** Functions, structs, enums, imports, control flow, pattern matching, exceptions, arrays/maps, model and dataset declarations, and bytecode execution for supported model declarations.
- **Universal CPU Backend:** Runtime CPUID + OSXSAVE detection (`Generic`, `SSE2`, `AVX2`, `AVX-512F`, `NEON` guards), multi-ISA SIMD kernels (`simd_add_f32`, `simd_matmul_f32`, etc.), and `CpuThreadPool`.
- **GPU Capability Reporting:** Probes `CPU`, `CUDA`, `ROCm`, `Vulkan`, `SYCL`, and `OpenCL` via `capability_matrix()`; GPU compute is reported ready only when a usable backend and kernels are available. CUDA and Vulkan builds are optional; other GPU backends may be report-only.
- **Tensor & Autograd:** Compact dtypes (`f16`, `bf16`, `i8`, `u8`, `i16`, `u16`, `u32`, `u64`, `bool`, `f32`, `f64`), `tensor_cat`, `tensor_stack`, `bmm`, `layer_norm`, `masked_fill`, `tensor_is_finite`, `tensor_gather`, `tensor_scatter`, `set_grad_enabled(false)` (`no_grad`), and `tensor_jvp_fd`.
- **Deep Learning:** Neural-network layers and models, optimizers, autograd, training and inference helpers, `positional_encoding`, `multi_head_attention`, `TransformerBlock`, `LSTMCell`, `GRUCell`, and `EarlyStopping`.
- **Data, Networking, Concurrency & Interop:** JSONL & `REXD` binary datasets, `PPM` image & `WAV` audio loaders, RFC 6455 WebSocket client (`ws_connect`, `ws_send`, `ws_recv`, `ws_close`), concurrency primitives (`chan_*`, `mutex_*`, `atomic_*`), C ABI FFI (`ffi_open`, `ffi_call_i64`, `ffi_call_f64`, `ffi_close`), and native binary Protobuf ONNX (`export_onnx`, `import_onnx`).
- **Developer Tooling:** `rex lint`, a minimal `rex lsp` JSON-RPC stdio endpoint (initialize/shutdown/exit), and package commands (`init`, `add`, `remove`, `install`, `update`, `list`, `search`, `info`). `rex publish` currently writes a local manifest digest; it does not upload to a registry.

## Build & Test

Requires CMake 3.20+, a C++20 compiler, Ninja (for the commands below), and OpenSSL development files. On Windows, use MSYS2 UCRT64 or MSVC with the required dependencies available to CMake.

```bash
cmake -S . -B build-cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake
ctest --test-dir build-cmake --output-on-failure
```

The CTest suite includes unit/integration tests and 10,000 deterministic fuzz rounds across five lexer/parser, JSON, bytecode, binary-loader, and manifest targets. Build with `-DREX_WERROR=ON` to treat compiler warnings as errors. Benchmarks are built by default as `build-cmake/rex_bench`.

GitHub Actions runs warning-as-error builds and tests on Windows, Ubuntu, and
macOS for every branch push and pull requests targeting `main`. Separate jobs
run the suite with AddressSanitizer/UndefinedBehaviorSanitizer and run the
fuzzer with a fixed 60-second budget.

## Quick CLI Usage

Run these commands from the repository root. On Windows, use `build-cmake\rex.exe` in place of `build-cmake/rex`.

```bash
build-cmake/rex version
build-cmake/rex check examples/v4_transformer_attention.rex
build-cmake/rex run examples/v4_transformer_attention.rex
build-cmake/rex vm examples/v4_bytecode_simd_concurrency.rex
build-cmake/rex compile examples/v4_onnx_and_rexd.rex out.rexc
build-cmake/rex build examples/v4_bytecode_simd_concurrency.rex my_app
build-cmake/rex lint examples/v4_transformer_attention.rex
build-cmake/rex run examples/train_xor.rex
build-cmake/rex run examples/train_iris.rex
```

The XOR example trains a small neural network and demonstrates saving, loading, and running inference with the trained model. The Iris example demonstrates CSV loading, train/test splitting, classification, and save/reload inference.

## Machine-Learning Demonstration

`examples/train_iris.rex` trains a 4→16→16→3 classifier on the 150-row [UCI Iris dataset](https://archive.ics.uci.edu/dataset/53/iris) (CC BY 4.0; Fisher, 1936). With seed 42, it uses 120 rows for training and 30 held-out rows for testing. One verified run scored 30/30 on that test split and 3/3 on the save/reload probes.

This is evidence that REX's data, training, evaluation, and model-persistence path works on a small classification task—not a broad benchmark or proof of general language understanding. Results may vary if the split, seed, or training configuration changes.

## Documentation
- `docs/getting_started.md` — install on Windows and run your first program
- `docs/tutorials.md` — guided learning path through the examples
- `docs/cheat_sheet.md` — syntax and CLI quick reference
- `docs/language_spec.md`
- `docs/status.md` — implemented, partial, and planned capabilities
- `docs/onnx_compatibility.md`
- `docs/testing_matrix.md`
- `docs/migration_v2_to_v4.md`
- `docs/architecture.md`
- `docs/gpu_and_dependencies.md`
- `NOTICE` — bundled third-party and dataset attribution notices

## Release Downloads

The [GitHub Releases page](https://github.com/cyborgJay297/Rex-AI-native-language-/releases)
contains versioned binaries. Matching `v<version>` releases include a Windows
x64 installer and Linux/macOS tar archives. Those archives are unsigned and
not yet tested across a broad range of distributions or hardware; consult each
release's notes and use
[`docs/getting_started.md`](docs/getting_started.md) to build from source if an
artifact is incompatible.

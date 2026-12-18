# REX Programming Language

[![Version](https://img.shields.io/badge/version-v4.2.1-blue.svg)](CHANGELOG.md)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](CMakeLists.txt)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)
[![CI](https://github.com/cyborgJay297/Rex-AI-native-language-/actions/workflows/ci.yml/badge.svg)](https://github.com/cyborgJay297/Rex-AI-native-language-/actions/workflows/ci.yml)

**AI-native programming language, bytecode VM, tensor engine, and deep learning runtime written in C++20.**

[Quick Start](#build--test) · [Examples](examples/README.md) · [Tutorials](docs/tutorials.md) · [Cheat Sheet](docs/cheat_sheet.md) · [Language Spec](docs/language_spec.md) · [Status](docs/status.md) · [Releases](https://github.com/cyborgJay297/Rex-AI-native-language-/releases)

> **Status:** Early-stage, single-maintainer research language — **not production-ready**. The compiler, bytecode VM, tensor/autograd stack, and test suite are implemented and tested; GPU compute, a full LSP, and a remote package registry are partial or planned. See [`docs/status.md`](docs/status.md).

Python is **not** required to build or run REX.

---

## REX at a Glance

```rex
-- Typed bindings, pipelines, closures, Option/Result, tensors, and autograd
const TARGET: f64 = 4.0

fn safe_div(a: f64, b: f64) -> Result<f64, str> {
    if b == 0.0 { return err("division by zero") }
    return ok(a / b)
}

-- Reverse-mode autograd with built-in SGD
let w = tensor_param(tensor_from([0.0]))
let opt = sgd([w], 0.25)
for _ in range(0, 15) {
    opt_zero_grad(opt)
    let diff = w - TARGET
    backward(sum(diff * diff))
    step(opt)
}

print("w:", t_get(w, [0]))
print("ratio:", unwrap_or(safe_div(9.0, 2.0), -1.0))
print("equal:", [1, 2] == [1, 2], tensor_from([true, false]) == tensor_from([true, false]))
```

Output:

```text
w: 3.99988
ratio: 4.5
equal: true true
```

---

## Highlights

| Area | What's Included |
|---|---|
| **Language** | `const`/`let`/`var`, optional type annotations, functions, lexical closures, mutual recursion, `\|>` pipelines, `struct`, `enum`, `match`/`case`, `try`/`catch`/`throw`, `Option<T>` & `Result<T, E>` (function syntax), raw strings `r"..."`, and cycle-safe structural `==`/`!=`. |
| **Execution** | Tree-walk interpreter (`rex run`), optimizing `.rexc` v3 bytecode compiler & stack VM (`rex compile`, `rex vm`, backward-compatible with v1/v2, FNV-1a checksums, constant folding, DCE), interactive step debugger (`rex debug`), profiler (`rex profile`), and standalone native executable builder (`rex build`, in-memory `.rexc` loading, no runtime `TMPDIR`, `REX_CXX` override). |
| **Safety & Parity** | Unified recursion limit across interpreter and VM (default `64`, max `256`, `--max-depth N`), uncatchable VM instruction fuel limit (`--max-steps N`), Bacon-Rajan cycle collection (`gc_collect()`), iterative `O(1)`-stack deep-container printing/equality/teardown, exact checked `i64`/`u64` and integer-tensor arithmetic, safe `int + f16` promotion (`f32`/`f64`), strict HTTP/WS request header & URL validation, and directory-input rejection across CLI commands. |
| **Tensors & Autograd** | 13 dtypes (`bool`, `i8`–`i64`, `u8`–`u64`, `f16`, `bf16`, `f32`, `f64`), broadcasting, tensor-scalar ops, `masked_fill` mask broadcasting, `matmul`, `bmm`, `reshape`, `transpose`, `t_slice`, `tensor_cat`/`stack`/`gather`/`scatter`, `layer_norm`, and reverse-mode autograd with `set_grad_enabled(false)`. |
| **Deep Learning** | Declarative `model { layers { ... } }`, validated `train ... using ...` (`adam`/`sgd`, `mse`/`cross_entropy`), `infer`, `nn_sequential` + `layer_*` (Linear, Conv2D, Max/AvgPool2D, BatchNorm, Dropout, Embedding, GELU/SiLU/LeakyReLU), attention & `positional_encoding`, `adamw`/`rmsprop`, LR schedulers, and `.rexm` checkpoints. |
| **CPU & GPU Backends** | Runtime CPUID/OSXSAVE detection (`Generic`, `SSE2`, `AVX2`, `AVX-512F`, `NEON` guards), `cpu_info()` / `cpu_set_simd()` / `cpu_set_threads()`, and `gpu_capability_matrix()` reporting (`CPU`, `CUDA`, `ROCm`, `Vulkan`, `SYCL`, `OpenCL`; optional CUDA/Vulkan builds; others report-only). |
| **Data, Net & Interop** | CSV, JSONL, streaming CSV, `REXD` binary datasets, `PPM`/`WAV` loaders, JSON (with `.0` float preservation and UTF-16 surrogate pairs), SHA-256, HTTP/HTTPS, RFC 6455 WebSocket, `chan_*`/`mutex_*`/`atomic_*`, C ABI FFI (`ffi_*`), and native binary Protobuf ONNX (`export_onnx`/`import_onnx`, with `ValueInfoProto` types/shapes). |
| **Tooling & Packages** | `rex check`, `rex lint`, `rex fmt`, `rex doc`, `rex ast`, minimal `rex lsp` (stdio JSON-RPC), `rex new`, and local package commands (`init`, `add`, `remove`, `install`, `update`, `list`, `search`, `info`) with staged atomic SHA-256 verification. `rex publish` writes a local manifest digest (`dist/package.sha256`; no remote upload). |

See [`CHANGELOG.md`](CHANGELOG.md) for full release notes and recent `[Unreleased]` fixes.

---

## Build & Test

**Requirements:** CMake 3.20+, a C++20 compiler, Ninja, and OpenSSL development files (Linux/macOS; on Windows, use MSYS2 UCRT64 or MSVC — see [`docs/getting_started.md`](docs/getting_started.md)).

```bash
cmake -S . -B build-cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake
ctest --test-dir build-cmake --output-on-failure
```

- Pass `-DREX_WERROR=ON` to build with warnings as errors (verified clean on GCC 12 at `-O2`, `-O3`, and under ASan+UBSan).
- Sanitizer builds automatically forward `-fsanitize=...` flags into `rex build` (no `g++` wrapper required):
  ```bash
  cmake -S . -B build-san -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
    -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined" -DREX_WERROR=ON
  cmake --build build-san && ctest --test-dir build-san --output-on-failure
  ```
- Benchmarks are built by default as `build-cmake/rex_bench`.
- CTest runs the unit/integration suite (`rex_tests`, 255 checks) and 12,000 deterministic fuzz rounds (`rex_fuzz`, supporting `--seed U64` and `--duration-seconds N`) across lexer/parser, JSON, bytecode, binary loaders, manifests, and ONNX/REXD/PPM/WAV/JSONL loaders.

GitHub Actions runs `-DREX_WERROR=ON` builds on Ubuntu, macOS, and Windows on every push and pull request to `main`, plus Linux ASan/UBSan/LSan, ThreadSanitizer, and a 60-second timed fuzz job.

---

## Quick CLI Usage

Run from the repository root (on Windows, use `build-cmake\rex.exe`):

```bash
build-cmake/rex version
build-cmake/rex check   examples/01_basics/hello.rex
build-cmake/rex run     examples/01_basics/hello.rex
build-cmake/rex vm      examples/01_basics/closures_and_recursion.rex
build-cmake/rex compile examples/04_data_and_interop/onnx_and_rexd.rex out.rexc
build-cmake/rex build   examples/02_modules/main.rex my_app && ./my_app
build-cmake/rex debug   examples/05_vm_and_systems/debug_walkthrough.rex
build-cmake/rex lint    examples/03_tensors_and_ml/transformer_attention.rex
build-cmake/rex run     examples/03_tensors_and_ml/train_xor.rex
build-cmake/rex run     examples/03_tensors_and_ml/train_iris.rex
```

---

## Examples & Playground

[`examples/`](examples/README.md) is organized by topic and includes reusable modules, a self-checking test template, and small ML experiments:

```text
examples/
├── README.md                  # Full catalog + interpreter/VM compatibility matrix
├── run_all.sh                 # Check, run & verify VM parity across all examples
├── data/                      # iris_150.csv & iris_mini.csv (see NOTICE)
├── 01_basics/                 # hello, pipeline, language_features, closures, Option/Result, JSON
├── 02_modules/                # Reusable math_ops, stats, assert_utils + direct & aliased mains
├── 03_tensors_and_ml/         # autograd, dtypes, gradient_descent, XOR, Iris, CNN, attention
├── 04_data_and_interop/       # streaming CSV, JSON/SHA-256/env/GPU, ONNX & REXD round-trips
├── 05_vm_and_systems/         # bytecode/concurrency & interactive debugger walkthrough
└── 06_playground/             # Editable sandbox, mini_test_suite, LR sweep, activation compare
```

Run the entire example suite (including VM parity checks):

```bash
./examples/run_all.sh
```

---

## Project Layout

```text
src/
├── frontend/    # Lexer, parser, AST, diagnostics, types, module loader, semantic analyzer
├── runtime/     # Values, interpreter, builtins, tensors, autograd, NN, CPU/GPU, JSON, HTTP/WS, ONNX/FFI
├── vm/          # .rexc bytecode IR/serializer, optimizing compiler, stack VM, debugger
├── pkg/         # Local package manager (rex.toml, rex.lock, atomic staged SHA-256 installs)
├── platform/    # Cross-platform POSIX/Windows layer (sockets, processes, atomic writes, dlopen)
└── cli/         # `rex` command-line interface & standalone native-build driver
tests/           # rex_tests (unit/integration) & rex_fuzz (6-target deterministic fuzzer)
benchmarks/      # rex_bench (SIMD & runtime microbenchmarks)
examples/        # Organized runnable examples, reusable modules & playground
docs/            # Guides, tutorials, cheat sheet, spec, and compatibility matrices
```

---

## Machine-Learning Demonstration

`examples/03_tensors_and_ml/train_iris.rex` trains a 4→16→16→3 classifier on the 150-row [UCI Iris dataset](https://archive.ics.uci.edu/dataset/53/iris) (CC BY 4.0; Fisher, 1936). With seed 42, it uses 120 rows for training and 30 held-out rows for testing. One verified run scored 30/30 on that test split and 3/3 on the save/reload probes.

This demonstrates that REX's data, training, evaluation, and model-persistence path works on a small classification task — not a broad benchmark or proof of general model quality. Results may vary with different splits, seeds, or hyperparameters.

---

## Documentation

| Document | Purpose |
|---|---|
| [`docs/getting_started.md`](docs/getting_started.md) | Install releases or build from source and run your first script |
| [`docs/tutorials.md`](docs/tutorials.md) | Hands-on 11-lesson walkthrough with runnable code and outputs |
| [`docs/cheat_sheet.md`](docs/cheat_sheet.md) | Complete CLI, debugger, syntax, builtin, and gotcha reference |
| [`examples/README.md`](examples/README.md) | Example catalog, module toolkit, and playground guide |
| [`docs/language_spec.md`](docs/language_spec.md) | Concise language, type system, equality, and execution-mode spec |
| [`docs/onnx_compatibility.md`](docs/onnx_compatibility.md) | Export/import operator table and ONNX limitations |
| [`docs/status.md`](docs/status.md) | Implemented, partial, and planned capabilities |
| [`docs/roadmap.md`](docs/roadmap.md) | Phased production-readiness roadmap and milestones |
| [`docs/stability.md`](docs/stability.md) | Stability, `.rexc`/`.rexm` compatibility, and deprecation policy |
| [`docs/gpu_and_dependencies.md`](docs/gpu_and_dependencies.md) | Optional CUDA/Vulkan builds and backend probing |
| [`docs/architecture.md`](docs/architecture.md) | High-level compiler and runtime architecture |
| [`docs/testing_matrix.md`](docs/testing_matrix.md) | Current test/CI baseline and historical v4.0.0 snapshot |
| [`docs/migration_v2_to_v4.md`](docs/migration_v2_to_v4.md) | Upgrading from v2.0.0 to v4.x |
| [`CHANGELOG.md`](CHANGELOG.md) | Release history and unreleased changes |
| [`NOTICE`](NOTICE) | Third-party and dataset attribution notices |

---

## Release Downloads

Pre-built binaries are published on the [GitHub Releases page](https://github.com/cyborgJay297/Rex-AI-native-language-/releases) (Windows x64 installer, Linux/macOS tar archives, and `SHA256SUMS` starting with `v4.2.0` for matching version-tagged releases). Archives are unsigned and not yet tested across a broad range of distributions or hardware; build from source via [`docs/getting_started.md`](docs/getting_started.md) if an artifact is incompatible.

---

## License & Disclaimer

Licensed under **Apache-2.0**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

REX is early-stage software provided under the terms of the Apache License 2.0. It is provided "AS IS," without warranties or conditions; see sections 7 and 8 of [`LICENSE`](LICENSE). To the extent permitted by applicable law, contributors are not liable for damages arising from use of, or inability to use, REX. Nothing in this README limits rights or liabilities that cannot legally be limited or changes the terms of the license.

You are responsible for evaluating, testing, securing, and monitoring REX before use; validating its outputs (including AI/model outputs); protecting your data and backups; and complying with applicable laws and third-party licenses. REX is not represented as production-ready. Do not rely on it for safety-critical or other high-impact decisions without appropriate independent review. No guarantee is made about accuracy, security, availability, support, or compatibility. This notice is informational and does not guarantee protection from legal claims; seek qualified legal advice about your situation.

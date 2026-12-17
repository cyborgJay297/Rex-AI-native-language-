# REX v4.2.0 Architecture Overview

REX is a self-contained C++20 language and ML scripting toolchain. Every
execution mode shares a single frontend (`Lexer` → `Parser` → `ModuleLoader` →
`SemanticAnalyzer`), backed by a tree-walk interpreter, an optimizing stack-based
bytecode VM (`.rexc` v3), an interactive debugger, and a native packaging helper.

## End-to-End Pipeline

```text
  .rex source(s)
        │
        ▼
  Lexer (src/frontend/lexer.*)
        │  tokens + SourceSpan
        ▼
  Parser (src/frontend/parser.*)
        │  AST + ModuleLoader (src/frontend/module.*, topological ModuleGraph)
        ▼
  SemanticAnalyzer (src/frontend/sema.*, types.*, diagnostics.*)
        │
        ├──────────────────────────────┐
        ▼                              ▼
  Interpreter                     BytecodeCompiler (src/vm/compiler.*)
  (src/runtime/interpreter.*)          │  constant folding, DCE, isolated module
  tree-walk execution +                │  environments → .rexc v3 + FNV-1a checksum
  `rex run` / `rex profile` / REPL     ▼
        │                         validate_bytecode (src/vm/bytecode.*)
        │                              │
        │                              ├─► BytecodeVM (src/vm/vm.*)
        │                              │   `rex vm`, `rex debug`, `rex compile`
        │                              │   (`--max-depth`, `--max-steps` fuel limit)
        │                              │
        │                              └─► Native executable (`rex build`)
        │                                  embeds .rexc bytes, loads via
        │                                  load_rexc_from_memory + librex_core
        └──────────────┬───────────────┘
                       ▼
           Shared Runtime & ML Engine (src/runtime/)
```

## Source Layout

### `src/frontend/` — Parsing, Modules & Type Checking
- `token.hpp`, `lexer.{hpp,cpp}`: Tokenizer tracking lines, columns, and
  source spans.
- `ast.{hpp,cpp}`, `parser.{hpp,cpp}`: Recursive-descent parser covering
  expressions, control flow, `struct`, `enum`, `match`/`case`, `try`/`catch`/`throw`,
  functions/lambdas, `import` (direct and `as alias`), and declarative ML blocks
  (`model`, `dataset`, `train`, `infer`).
- `module.{hpp,cpp}`: `ModuleLoader` (enforcing `is_regular_file`), relative
  import resolution, cycle detection, and topological `ModuleGraph` ordering.
- `types.{hpp,cpp}`, `sema.{hpp,cpp}`, `diagnostics.{hpp,cpp}`: Type annotations
  (primitives, all 13 `tensor<DType>` dtypes, `Option<T>`, `Result<T, E>`),
  `const` immutability checks, `train` config validation, and structured
  diagnostics (`E1xxx`–`E3xxx`).

### `src/vm/` — Bytecode Compiler & Virtual Machine
- `bytecode.{hpp,cpp}`: `.rexc` v1–v3 instruction set (50 opcodes; v2/v3
  opcodes are appended after `HALT` to preserve v1/v2 numeric IDs), binary
  serialization with FNV-1a 64-bit checksums, `load_rexc_from_memory`, and
  `validate_bytecode` (version, jump target, constant/name/function/model index
  checks).
- `compiler.{hpp,cpp}`: Compiles `ModuleGraph` in topological order with
  per-module isolated environments (`PUSH_SCOPE`/`POP_SCOPE`), constant folding,
  dead-code elimination, lexical closures (`MAKE_CLOSURE`), `match`/`case` with
  loop unwind, `try`/`catch`/`throw` handler tables, `for ... in` over `null`
  elements (`ITER_NEXT` `a = 1`), and dynamic `model` layer expressions
  (`BUILD_MODEL`).
- `vm.{hpp,cpp}`: Stack-based `BytecodeVM` supporting standard execution and
  interactive step-debugging (`(line, call_depth)` breakpoints), shared
  declarative ML helpers (`build_declarative_model`, `build_declarative_dataset`,
  `run_declarative_train`), legacy `MODEL_DECL` compatibility, configurable call
  depth (`--max-depth`, default 64, max 256), and an uncatchable
  instruction-count fuel limit (`--max-steps`).

### `src/runtime/` — Values, Memory, Tensors, ML & I/O
- `value.{hpp,cpp}`, `int_math.hpp`: Tagged `Value` variant, cycle-safe
  structural equality (`==`/`!=`), checked integer arithmetic, and `Environment`
  frames.
- `gc.{hpp,cpp}`: Bacon-Rajan trial-deletion cycle collector covering `Array`,
  `Map`, `Struct`, `ModuleNamespace`, and `Environment` graphs (triggered on an
  adaptive threshold, on interpreter/VM teardown, or via `gc_collect()`),
  coordinated with `GcExecGuard` / `GcPauseGuard` for thread safety across
  `future_spawn` workers.
- `interpreter.{hpp,cpp}`: Tree-walk evaluator plus the shared declarative
  `model`/`dataset`/`train` builders called by both interpreter and VM.
- `builtins.{hpp,cpp}`, `builtins_v2.{hpp,cpp}`, `builtins_v4.{hpp,cpp}`:
  Standard-library builtins registered into the global environment.
- `cpu_backend.{hpp,cpp}`, `tensor.{hpp,cpp}`, `tensor_v4.{hpp,cpp}`: CPU SIMD
  feature dispatch (`Generic`, `SSE2`, `AVX2`, `AVX-512F`, `NEON`/`SVE`),
  multi-dtype tensors (13 dtypes), broadcasting, views, and reverse-mode
  autograd.
- `nn.{hpp,cpp}`, `nn_v4.{hpp,cpp}`, `dataset.{hpp,cpp}`: Layers (`Linear`,
  `Conv2d`, activations, `Dropout`, `BatchNorm`, pooling, etc.), optimizers
  (`SGD`, `Adam`), losses, schedulers, and dataset loaders.
- `persist.{hpp,cpp}`, `ffi_onnx.{hpp,cpp}`: Checksummed `.rexm` v1–v2 model
  checkpoints and native binary ONNX protobuf export/import (see
  [`onnx_compatibility.md`](onnx_compatibility.md)).
- `gpu.{hpp,cpp}`, `gpu_cuda.cu`: Hardware capability probing and optional
  opt-in CUDA/Vulkan scaffolding (disabled by default; see
  [`gpu_and_dependencies.md`](gpu_and_dependencies.md)).
- `json.{hpp,cpp}`, `net.{hpp,cpp}`, `data_net_v4.{hpp,cpp}`: JSON/JSONL,
  HTTP/HTTPS (OpenSSL) with header/redirect hardening, RFC 6455 WebSocket client
  (with TLS IP-literal verification and 16 MiB frame cap), bounded PPM/WAV media
  loaders, and `future_spawn` concurrency primitives.

### `src/platform/`, `src/pkg/`, `src/cli/` & `src/version.hpp`
- `src/platform/`: POSIX (`platform_posix.cpp`) and Win32 (`platform_win.cpp`)
  socket/process wrappers plus shared helpers (`platform.{hpp,cpp}`).
- `src/pkg/pkg_manager.{hpp,cpp}`: `rex.toml` / `rex.lock` manifest handling,
  SHA-256 verification, and atomic staged local package installs.
- `src/cli/main.cpp`: Unified `rex` CLI (`run`, `vm`, `compile`, `build`,
  `debug`, `profile`, `check`, `fmt`, `doc`, `repl`, `init`, `install`,
  `publish`, `test`, `bench`, `info`).
- `src/version.hpp`: Generated/populated version string (`rex::kRexVersion`).

### `tests/`, `benchmarks/` & `examples/`
- `tests/`: `test_main.cpp`, `test_v2.cpp`, `test_v4.cpp` (unit, parity, GC,
  hardening, concurrency, and CLI tests) and `fuzz_v4.cpp` (6-target deterministic
  or timed fuzzer, including bounded-fuel execution of validated random
  bytecode).
- `benchmarks/`: `bench_v2.cpp`, `bench_v4.cpp`.
- `examples/`: 28 `.rex` programs organized under `01_basics/` through
  `06_playground/` (plus `data/`), verified across `rex check`, `rex run`, and
  `rex vm` via `examples/run_all.sh`.

See [`testing_matrix.md`](testing_matrix.md) for current verification baselines,
[`stability.md`](stability.md) for compatibility guarantees, and
[`roadmap.md`](roadmap.md) for planned milestones.

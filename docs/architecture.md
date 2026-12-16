# REX v2.0.0 Architecture

REX is structured as a modular C++20 compiler frontend, AI/tensor runtime, networking stack, and package manager.

## Directory Layout

- `src/frontend/`
  - `diagnostics.hpp/.cpp`: Source location spans and formatted multi-file error/warning reporting (`E0xxx` lexer, `E1xxx` parser, `E2xxx` semantic/module, `E3xxx` runtime).
  - `token.hpp` & `lexer.cpp`: Tokenizer supporting `--` line comments, nested `/* ... */` block comments, `|>` pipelines, `=>` match arms, and all REX keywords.
  - `ast.hpp/.cpp`: AST nodes including `MapLitExpr` (`{"k": v}`), `StructDecl`, `EnumDecl`, `ModelDecl`, `DatasetDecl`, `TrainStmt`, `InferExpr`, `MatchStmt`, `TryCatchStmt`.
  - `parser.hpp/.cpp`: Recursive-descent parser with `allow_struct_init_` disambiguation and map/brace literal parsing.
  - `types.hpp/.cpp`: Static type representation (`I64`, `F64`, `Bool`, `Str`, `Null`, `Array`, `Map`, `Tensor`, `Struct`, `Enum`, `Model`, `Dataset`, `Optimizer`, `Agent`, `Function`, `Any`).
  - `module.hpp/.cpp`: Recursive relative import loader, diamond deduplication, topological sort, and cycle detection (`E2101`).
  - `sema.hpp/.cpp`: Static semantic analyzer (lexical scoping, `let` immutability, loop-depth tracking, `Struct`/`Enum`/map resolution, module alias namespaces, definite-return checking, and builtin registration).
- `src/runtime/`
  - `gpu.hpp/.cpp` & `gpu_cuda.cu`: `GpuRuntime` device discovery and backend abstraction (`CPU`, `CUDA`, `Vulkan`) with explicit unavailability diagnostics.
  - `tensor.hpp/.cpp`: Compact `TensorBuffer` (`f32`/`f64`/`i32`/`i64`), zero-copy strided views (`t_slice`, `transpose`, contiguous `reshape`), `safe_shape_numel`, live/peak memory telemetry, broadcasting, `matmul`, `conv2d`, pooling, attention, and reverse-mode `GradNode` autograd.
  - `dataset.hpp/.cpp`: Eager `DatasetValue` and bounded-memory `DatasetStream` (`from_csv`, `from_dataset`) with `memory_limit_bytes` enforcement.
  - `nn.hpp/.cpp`: `Layer` hierarchy (`Linear`, `ReLU`, `Sigmoid`, `Tanh`, `Softmax`, `GELU`, `SiLU`, `LeakyReLU`, `Conv2D`, `MaxPool2D`, `AvgPool2D`, `BatchNorm`, `Dropout`, `Embedding`), `ModelValue` (with `train`/`eval` mode), and `OptimizerValue` (`SGD`, `Adam`, `AdamW`, `RMSprop`, LR schedulers).
  - `persist.hpp/.cpp`: Portable little-endian `REXM` v2 binary serialization (backward-compatible with v1), FNV-1a 64-bit checksums, checkpoints, and ONNX-JSON graph export.
  - `json.hpp/.cpp`: RFC 8259 JSON parser and serializer.
  - `net.hpp/.cpp`: POSIX socket + OpenSSL 3 HTTP/HTTPS client, TLS verification, SHA-256 (`EVP_sha256`), `download_file` (`.part` atomic rename, `Range` resume, path traversal checks), `upload_file`, and `api_request` retry/redaction.
  - `value.hpp/.cpp`: Tagged `std::variant` runtime value system including `MapPtr` and `DatasetStreamPtr`.
  - `builtins.hpp/.cpp` & `builtins_v2.cpp`: Built-in function registry bridging REX calls to C++ runtime subsystems.
  - `interpreter.hpp/.cpp`: Tree-walk interpreter with profiling hooks, per-module isolated `Environment`s, and declarative `model`/`dataset`/`train`/`infer` execution.
- `src/pkg/pkg_manager.hpp/.cpp`: `rex.toml` / `rex.lock` manifest handling, SemVer constraint resolution, transitive dependency graph, SHA-256 verification, and local cache/install directories.
- `src/cli/main.cpp`: CLI entry point (`version`, `check`, `run`, `ast`, `profile`, `fmt`, `doc`, `new`, `init`, `add`, `remove`, `install`, `update`, `list`, `search`, `info`, `help`).
- `tests/` & `benchmarks/`: 103 automated tests (`test_main.cpp`, `test_v2.cpp`) and reproducible CPU benchmarks (`benchmarks/bench_v2.cpp`).

# REX Production-Readiness Roadmap

This roadmap tracks what is required to move REX from an early-stage research
language toward a dependable, production-grade toolchain, organized around
explicit scope and honest status (see [`status.md`](status.md)).

## Current Baseline (`4.2.1`)

REX ships a self-contained C++20 pipeline (lexer, parser, semantic analyzer,
tree-walk interpreter, `.rexc` v3 bytecode compiler/VM, interactive debugger,
native packaging helper, CPU SIMD tensor/autograd engine, HTTP/HTTPS & WebSocket
client, local package manager, and native binary ONNX import/export for a
documented subset) verified under `-DREX_WERROR=ON` across Release,
RelWithDebInfo, ASan+UBSan+LSan, and ThreadSanitizer.

Known limits outside Phase 1 remain documented in [`status.md`](status.md),
[`onnx_compatibility.md`](onnx_compatibility.md), and
[`gpu_and_dependencies.md`](gpu_and_dependencies.md).

---

## Phase 0 — Scope & Positioning

Before committing to custom-kernel or ecosystem scope, define REX's primary
target and keep documentation aligned with actual capabilities:

- [ ] **Pick the primary production target** (embedded scripting/inference DSL,
  CPU ML scripting runtime, or full GPU-backed deep-learning framework).
- [x] **Document a formal stability / compatibility policy** for language
  syntax, `.rexc` bytecode versions, `.rexm` checkpoints, and CLI flags —
  added [`stability.md`](stability.md) (`.rexc` v3 preserves v1/v2 opcode IDs
  and fallback paths).
- [x] **Align version metadata across legacy docs** (`architecture.md`,
  `gpu_and_dependencies.md`, `testing_matrix.md`) with `src/version.hpp`
  (`4.2.1`).

---

## Phase 1 — Correctness, Safety & Parity *(Milestone 1)*

Goal: one consistent language across every execution mode, bounded handling of
untrusted inputs and cyclic graphs, and automated sanitizer/example coverage in CI.

- [x] **Full interpreter ↔ bytecode VM parity (`.rexc` v3):**
  - Added `MEMBER_SET`, `MAKE_STRUCT`, `MAKE_ENUM`, `MAKE_MODULE`, `INFER`,
    `TRY_BEGIN`, `TRY_END`, `THROW`, `DATASET_DECL`, and `TRAIN` opcodes
    (appended after `HALT = 38` to preserve v1/v2 compatibility), plus
    `BytecodeProgram` version checks in `load_rexc_from_memory` and shared
    declarative `dataset`/`train` helpers between the interpreter and VM.
  - Added `match`/`case` compilation (with proper loop `break`/`continue` scope
    unwinding), `try`/`catch`/`throw` handler unwinding (across calls, nested
    rethrows, runtime errors, and `break`/`continue`/`return`), and `for ... in`
    iteration over arrays containing `null` (`ITER_NEXT` flag `a = 1`).
  - Added `ModuleNamespace` lookup in `MEMBER_GET` and per-module isolated
    environments in `BytecodeCompiler::compile_graph` (supporting both direct
    and aliased `import "..." as alias` without leaking private helpers).
  - Verified all 25 runnable examples on `rex run` and `rex vm` (24 exact stdout
    matches + `cnn_and_schedulers.rex` exit-status match) and native `rex build`
    on the 7 newly-supported examples with missing `TMPDIR`.
- [x] **Cycle collector (`src/runtime/gc.{hpp,cpp}`):**
  - Added Bacon-Rajan trial-deletion cycle collection over `Array`, `Map`,
    `Struct`, `ModuleNamespace`, and `Environment` graphs (reclaiming unbroken
    self/mutual container and multi-hop closure cycles automatically on adaptive
    threshold and interpreter/VM teardown).
  - Exposed the `gc_collect()` builtin returning the reclaimed object count.
  - Synchronized via `GcExecGuard` and `GcPauseGuard` (including `future_spawn`
    worker lifetimes) so concurrent threads never race on `shared_ptr::use_count()`.
- [x] **Network, media & bytecode input hardening:**
  - WebSocket client (`ws_connect` / `ws_recv_text`): strict `HTTP/1.1 101`
    status-line validation, RFC 6455 `Sec-WebSocket-Accept` verification,
    bracketed IPv6 authority parsing, IPv4/IPv6 literal TLS verification via
    `X509_VERIFY_PARAM_set1_ip_asc` (omitting SNI for IP literals), RAII socket/TLS
    cleanup on handshake failure, RFC 6455 MSB rejection on 64-bit frame lengths,
    and a 16 MiB frame payload cap before allocation.
  - Media loaders (`load_ppm_image`, `load_wav_audio`): regular-file and 256 MiB
    file-size checks, PPM dimension/pixel-count overflow guards, `P6` `maxval <= 255`
    check, pre-allocation remaining-byte validation for both `P6` and `P3`, and
    rejection of zero-sample WAV data chunks.
  - VM stack-underflow guards before vector allocation on `PRINT`, `MAKE_ARRAY`,
    `MAKE_MAP`, and all v3 container/declaration opcodes.
- [x] **Expanded CI, sanitizers & fuzzing:**
  - Wired `./examples/run_all.sh` into `.github/workflows/ci.yml` on Linux,
    macOS, Windows (MSYS2 UCRT64), and the ASan+UBSan+LSan job.
  - Added a dedicated Linux ThreadSanitizer (`-fsanitize=thread`) CI job with a
    matching `g++` wrapper for `rex build`.
  - Expanded `tests/fuzz_v4.cpp` to 6 targets (12,000 default deterministic
    rounds; adding ONNX Protobuf, REXD, PPM, WAV, and JSONL loaders, widening
    bytecode opcode fuzzing to `0..63`, and executing validated random bytecode
    under the VM fuel limit) and added differential, cycle-collector, fuel-limit,
    dynamic-`model`, hardening, and concurrency tests in `tests/test_v4.cpp`
    (238 checks in v4.2.0; 255 in v4.2.1 after adding regression checks `16a`–`16k`).
- [x] **VM instruction-count ("fuel") limit & dynamic `model` layer arguments:**
  - Added `BytecodeVM::set_max_instructions(size_t)` (`0` = unlimited) checked
    outside the `try`/`catch` dispatch block so loops cannot swallow fuel
    exhaustion, exposed via `--max-steps N` / `--max-steps=N` (exit `2` on
    invalid values, exit `1` on exhaustion) on `rex vm` and `rex debug`, and
    wired into `tests/fuzz_v4.cpp` target 3.
  - Added shared `build_declarative_model(...)` (with strict runtime type/range
    validation for `dense`/`linear`, `dropout`, and `batch_norm`) and the
    `BUILD_MODEL` opcode (appended after `TRAIN`; legacy `MODEL_DECL` kept for
    v1/v2 compatibility) so declarative `model` layer arguments evaluate arbitrary
    runtime expressions on the VM and `rex build`.
- [ ] **Remaining Phase 1 follow-ups:**
  - Add continuous coverage-guided fuzzing (`libFuzzer` / OSS-Fuzz) and tighten
    `sema.cpp` static checks for `any`-typed builtins.
  - Add a native OS trust-store option on Windows/macOS (beyond OpenSSL default
    paths and `ca_file` / `SSL_CERT_FILE`) and add a Windows MSVC CI job.

---

## Phase 2 — Performance, Packaging & Release Engineering *(Milestone 2)*

Goal: predictable CPU compute performance, single-file distribution without a
local C++ toolchain, and verifiable release artifacts.

- [ ] **Optional BLAS/LAPACK backend (OpenBLAS / Apple Accelerate / BLIS):**
  - Accelerate `matmul`, `bmm`, and `conv2d` (via `im2col` + GEMM) behind a CMake
    option while retaining the portable SIMD fallback.
- [ ] **Numerical `gradcheck` & expanded autograd testing:**
  - Finite-difference gradient verification in `rex_tests` across every
    differentiable tensor op and layer, covering non-contiguous/transposed views,
    broadcasting, and `f32`/`f64`.
- [ ] **Tensor allocator & kernel benchmarks:**
  - Replace ad-hoc scratch allocations in hot ops with a reusable arena/pool and
    track throughput regressions in `benchmarks/bench_v4.cpp`.
- [ ] **Compiler-free `rex build` (appended `.rexc` runtime stub):**
  - Ship a prebuilt minimal runtime stub so `rex build app.rex app` appends the
    verified `.rexc` payload + trailer without requiring a source checkout or
    `g++` / `REX_CXX`.
- [ ] **Hardened `release.yml`:**
  - Publish `SHA256SUMS` (and provenance/attestations), run clean-container
    smoke tests on packaged artifacts, enable macOS code signing/notarization and
    Windows Authenticode signing, and unify version tags.

---

## Phase 3 — Developer Experience & Ecosystem *(Milestone 3)*

Goal: productive day-to-day authoring, reproducible dependency management, and a
sustainable accelerator/interoperability strategy.

- [ ] **Real Language Server (`rex lsp`) & editor support:**
  - Add incremental document sync, live diagnostics (`DiagnosticEngine`), hover
    types, go-to-definition, and basic completion on top of `sema.cpp`.
  - Publish a minimal VS Code extension (TextMate grammar + LSP client).
- [ ] **Reproducible package management (`rex.lock`):**
  - Support Git-URL and commit-pinned dependencies (with optional remote HTTPS
    index) while keeping SHA-256 verification and atomic installs.
- [ ] **Accelerator & ONNX strategy:**
  - Decide between integrating mature runtimes (ONNX Runtime execution providers
    / cuBLAS / cuDNN / MIOpen / Metal) versus expanding REX's custom
    `gpu_cuda.cu` / Vulkan SPIR-V kernels, and add self-hosted GPU CI before
    marking any GPU backend production-ready.
  - Expand ONNX import/export coverage (dynamic shapes, residual/branching DAGs,
    `Conv`/`BatchNorm`/`LayerNorm`/`Attention` import, and quantization).

# REX Stability & Compatibility Policy

This document records the stability guarantees for REX **`4.1.1` (Unreleased
Phase 1)** so users know which surfaces are expected to stay compatible and
which may still change.

## Release Stage

REX is currently an early-stage research and systems toolchain (`4.x`). Until a
primary production target is chosen and a formal stability milestone is declared
(see [`roadmap.md`](roadmap.md)), minor releases may evolve language semantics,
builtins, or defaults when needed to fix correctness or safety issues. Every
user-visible breaking change is documented in [`../CHANGELOG.md`](../CHANGELOG.md)
and, for major transitions, paired with a migration guide
(`migration_v1_to_v2.md`, `migration_v2_to_v4.md`).

## Surface-by-Surface Guarantees

| Surface | Status | Compatibility Commitment |
| :--- | :--- | :--- |
| **Version identifier** | Authoritative | Single source of truth in `CMakeLists.txt` → `src/version.hpp` (`rex::kRexVersion`, currently `4.1.1`). Reported by `rex --version`, CLI banners, HTTP `User-Agent`, ONNX `producer_version`, and persisted formats. |
| **Core language syntax & semantics** | Evolving (`4.x`) | Existing documented syntax (`language_spec.md`) is kept working across patch releases. Interpreter (`rex run`) and bytecode VM (`rex vm`) aim for behavioral parity; divergences are treated as bugs. |
| **`.rexc` bytecode format** | Backward-compatible (`v1`–`v3`) | `load_rexc_from_memory` validates magic, version (`1..3`), FNV-1a 64-bit checksum, and structural bytecode invariants (`validate_bytecode`). New opcodes in `v2`/`v3` are appended without renumbering earlier opcodes, and legacy fallback paths (`ITER_NEXT` `a = 0`, `MODEL_DECL`, `v1` un-closured functions) remain supported within `4.x`. Files from newer/unknown major `.rexc` versions are rejected cleanly. |
| **`.rexm` model checkpoints** | Backward-compatible (`v1`–`v2`) | Checksummed binary format (`persist.cpp`); `v2` retains `v1` loading within `4.x`. |
| **ONNX import / export** | Documented subset | Native binary protobuf reader/writer covering the subset in [`onnx_compatibility.md`](onnx_compatibility.md); unsupported ops, dtypes, attributes, and external tensor data are rejected explicitly rather than silently ignored. |
| **CLI commands & exit codes** | Stable core | Exit codes: `0` on success, `1` on compile/runtime/missing-argument errors (including `--max-steps` exhaustion), `2` on invalid option values or unknown flags in execution commands (e.g., `--max-depth`, `--max-steps`). Help/output formatting is not guaranteed to be machine-stable. |
| **Standard-library builtins** | Evolving (`4.x`) | Core signatures remain stable across patch releases; new helpers (such as `gc_collect()`) may be added in minor releases. |
| **GPU backends (`CUDA`, `Vulkan`)** | Experimental / opt-in | Disabled by default and **not** run in hosted CI (CPU-only runners). See [`gpu_and_dependencies.md`](gpu_and_dependencies.md). |
| **C++ internal API (`librex_core`)** | Unstable | Headers under `src/` and `rex build` generated stub glue are internal implementation details and have no ABI or source-stability guarantee between releases. |

## Security & Untrusted Input Boundaries

- Untrusted `.rexc`, `.rexm`, `.rexd`, `.onnx`, `.ppm`, `.wav`, `.json`/`.jsonl`,
  and `rex.toml` inputs are validated against structural and size bounds so
  malformed inputs fail with errors rather than crashes or unbounded allocations.
- For untrusted REX programs or `.rexc` bytecode executed on the VM, pass
  `--max-steps N` (and `--max-depth N`) to bound instruction count and recursion
  depth. Instruction-limit exhaustion cannot be caught by user `try`/`catch`.
- REX does **not** provide an OS-level filesystem or network sandbox; isolate
  untrusted code with OS containers or seccomp/AppArmor when filesystem or
  network access must be restricted.

## Deprecation Process

1. Deprecated flags, opcodes, or builtins are marked in `CHANGELOG.md` and the
   relevant reference doc before removal.
2. Within `4.x`, deprecated bytecode opcodes keep their VM execution handler and
   numeric ID while the compiler switches to the replacement opcode (for example,
   `MODEL_DECL` remains executable while the compiler emits `BUILD_MODEL`).
3. Removal is deferred to a major version bump (or explicitly noted in the
   release changelog if an unfixable security flaw requires earlier removal).

# REX Status and Maturity

REX is an early-stage, single-maintainer research language. It is not
production-ready. “Implemented” means code exists and is used by the project;
it does not imply every edge case or platform is validated.

| Area | Status | Evidence and limits |
|---|---|---|
| Lexer, parser, semantic analysis, bytecode compiler, and VM | Implemented | C++20 pipeline with unit and integration tests; see `checked.md` for checks actually run. |
| CPU tensor operations, autograd, and neural-network layers | Implemented | CPU paths and selected operators are exercised by tests and examples; operator coverage is not exhaustive. |
| Training examples | Implemented | XOR and Iris training, evaluation, and model save/reload examples run locally. Iris is a small-task demonstration, not a general AI benchmark. |
| GPU compute | Partial | Optional CUDA kernels exist; CUDA/Vulkan build and hardware execution are not covered by standard CI. Other reported backends may be detection-only. |
| Language server | Partial | `rex lsp` currently handles `initialize`, `shutdown`, and `exit`; it is not a full editor language server. |
| Package management | Partial | Local manifest and package commands exist. `rex publish` writes a local manifest digest; there is no remote package registry. |
| ONNX interoperability | Partial | Native import/export handles a documented subset; compatibility boundaries are in `docs/onnx_compatibility.md`. |
| Windows/Linux/macOS CI | Implemented | Hosted build-and-test jobs run `ctest` and `./examples/run_all.sh` (VM parity) on all three operating systems. GPU hardware is excluded. |
| Sanitizer and timed-fuzz CI | Implemented | Linux CI runs ASan/UBSan/LSan (including `./examples/run_all.sh`), ThreadSanitizer (`rex_tests`), and a 60-second 6-target fuzz run. |
| Multi-platform release artifacts | Partial | Release automation is configured to build Windows, Linux, and macOS artifacts. macOS artifacts are unsigned; broad runtime compatibility is not established. |
| Remote package registry, full LSP, and production GPU compute | Planned | No production-ready implementation or external validation is claimed. |

For planned milestones, see [`docs/roadmap.md`](roadmap.md). For detailed
verification, including explicit “not exercised” boundaries, see
[`checked.md`](../checked.md).

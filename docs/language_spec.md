# REX v4.1.1 Language Specification

## 1. Lexical & Syntactic Overview
- **Source extension:** `.rex`
- **Comments:** `-- single-line comment`
- **Declarations:**
  - `let x: T = expr` (immutable binding)
  - `var x: T = expr` (mutable binding)
  - `const C: T = expr` (compile-time/runtime constant binding; reassignment rejected by static semantic analysis)
  - `fn name(p1: T1, ...) -> RetType { ... }`
  - `struct Name { field: Type, ... }`
  - `enum Name { Variant1, Variant2, ... }`
  - `model Name { ... }` (AI model declaration syntax)
  - `import "path/to/mod.rex"` / `from "path" import sym`
- **Control Flow:** `if (...) { ... } else { ... }`, `while (...) { ... }`, `for x in iter { ... }`, `match expr { ... }`, `try { ... } catch err { ... }`, `throw expr`, `break`, `continue`, `return expr`.

## 2. Type System
- **Primitives:** `i64`, `f64`, `bool`, `str`, `void`
- **Containers:** `T[]` (arrays), `map<str, V>`, `Result<T, E>` (`ok(v)`, `err(e)`, `is_ok`, `is_err`, `unwrap`, `unwrap_or`), `Option<T>` (`some(v)`, `none()`, `is_some`, `is_none`, `unwrap`, `unwrap_or`)
- **Tensors:** `tensor<DType>[d1, d2, ...]` or `DType[d1, d2, ...]`, supporting `f32`, `f64`, `f16`, `bf16`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`, `u64`, `bool`.

## 3. Execution Modes
1. **Tree-Walk Interpreter (`rex run file.rex`):** Direct AST evaluation after module resolution and static semantic checks.
2. **Optimizing Bytecode Compiler & Stack VM (`rex compile`, `rex vm`):** Compiles AST/`ModuleGraph` to `.rexc` bytecode with constant folding, dead-code elimination, structural bytecode verification (`validate_bytecode`), and FNV-1a 64-bit integrity checksums.
3. **Interactive Step Debugger (`rex debug`):** Supports breakpoints (`b <line>`), step (`s`), continue (`c`), variable inspection (`p <var>`), backtrace (`bt`), and quit (`q`).
4. **Native Executable Packaging (`rex build`):** Embeds verified `.rexc` bytecode into a standalone C++20 binary linked with `g++` against the REX runtime.

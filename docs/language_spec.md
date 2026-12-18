# REX v4.2.1 Language Specification

## 1. Lexical & Syntactic Overview
- **Source extension:** `.rex`
- **Comments:** `-- single-line comment`
- **Strings:** Standard double-quoted strings with escapes (`\n`, `\r`, `\t`, `\\`, `\"`, `\uXXXX`, including UTF-16 surrogate pairs `\uD800`–`\uDBFF` followed by `\uDC00`–`\uDFFF`) and raw strings `r"..."` or `r'...'` (no escape processing; may span lines).
- **Declarations:**
  - `let x: T = expr` (immutable binding)
  - `var x: T = expr` (mutable binding)
  - `const C: T = expr` (immutable constant binding; reassignment rejected with `'const'` diagnostic)
  - `fn name(p1: T1, ...) -> RetType { ... }` (supports nesting, lexical closures, and recursion; parameter/return annotations are optional)
  - `struct Name { field: Type, ... }`
  - `enum Name { Variant1, Variant2, ... }`
  - `model Name { layers { ... } }` (sequential AI model declaration)
  - `train ModelName using dataset_expr { optimizer: "...", loss: "...", epochs: N, lr: F, batch: N }`
  - `infer ModelName(input_expr)`
  - `import "path/to/mod.rex"` / `import "path/to/mod.rex" as alias`
- **Control Flow:** `if cond { ... } else { ... }`, `while cond { ... }`, `for x in iter { ... }`, `match expr { case pat => { ... } case _ => { ... } }`, `try { ... } catch err { ... }`, `throw expr`, `break`, `continue`, `return expr`. (Parentheses around `if`/`while` conditions are optional.)
- **Operators:** Arithmetic (`+`, `-`, `*`, `/`, `%`, unary `-`), comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`), logical (`&&`, `||`, `!`), and pipeline (`x |> f` or `x |> f(a, b)`).

## 2. Type System
- **Primitives:** `i64` (aliases `i32`, `int`), `f64` (aliases `f32`, `float`), `bool`, `str` (alias `string`), `null` (alias `void`), `any`
- **Containers:**
  - `array<T>` (or bare `array`)
  - `map<str, V>` (keys must be `str`)
  - `Option<T>` (or bare `Option`) — constructed/used via functions `some(v)`, `none()`, `is_some(o)`, `is_none(o)`, `unwrap(o)`, `unwrap_or(o, default)`
  - `Result<T, E>` (or bare `Result`) — constructed/used via functions `ok(v)`, `err(e)`, `is_ok(r)`, `is_err(r)`, `unwrap(r)`, `unwrap_or(r, default)`
  - Method-call syntax such as `r.unwrap()` is not supported and produces a diagnostic pointing to the function form.
- **Tensors:** `tensor<DType>[d1, d2, ...]`, `tensor[d1, d2, ...]`, or bare `tensor`. Supported dtypes: `bool`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`, `u64`, `f16`, `bf16`, `f32`, `f64`.
- **AI-native handle types:** `model`, `dataset`, `optimizer`, `agent`.

## 3. Semantics Notes
- **Equality:** `==` and `!=` perform structural equality for primitives, arrays, maps, `Option`/`Result`, and tensors (comparing dtype, shape, and logical elements, including transposed views), handling cyclic arrays/maps without overflowing the stack. `match` compares patterns with the same equality.
- **Integer arithmetic:** Scalar and integer-tensor arithmetic check for overflow, underflow, and division by zero and raise a runtime error instead of wrapping; `i64`/`u64` tensors preserve full 64-bit precision (negative inputs to `u64` are rejected). Ordering (`<`, `<=`, `>`, `>=`) applies to numbers only (`E2012` on strings), and missing fields in struct literals are rejected statically (`E2017`).
- **Tensor dtype promotion:** Mixing `float` with `i64`/`u64` promotes to `f64`; mixing `float` with narrower integers (or `f16` with `bf16`) promotes to `f32`.
- **`train` configuration:** Only `optimizer` (`"adam"`, `"sgd"`), `loss` (`"mse"`, `"cross_entropy"`), `epochs` (`i64`), `lr` (numeric), and `batch` (`i64`) are accepted; unknown keys or values are rejected.
- **JSON serialization:** Integral `f64` values retain a trailing `.0` (e.g. `1.0`). `Option`/`Result` values serialize as `null` (`none()`), `x` (`some(x)`), `{"ok":x}` (`ok(x)`), and `{"err":e}` (`err(e)`). UTF-16 surrogate pairs decode to valid UTF-8 and subnormal `f64` values (e.g. `5e-324`) are preserved; lone surrogates, unescaped control characters (`< 0x20`), leading zeros on numbers, and out-of-range numbers raise parse errors.
- **Call depth & VM step limit:** Both the interpreter and bytecode VM enforce a default maximum call depth of `64` (configurable up to `256` via `--max-depth N`). On `rex vm` and `rex debug`, `--max-steps N` (or `--max-steps=N`, positive integer; invalid values exit `2`) enforces an instruction-count ("fuel") limit that raises an uncatchable `RuntimeError` on exhaustion (exit `1`).
- **Cycle collection & deep containers:** Reference cycles across arrays, maps, structs, module namespaces, and multi-hop closure environments are reclaimed automatically via trial deletion (on adaptive threshold and interpreter/VM teardown) or on demand with `gc_collect()`. Stringification, structural equality, and teardown of deeply nested containers run iteratively with `O(1)` call-stack depth.
- **Errors & `print`:** Uncaught `throw` values report a clean runtime error and exit `1` (rather than aborting). `print(...)` buffers formatted arguments before emitting to `stdout`, and `stdout` is flushed before printing runtime errors.

## 4. Execution Modes
1. **Tree-Walk Interpreter (`rex run file.rex`):** Direct AST evaluation after module resolution and static semantic checks.
2. **Optimizing Bytecode Compiler & Stack VM (`rex compile`, `rex vm`):** Compiles AST/`ModuleGraph` (in topological order, with per-module isolated environments for both direct and aliased imports) to `.rexc` v3 bytecode (retaining v1/v2 opcode IDs and fallback) with constant folding, dead-code elimination, lexical closures, `struct`, `enum`, `match`/`case`, `try`/`catch`/`throw`, dynamic `model` layer expressions (`BUILD_MODEL`, retaining `MODEL_DECL` for v1/v2), `dataset`, `train`, `infer`, `for ... in` over arrays containing `null`, tensor-scalar ops, structural verification (`validate_bytecode`), an uncatchable `--max-steps N` fuel limit, and FNV-1a 64-bit integrity checksums.
3. **Interactive Step Debugger (`rex debug`):** Runs on the bytecode VM with validated executable-line breakpoints (`b <line>`, firing repeatedly inside functions), step (`s`), continue (`c`), variable inspection (`p <var>`), backtrace (`bt`), and quit (`q`).
4. **Native Executable Packaging (`rex build`):** Embeds verified `.rexc` bytecode into a standalone C++20 binary linked via `g++` (or `REX_CXX`) against `librex_core`. The generated binary loads bytecode directly from memory (no runtime temporary files) and wraps execution in `try/catch`, printing `runtime error: ...` and exiting `1` on failure.

# REX v4.1.1 Language Specification

## 1. Lexical & Syntactic Overview
- **Source extension:** `.rex`
- **Comments:** `-- single-line comment`
- **Strings:** Standard double-quoted strings with escapes (`\n`, `\r`, `\t`, `\\`, `\"`, `\uXXXX`) and raw strings `r"..."` or `r'...'` (no escape processing; may span lines).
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
- **Integer arithmetic:** Scalar and integer-tensor arithmetic check for overflow, underflow, and division by zero and raise a runtime error instead of wrapping.
- **Tensor dtype promotion:** Mixing `float` with `i64`/`u64` promotes to `f64`; mixing `float` with narrower integers (or `f16` with `bf16`) promotes to `f32`.
- **`train` configuration:** Only `optimizer` (`"adam"`, `"sgd"`), `loss` (`"mse"`, `"cross_entropy"`), `epochs` (`i64`), `lr` (numeric), and `batch` (`i64`) are accepted; unknown keys or values are rejected.
- **JSON serialization:** Integral `f64` values retain a trailing `.0` (e.g. `1.0`). `Option`/`Result` values serialize as `null` (`none()`), `x` (`some(x)`), `{"ok":x}` (`ok(x)`), and `{"err":e}` (`err(e)`). UTF-16 surrogate pairs decode to valid UTF-8; lone surrogates and out-of-range numbers raise parse errors.
- **Call depth:** Both the interpreter and bytecode VM enforce a default maximum call depth of `64` (configurable up to `256` via `--max-depth N`).

## 4. Execution Modes
1. **Tree-Walk Interpreter (`rex run file.rex`):** Direct AST evaluation after module resolution and static semantic checks. Supports the full language surface.
2. **Optimizing Bytecode Compiler & Stack VM (`rex compile`, `rex vm`):** Compiles AST/`ModuleGraph` (in topological order) to `.rexc` v2 bytecode (with v1 fallback) with constant folding, dead-code elimination, lexical closures, tensor-scalar ops, structural verification (`validate_bytecode`), and FNV-1a 64-bit integrity checksums. Unsupported constructs (e.g. `struct`, `enum`, `match`, `try`/`catch`, `train`, `infer`, aliased imports) fail at compile time.
3. **Interactive Step Debugger (`rex debug`):** Runs on the bytecode VM with validated executable-line breakpoints (`b <line>`, firing repeatedly inside functions), step (`s`), continue (`c`), variable inspection (`p <var>`), backtrace (`bt`), and quit (`q`).
4. **Native Executable Packaging (`rex build`):** Embeds verified `.rexc` bytecode into a standalone C++20 binary linked via `g++` (or `REX_CXX`) against `librex_core`. The generated binary loads bytecode directly from memory (no runtime temporary files) and wraps execution in `try/catch`, printing `runtime error: ...` and exiting `1` on failure.

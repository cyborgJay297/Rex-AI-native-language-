# REX Cheat Sheet (v4.2.1)

A fast, complete reference for REX syntax, CLI commands, standard builtins, tensors, training, networking, and tooling. Every code snippet follows the implemented v4.2.1 syntax.

**Contents:** [CLI](#cli) · [Debugger](#interactive-debugger) · [Syntax & Literals](#syntax--literals) · [Bindings & Types](#bindings--types) · [Operators & Pipelines](#operators--pipelines) · [Control Flow](#control-flow) · [Functions & Closures](#functions--closures) · [Structs, Enums & Modules](#structs-enums--modules) · [Error Handling](#error-handling) · [Collections, Strings & Math](#collections-strings--math) · [Tensors & Autograd](#tensors--autograd) · [Models, Training & Persistence](#models-training--persistence) · [Datasets, JSON & Media](#datasets-json--media) · [Networking](#networking) · [Concurrency, System & FFI](#concurrency-system--ffi) · [Interpreter vs. VM](#interpreter-vs-bytecode-vm) · [Common Gotchas](#common-gotchas)

---

## CLI

All file-taking commands require a **regular file** (directories are rejected with a non-zero exit). `--max-depth N` accepts `1..256` (default `64`), `--max-steps N` (`vm` and `debug` only) accepts any positive integer instruction budget (uncatchable by `try`/`catch`, exits `1` on exhaustion), and both accept `--flag N` or `--flag=N` before or after the file path (invalid values exit `2`).

### Running, checking & building

| Goal | Command |
|---|---|
| Run on the interpreter | `rex run [--max-depth N] file.rex` |
| Run source or `.rexc` on the bytecode VM | `rex vm [--max-depth N] [--max-steps N] file.rex\|file.rexc` |
| Compile & validate optimized `.rexc` (v3) | `rex compile file.rex [out.rexc]` (or `-o out.rexc`) |
| Build standalone native executable | `rex build file.rex [out]` (or `-o out`) |
| Step-debug on the bytecode VM | `rex debug [--max-depth N] [--max-steps N] file.rex` |
| Profile calls & tensor memory | `rex profile [--max-depth N] file.rex` |
| Check syntax, imports & types only | `rex check file.rex` |
| Run static lint & style checks | `rex lint file.rex` |
| Format a file in place (lex/parse-checked first) | `rex fmt file.rex` |
| Generate Markdown API docs | `rex doc file.rex` |
| Print parsed AST | `rex ast file.rex` |
| Start minimal JSON-RPC LSP (stdio) | `rex lsp` |
| Show version, CPU SIMD & GPU backends | `rex version` (`-v`, `--version`) |
| Show command help | `rex help` (`-h`, `--help`) |

### Projects & packages

| Goal | Command |
|---|---|
| Create a new project scaffold | `rex new project_name` |
| Initialize `rex.toml` in current dir | `rex init [name]` (defaults to dir basename) |
| Add & install a dependency (atomic) | `rex add pkg [constraint]` |
| Remove a dependency | `rex remove pkg` |
| Install from `rex.toml` / `rex.lock` | `rex install` |
| Update to latest matching versions | `rex update` |
| List installed packages (`rex.lock`) | `rex list` |
| Search configured registry | `rex search query` |
| Show package metadata | `rex info pkg` |
| Write local SHA-256 digest of `rex.toml` | `rex publish` (writes `dist/package.sha256`; no upload) |

`rex add`, `rex install`, and `rex update` stage downloads/copies and verify SHA-256 checksums before atomically writing `rex.toml` and `rex.lock`. Directory-valued local package sources are rejected without mutating project files.

### Environment variables

| Variable | Effect |
|---|---|
| `REX_CXX` | Overrides the C++20 compiler used by `rex build` (default: `g++`). |
| `REX_REGISTRY` | Local package registry directory containing `index.json`. |

### Windows paths

- **PowerShell:** `.\build-cmake\rex.exe run examples\01_basics\hello.rex`
- **MSYS2 UCRT64:** `./build-cmake/rex.exe run examples/01_basics/hello.rex`

---

## Interactive Debugger

Start with `rex debug file.rex` (supports `--max-depth N` and `--max-steps N`). Breakpoints are validated against executable lines and fire repeatedly on every call into a function.

| Command | Alias | Action |
|---|---|---|
| `b <line>` | `break <line>` | Set breakpoint on an executable line |
| `s` | `step` | Step to the next source line or call-depth change |
| `c` | `continue` | Run until the next breakpoint or exit |
| `p <var>` | `print <var>` | Print a variable in the current lexical scope |
| `bt` | — | Print the current call stack |
| `q` | `quit` | Exit the debugger |

---

## Syntax & Literals

```rex
-- Single-line comment (there are no block comments)

let i = 42                         -- i64 integer
let f = 3.14                       -- f64 float
let ok_flag = true                 -- bool (true / false)
let nothing = null                 -- null
let s = "line 1\nline 2\t\"ok\""   -- escapes: \n \r \t \\ \" \uXXXX
let win = r"C:\Users\me\data.csv"  -- raw string (r"..." or r'...'), no escapes
let multi = r'raw strings
can span multiple lines'
print(i, f, ok_flag, nothing, s, win, multi)
```

Semicolons at the end of statements are optional.

---

## Bindings & Types

```rex
const PI: f64 = 3.14159            -- immutable; reassign error names 'const'
let name: str = "REX"              -- immutable; reassign error names 'let'
var count: i64 = 0                 -- mutable
count = count + 1

-- Container annotations
let nums: array<i64> = [1, 2, 3]
let scores: map<str, f64> = {"alice": 0.95}
let found: Option<i64> = some(7)
let missing: Option<i64> = none()
let parsed: Result<i64, str> = ok(10)
let failed: Result<i64, str> = err("bad input")
let loose: any = "anything"

-- Tensor annotations
let t1: tensor<f32>[2, 3] = tensor_zeros([2, 3], "f32")
let t2: tensor<u8>[2] = tensor_from([1, 2], "u8")
let mask: tensor<bool>[2] = tensor_from([true, false])
print(PI, name, count, nums, scores, found, missing, parsed, failed, loose, dtype(t1), dtype(t2), dtype(mask))
```

### Type names

- **Primitives:** `i64` (`i32`, `int`), `f64` (`f32`, `float`), `bool`, `str` (`string`), `null` (`void`), `any`
- **Containers:** `array<T>` (or `array`), `map<str, V>` (keys must be `str`), `Option<T>` (or `Option`), `Result<T, E>` (or `Result`)
- **Tensors:** `tensor<DType>[d1, d2, ...]`, `tensor[d1, d2, ...]`, or `tensor`
- **Handles:** `model`, `dataset`, `optimizer`, `agent`

### Supported tensor dtypes (all 13)

| Category | Dtypes |
|---|---|
| Boolean | `bool` |
| Signed int | `i8`, `i16`, `i32`, `i64` |
| Unsigned int | `u8`, `u16`, `u32`, `u64` |
| Floating point | `f16`, `bf16`, `f32`, `f64` |

### Type inspection & conversions

| Function | Behavior |
|---|---|
| `type_of(x)` | Runtime type name as `str` (e.g. `"i64"`, `"f64"`, `"bool"`, `"str"`, `"tensor"`, `"array"`, `"map"`) |
| `to_int(x)` | Converts number/bool/numeric string to `i64`; out-of-range or non-finite floats throw `RuntimeError` |
| `to_float(x)` | Converts to `f64` |
| `to_str(x)` | Converts to `str` |
| `to_dtype(t, "f16")` | Casts tensor `t` to another supported dtype |

---

## Operators & Pipelines

| Category | Operators | Notes |
|---|---|---|
| Arithmetic | `+`, `-`, `*`, `/`, `%`, unary `-` | Checked integer overflow/underflow/div-by-zero on scalars and integer tensors; `+` also concatenates strings |
| Equality | `==`, `!=` | Cycle-safe structural equality for primitives, arrays, maps, `Option`/`Result`, and tensors (dtype + shape + logical values) |
| Ordering | `<`, `<=`, `>`, `>=` | Numbers only (`i64`/`f64`; rejected on strings with `E2012`) |
| Logical | `&&`, `||`, `!` | Boolean operators (short-circuiting for `&&`, `||`) |
| Pipeline | `x \|> f`, `x \|> f(a, b)` | Passes `x` as the first argument to `f` |

```rex
fn scale(x: f64, factor: f64) -> f64 { return x * factor }
fn inc(x: f64) -> f64 { return x + 1.0 }

let out = 5.0 |> scale(2.0) |> inc   -- inc(scale(5.0, 2.0)) == 11.0
print(out)

-- Structural equality works on tensors, arrays, maps, and Option/Result
print([1, 2] == [1, 2], {"a": 1} == {"a": 1}, none() == none())
print(tensor_from([1.0, 2.0]) == tensor_from([1.0, 2.0]))
```

### Tensor dtype promotion

- `float` + `i64`/`u64` → `f64` (never overflows `f16`)
- `float` + narrower integer (`i8`..`u32`) or `f16` + `bf16` → `f32`
- `u64` + unsigned → `u64`; `u64` + signed → `i64`; `i64` + integer → `i64`
- `u32` + unsigned → `u32`; `u32` + signed → `i64`; narrower mixed integers → `i32`

---

## Control Flow

Parentheses around `if` and `while` conditions are optional.

```rex
let x = 7
if x < 0 {
  print("neg")
} else {
  if x == 0 {
    print("zero")
  } else {
    print("pos")
  }
}

var sum_odd = 0
for i in range(0, 10) {
  if i % 2 == 0 { continue }
  if i > 7 { break }
  sum_odd = sum_odd + i
}

var n = 3
while n > 0 {
  n = n - 1
}

-- match is a statement and uses `case <pattern> => { ... }`
match [1, 2] {
  case [1, 3] => { print("no") }
  case [1, 2] => { print("matched") }
  case _ => { print("other") }
}
print(sum_odd, n)
```

---

## Functions & Closures

Parameter and return type annotations are optional. Nested functions capture enclosing lexical bindings by reference in both the interpreter and bytecode VM. Mutual recursion is supported.

```rex
fn make_counter(start: i64) {
  var c = start
  fn next() -> i64 {
    c = c + 1
    return c
  }
  return next
}

let a = make_counter(0)
let b = make_counter(10)
print(a(), a(), b())                 -- 1 2 11
```

Default call-depth limit is **64** in both backends (raise up to **256** with `--max-depth N`).

---

## Structs, Enums & Modules

```rex
struct Point {
  x: f64,
  y: f64
}

enum State {
  Idle,
  Running,
  Done
}

let p = Point { x: 1.5, y: 2.5 }
let st = State.Running
print(p.x, p.y, st == State.Running)
```

Modules are imported by relative/file path:

```rex
-- Brings declarations into the current scope (interpreter + VM)
import "math_ops.rex"

-- Imports into a namespace (interpreter + VM)
import "math_ops.rex" as math
-- math.clamp(1.5, 0.0, 1.0)
```

Import cycles are detected with an error chain.

---

## Error Handling

### `Option<T>` and `Result<T, E>` (function syntax)

Use helper **functions** — not method calls (`unwrap(r)`, not `r.unwrap()`):

```rex
fn safe_div(a: f64, b: f64) -> Result<f64, str> {
  if b == 0.0 { return err("division by zero") }
  return ok(a / b)
}

let r1 = safe_div(10.0, 2.0)
let r2 = safe_div(10.0, 0.0)
let o1: Option<i64> = some(42)
let o2: Option<i64> = none()

print(is_ok(r1), unwrap(r1), is_err(r2), unwrap_or(r2, -1.0))
print(is_some(o1), is_none(o2), unwrap_or(o2, 99))
```

### `try` / `catch` / `throw` (interpreter)

```rex
try {
  throw "invalid config"
} catch e {
  print("caught:", e)
}
```

---

## Collections, Strings & Math

### Arrays

| Function | Description |
|---|---|
| `len(arr)` | Number of elements (also works on strings, maps, and datasets) |
| `push(arr, val)` | Append `val` in place |
| `pop(arr)` | Remove and return the last element |
| `slice(arr, start, end)` | Sub-array `[start, end)` |
| `concat(a, b)` | New array containing `a` followed by `b` |
| `range(end)` / `range(start, end)` | Eager integer array (capped at `10,000,000` elements) |

Index/assign with `arr[i]` and `arr[i] = v`.

### Maps (`map<str, V>`)

| Syntax / Function | Description |
|---|---|
| `{"k": 1, "m": 2}` | Map literal (keys must be strings) |
| `m["k"]`, `m["k"] = 3` | Lookup / insert / update |
| `map_has(m, "k")` | `true` if key exists |
| `map_keys(m)` | Array of keys |

### Strings & scalar math

- **Strings:** `str_trim(s)`, `str_split(s, delim)`, `str_contains(s, substr)`, `len(s)`, `a + b`
- **Math:** `abs(x)`, `min(a, b)`, `max(a, b)`, `pow(a, b)`, `sqrt(x)`, `exp(x)`, `log(x)`, `seed_rng(seed)`

---

## Tensors & Autograd

### Creation

| Function | Signature |
|---|---|
| `tensor_from` | `(nested_array, dtype?)` — bool arrays default to `"bool"`, numeric default to `"f64"` |
| `tensor_zeros` / `tensor_ones` | `(shape, dtype?)` |
| `tensor_full` | `(shape, value, dtype?)` |
| `tensor_arange` | `(start, end, step?, dtype?)` |
| `tensor_rand` | `(shape, dtype?)` |
| `tensor_randn` | `(shape, mean?, std?, dtype?)` |
| `tensor_xavier` / `tensor_kaiming` | `(shape, dtype?, req_grad?)` |
| `tensor_param` | `(tensor)` — clones with `requires_grad = true` |

### Inspection, indexing & shape ops

| Function | Signature |
|---|---|
| `shape(t)`, `ndim(t)`, `numel(t)`, `dtype(t)` | Metadata helpers |
| `t_get(t, indices)` | Element at `indices` (`[]` for 0-D scalar tensors) |
| `t_set(t, indices, val)` | Set element in place |
| `reshape(t, new_shape)` | Supports `-1` inferred dimension |
| `transpose(t)` | Transpose view |
| `t_slice(t, dim, start, end)` | Slice along `dim` |
| `tensor_cat(tensors, axis?)` | Concatenate along existing axis |
| `tensor_stack(tensors, axis?)` | Stack along a new axis |
| `tensor_gather(x, dim, index)` | Gather along `dim` |
| `tensor_scatter(x, dim, index, src)` | Scatter along `dim` |
| `masked_fill(x, mask, val)` | Replaces entries where `mask` is truthy; **broadcasts** `mask` to `x` |
| `tensor_is_finite(t)` | `true` if all entries are finite |

### Math, activations & reductions

- **Operators:** `a + b`, `a - b`, `a * b`, `a / b` (with NumPy-style broadcasting and tensor-scalar ops on both interpreter and VM), `-a`
- **Matrix multiply:** `matmul(a, b)`, `bmm(a, b)` (batched)
- **Elementwise & activations:** `t_exp`, `t_log`, `t_sqrt`, `t_relu`, `t_sigmoid`, `t_tanh`, `t_softmax`, `tensor_gelu`, `tensor_silu`, `tensor_leaky_relu`
- **Reductions:** `sum(t)`, `mean(t)`, `sum_axis(t, axis)`, `min_val(t)`, `max_val(t)`, `argmax(t, axis?)`

### Autograd

```rex
let x = tensor_param(tensor_from([3.0]))
let y = x * x + x * 2.0
backward(y)                          -- dy/dx = 2x + 2 = 8
print(t_get(grad(x), [0]))           -- 8
zero_grad(x)

set_grad_enabled(false)              -- disable gradient tracking for inference
let z = x * 5.0
print(is_grad_enabled(), t_get(z, [0]))
set_grad_enabled(true)
```

Also: `requires_grad(t, bool)`, `detach(t)`.

> **Current autograd & rank limits:** `to_dtype`, `tensor_to_device`, and `tensor_scatter` propagate gradients to their inputs (`tensor_scatter` uses last-write-wins when indices repeat; `Tensor::clone` also preserves autograd in C++). `max_pool2d`, `avg_pool2d`, and `tensor_gather` are forward-only (no backward pass yet). `argmax(t, axis?)` returns an `i64` index tensor and currently supports 1D tensors with `axis = -1` (default) and 2D tensors with `axis = 1` or `-1` (`axis = 0` is unsupported). `sum_axis` and `batch_norm` currently operate on 1D/2D inputs (3D tensors are rejected), `t_softmax` supports 1D/2D, and `tensor_gather` / `tensor_scatter` require 2D inputs.

---

## Models, Training & Persistence

### Declarative `model` & `train`

Supported layers inside `model Name { layers { ... } }`: `dense(in, out)` / `linear(in, out)`, `relu()`, `sigmoid()`, `tanh()`, `softmax()`, `gelu()`, `silu()`, `dropout(...)`, `batch_norm(...)`.

Supported keys in `train Model using ds { ... }`:
- `optimizer`: `"adam"` or `"sgd"`
- `loss`: `"mse"` or `"cross_entropy"`
- `epochs`: integer
- `lr`: number
- `batch`: integer (optional)

Unknown keys or values are rejected with a diagnostic.

### Imperative `nn_sequential` & layers

`nn_sequential([ ... ])` with:
- `layer_linear(in, out)`
- `layer_conv2d(in_c, out_c, k, stride?, pad?)`
- `layer_max_pool2d(k, stride?)`, `layer_avg_pool2d(k, stride?)`
- `layer_batch_norm(num_features, momentum?)`, `layer_dropout(p?)`, `layer_embedding(vocab_size, embed_dim)`
- `layer_relu()`, `layer_sigmoid()`, `layer_tanh()`, `layer_softmax()`, `layer_gelu()`, `layer_silu()`, `layer_leaky_relu(alpha?)`

### Functional NN ops

`conv2d(x, w, b?, stride?, pad?)`, `max_pool2d(x, k, stride?)`, `avg_pool2d(x, k, stride?)`, `batch_norm(x, gamma, beta, mean, var, training?)`, `layer_norm(x, eps?)`, `dropout(x, p?, training?)`, `embedding(weight, indices)`, `attention(q, k, v)`, `positional_encoding(seq_len, d_model)`, `multi_head_attention(q, k, v, num_heads, w_o?)`.

### Losses, optimizers, schedulers & evaluation

- **Losses:** `mse_loss(pred, target)`, `cross_entropy_loss(logits, targets)`, `bce_loss(pred, target)`, `huber_loss(pred, target, delta?)`
- **Optimizers:** `sgd(params, lr, momentum?)`, `adam(params, lr?, beta1?, beta2?, eps?)`, `adamw(params, lr?, weight_decay?)`, `rmsprop(params, lr?, alpha?)`
- **Step & grad:** `parameters(model)`, `forward(model, x)`, `infer Model(x)`, `opt_zero_grad(opt)`, `step(opt)`, `clip_grad_norm(params, max_norm)`, `opt_set_lr(opt, lr)`
- **Schedulers:** `lr_step(opt, epoch, step_size, gamma)`, `lr_cosine(opt, epoch, t_max, eta_min?)`
- **Mode & metric:** `model_train(model)`, `model_eval(model)`, `accuracy(logits_2d, targets)`

### Persistence & ONNX

- **Native checkpoints:** `save_model(model, path)`, `load_model(path)`, `save_checkpoint(model, opt, epoch, path)`, `load_checkpoint(model, opt, path)`
- **ONNX:** `export_onnx(model, path)`, `import_onnx(path)`, `export_onnx_json(model, path)` (see [`onnx_compatibility.md`](onnx_compatibility.md))

---

## Datasets, JSON & Media

### Datasets

- `dataset_from(features, labels, column_names)`
- `dataset_load_csv(path, has_header?, label_col?)`
- `dataset_load_jsonl(path, feature_keys, label_key?)`
- `dataset_save_rexd(ds, path)` / `dataset_load_rexd(path)`
- `dataset_columns(ds)`, `dataset_column(ds, name_or_idx)`, `dataset_row(ds, idx)`
- `dataset_normalize(ds)`, `dataset_split(ds, train_ratio, seed?)`, `dataset_split3(ds, train_ratio, val_ratio, seed?)`
- `dataset_batches(ds, batch_size, shuffle?)` → array of `[x_batch, y_batch]`
- Streaming: `dataset_stream(ds, batch_size, ...)`, `dataset_stream_csv(path, batch_size, has_header?, label_col?, memory_limit_bytes?)`, `stream_has_next(s)`, `stream_next(s)`, `stream_reset(s)`, `stream_close(s)`

### JSON, hashing & media

- `json_parse(str)` — supports UTF-16 surrogate pairs (`\uD83D\uDE00` → 4-byte UTF-8); rejects lone surrogates, deep nesting, and out-of-range numbers.
- `json_stringify(val, indent?)` — keeps `.0` on integral floats (`1.0` → `"1.0"`), serializes `none()` → `null`, `some(x)` → `x`, `ok(x)` → `{"ok":x}`, `err(e)` → `{"err":e}`, and rejects cyclic containers and non-finite floats.
- `load_ppm(path)`, `load_wav(path)`
- `sha256_str(text)`, `sha256_file(path)`, `env_get(name, default?)`

---

## Networking

### HTTP / HTTPS

- Convenience calls: `http_get`, `http_post`, `http_put`, `http_patch`, `http_delete`, `http_head` — signature `(url, headers?, body?, opts?)` where `opts` may contain `timeout_ms`, `ca_file`, `verify_tls`.
- Map-based: `http_request(config_map)`, `api_request(config_map)`.
- Files: `download_file(url, dest_path, opts?)`, `upload_file(url, file_path, headers?, ca_file?)`.
- Response map keys: `"status"` (`i64`), `"body"` (`str`), `"final_url"` (`str`), `"headers"` (`map<str, str>`).
- **Request safety:** CR/LF and control characters in URLs, methods, and header names/values are rejected (tabs allowed in values). Caller-supplied `Host`, `Content-Length`, and `Transfer-Encoding` are rejected; `Host` (including bracketed IPv6) and `Content-Length` are generated automatically, and `User-Agent` is `REX/4.2.1`. Cross-origin redirects strip sensitive headers (`Authorization`, `Proxy-Authorization`, `Cookie`, `X-Api-Key`, and `X-Auth-Token`) case-insensitively and reject non-`http`/`https` schemes.

### WebSocket (RFC 6455)

`ws_connect(url, timeout_ms?, ca_file?)`, `ws_send(handle, msg)`, `ws_recv(handle)`, `ws_close(handle)`.

---

## Concurrency, System & FFI

- **Channels:** `chan_create(capacity?)`, `chan_send(ch, val)`, `chan_recv(ch)`, `chan_close(ch)`
- **Mutex:** `mutex_create()`, `mutex_lock(m)`, `mutex_unlock(m)`
- **Atomics:** `atomic_create(init)`, `atomic_load(a)`, `atomic_add(a, delta)`, `atomic_cas(a, expected, desired)`
- **CPU / GPU:** `cpu_info()`, `cpu_num_threads()`, `cpu_set_threads(n)`, `cpu_set_simd(mode)`, `gpu_capability_matrix()`, `gpu_is_available()`, `gpu_devices()`, `gpu_memory_info()`, `gpu_auto_select()`, `tensor_device(t)`, `tensor_to_device(t, dev)`
- **Memory:** `tensor_memory_bytes(t)`, `runtime_memory_stats()`, `gc_collect()`
- **C ABI FFI:** `ffi_open(path)`, `ffi_call_i64(handle, symbol, args)`, `ffi_call_f64(handle, symbol, args)`, `ffi_close(handle)` (up to 4 arguments)

---

## Interpreter vs. Bytecode VM

`rex compile`, `rex vm`, `rex debug`, and `rex build` share the bytecode compiler (`.rexc` v3, backward-compatible with v1/v2) and match the interpreter across the full language surface:

| Feature | `rex run` | `rex vm` / `rex build` |
|---|:---:|:---:|
| Bindings (`const`/`let`/`var`), indexing, arrays, maps | Yes | Yes |
| Functions, nested closures, mutual recursion | Yes | Yes |
| `if`/`else`, `while`, `for ... in` (incl. `null` items), `break`, `continue`, `\|>` | Yes | Yes |
| `struct`, `enum`, `match`/`case`, `try`/`catch`/`throw` | Yes | Yes |
| Tensors, autograd, tensor-scalar ops, unary `-tensor` | Yes | Yes |
| Structural `==` / `!=` (incl. aggregates) | Yes | Yes |
| `Option` / `Result` builtins (`ok`, `err`, `some`, `none`, ...) | Yes | Yes |
| `model Name { layers { ... } }` (incl. dynamic args), `dataset`, `train`, `infer`, `nn_sequential` | Yes | Yes |
| `import "mod.rex"` and `import "mod.rex" as alias` | Yes | Yes |
| Cycle collection (`gc_collect()` + automatic teardown) | Yes | Yes |

`rex build` embeds `.rexc` bytes directly in the executable and loads them from memory (no `TMPDIR` needed at runtime). Uncaught runtime errors print `runtime error: ...` and exit `1`.

---

## Common Gotchas

1. **Array type syntax is `array<T>`**, not `T[]`.
2. **Use `unwrap(r)`, not `r.unwrap()`** — `Option` and `Result` helpers are standalone functions.
3. **`match` is a statement** and uses `case pat => { ... }` (and `case _ => { ... }`).
4. **Integer overflow errors out** on both scalars and integer tensors (`tensor_from([127], "i8") + tensor_from([1], "i8")` throws rather than wrapping to `-128`).
5. **`range()` is eager** and capped at `10,000,000` elements; use `while` for larger counts.
6. **Map keys must be `str`** and accessed with `m["key"]`.
7. **HTTP `Host` / `Content-Length` / `Transfer-Encoding`** cannot be overridden by callers.
8. **AI keywords are reserved** — avoid naming variables `model`, `dataset`, `train`, `infer`, `tensor`, `layers`, `using`, `agent`, `swarm`, `on`, or `flow`.

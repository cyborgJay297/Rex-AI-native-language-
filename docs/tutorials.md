# REX Tutorials

A hands-on, step-by-step guide to REX — from your first script to tensors, autograd, training neural networks, bytecode debugging, native builds, and ONNX export.

> **Before you start:** Install or build REX via [Getting Started](getting_started.md), then confirm it works with `rex version`. Run commands from the repository root (substitute `./build-cmake/rex` on Linux/macOS or `.\build-cmake\rex.exe` on Windows if `rex` is not on your `PATH`). Keep the [Cheat Sheet](cheat_sheet.md) open for a full list of builtins and flags.

**Lessons:**
1. [Hello REX, Bindings & Pipelines](#lesson-1-hello-rex-bindings--pipelines)
2. [Control Flow, Structs, Enums & `match`](#lesson-2-control-flow-structs-enums--match)
3. [Functions, Closures & Recursion Depth](#lesson-3-functions-closures--recursion-depth)
4. [Error Handling: `Option`, `Result` & `try`/`catch`](#lesson-4-error-handling-option-result--trycatch)
5. [Collections, Maps & JSON](#lesson-5-collections-maps--json)
6. [Tensors, Dtypes & Broadcasting](#lesson-6-tensors-dtypes--broadcasting)
7. [Automatic Differentiation (Autograd)](#lesson-7-automatic-differentiation-autograd)
8. [Training a Neural Network](#lesson-8-training-a-neural-network)
9. [Modules, Projects & Packages](#lesson-9-modules-projects--packages)
10. [Bytecode VM, Debugger & Native Builds](#lesson-10-bytecode-vm-debugger--native-builds)
11. [ONNX & REXD Model/Data Exchange](#lesson-11-onnx--rexd-modeldata-exchange)

---

## Lesson 1: Hello REX, Bindings & Pipelines

REX uses `--` for comments, optional type annotations, and three binding keywords:

- `const` — immutable constant (reassignment fails with an error naming `'const'`)
- `let` — immutable binding (reassignment fails with an error naming `'let'`)
- `var` — mutable binding

Save this as `lesson1.rex`:

```rex
const GREETING: str = "Hello"
let target: str = "REX"
var runs: i64 = 1
runs = runs + 1

fn exclaim(text: str) -> str {
  return text + "!"
}

fn repeat_tag(text: str, count: i64) -> str {
  return text + " (x" + to_str(count) + ")"
}

-- The pipeline operator `|>` passes the left value as the first argument
let msg = (GREETING + ", " + target) |> exclaim |> repeat_tag(runs)
print(msg)

-- Raw strings ignore backslashes (handy for Windows paths)
let path = r"C:\data\sample.csv"
print("path:", path)
```

Type-check, lint, and run it:

```bash
rex check lesson1.rex
rex lint lesson1.rex
rex run lesson1.rex
```

Expected output:

```text
Hello, REX! (x2)
path: C:\data\sample.csv
```

**Try it:** Uncomment or add `GREETING = "Hi"` and run `rex check lesson1.rex` to see `error[E2003]` explain why it failed.

---

## Lesson 2: Control Flow, Structs, Enums & `match`

REX supports `if`/`else`, `for ... in`, `while`, `break`, `continue`, `struct`, `enum`, and statement-level `match` using `case <pattern> => { ... }`. Equality (`==` and `!=`) compares arrays, maps, tensors, and `Option`/`Result` structurally.

Save as `lesson2.rex`:

```rex
struct Task {
  id: i64,
  priority: i64
}

enum Status {
  Queued,
  Running,
  Done
}

fn label(s: Status) -> str {
  match s {
    case Status.Queued => { return "queued" }
    case Status.Running => { return "running" }
    case Status.Done => { return "done" }
  }
  return "unknown"
}

let t = Task { id: 101, priority: 3 }
print("task", t.id, "priority", t.priority, "->", label(Status.Running))

-- Sum odd integers in [0, 10) up to 7
var total = 0
for i in range(0, 10) {
  if i % 2 == 0 { continue }
  if i > 7 { break }
  total = total + i
}
print("odd sum:", total)

-- match also works on aggregate values via structural equality
let pair = [2, 3]
match pair {
  case [1, 2] => { print("one-two") }
  case [2, 3] => { print("two-three") }
  case _ => { print("other") }
}
```

Run `rex run lesson2.rex`:

```text
task 101 priority 3 -> running
odd sum: 16
two-three
```

See [`examples/01_basics/language_features.rex`](../examples/01_basics/language_features.rex) for more.

---

## Lesson 3: Functions, Closures & Recursion Depth

Nested functions capture variables from enclosing scopes by reference. Both the interpreter (`rex run`) and the bytecode VM (`rex vm`) run the same closure semantics.

Save as `lesson3.rex`:

```rex
fn make_accumulator(initial: i64) {
  var total = initial
  fn add(delta: i64) -> i64 {
    total = total + delta
    return total
  }
  return add
}

let acc = make_accumulator(10)
print(acc(5), acc(3), acc(-2))

-- Mutual recursion
fn is_even(n: i64) -> bool {
  if n == 0 { return true }
  return is_odd(n - 1)
}

fn is_odd(n: i64) -> bool {
  if n == 0 { return false }
  return is_even(n - 1)
}

print(is_even(10), is_odd(10), is_odd(7))
```

Run it on **both** backends:

```bash
rex run lesson3.rex
rex vm lesson3.rex
```

Expected output (identical in both):

```text
15 18 16
true false true
```

### Controlling recursion depth

Both backends enforce a default call depth of **64** (maximum **256**). Try a deeper recursive call (`deep.rex`):

```rex
fn countdown(n: i64) -> i64 {
  if n == 0 { return 0 }
  return countdown(n - 1)
}
print(countdown(100))
```

```bash
rex run deep.rex                   # fails: exceeds default depth 64
rex run --max-depth 200 deep.rex   # prints 0
rex vm --max-depth=200 deep.rex    # prints 0
```

---

## Lesson 4: Error Handling: `Option`, `Result` & `try`/`catch`

REX provides `Option<T>` (`some(v)` / `none()`) for optional values and `Result<T, E>` (`ok(v)` / `err(e)`) for recoverable failures. Both work in type annotations.

> **Important:** Call helpers as **functions** (`unwrap(r)`, `unwrap_or(r, 0)`), not as methods (`r.unwrap()`).

Save as `lesson4.rex`:

```rex
fn safe_div(a: f64, b: f64) -> Result<f64, str> {
  if b == 0.0 {
    return err("cannot divide by zero")
  }
  return ok(a / b)
}

fn find_first_even(nums: array<i64>) -> Option<i64> {
  for n in nums {
    if n % 2 == 0 {
      return some(n)
    }
  }
  return none()
}

let good: Result<f64, str> = safe_div(9.0, 2.0)
let bad: Result<f64, str> = safe_div(9.0, 0.0)
print("good:", is_ok(good), unwrap(good))
print("bad fallback:", is_err(bad), unwrap_or(bad, -1.0))

let hit: Option<i64> = find_first_even([1, 3, 8, 9])
let miss: Option<i64> = find_first_even([1, 3, 5])
print("hit:", unwrap_or(hit, -1), "miss:", unwrap_or(miss, -1))

-- Exceptions via try / catch / throw (interpreter + VM)
try {
  throw "unexpected state"
} catch err_msg {
  print("caught:", err_msg)
}
```

Run `rex run lesson4.rex`:

```text
good: true 4.5
bad fallback: true -1
hit: 8 miss: -1
caught: unexpected state
```

**Try it:** Replace `unwrap(good)` with `good.unwrap()` — REX will tell you to call `unwrap(...)` instead.

---

## Lesson 5: Collections, Maps & JSON

Arrays (`array<T>`) are mutable and indexed from `0`. Maps (`map<str, V>`) always use string keys.

Save as `lesson5.rex`:

```rex
-- Arrays
var tags: array<str> = ["ai", "vm"]
push(tags, "rex")
let last = pop(tags)
let joined = concat(tags, slice(["a", "b", "c"], 1, 3))
print("last:", last, "joined:", joined, "len:", len(joined))

-- Maps
var cfg: map<str, any> = {"lr": 0.01, "epochs": 10}
cfg["name"] = "demo"
print("has lr:", map_has(cfg, "lr"), "keys:", map_keys(cfg))

-- Strings
let parts = str_split(str_trim("  red,green,blue  "), ",")
print("middle:", parts[1], "contains re:", str_contains(parts[0], "re"))

-- JSON: floats keep `.0`; Option/Result serialize cleanly without `_kind`
print(json_stringify({"a": 1.0, "b": 2}))
print(json_stringify(none()), json_stringify(some(3)))
print(json_stringify(ok(5)), json_stringify(err("nope")))

-- UTF-16 surrogate pairs decode to valid 4-byte UTF-8
let emoji = json_parse("\"\\ud83d\\ude00\"")
let parsed = json_parse("{\"label\":\"ok\",\"ratio\":1.0}")
print(len(emoji), emoji == "😀", parsed["label"], type_of(parsed["ratio"]))
```

Run `rex run lesson5.rex`:

```text
last: rex joined: [ai, vm, b, c] len: 4
has lr: true keys: [epochs, lr, name]
middle: green contains re: true
{"a":1.0,"b":2}
null 3
{"ok":5} {"err":"nope"}
4 true ok f64
```

Out-of-range JSON numbers like `json_parse("1e400")` and lone surrogates like `"\ud800"` raise descriptive parse errors.

---

## Lesson 6: Tensors, Dtypes & Broadcasting

Tensors are first-class values with 13 supported dtypes (`bool`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`, `u64`, `f16`, `bf16`, `f32`, `f64`).

Save as `lesson6.rex`:

```rex
let a: tensor<f32>[2, 3] = tensor_from([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], "f32")
let bias = tensor_from([[10.0, 20.0, 30.0]])
let c = a + bias                      -- broadcasts [1, 3] over [2, 3]
print("shape:", shape(c), "dtype:", dtype(c), "c[1,2]:", t_get(c, [1, 2]))

-- Shape manipulation & reductions
let at = transpose(a)
print("matmul shape:", shape(matmul(a, at)))
print("reshape [3, -1]:", shape(reshape(a, [3, -1])))
print("slice [:, 1:3]:", shape(t_slice(a, 1, 1, 3)))
print("sum_axis 0:", sum_axis(a, 0))

-- Boolean tensors & broadcasted masked_fill
let mask: tensor<bool>[3] = tensor_from([true, false, true])
let scores = tensor_from([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
let masked = masked_fill(scores, mask, -1.0)
print("masked:", masked)
print("equal check:", masked == tensor_from([[-1.0, 2.0, -1.0], [-1.0, 5.0, -1.0]]))

-- Safe mixed dtype promotion (i64 + f16 promotes to f64 instead of overflowing f16)
let big = tensor_from([1000000], "i64")
let half = tensor_from([1.0], "f16")
let promoted = big + half
print("promoted:", dtype(promoted), promoted)

-- Integer tensor overflow raises an error instead of silently wrapping
try {
  let bad = tensor_from([127], "i8") + tensor_from([1], "i8")
  print(bad)
} catch e {
  print("overflow caught:", e)
}
```

Run `rex run lesson6.rex`:

```text
shape: [2, 3] dtype: f64 c[1,2]: 36
matmul shape: [2, 2]
reshape [3, -1]: [3, 2]
slice [:, 1:3]: [2, 2]
sum_axis 0: tensor<f32>[3]([5, 7, 9])
masked: tensor<f64>[2, 3]([-1, 2, -1, -1, 5, -1])
equal check: true
promoted: f64 tensor<f64>[1](1e+06)
overflow caught: Integer overflow/underflow for tensor dtype 'i8'
```

Also see [`examples/03_tensors_and_ml/tensors_autograd.rex`](../examples/03_tensors_and_ml/tensors_autograd.rex).

---

## Lesson 7: Automatic Differentiation (Autograd)

Wrap a tensor with `tensor_param` to track gradients, run `backward(loss)` on a scalar tensor, and inspect `grad(param)`. Below we find the minimum of $f(x) = (x - 4)^2$ with SGD:

Save as `lesson7.rex`:

```rex
-- 1. Single derivative check: y = x^2 + 2x at x = 3 -> dy/dx = 8
let x = tensor_param(tensor_from([3.0]))
let y = x * x + x * 2.0
backward(y)
print("dy/dx at 3:", t_get(grad(x), [0]))
zero_grad(x)

-- 2. Minimize f(w) = (w - 4)^2 starting at w = 0
let w = tensor_param(tensor_from([0.0]))
let opt = sgd([w], 0.25)

for step_i in range(0, 15) {
  opt_zero_grad(opt)
  let diff = w - 4.0
  let loss = sum(diff * diff)
  backward(loss)
  step(opt)
}

print("w after 15 steps:", t_get(w, [0]))

-- 3. Disable autograd during inference
set_grad_enabled(false)
print("grad enabled:", is_grad_enabled(), "pred:", t_get(w * 2.0, [0]))
set_grad_enabled(true)
```

Run `rex run lesson7.rex`:

```text
dy/dx at 3: 8
w after 15 steps: 3.99988
grad enabled: false pred: 7.99976
```

**Try it:** Change the learning rate from `0.25` to `0.5` and watch `w` converge in a single step.

---

## Lesson 8: Training a Neural Network

REX gives you two ways to train: a **manual loop** for full control, and a **declarative `train` block** for quick experiments.

### Part A: Manual training loop (XOR)

Run the bundled XOR example:

```bash
rex run examples/03_tensors_and_ml/train_xor.rex
```

It declares `model XorNet { layers { dense(2, 8) tanh() dense(8, 1) sigmoid() } }`, loops `opt_zero_grad` → `forward` → `mse_loss` → `backward` → `step` with `adam`, saves the trained weights to `rex_xor_example.rexm` via `save_model`, reloads them with `load_model`, and predicts with `infer`.

### Part B: Declarative `train` on a CSV dataset

Save as `lesson8.rex` (run from the repo root so `examples/data/iris_mini.csv` resolves):

```rex
seed_rng(42)

let raw = dataset_load_csv("examples/data/iris_mini.csv")
let norm = dataset_normalize(raw)
let splits = dataset_split(norm, 0.75, 42)
let train_ds = splits[0]
let test_ds = splits[1]

model TinyClf {
  layers {
    dense(2, 4)
    relu()
    dense(4, 2)
  }
}

-- Allowed keys: optimizer ("adam"|"sgd"), loss ("mse"|"cross_entropy"), epochs, lr, batch
train TinyClf using train_ds {
  optimizer: "adam",
  loss: "cross_entropy",
  epochs: 80,
  lr: 0.05
}

let batches = dataset_batches(test_ds, 16, false)
let logits = infer TinyClf(batches[0][0])
print("test accuracy:", accuracy(logits, batches[0][1]))
```

Run `rex run lesson8.rex` (invalid `optimizer`/`loss` values or unknown keys are caught before training starts).

**Explore more bundled ML examples:**

```bash
rex run examples/03_tensors_and_ml/train_iris.rex                 # 150-row Iris CSV (deterministic single split)
rex run examples/03_tensors_and_ml/cnn_and_schedulers.rex         # Conv2D, GELU, MaxPool2D, attention, LR schedule
rex run examples/03_tensors_and_ml/transformer_attention.rex      # positional_encoding + multi_head_attention
```

*(Note: `train_iris.rex` writes a model file into the current directory; its accuracy reflects one small deterministic split, not a general benchmark.)*

---

## Lesson 9: Modules, Projects & Packages

### Splitting code into modules

Inspect [`examples/02_modules/math_ops.rex`](../examples/02_modules/math_ops.rex) and [`examples/02_modules/main.rex`](../examples/02_modules/main.rex), then run:

```bash
rex run examples/02_modules/main.rex
```

Use `import "math_ops.rex"` to import declarations into the current scope, or `import "math_ops.rex" as math` to namespace them under `math` (both work in the interpreter and bytecode VM).

### Creating a project and managing packages

```bash
rex new my_app
cd my_app
rex check src/main.rex
rex run src/main.rex
```

To initialize a `rex.toml` in an existing directory, run `rex init` (without a name argument, it automatically uses the directory's basename).

```bash
mkdir demo_pkg && cd demo_pkg
rex init
cat rex.toml           # name = "demo_pkg"
```

When using a local registry (`REX_REGISTRY=/path/to/registry` containing `index.json`), `rex add <pkg>` stages the file and verifies its SHA-256 digest before atomically updating `rex.toml` and `rex.lock` — a failed checksum or a directory-valued source leaves your project untouched.

---

## Lesson 10: Bytecode VM, Debugger & Native Builds

### 1. Compile and run on the VM

```bash
rex compile examples/01_basics/pipeline.rex pipeline.rexc
rex vm pipeline.rexc
```

`.rexc` v2 files are structurally validated and include an FNV-1a 64-bit checksum (corrupted files are rejected).

### 2. Debug inside a function

Launch the interactive debugger on `examples/01_basics/pipeline.rex`:

```bash
rex debug examples/01_basics/pipeline.rex
```

Inside the prompt:

```text
(rex-dbg) b 9999
Error: no executable code at line 9999 (valid lines: 3..21)
(rex-dbg) b 4
Breakpoint set at line 4
(rex-dbg) c
[line 4 ip=1 LOAD_VAR]
(rex-dbg) bt
  #0 scale
  #1 <main>
(rex-dbg) p x
x = -2
(rex-dbg) p factor
factor = 2
(rex-dbg) c
-2 -> 0
[line 4 ip=1 LOAD_VAR]
(rex-dbg) q
```

Breakpoints inside functions fire on every invocation, and `b <line>` rejects non-executable lines.

### 3. Build a standalone native executable

From the repository root (so `rex` can locate `src/` and `librex_core`):

```bash
rex build lesson3.rex lesson3_bin
TMPDIR=/nonexistent ./lesson3_bin
```

Expected output:

```text
15 18 16
true false true
```

The generated binary embeds the `.rexc` bytes and loads them directly from memory — no writable temp directory is needed at runtime — and wraps execution in `try`/`catch` so runtime errors print `runtime error: ...` and exit `1`. Set `REX_CXX` if you want `rex build` to use a compiler other than `g++`. If a program uses a construct unsupported by the bytecode compiler (such as non-constant arguments inside a declarative `model` layer), `rex build` reports a `bytecode error` and exits non-zero instead of producing a broken binary.

### 4. Profile execution

```bash
rex profile examples/01_basics/pipeline.rex
```

---

## Lesson 11: ONNX & REXD Model/Data Exchange

`export_onnx` writes standard binary Protobuf ONNX (`ir_version = 8`, `opset = 17`) with `FLOAT` `ValueInfoProto` types and shapes — no Python required.

Save as `lesson11.rex`:

```rex
seed_rng(7)

let net = nn_sequential([
  layer_linear(4, 8),
  layer_relu(),
  layer_linear(8, 2)
])

export_onnx(net, "/tmp/rex_lesson11.onnx")
let reloaded = import_onnx("/tmp/rex_lesson11.onnx")

let x = tensor_ones([1, 4])
print("orig:", shape(forward(net, x)), "reloaded:", shape(forward(reloaded, x)))

-- Save and reload a binary REXD dataset
let ds = dataset_from(tensor_ones([3, 4]), tensor_zeros([3]), ["f0", "f1", "f2", "f3"])
dataset_save_rexd(ds, "/tmp/rex_lesson11.rexd")
let ds2 = dataset_load_rexd("/tmp/rex_lesson11.rexd")
print("rexd rows:", len(ds2))
```

Run `rex run lesson11.rex`:

```text
orig: [1, 2] reloaded: [1, 2]
rexd rows: 3
```

If you have Python with `onnx` and `onnxruntime` installed, you can verify `/tmp/rex_lesson11.onnx` directly:

```python
import numpy as np, onnx, onnxruntime as ort

m = onnx.load("/tmp/rex_lesson11.onnx")
onnx.checker.check_model(m)
sess = ort.InferenceSession("/tmp/rex_lesson11.onnx")
print(sess.run(None, {"input": np.ones((1, 4), dtype=np.float32)})[0])
```

See [ONNX Compatibility](onnx_compatibility.md) for the exact export/import operator table (and [`examples/05_vm_and_systems/bytecode_simd_concurrency.rex`](../examples/05_vm_and_systems/bytecode_simd_concurrency.rex) for channels, atomics, and `cpu_info`).

---

## Next Steps

- [Cheat Sheet](cheat_sheet.md) — complete syntax, CLI, and builtin reference
- [Language Specification](language_spec.md) — concise rules for types, equality, JSON, and execution modes
- [ONNX Compatibility](onnx_compatibility.md) — supported ONNX ops and limits
- [Status and Maturity](status.md) — honest breakdown of implemented vs. partial vs. planned features
- [`examples/`](../examples/README.md) — organized runnable `.rex` programs, reusable modules, and playground

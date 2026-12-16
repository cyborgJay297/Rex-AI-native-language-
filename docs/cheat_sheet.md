# REX Cheat Sheet

## CLI

Run `rex help` for the installed version's command list and `rex version` for
the runtime and backend status.

| Goal | Command |
|---|---|
| Check syntax, imports, and types | `rex check file.rex` |
| Run a source program | `rex run file.rex` |
| Lint a source program | `rex lint file.rex` |
| Compile to bytecode | `rex compile file.rex [output.rexc]` |
| Run source or bytecode on the VM | `rex vm file.rex` or `rex vm file.rexc` |
| Debug on the bytecode VM | `rex debug file.rex` |
| Build a native executable | `rex build file.rex [output]` |
| Format a file in place | `rex fmt file.rex` |
| Generate Markdown API docs | `rex doc file.rex` |
| Create a project scaffold | `rex new project_name` |
| Show CPU/GPU availability | `rex version` |

`rex publish` currently writes a local SHA-256 digest for `rex.toml` to
`dist/package.sha256`; it does not sign or upload a package.

## Declarations

```rex
const VERSION: str = "0.1"
let name: str = "REX"       -- immutable binding
var count: i64 = 0          -- mutable binding

fn greet(who: str) -> str {
  return "Hello, " + who
}
```

## Control flow

```rex
if count < 3 {
  count = count + 1
} else {
  print("done")
}

for i in range(0, 5) {
  print(i)
}

while count < 5 {
  count = count + 1
}
```

## Types and data

```rex
struct Sample {
  id: i64,
  score: f64
}

enum Status {
  Ready,
  Training
}

let values = [1, 2, 3]
let labels = ["ai", "language"]
push(labels, "REX")
```

For matching, exceptions, and more collection operations, see
[`examples/language_features.rex`](../examples/language_features.rex).

## Functions and pipelines

```rex
fn double(value: i64) -> i64 {
  return value * 2
}

let result = 21 |> double
print(result)
```

`value |> function` passes `value` as the function's argument.

## Common development loop

```text
rex check file.rex
rex lint file.rex
rex run file.rex
```

For tensors and gradients, start with
[`examples/tensors_autograd.rex`](../examples/tensors_autograd.rex). For model
training, see [`examples/train_xor.rex`](../examples/train_xor.rex) and
[`examples/train_iris.rex`](../examples/train_iris.rex).

## Windows paths

In PowerShell, use `.\build-cmake\rex.exe run examples\hello.rex`. In MSYS2
UCRT64, use `./build-cmake/rex.exe run examples/hello.rex`.

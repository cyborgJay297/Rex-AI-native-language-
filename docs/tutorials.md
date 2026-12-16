# REX Tutorial Path

Start with [Getting Started](getting_started.md), then work through the examples
in order. Run commands from the repository root with `rex` on PATH, or replace
`rex` with `./build-cmake/rex.exe` in an MSYS2 UCRT64 terminal.

## 1. First program and language basics

Run:

```bash
rex run examples/hello.rex
rex run examples/language_features.rex
```

Look for function declarations, immutable `let` and mutable `var` bindings,
structs, enums, `match`, loops, exceptions, and the `|>` pipeline operator.
The [language specification](language_spec.md) is the reference for supported
syntax.

## 2. Projects and modules

Generate a starter project and run its entry point:

```bash
rex new my_first_rex
cd my_first_rex
rex check src/main.rex
rex run src/main.rex
```

To see a small multi-file example, inspect
[`examples/modules/main.rex`](../examples/modules/main.rex) and
[`examples/modules/math_ops.rex`](../examples/modules/math_ops.rex).

## 3. Tensors and automatic differentiation

Run [`examples/tensors_autograd.rex`](../examples/tensors_autograd.rex):

```bash
rex run examples/tensors_autograd.rex
```

It demonstrates tensor operations and gradient calculation. The v4 model and
attention example is [`examples/v4_transformer_attention.rex`](../examples/v4_transformer_attention.rex).

## 4. Train and evaluate a small model

Start with the four-row XOR example:

```bash
rex run examples/train_xor.rex
```

Then run the Iris classifier:

```bash
rex run examples/train_iris.rex
```

The Iris example loads a small tabular dataset, trains a classifier, evaluates
held-out rows, and saves/reloads the model. Its reported score is for one
deterministic split; it is not a general benchmark.

## 5. Bytecode, data, and model exchange

- [`examples/v4_bytecode_simd_concurrency.rex`](../examples/v4_bytecode_simd_concurrency.rex)
  introduces bytecode VM execution and concurrency.
- [`examples/v4_onnx_and_rexd.rex`](../examples/v4_onnx_and_rexd.rex)
  demonstrates ONNX and REXD data operations.
- See [ONNX compatibility](onnx_compatibility.md) for supported interchange
  boundaries.

## A repeatable edit-run loop

For your own `program.rex`:

```bash
rex check program.rex
rex lint program.rex
rex run program.rex
```

Once it works, try `rex compile program.rex program.rexc` and
`rex vm program.rexc` to explore the bytecode path. Use `rex debug program.rex`
for the interactive debugger.

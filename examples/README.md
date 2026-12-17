# REX Examples & Playground

Organized, runnable `.rex` programs for learning REX, testing features, inspecting multi-file modules, and running small experiments.

Run all commands from the **repository root** (so `examples/data/*.csv` resolves). Replace `rex` with `./build-cmake/rex` (Linux/macOS) or `.\build-cmake\rex.exe` (Windows) if `rex` is not on your `PATH`.

## Directory Layout

```text
examples/
├── README.md                  # You are here
├── run_all.sh                 # Check, run, and verify VM parity across all examples
├── data/                      # Bundled CSV datasets (see NOTICE for UCI Iris attribution)
├── 01_basics/                 # Core syntax, control flow, closures, Option/Result, JSON
├── 02_modules/                # Reusable multi-file libraries (math, stats, assertions)
├── 03_tensors_and_ml/         # Tensors, autograd, gradient descent, XOR, Iris, CNN, attention
├── 04_data_and_interop/       # Streaming CSV, JSON/SHA-256/env/GPU, ONNX & REXD round-trips
├── 05_vm_and_systems/         # Bytecode VM, concurrency primitives, interactive debugger
└── 06_playground/             # Editable sandbox, mini test suite, and ML experiments
```

## Run Everything at Once

```bash
./examples/run_all.sh                     # uses `rex` on PATH or ./build-cmake/rex
REX=/path/to/rex ./examples/run_all.sh    # specify a custom rex binary
```

`run_all.sh` runs `rex check` on the library modules, runs every entrypoint with `rex run` (which also runs semantic checks), fails on any `[FAIL]` assertion line, verifies `rex vm` matches `rex run` across every runnable example, and cleans up temporary model/data artifacts it creates.

## Catalog

### `01_basics/` — Language fundamentals

| File | Level | `run` | `vm` / `build` | What it covers |
|---|---|:---:|:---:|---|
| `hello.rex` | Beginner | Yes | Yes | First program, function, and `\|>` pipeline |
| `pipeline.rex` | Beginner | Yes | Yes | Chained `\|>` pipelines and `for ... in` loops |
| `language_features.rex` | Beginner | Yes | Yes | `struct`, `enum`, `match`/`case`, `try`/`catch`/`throw`, `break`/`continue` |
| `closures_and_recursion.rex` | Intermediate | Yes | Yes | Nested helpers, escaping stateful closures, loop capture, mutual recursion |
| `option_result.rex` | Beginner | Yes | Yes | `Option<T>`, `Result<T, E>`, `unwrap`/`unwrap_or`, equality, JSON encoding |
| `collections_and_json.rex` | Beginner | Yes | Yes | Arrays, maps, structural `==`, float `.0`, UTF-16 surrogates, error handling |

### `02_modules/` — Multi-file modules & reusable helpers

See [`02_modules/README.md`](02_modules/README.md) for details.

| File | Role | `run` | `vm` / `build` | What it provides / shows |
|---|---|:---:|:---:|---|
| `math_ops.rex` | Library | — | — | `clamp`, `relu`, `leaky_relu_scalar`, `sigmoid_scalar`, `lerp`, `approx_eq`, `normalize_01`, `safe_div` |
| `stats.rex` | Library | — | — | `arr_sum`, `arr_mean`, `arr_var`, `arr_std`, `arr_min`, `arr_max`, `arr_argmax`, `arr_scale` |
| `assert_utils.rex` | Library | — | — | `new_suite`, `assert_true`, `assert_eq`, `assert_ne`, `assert_near`, `suite_summary` |
| `main.rex` | Entrypoint | Yes | Yes | Direct `import "..."` across all three modules with self-checks |
| `aliased_main.rex` | Entrypoint | Yes | Yes | Namespaced `import "..." as alias` |

### `03_tensors_and_ml/` — Tensors, autograd & neural networks

| File | Level | `run` | `vm` / `build` | What it covers |
|---|---|:---:|:---:|---|
| `tensors_autograd.rex` | Beginner | Yes | Yes | Broadcast add, `matmul`, `transpose`, `reshape`, `t_slice`, `backward`/`grad` |
| `dtypes_and_broadcasting.rex` | Intermediate | Yes | Yes | `u8`..`u64`/`bool` annotations, `masked_fill` broadcast, `int + f16` promotion, checked overflow |
| `gradient_descent.rex` | Beginner | Yes | Yes | Minimizing `(w - 4)^2` with SGD and fitting `y = 3x + 2` with Adam |
| `train_xor.rex` | Intermediate | Yes | Yes | Manual Adam loop, `save_model`/`load_model` (`rex_xor_example.rexm`), `infer` |
| `csv_dataset_train.rex` | Intermediate | Yes | Yes | Declarative `train` on `examples/data/iris_mini.csv` |
| `train_iris.rex` | Intermediate | Yes | Yes | 150-row Iris classifier (`iris_classifier.rexm`), save/reload probes |
| `cnn_and_schedulers.rex` | Advanced | Yes | Yes* | `conv2d`, GELU, `max_pool2d`, `attention`, AdamW, grad clipping, cosine LR |
| `transformer_attention.rex` | Advanced | Yes | Yes | `positional_encoding`, `multi_head_attention`, `layer_norm`, `set_grad_enabled` |

*\*`cnn_and_schedulers.rex` runs to completion with identical numerical results on both `run` and `vm`; only the trailing `runtime_memory_stats()` counters differ slightly.*

### `04_data_and_interop/` — Datasets, JSON & interchange

| File | Level | `run` | `vm` / `build` | What it covers |
|---|---|:---:|:---:|---|
| `streaming_csv.rex` | Intermediate | Yes | Yes | Bounded-memory `dataset_stream_csv` + 3-way split on `iris_mini.csv` |
| `json_hash_env_devices.rex` | Intermediate | Yes | Yes | JSON maps, `sha256_str`, `env_get`, honest GPU device discovery |
| `onnx_and_rexd.rex` | Intermediate | Yes | Yes | Binary Protobuf `export_onnx`/`import_onnx` + REXD dataset round-trip |

### `05_vm_and_systems/` — VM, concurrency & debugging

| File | Level | `run` | `vm` / `build` | What it covers |
|---|---|:---:|:---:|---|
| `bytecode_simd_concurrency.rex` | Intermediate | Yes | Yes | `cpu_info`, channels (`chan_*`), atomics (`atomic_*`), `Option`/`Result` |
| `debug_walkthrough.rex` | Beginner | Yes | Yes | Practice file with step-by-step `rex debug` commands in header comments |

### `06_playground/` — Code, test & experiment

See [`06_playground/README.md`](06_playground/README.md) for instructions on adding your own scripts.

| File | Level | `run` | `vm` / `build` | What it covers |
|---|---|:---:|:---:|---|
| `sandbox.rex` | Any | Yes | Yes | Editable scratchpad importing `math_ops` and `stats` |
| `mini_test_suite.rex` | Any | Yes | Yes | Runnable self-checking test suite importing `assert_utils` |
| `experiment_lr_sweep.rex` | Intermediate | Yes | Yes | SGD vs. Adam vs. AdamW learning-rate sweep |
| `experiment_activation_compare.rex` | Beginner | Yes | Yes | Side-by-side comparison of 7 built-in tensor activations |

## Suggested Learning Path

1. Start with `01_basics/hello.rex`, `pipeline.rex`, `option_result.rex`, and `closures_and_recursion.rex`.
2. Read `02_modules/main.rex` to see how modules and assertions fit together.
3. Run `03_tensors_and_ml/tensors_autograd.rex` → `gradient_descent.rex` → `train_xor.rex` → `train_iris.rex`.
4. Practice debugging with `rex debug examples/05_vm_and_systems/debug_walkthrough.rex` and native builds with `rex build examples/02_modules/main.rex mod_bin && ./mod_bin`.
5. Copy `06_playground/sandbox.rex` to start coding your own experiments, and follow the [full tutorials](../docs/tutorials.md) and [cheat sheet](../docs/cheat_sheet.md).

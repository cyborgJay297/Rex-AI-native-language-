# `examples/02_modules` — Multi-File Modules & Reusable Helpers

This folder shows how to split REX code into small, reusable modules and import them from other scripts (including from [`../06_playground/`](../06_playground/)).

## Files

| File | Role | Provides / Demonstrates |
|---|---|---|
| `math_ops.rex` | Library | `clamp`, `relu`, `leaky_relu_scalar`, `sigmoid_scalar`, `lerp`, `approx_eq`, `normalize_01`, `safe_div` |
| `stats.rex` | Library | `arr_sum`, `arr_mean`, `arr_var`, `arr_std`, `arr_min`, `arr_max`, `arr_argmax`, `arr_scale` |
| `assert_utils.rex` | Library | `new_suite`, `assert_true`, `assert_eq`, `assert_ne`, `assert_near`, `suite_summary` |
| `main.rex` | Entrypoint | Direct `import "..."` across all three modules + self-check (**`rex run` + `rex vm` + `rex build`**) |
| `aliased_main.rex` | Entrypoint | Namespaced `import "..." as alias` (**`rex run` + `rex vm` + `rex build`**) |

## Run

From the repository root:

```bash
# Direct imports (interpreter, VM, or native build)
rex run examples/02_modules/main.rex
rex vm examples/02_modules/main.rex
rex build examples/02_modules/main.rex main_mod && ./main_mod

# Namespaced imports (interpreter, VM, or native build)
rex run examples/02_modules/aliased_main.rex
rex vm examples/02_modules/aliased_main.rex
rex build examples/02_modules/aliased_main.rex aliased_mod && ./aliased_mod
```

## Reusing in your own experiments

Import paths resolve relative to the importing file:

```rex
import "../02_modules/assert_utils.rex"

let s = new_suite("my experiment")
assert_eq(s, 2 + 2, 4, "math still works")
suite_summary(s)
```

Import cycles are detected automatically during module loading.

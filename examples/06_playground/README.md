# `examples/06_playground` — Code, Test & Experiment

A scratch area for trying out REX syntax, writing quick self-checking tests, and running small ML experiments without touching the tutorial examples or core test suite.

## Files

| File | Purpose | Backends |
|---|---|---|
| `sandbox.rex` | Clean editable scratchpad template | `run`, `vm`, `build` |
| `mini_test_suite.rex` | Self-checking test suite importing [`../02_modules/assert_utils.rex`](../02_modules/assert_utils.rex) | `run`, `vm`, `build` |
| `experiment_lr_sweep.rex` | Compares SGD, Adam, and AdamW across learning rates on `f(w) = (w - 4)^2` | `run`, `vm`, `build` |
| `experiment_activation_compare.rex` | Compares ReLU, LeakyReLU, Sigmoid, Tanh, GELU, SiLU, and Softmax outputs side by side | `run`, `vm`, `build` |

## Quick commands

```bash
rex run examples/06_playground/sandbox.rex
rex run examples/06_playground/mini_test_suite.rex
rex vm examples/06_playground/mini_test_suite.rex
rex run examples/06_playground/experiment_lr_sweep.rex
rex run examples/06_playground/experiment_activation_compare.rex
```

## Making your own experiment

Copy `sandbox.rex` to a new file (e.g. `my_idea.rex`), edit it, and iterate:

```bash
cp examples/06_playground/sandbox.rex examples/06_playground/my_idea.rex
rex check examples/06_playground/my_idea.rex
rex run examples/06_playground/my_idea.rex
rex profile examples/06_playground/my_idea.rex
```

Tip: import `../02_modules/assert_utils.rex` and `../02_modules/stats.rex` to reuse assertions and array stats.

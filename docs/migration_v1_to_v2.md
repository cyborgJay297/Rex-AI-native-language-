# Migration Guide: REX v1.0.0 to REX v2.0.0

REX v2.0.0 preserves backward compatibility with valid v1.0.0 `.rex` programs and `REXM` v1 model files while introducing stricter memory semantics and new subsystems.

## 1. Backward-Compatible Features
- All v1.0.0 syntax (`let`, `var`, `fn`, `struct`, `enum`, `match`, `try`/`catch`, `model`, `dataset`, `train`, `infer`, `|>`) continues to work unchanged.
- Existing `REXM` v1 binary model files load seamlessly via `load_model(path)` alongside new `REXM` v2 files saved by `save_model(model, path)`.

## 2. Behavioral Changes to Watch
- **Compact Tensor Storage**: `f32` and `i32` tensors now allocate 4 bytes per element instead of 8-byte `double` slots. Memory-sensitive code using `f32` will observe 50% lower tensor RAM usage.
- **Integer Autograd Rejection**: Calling `requires_grad` on `i32` or `i64` tensors now throws an explicit runtime error instead of silently tracking gradients.
- **`f32` Gradient Buffers**: Gradients for `f32` parameters are stored in compact `f32` buffers (4 bytes/element).
- **Map Literals & JSON**: `{ "key": val }` creates a `Map` value. Note that reserved keywords (e.g., `model`) cannot be used as bare `.field` identifiers after a dot; use non-keyword names or `map_keys` / `json_parse`.

## 3. New Developer & ML Workflows
- Use `dataset_stream_csv(path, batch_size, has_header, label_col, memory_limit_bytes)` instead of `dataset_load_csv` for large datasets that must stay within a fixed tensor memory budget.
- Use `rex fmt`, `rex doc`, and `rex profile` for formatting, API doc generation, and per-function/memory profiling.
- Use `rex init` / `rex add` / `rex install` to manage dependencies with `rex.toml` and `rex.lock`.

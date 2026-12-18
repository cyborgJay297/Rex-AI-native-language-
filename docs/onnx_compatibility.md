# REX v4.2.1 ONNX Compatibility Matrix

REX v4.2.1 includes a native binary Protobuf ONNX encoder and decoder (`src/runtime/ffi_onnx.cpp`) with no `libprotobuf` or Python dependency.

## Supported Scope
- **Format:** Standard binary Protobuf (`ModelProto`, `GraphProto`, `NodeProto`, `TensorProto`, `ValueInfoProto`, `AttributeProto`). Exports target `ir_version = 8`, `opset_import = 17` (`ai.onnx`), `producer_name = "REX"`, `producer_version = "4.2.1"`.
- **Data type:** `FLOAT` (`f32`, `elem_type = 1`) only. Exported weights are cast/downcast to little-endian `f32` (`TensorProto.raw_data`). Imported weights are loaded as `f32` with `requires_grad = true` (both `raw_data` and `float_data`, packed or unpacked, are accepted; setting both on one initializer is rejected).
- **Value info & shapes (export):** `input` and `output` `ValueInfoProto` entries carry `FLOAT` and `TensorShapeProto` dimensions (symbolic `dim_param` such as `"batch"`, `"height"`, `"width"`, and static `dim_value` for known feature/channel counts).
- **Builtins:**
  - `export_onnx(model, "path.onnx")` — binary Protobuf export (rejects null, empty, or unsupported-layer models).
  - `import_onnx("path.onnx")` — binary Protobuf import returning a `ModelValue` (rejects directories, empty files, non-sequential graphs, and unsupported ops/dtypes).
  - `export_onnx_json(model, "path.onnx.json")` — legacy REX v2.0 JSON representation (not standard ONNX Protobuf).

## Supported Operators

| ONNX Op | REX Layer | Export | Import | Notes |
|---|---|:---:|:---:|---|
| `Gemm` | `LayerKind::Linear` | Yes | Yes | Import supports `transB` (`0` or `1`, e.g. PyTorch `nn.Linear`), `alpha`, `beta`, and optional bias (`[]`, `[1]`, `[out]`, or `[1, out]`). `transA != 0` and other attributes are rejected. |
| `MatMul` (and `MatMul` + `Add`) | `LayerKind::Linear` | No (exports `Gemm`) | Yes | `MatMul(x, W)` with a 2D `FLOAT` initializer `W` (`[in, out]`). An immediately following `Add` with a `FLOAT` bias initializer (either operand order) is fused into the linear layer's bias. Standalone `Add` is rejected. |
| `Conv` | `LayerKind::Conv2D` | Yes | No | Emits square `kernel_shape`, `strides`, and symmetric `pads` (`INTS`). |
| `MaxPool` | `LayerKind::MaxPool2D` | Yes | No | Emits square `kernel_shape`, `strides` (`INTS`). |
| `AveragePool` | `LayerKind::AvgPool2D` | Yes | No | Emits square `kernel_shape`, `strides` (`INTS`). |
| `Relu` | `LayerKind::ReLU` | Yes | Yes | |
| `Sigmoid` | `LayerKind::Sigmoid` | Yes | Yes | |
| `Tanh` | `LayerKind::Tanh` | Yes | Yes | |
| `Softmax` | `LayerKind::Softmax` | Yes | Yes | Last axis only (`axis = -1`, or `axis = 1` on 2D / `axis = 0` on 1D inputs). Other `axis` values are rejected. |

## Limitations

### Export
- **Sequential models only:** Only `nn_sequential` and declarative `model` chains are supported (single input, single output; no branching, skip connections, or recurrent graphs).
- **Unsupported layers:** Layers outside the table above — including `GELU`, `SiLU`, `LeakyReLU`, `BatchNorm`, `Dropout`, and `Embedding` — are rejected by `export_onnx`.
- **No automatic `Flatten`/`Reshape`:** Combining `Conv2D`/pooling with `Linear` in one sequential model does not insert a `Flatten` or `Reshape` node between them.
- **Conv/pool attributes:** Only square `kernel_shape`/`strides` and symmetric `pads` are emitted (matching `LayerKind::Conv2D` / `MaxPool2D` / `AvgPool2D`). Dilations and groups are not supported.
- **Precision & format:** Weights are always written as `FLOAT` (`f32`); `f64`, `f16`, and `bf16` parameters are cast to `f32`.

### Import
- **No CNN/pooling import:** `Conv`, `MaxPool`, and `AveragePool` are export-only; `import_onnx` rejects them.
- **Strict sequential wiring:** Graphs must have at most one non-initializer input and at most one output, with each node consuming the immediately preceding node's output in file (topological) order. Multi-input/multi-output graphs, branches, skip connections (e.g. `Add` of two activations), and cycles are rejected.
- **`FLOAT` (`f32`) only:** Non-`FLOAT` initializers and non-`FLOAT` graph inputs/outputs (e.g. `DOUBLE`, `FLOAT16`, `INT64`, quantized types) are rejected. Initializer `dims` must match the stored element count, and adjacent `Linear` feature dimensions must match.
- **No constant/shape/quantized ops:** `Constant` nodes (weights must be `GraphProto.initializer` entries), `QLinearConv`, and arbitrary other ONNX operators are not supported.
- **No external tensor data:** Models referencing external `.onnx_data` files (`data_location = EXTERNAL` or `external_data`) are rejected.
- **No `ir_version` / `opset_import` enforcement:** `import_onnx` validates operators, attributes, and wiring directly rather than rejecting newer or older `ir_version`/`opset_import` numbers; unknown attributes on supported ops are rejected. (Older IR < 4 files that duplicate initializers inside `graph.input` are handled.)
- **Legacy JSON cannot be imported:** There is no `import_onnx_json` companion for `export_onnx_json`.

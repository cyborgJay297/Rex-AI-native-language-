# REX v4.1.1 ONNX Compatibility Matrix

REX v4.1.1 provides a native binary Protobuf ONNX encoder and decoder (`src/runtime/ffi_onnx.cpp`) without requiring external `libprotobuf` or Python dependencies.

## Supported Scope
- **Format:** Standard binary Protobuf (`ModelProto`, `GraphProto`, `NodeProto`, `TensorProto`, `ValueInfoProto`), `ir_version = 8`, `opset_import = 17` (`ai.onnx`), `producer_name = "REX"`, `producer_version = "4.1.1"`.
- **Value info & shapes:** Exported `input` and `output` `ValueInfoProto` entries include `FLOAT` (`elem_type = 1`) and `TensorShapeProto` dimensions (symbolic `dim_param` such as `"batch"`, `"height"`, `"width"`, and static `dim_value` for known feature/channel sizes).
- **Builtins:**
  - `export_onnx(model, "path.onnx")` — binary Protobuf export (rejects null, empty, or unsupported-layer models).
  - `import_onnx("path.onnx")` — binary Protobuf import returning a `ModelValue`.
  - `export_onnx_json(model, "path.onnx.json")` — legacy v2.0 JSON representation, preserved.

## Supported Operators

| ONNX Op | REX Layer | Export | Import | Notes |
|---|---|:---:|:---:|---|
| `Gemm` / `MatMul` + `Add` | `LayerKind::Linear` | Yes (`Gemm`) | Yes | `FLOAT` weight & bias initializers |
| `Conv` | `LayerKind::Conv2D` | Yes | No | Emits `kernel_shape`, `strides`, `pads` (`INTS`) |
| `MaxPool` | `LayerKind::MaxPool2D` | Yes | No | Emits `kernel_shape`, `strides` (`INTS`) |
| `AveragePool` | `LayerKind::AvgPool2D` | Yes | No | Emits `kernel_shape`, `strides` (`INTS`) |
| `Relu` | `LayerKind::ReLU` | Yes | Yes | |
| `Sigmoid` | `LayerKind::Sigmoid` | Yes | Yes | |
| `Tanh` | `LayerKind::Tanh` | Yes | Yes | |
| `Softmax` | `LayerKind::Softmax` | Yes | Yes | |

## Limitations
- Only sequential feedforward topologies (`nn_sequential` / `model`) are supported.
- Layers not listed above (such as `GELU`, `SiLU`, `LeakyReLU`, `BatchNorm`, `Dropout`, `Embedding`) are rejected during `export_onnx`.
- Arbitrary cyclic/recurrent ONNX graphs, quantized `QLinearConv` ops, and external tensor data files (`.onnx_data`) are not supported currently.

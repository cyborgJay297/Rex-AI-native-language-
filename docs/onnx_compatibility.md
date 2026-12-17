# REX v4.1.1 ONNX Compatibility Matrix

REX v4.1.1 provides a native binary Protobuf ONNX encoder and decoder (`src/runtime/ffi_onnx.cpp`) without requiring external `libprotobuf` or Python dependencies.

## Supported Scope
- **Format:** Standard binary Protobuf (`ModelProto`, `GraphProto`, `NodeProto`, `TensorProto`, `ValueInfoProto`), `ir_version = 8`, `opset_import = 17` (`ai.onnx`).
- **Builtins:**
  - `export_onnx(model, "path.onnx")` (binary Protobuf)
  - `import_onnx("path.onnx")` (binary Protobuf -> `ModelValue`)
  - `export_onnx_json(model, "path.onnx.json")` (legacy v2.0 JSON representation, preserved)
- **Supported Operators:**
  - `Gemm` / `MatMul` + `Add` (`LayerKind::Linear` with `FLOAT` initializers)
  - `Relu` (`LayerKind::ReLU`)
  - `Sigmoid` (`LayerKind::Sigmoid`)
  - `Tanh` (`LayerKind::Tanh`)
  - `Gelu` (`LayerKind::GELU`)
  - `Softmax` (`LayerKind::Softmax`)
  - `BatchNormalization` (`LayerKind::BatchNorm`)
- **Limitations:**
  - Sequential feedforward topologies (`nn_sequential`) are supported end-to-end.
  - Arbitrary cyclic/recurrent ONNX graphs, quantized `QLinearConv` ops, and external tensor data files (`.onnx_data`) are not supported in v4.0.0.

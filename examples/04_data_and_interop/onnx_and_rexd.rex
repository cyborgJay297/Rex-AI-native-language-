-- REX v4.0.0 — Binary Protobuf ONNX & REXD Dataset Round-Trip
let m = nn_sequential([
    layer_linear(4, 8),
    layer_relu(),
    layer_linear(8, 2)
])

export_onnx(m, "/tmp/rex_v4_example.onnx")
let m2 = import_onnx("/tmp/rex_v4_example.onnx")

let x = tensor_ones([1, 4])
let y1 = forward(m, x)
let y2 = forward(m2, x)
print("ONNX round-trip shapes:", shape(y1), shape(y2))

let ds = dataset_from(tensor_ones([3, 4]), tensor_zeros([3]), ["f0", "f1", "f2", "f3"])
dataset_save_rexd(ds, "/tmp/rex_v4_example.rexd")
let ds2 = dataset_load_rexd("/tmp/rex_v4_example.rexd")
print("REXD dataset rows:", len(ds2))

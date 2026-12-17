#include "runtime/ffi_onnx.hpp"

#include "platform/platform.hpp"
#include "version.hpp"

#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace rex {

namespace {

std::mutex g_ffi_mu;
std::unordered_map<int64_t, void*> g_ffi_libs;
int64_t g_next_ffi_handle = 1;

void* get_lib(int64_t handle) {
    std::lock_guard<std::mutex> lk(g_ffi_mu);
    auto it = g_ffi_libs.find(handle);
    if (it == g_ffi_libs.end()) throw std::runtime_error("FFI: invalid library handle");
    return it->second;
}

// --- Protobuf Wire Format Helpers ---
void pb_write_varint(std::vector<uint8_t>& out, uint64_t v) {
    while (v >= 0x80) {
        out.push_back(static_cast<uint8_t>((v & 0x7F) | 0x80));
        v >>= 7;
    }
    out.push_back(static_cast<uint8_t>(v));
}

void pb_write_tag(std::vector<uint8_t>& out, uint32_t field, uint8_t wire_type) {
    pb_write_varint(out, (static_cast<uint64_t>(field) << 3) | wire_type);
}

void pb_write_bytes(std::vector<uint8_t>& out, uint32_t field, const uint8_t* data, size_t len) {
    pb_write_tag(out, field, 2);
    pb_write_varint(out, len);
    out.insert(out.end(), data, data + len);
}

void pb_write_string(std::vector<uint8_t>& out, uint32_t field, const std::string& s) {
    pb_write_bytes(out, field, reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

void pb_write_int64(std::vector<uint8_t>& out, uint32_t field, int64_t v) {
    pb_write_tag(out, field, 0);
    pb_write_varint(out, static_cast<uint64_t>(v));
}

uint64_t pb_read_varint(const std::vector<uint8_t>& buf, size_t& pos) {
    uint64_t res = 0;
    int shift = 0;
    while (pos < buf.size()) {
        uint8_t b = buf[pos++];
        uint64_t payload = static_cast<uint64_t>(b & 0x7F);
        if (shift >= 64 || (shift == 63 && payload > 1)) {
            throw std::runtime_error("ONNX protobuf varint overflow");
        }
        res |= payload << shift;
        if ((b & 0x80) == 0) return res;
        shift += 7;
        if (shift > 63) throw std::runtime_error("ONNX protobuf varint overflow");
    }
    throw std::runtime_error("ONNX protobuf unexpected EOF in varint");
}

std::vector<uint8_t> pb_read_bytes(const std::vector<uint8_t>& buf, size_t& pos) {
    uint64_t len = pb_read_varint(buf, pos);
    if (len > buf.size() - pos) throw std::runtime_error("ONNX protobuf length out of bounds");
    size_t clen = static_cast<size_t>(len);
    if (pos > buf.size() || clen > buf.size() - pos) throw std::runtime_error("ONNX protobuf length out of bounds");
    std::vector<uint8_t> out(buf.begin() + pos, buf.begin() + pos + clen);
    pos += clen;
    return out;
}

void pb_skip_field(const std::vector<uint8_t>& buf, size_t& pos, uint8_t wire) {
    if (wire == 0) (void)pb_read_varint(buf, pos);
    else if (wire == 1) { if (pos + 8 > buf.size()) throw std::runtime_error("ONNX EOF"); pos += 8; }
    else if (wire == 2) (void)pb_read_bytes(buf, pos);
    else if (wire == 5) { if (pos + 4 > buf.size()) throw std::runtime_error("ONNX EOF"); pos += 4; }
    else throw std::runtime_error("ONNX unsupported wire type");
}

std::vector<uint8_t> encode_tensor_proto(const std::string& name, const TensorPtr& t) {
    std::vector<uint8_t> tp;
    // field 1: dims (repeated int64, unpacked varint for compatibility)
    for (int64_t d : t->shape) pb_write_int64(tp, 1, d);
    // field 2: data_type = 1 (FLOAT)
    pb_write_int64(tp, 2, 1);
    // field 8: name
    pb_write_string(tp, 8, name);
    // field 9: raw_data (little-endian float32)
    auto c = t->contiguous();
    std::vector<uint8_t> raw(c->numel() * sizeof(float));
    for (size_t i = 0; i < c->numel(); ++i) {
        float f = static_cast<float>(c->get_flat(i));
        std::memcpy(raw.data() + i * sizeof(float), &f, sizeof(float));
    }
    pb_write_bytes(tp, 9, raw.data(), raw.size());
    return tp;
}

std::vector<uint8_t> encode_attr_ints(const std::string& name, const std::vector<int64_t>& vals) {
    std::vector<uint8_t> ap;
    pb_write_string(ap, 1, name);
    for (int64_t v : vals) pb_write_int64(ap, 8, v); // ints (field 8; field 7 is floats)
    pb_write_int64(ap, 20, 7);                       // AttributeType::INTS = 7
    return ap;
}

std::vector<uint8_t> encode_node_proto(const std::string& op_type,
                                       const std::vector<std::string>& inputs,
                                       const std::vector<std::string>& outputs,
                                       const std::string& name,
                                       const std::vector<std::vector<uint8_t>>& attrs = {}) {
    std::vector<uint8_t> np;
    for (const auto& in : inputs) pb_write_string(np, 1, in);
    for (const auto& out : outputs) pb_write_string(np, 2, out);
    pb_write_string(np, 3, name);
    pb_write_string(np, 4, op_type);
    for (const auto& a : attrs) pb_write_bytes(np, 5, a.data(), a.size());
    return np;
}

struct OnnxDim {
    int64_t value = 0;
    std::string param;
};

std::vector<uint8_t> encode_value_info(const std::string& name,
                                       int64_t elem_type,
                                       const std::vector<OnnxDim>& dims) {
    std::vector<uint8_t> tensor_type;
    pb_write_int64(tensor_type, 1, elem_type); // TensorProto.DataType (1 = FLOAT)
    if (!dims.empty()) {
        std::vector<uint8_t> shape;
        for (const auto& d : dims) {
            std::vector<uint8_t> dim;
            if (!d.param.empty()) pb_write_string(dim, 2, d.param);
            else pb_write_int64(dim, 1, d.value);
            pb_write_bytes(shape, 1, dim.data(), dim.size());
        }
        pb_write_bytes(tensor_type, 2, shape.data(), shape.size());
    }
    std::vector<uint8_t> type_pb;
    pb_write_bytes(type_pb, 1, tensor_type.data(), tensor_type.size());

    std::vector<uint8_t> vi;
    pb_write_string(vi, 1, name);
    pb_write_bytes(vi, 2, type_pb.data(), type_pb.size());
    return vi;
}

struct ParsedTensor {
    std::string name;
    std::vector<int64_t> dims;
    int64_t data_type = 1;
    std::vector<float> floats;
};

ParsedTensor decode_tensor_proto(const std::vector<uint8_t>& buf) {
    ParsedTensor pt;
    size_t pos = 0;
    while (pos < buf.size()) {
        uint64_t tag = pb_read_varint(buf, pos);
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint8_t wire = static_cast<uint8_t>(tag & 0x7);
        if (field == 1 && wire == 0) {
            pt.dims.push_back(static_cast<int64_t>(pb_read_varint(buf, pos)));
        } else if (field == 1 && wire == 2) {
            auto packed = pb_read_bytes(buf, pos);
            size_t p2 = 0;
            while (p2 < packed.size()) pt.dims.push_back(static_cast<int64_t>(pb_read_varint(packed, p2)));
        } else if (field == 2 && wire == 0) {
            pt.data_type = static_cast<int64_t>(pb_read_varint(buf, pos));
        } else if (field == 8 && wire == 2) {
            auto b = pb_read_bytes(buf, pos);
            pt.name.assign(b.begin(), b.end());
        } else if (field == 9 && wire == 2) {
            auto raw = pb_read_bytes(buf, pos);
            if (raw.size() % 4 != 0) throw std::runtime_error("ONNX raw_data size not divisible by 4");
            pt.floats.resize(raw.size() / 4);
            std::memcpy(pt.floats.data(), raw.data(), raw.size());
        } else {
            pb_skip_field(buf, pos, wire);
        }
    }
    return pt;
}

struct ParsedNode {
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::string name;
    std::string op_type;
};

ParsedNode decode_node_proto(const std::vector<uint8_t>& buf) {
    ParsedNode pn;
    size_t pos = 0;
    while (pos < buf.size()) {
        uint64_t tag = pb_read_varint(buf, pos);
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint8_t wire = static_cast<uint8_t>(tag & 0x7);
        if (field == 1 && wire == 2) {
            auto b = pb_read_bytes(buf, pos);
            pn.inputs.emplace_back(b.begin(), b.end());
        } else if (field == 2 && wire == 2) {
            auto b = pb_read_bytes(buf, pos);
            pn.outputs.emplace_back(b.begin(), b.end());
        } else if (field == 3 && wire == 2) {
            auto b = pb_read_bytes(buf, pos);
            pn.name.assign(b.begin(), b.end());
        } else if (field == 4 && wire == 2) {
            auto b = pb_read_bytes(buf, pos);
            pn.op_type.assign(b.begin(), b.end());
        } else {
            pb_skip_field(buf, pos, wire);
        }
    }
    return pn;
}

} // namespace

int64_t ffi_open_lib(const std::string& path) {
    std::string err;
    platform::LibHandle h = platform::lib_open(path, &err);
    if (!h) {
        // Lets scripts say ffi_open_lib("m") instead of hard-coding a platform
        // file-name suffix. Only the bare name is expanded; paths are verbatim.
        bool is_bare_name = path.find('/') == std::string::npos && path.find('\\') == std::string::npos &&
                             path.find('.') == std::string::npos;
        if (is_bare_name) {
            for (const auto& cand : platform::lib_name_candidates(path)) {
                h = platform::lib_open(cand, &err);
                if (h) break;
            }
        }
    }
    if (!h) {
        throw std::runtime_error(std::string("FFI library load failed for '") + path + "': " +
                                 (err.empty() ? "unknown error" : err));
    }
    std::lock_guard<std::mutex> lk(g_ffi_mu);
    int64_t id = g_next_ffi_handle++;
    g_ffi_libs[id] = h;
    return id;
}

void ffi_close_lib(int64_t handle) {
    platform::LibHandle h = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_ffi_mu);
        auto it = g_ffi_libs.find(handle);
        if (it == g_ffi_libs.end()) return;
        h = it->second;
        g_ffi_libs.erase(it);
    }
    // Close outside the lock: dlclose may run library destructors.
    platform::lib_close(h);
}

int64_t ffi_call_i64(int64_t handle, const std::string& symbol, const std::vector<int64_t>& args) {
    void* lib = get_lib(handle);
    std::string err;
    void* sym = platform::lib_symbol(lib, symbol, &err);
    if (!sym) throw std::runtime_error("FFI symbol lookup failed for '" + symbol + "': " +
                                       (err.empty() ? "not found" : err));

    switch (args.size()) {
        case 0: return reinterpret_cast<int64_t(*)()>(sym)();
        case 1: return reinterpret_cast<int64_t(*)(int64_t)>(sym)(args[0]);
        case 2: return reinterpret_cast<int64_t(*)(int64_t, int64_t)>(sym)(args[0], args[1]);
        case 3: return reinterpret_cast<int64_t(*)(int64_t, int64_t, int64_t)>(sym)(args[0], args[1], args[2]);
        case 4: return reinterpret_cast<int64_t(*)(int64_t, int64_t, int64_t, int64_t)>(sym)(args[0], args[1], args[2], args[3]);
        default: throw std::runtime_error("FFI supports up to 4 i64 arguments");
    }
}

double ffi_call_f64(int64_t handle, const std::string& symbol, const std::vector<double>& args) {
    void* lib = get_lib(handle);
    std::string err;
    void* sym = platform::lib_symbol(lib, symbol, &err);
    if (!sym) throw std::runtime_error("FFI symbol lookup failed for '" + symbol + "': " +
                                       (err.empty() ? "not found" : err));

    switch (args.size()) {
        case 0: return reinterpret_cast<double(*)()>(sym)();
        case 1: return reinterpret_cast<double(*)(double)>(sym)(args[0]);
        case 2: return reinterpret_cast<double(*)(double, double)>(sym)(args[0], args[1]);
        case 3: return reinterpret_cast<double(*)(double, double, double)>(sym)(args[0], args[1], args[2]);
        case 4: return reinterpret_cast<double(*)(double, double, double, double)>(sym)(args[0], args[1], args[2], args[3]);
        default: throw std::runtime_error("FFI supports up to 4 f64 arguments");
    }
}

void export_onnx_binary(const ModelPtr& model, const std::string& path) {
    if (!model) throw std::runtime_error("export_onnx: null model");
    if (model->layers.empty()) throw std::runtime_error("export_onnx: model has no layers");

    std::vector<OnnxDim> in_dims = {{0, "batch"}};
    for (const auto& l : model->layers) {
        if (l.kind == LayerKind::Linear) {
            in_dims = {{0, "batch"}, {l.in_features, ""}};
            break;
        }
        if (l.kind == LayerKind::Conv2D) {
            in_dims = {{0, "batch"}, {l.in_features, ""}, {0, "height"}, {0, "width"}};
            break;
        }
        if (l.kind == LayerKind::MaxPool2D || l.kind == LayerKind::AvgPool2D) {
            in_dims = {{0, "batch"}, {0, "channels"}, {0, "height"}, {0, "width"}};
            break;
        }
    }

    constexpr int64_t kOnnxFloat = 1;
    std::vector<uint8_t> graph_pb;
    pb_write_string(graph_pb, 2, model->name.empty() ? "rex_model" : model->name);
    auto in_vi = encode_value_info("input", kOnnxFloat, in_dims);
    pb_write_bytes(graph_pb, 11, in_vi.data(), in_vi.size());

    std::vector<OnnxDim> cur_dims = in_dims;
    std::string cur_tensor = "input";
    for (size_t i = 0; i < model->layers.size(); ++i) {
        const auto& l = model->layers[i];
        std::string next_tensor = (i + 1 == model->layers.size()) ? "output" : ("h_" + std::to_string(i));
        std::string node_name = "node_" + std::to_string(i);

        std::string op_type;
        std::vector<std::string> inputs = {cur_tensor};
        std::vector<std::vector<uint8_t>> attrs;
        if (l.kind == LayerKind::Linear) {
            op_type = "Gemm";
            std::string wn = "w_" + std::to_string(i);
            std::string bn = "b_" + std::to_string(i);
            inputs.push_back(wn);
            inputs.push_back(bn);
            auto wtp = encode_tensor_proto(wn, l.weight);
            auto btp = encode_tensor_proto(bn, l.bias);
            pb_write_bytes(graph_pb, 5, wtp.data(), wtp.size());
            pb_write_bytes(graph_pb, 5, btp.data(), btp.size());
            cur_dims = {{0, "batch"}, {l.out_features, ""}};
        } else if (l.kind == LayerKind::Conv2D) {
            op_type = "Conv";
            std::string wn = "w_" + std::to_string(i);
            std::string bn = "b_" + std::to_string(i);
            inputs.push_back(wn);
            inputs.push_back(bn);
            auto wtp = encode_tensor_proto(wn, l.weight);
            auto btp = encode_tensor_proto(bn, l.bias);
            pb_write_bytes(graph_pb, 5, wtp.data(), wtp.size());
            pb_write_bytes(graph_pb, 5, btp.data(), btp.size());
            int64_t k = l.kernel_size > 0 ? l.kernel_size : 1;
            int64_t s = l.stride > 0 ? l.stride : 1;
            int64_t p = l.padding >= 0 ? l.padding : 0;
            attrs.push_back(encode_attr_ints("kernel_shape", {k, k}));
            attrs.push_back(encode_attr_ints("strides", {s, s}));
            attrs.push_back(encode_attr_ints("pads", {p, p, p, p}));
            cur_dims = {{0, "batch"}, {l.out_features, ""}, {0, "h_" + std::to_string(i)}, {0, "w_" + std::to_string(i)}};
        } else if (l.kind == LayerKind::ReLU) op_type = "Relu";
        else if (l.kind == LayerKind::Sigmoid) op_type = "Sigmoid";
        else if (l.kind == LayerKind::Tanh) op_type = "Tanh";
        else if (l.kind == LayerKind::Softmax) op_type = "Softmax";
        else if (l.kind == LayerKind::MaxPool2D || l.kind == LayerKind::AvgPool2D) {
            op_type = (l.kind == LayerKind::MaxPool2D) ? "MaxPool" : "AveragePool";
            int64_t k = l.kernel_size > 0 ? l.kernel_size : 1;
            int64_t s = l.stride > 0 ? l.stride : k;
            attrs.push_back(encode_attr_ints("kernel_shape", {k, k}));
            attrs.push_back(encode_attr_ints("strides", {s, s}));
            if (cur_dims.size() == 4) {
                cur_dims[2] = {0, "h_" + std::to_string(i)};
                cur_dims[3] = {0, "w_" + std::to_string(i)};
            }
        } else throw std::runtime_error("export_onnx: unsupported layer '" + l.describe() + "' for ONNX export");

        auto np = encode_node_proto(op_type, inputs, {next_tensor}, node_name, attrs);
        pb_write_bytes(graph_pb, 1, np.data(), np.size());
        cur_tensor = next_tensor;
    }

    auto out_vi = encode_value_info("output", kOnnxFloat, cur_dims);
    pb_write_bytes(graph_pb, 12, out_vi.data(), out_vi.size());

    // ModelProto
    std::vector<uint8_t> model_pb;
    pb_write_int64(model_pb, 1, 8); // ir_version = 8
    pb_write_string(model_pb, 2, "REX");
    pb_write_string(model_pb, 3, kRexVersion);
    pb_write_bytes(model_pb, 7, graph_pb.data(), graph_pb.size());

    // opset_import (field 8): version=17
    std::vector<uint8_t> opset;
    pb_write_string(opset, 1, "");
    pb_write_int64(opset, 2, 17);
    pb_write_bytes(model_pb, 8, opset.data(), opset.size());

    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open '" + path + "' for ONNX export");
    out.write(reinterpret_cast<const char*>(model_pb.data()), static_cast<std::streamsize>(model_pb.size()));
    out.flush();
    // v4.0.0 never checked the write, so a full disk produced a silent success.
    if (!out) throw std::runtime_error("Failed writing ONNX file '" + path + "'");
}

ModelPtr import_onnx_binary(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open ONNX file '" + path + "'");
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (buf.empty()) throw std::runtime_error("Empty ONNX file");

    std::vector<uint8_t> graph_buf;
    size_t pos = 0;
    while (pos < buf.size()) {
        uint64_t tag = pb_read_varint(buf, pos);
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint8_t wire = static_cast<uint8_t>(tag & 0x7);
        if (field == 7 && wire == 2) {
            graph_buf = pb_read_bytes(buf, pos);
        } else {
            pb_skip_field(buf, pos, wire);
        }
    }
    if (graph_buf.empty()) throw std::runtime_error("ONNX ModelProto missing GraphProto");

    std::string model_name = "onnx_imported";
    std::vector<ParsedNode> nodes;
    std::unordered_map<std::string, ParsedTensor> initializers;

    size_t gpos = 0;
    while (gpos < graph_buf.size()) {
        uint64_t tag = pb_read_varint(graph_buf, gpos);
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint8_t wire = static_cast<uint8_t>(tag & 0x7);
        if (field == 1 && wire == 2) {
            nodes.push_back(decode_node_proto(pb_read_bytes(graph_buf, gpos)));
        } else if (field == 2 && wire == 2) {
            auto b = pb_read_bytes(graph_buf, gpos);
            model_name.assign(b.begin(), b.end());
        } else if (field == 5 && wire == 2) {
            auto pt = decode_tensor_proto(pb_read_bytes(graph_buf, gpos));
            initializers[pt.name] = std::move(pt);
        } else {
            pb_skip_field(graph_buf, gpos, wire);
        }
    }

    std::vector<Layer> layers;
    for (const auto& n : nodes) {
        if (n.op_type == "Gemm" || n.op_type == "MatMul") {
            if (n.inputs.size() < 2 || initializers.find(n.inputs[1]) == initializers.end()) {
                throw std::runtime_error("ONNX import: Gemm missing weight initializer");
            }
            const auto& wt = initializers[n.inputs[1]];
            if (wt.dims.size() != 2) throw std::runtime_error("ONNX import: Gemm weight must be 2D");
            Layer l = Layer::make_linear(wt.dims[0], wt.dims[1]);
            std::vector<double> wd(wt.floats.begin(), wt.floats.end());
            l.weight = Tensor::from_flat(wt.dims, wd, DType::F32, true);
            if (n.inputs.size() >= 3 && initializers.count(n.inputs[2])) {
                const auto& bt = initializers[n.inputs[2]];
                std::vector<double> bd(bt.floats.begin(), bt.floats.end());
                l.bias = Tensor::from_flat(bt.dims, bd, DType::F32, true);
            }
            layers.push_back(std::move(l));
        } else if (n.op_type == "Relu") {
            layers.push_back(Layer::make_activation(LayerKind::ReLU));
        } else if (n.op_type == "Sigmoid") {
            layers.push_back(Layer::make_activation(LayerKind::Sigmoid));
        } else if (n.op_type == "Tanh") {
            layers.push_back(Layer::make_activation(LayerKind::Tanh));
        } else if (n.op_type == "Softmax") {
            layers.push_back(Layer::make_activation(LayerKind::Softmax));
        } else {
            throw std::runtime_error("ONNX import: unsupported operator '" + n.op_type + "'");
        }
    }
    return ModelValue::create(model_name, std::move(layers));
}

} // namespace rex

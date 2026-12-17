#include "runtime/ffi_onnx.hpp"

#include "platform/platform.hpp"
#include "version.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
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

float read_le_f32(const uint8_t* p) {
    uint32_t bits = static_cast<uint32_t>(p[0]) |
                    (static_cast<uint32_t>(p[1]) << 8) |
                    (static_cast<uint32_t>(p[2]) << 16) |
                    (static_cast<uint32_t>(p[3]) << 24);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

void write_le_f32(uint8_t* p, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(float));
    p[0] = static_cast<uint8_t>(bits & 0xFFu);
    p[1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((bits >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((bits >> 24) & 0xFFu);
}

float pb_read_fixed32_f32(const std::vector<uint8_t>& buf, size_t& pos) {
    if (pos > buf.size() || buf.size() - pos < 4) {
        throw std::runtime_error("ONNX protobuf unexpected EOF in fixed32");
    }
    float f = read_le_f32(buf.data() + pos);
    pos += 4;
    return f;
}

std::vector<uint8_t> encode_tensor_proto(const std::string& name, const TensorPtr& t) {
    if (!t) throw std::runtime_error("export_onnx: null tensor '" + name + "'");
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
        write_le_f32(raw.data() + i * sizeof(float), f);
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
    int64_t data_type = 0; // 0 = UNDEFINED, 1 = FLOAT
    std::vector<float> floats;
    std::vector<uint8_t> raw_bytes;
    bool has_raw_data = false;
    bool has_float_data = false;
    bool is_external = false;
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
        } else if (field == 4 && wire == 5) {
            pt.has_float_data = true;
            pt.floats.push_back(pb_read_fixed32_f32(buf, pos));
        } else if (field == 4 && wire == 2) {
            auto packed = pb_read_bytes(buf, pos);
            if (packed.size() % 4 != 0) {
                throw std::runtime_error("ONNX float_data size not divisible by 4");
            }
            pt.has_float_data = true;
            size_t n = packed.size() / 4;
            size_t old_sz = pt.floats.size();
            pt.floats.resize(old_sz + n);
            for (size_t i = 0; i < n; ++i) {
                pt.floats[old_sz + i] = read_le_f32(packed.data() + i * 4);
            }
        } else if (field == 8 && wire == 2) {
            auto b = pb_read_bytes(buf, pos);
            pt.name.assign(b.begin(), b.end());
        } else if (field == 9 && wire == 2) {
            pt.raw_bytes = pb_read_bytes(buf, pos);
            pt.has_raw_data = true;
        } else if (field == 13 && wire == 2) {
            (void)pb_read_bytes(buf, pos);
            pt.is_external = true;
        } else if (field == 14 && wire == 0) {
            if (pb_read_varint(buf, pos) != 0) pt.is_external = true;
        } else {
            pb_skip_field(buf, pos, wire);
        }
    }
    if (pt.is_external) {
        throw std::runtime_error("ONNX import: external tensor data (.onnx_data) is not supported");
    }
    if (pt.has_raw_data && pt.has_float_data) {
        throw std::runtime_error("ONNX import: initializer '" + pt.name +
                                 "' sets both raw_data and float_data");
    }
    if (pt.has_raw_data && pt.data_type == 1) {
        if (pt.raw_bytes.size() % 4 != 0) {
            throw std::runtime_error("ONNX raw_data size not divisible by 4");
        }
        size_t n = pt.raw_bytes.size() / 4;
        pt.floats.resize(n);
        for (size_t i = 0; i < n; ++i) {
            pt.floats[i] = read_le_f32(pt.raw_bytes.data() + i * 4);
        }
    }
    pt.raw_bytes.clear();
    return pt;
}

void validate_float_tensor(const ParsedTensor& pt, const std::string& ctx) {
    if (pt.data_type != 1) {
        throw std::runtime_error(ctx + ": only FLOAT (data_type=1) initializers are supported (got " +
                                 std::to_string(pt.data_type) + ")");
    }
    size_t expected = 1;
    bool has_zero = false;
    for (int64_t d : pt.dims) {
        if (d < 0) {
            throw std::runtime_error(ctx + ": negative dimension " + std::to_string(d));
        }
        if (d == 0) {
            has_zero = true;
            expected = 0;
        } else if (!has_zero) {
            size_t ud = static_cast<size_t>(d);
            if (expected > pt.floats.size() / ud) {
                throw std::runtime_error(ctx + ": initializer shape exceeds available float data");
            }
            expected *= ud;
        }
    }
    if (expected != pt.floats.size()) {
        throw std::runtime_error(ctx + ": initializer element count (" + std::to_string(pt.floats.size()) +
                                 ") does not match shape size (" + std::to_string(expected) + ")");
    }
}

std::vector<double> load_linear_bias(const ParsedTensor& bt, int64_t out_f,
                                     double beta, const std::string& ctx) {
    validate_float_tensor(bt, ctx);
    size_t n_out = static_cast<size_t>(out_f);
    std::vector<double> bd(n_out, 0.0);
    bool is_scalar = bt.dims.empty() ||
                     (bt.dims.size() == 1 && bt.dims[0] == 1) ||
                     (bt.dims.size() == 2 && bt.dims[0] == 1 && bt.dims[1] == 1);
    bool is_vec = (bt.dims.size() == 1 && bt.dims[0] == out_f) ||
                  (bt.dims.size() == 2 && bt.dims[0] == 1 && bt.dims[1] == out_f);
    if (is_scalar) {
        double v = static_cast<double>(bt.floats[0]) * beta;
        bd.assign(n_out, v);
    } else if (is_vec) {
        for (size_t i = 0; i < n_out; ++i) {
            bd[i] = static_cast<double>(bt.floats[i]) * beta;
        }
    } else {
        throw std::runtime_error(ctx + ": bias shape must be scalar, [1], [" +
                                 std::to_string(out_f) + "], or [1, " + std::to_string(out_f) + "]");
    }
    return bd;
}

struct ParsedAttr {
    std::string name;
    int64_t type = 0; // 0 = UNDEFINED, 1 = FLOAT, 2 = INT
    float f = 0.0f;
    int64_t i = 0;
    bool has_f = false;
    bool has_i = false;
};

ParsedAttr decode_attr_proto(const std::vector<uint8_t>& buf) {
    ParsedAttr pa;
    size_t pos = 0;
    while (pos < buf.size()) {
        uint64_t tag = pb_read_varint(buf, pos);
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint8_t wire = static_cast<uint8_t>(tag & 0x7);
        if (field == 1 && wire == 2) {
            auto b = pb_read_bytes(buf, pos);
            pa.name.assign(b.begin(), b.end());
        } else if (field == 2 && wire == 5) {
            pa.f = pb_read_fixed32_f32(buf, pos);
            pa.has_f = true;
        } else if (field == 3 && wire == 0) {
            pa.i = static_cast<int64_t>(pb_read_varint(buf, pos));
            pa.has_i = true;
        } else if (field == 20 && wire == 0) {
            pa.type = static_cast<int64_t>(pb_read_varint(buf, pos));
        } else {
            pb_skip_field(buf, pos, wire);
        }
    }
    return pa;
}

struct ParsedValueInfo {
    std::string name;
    int64_t elem_type = 0;
    int rank = -1;
};

ParsedValueInfo decode_value_info(const std::vector<uint8_t>& buf) {
    ParsedValueInfo vi;
    size_t pos = 0;
    while (pos < buf.size()) {
        uint64_t tag = pb_read_varint(buf, pos);
        uint32_t field = static_cast<uint32_t>(tag >> 3);
        uint8_t wire = static_cast<uint8_t>(tag & 0x7);
        if (field == 1 && wire == 2) {
            auto b = pb_read_bytes(buf, pos);
            vi.name.assign(b.begin(), b.end());
        } else if (field == 2 && wire == 2) {
            // TypeProto -> field 1: tensor_type (Tensor)
            auto tpb = pb_read_bytes(buf, pos);
            size_t tpos = 0;
            while (tpos < tpb.size()) {
                uint64_t ttag = pb_read_varint(tpb, tpos);
                uint32_t tf = static_cast<uint32_t>(ttag >> 3);
                uint8_t tw = static_cast<uint8_t>(ttag & 0x7);
                if (tf == 1 && tw == 2) {
                    auto ttp = pb_read_bytes(tpb, tpos);
                    size_t p2 = 0;
                    while (p2 < ttp.size()) {
                        uint64_t tt_tag = pb_read_varint(ttp, p2);
                        uint32_t ttf = static_cast<uint32_t>(tt_tag >> 3);
                        uint8_t ttw = static_cast<uint8_t>(tt_tag & 0x7);
                        if (ttf == 1 && ttw == 0) {
                            vi.elem_type = static_cast<int64_t>(pb_read_varint(ttp, p2));
                        } else if (ttf == 2 && ttw == 2) {
                            auto sp = pb_read_bytes(ttp, p2);
                            size_t sp_pos = 0;
                            int dims = 0;
                            while (sp_pos < sp.size()) {
                                uint64_t stag = pb_read_varint(sp, sp_pos);
                                uint32_t sf = static_cast<uint32_t>(stag >> 3);
                                uint8_t sw = static_cast<uint8_t>(stag & 0x7);
                                if (sf == 1 && sw == 2) {
                                    (void)pb_read_bytes(sp, sp_pos);
                                    ++dims;
                                } else {
                                    pb_skip_field(sp, sp_pos, sw);
                                }
                            }
                            vi.rank = dims;
                        } else {
                            pb_skip_field(ttp, p2, ttw);
                        }
                    }
                } else {
                    pb_skip_field(tpb, tpos, tw);
                }
            }
        } else {
            pb_skip_field(buf, pos, wire);
        }
    }
    return vi;
}

struct ParsedNode {
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::string name;
    std::string op_type;
    std::unordered_map<std::string, ParsedAttr> attrs;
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
        } else if (field == 5 && wire == 2) {
            auto pa = decode_attr_proto(pb_read_bytes(buf, pos));
            pn.attrs[pa.name] = std::move(pa);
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
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        throw std::runtime_error("ONNX path '" + path + "' is a directory");
    }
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
    std::vector<ParsedValueInfo> raw_inputs;
    std::vector<ParsedValueInfo> graph_outputs;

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
        } else if (field == 11 && wire == 2) {
            raw_inputs.push_back(decode_value_info(pb_read_bytes(graph_buf, gpos)));
        } else if (field == 12 && wire == 2) {
            graph_outputs.push_back(decode_value_info(pb_read_bytes(graph_buf, gpos)));
        } else {
            pb_skip_field(graph_buf, gpos, wire);
        }
    }
    if (nodes.empty()) throw std::runtime_error("ONNX import: graph has no nodes");

    // In IR < 4, initializers may also be listed in graph.input; filter them out.
    std::vector<ParsedValueInfo> graph_inputs;
    for (const auto& vi : raw_inputs) {
        if (!vi.name.empty() && initializers.find(vi.name) == initializers.end()) {
            graph_inputs.push_back(vi);
        }
    }
    if (graph_inputs.size() > 1) {
        throw std::runtime_error("ONNX import: only single-input sequential graphs are supported");
    }
    if (graph_outputs.size() > 1) {
        throw std::runtime_error("ONNX import: only single-output sequential graphs are supported");
    }

    std::string cur_tensor;
    int cur_rank = -1;
    if (graph_inputs.size() == 1) {
        if (graph_inputs[0].elem_type != 0 && graph_inputs[0].elem_type != 1) {
            throw std::runtime_error("ONNX import: only FLOAT graph inputs are supported");
        }
        cur_tensor = graph_inputs[0].name;
        cur_rank = graph_inputs[0].rank;
    } else {
        if (nodes[0].inputs.empty() || nodes[0].inputs[0].empty() ||
            initializers.count(nodes[0].inputs[0])) {
            throw std::runtime_error("ONNX import: first node has no non-initializer input tensor");
        }
        cur_tensor = nodes[0].inputs[0];
    }
    if (graph_outputs.size() == 1 &&
        graph_outputs[0].elem_type != 0 && graph_outputs[0].elem_type != 1) {
        throw std::runtime_error("ONNX import: only FLOAT graph outputs are supported");
    }

    auto require_no_attrs = [](const ParsedNode& n) {
        if (!n.attrs.empty()) {
            throw std::runtime_error("ONNX import: unsupported attribute '" +
                                     n.attrs.begin()->first + "' on " + n.op_type);
        }
    };
    auto read_int_attr = [](const ParsedAttr& a, const std::string& ctx) -> int64_t {
        if (!a.has_i && a.type != 2) {
            throw std::runtime_error(ctx + ": attribute '" + a.name + "' must be INT");
        }
        return a.i;
    };
    auto read_float_attr = [](const ParsedAttr& a, const std::string& ctx) -> float {
        if (!a.has_f && a.type != 1) {
            throw std::runtime_error(ctx + ": attribute '" + a.name + "' must be FLOAT");
        }
        if (!std::isfinite(a.f)) {
            throw std::runtime_error(ctx + ": attribute '" + a.name + "' must be finite");
        }
        return a.f;
    };

    std::vector<Layer> layers;
    bool last_was_matmul_no_bias = false;
    int64_t cur_out_features = -1;

    for (const auto& n : nodes) {
        if (n.outputs.size() != 1 || n.outputs[0].empty()) {
            throw std::runtime_error("ONNX import: node '" + n.op_type +
                                     "' must have exactly one non-empty output");
        }
        if (n.op_type == "Gemm" || n.op_type == "MatMul") {
            const bool is_gemm = (n.op_type == "Gemm");
            if (is_gemm) {
                if (n.inputs.size() < 2 || n.inputs.size() > 3) {
                    throw std::runtime_error("ONNX import: Gemm expects 2 or 3 inputs");
                }
            } else {
                if (n.inputs.size() != 2) {
                    throw std::runtime_error("ONNX import: MatMul expects 2 inputs");
                }
            }
            if (n.inputs[0] != cur_tensor) {
                throw std::runtime_error("ONNX import: non-sequential graph at " + n.op_type +
                                         " (expected input '" + cur_tensor + "', got '" + n.inputs[0] + "')");
            }
            auto wit = initializers.find(n.inputs[1]);
            if (wit == initializers.end()) {
                throw std::runtime_error("ONNX import: " + n.op_type + " missing weight initializer '" +
                                         n.inputs[1] + "'");
            }
            const auto& wt = wit->second;
            validate_float_tensor(wt, "ONNX import: " + n.op_type + " weight '" + wt.name + "'");
            if (wt.dims.size() != 2 || wt.dims[0] <= 0 || wt.dims[1] <= 0) {
                throw std::runtime_error("ONNX import: " + n.op_type +
                                         " weight must be a non-empty 2D tensor");
            }

            int64_t trans_b = 0;
            double alpha = 1.0;
            double beta = 1.0;
            if (is_gemm) {
                for (const auto& kv : n.attrs) {
                    const std::string& an = kv.first;
                    const ParsedAttr& av = kv.second;
                    if (an == "transA") {
                        if (read_int_attr(av, "ONNX import: Gemm") != 0) {
                            throw std::runtime_error("ONNX import: Gemm transA != 0 is not supported");
                        }
                    } else if (an == "transB") {
                        trans_b = read_int_attr(av, "ONNX import: Gemm");
                        if (trans_b != 0 && trans_b != 1) {
                            throw std::runtime_error("ONNX import: Gemm transB must be 0 or 1");
                        }
                    } else if (an == "alpha") {
                        alpha = static_cast<double>(read_float_attr(av, "ONNX import: Gemm"));
                    } else if (an == "beta") {
                        beta = static_cast<double>(read_float_attr(av, "ONNX import: Gemm"));
                    } else {
                        throw std::runtime_error("ONNX import: unsupported Gemm attribute '" + an + "'");
                    }
                }
            } else {
                require_no_attrs(n);
            }

            int64_t in_f = trans_b ? wt.dims[1] : wt.dims[0];
            int64_t out_f = trans_b ? wt.dims[0] : wt.dims[1];
            if (cur_out_features > 0 && in_f != cur_out_features) {
                throw std::runtime_error("ONNX import: " + n.op_type +
                                         " input features (" + std::to_string(in_f) +
                                         ") do not match previous layer output (" +
                                         std::to_string(cur_out_features) + ")");
            }

            size_t u_in = static_cast<size_t>(in_f);
            size_t u_out = static_cast<size_t>(out_f);
            std::vector<double> wd(u_in * u_out, 0.0);
            if (trans_b) {
                for (size_t r = 0; r < u_in; ++r) {
                    for (size_t c = 0; c < u_out; ++c) {
                        wd[r * u_out + c] = static_cast<double>(wt.floats[c * u_in + r]) * alpha;
                    }
                }
            } else {
                for (size_t i = 0; i < wt.floats.size(); ++i) {
                    wd[i] = static_cast<double>(wt.floats[i]) * alpha;
                }
            }

            Layer l = Layer::make_linear(in_f, out_f);
            l.weight = Tensor::from_flat({in_f, out_f}, wd, DType::F32, true);
            if (is_gemm && n.inputs.size() == 3 && !n.inputs[2].empty()) {
                auto bit = initializers.find(n.inputs[2]);
                if (bit == initializers.end()) {
                    throw std::runtime_error("ONNX import: Gemm missing bias initializer '" +
                                             n.inputs[2] + "'");
                }
                auto bd = load_linear_bias(bit->second, out_f, beta,
                                           "ONNX import: Gemm bias '" + bit->second.name + "'");
                l.bias = Tensor::from_flat({1, out_f}, bd, DType::F32, true);
            } else {
                l.bias = Tensor::zeros({1, out_f}, DType::F32, true);
            }
            layers.push_back(std::move(l));
            cur_tensor = n.outputs[0];
            cur_rank = 2;
            cur_out_features = out_f;
            last_was_matmul_no_bias = !is_gemm;
        } else if (n.op_type == "Add") {
            require_no_attrs(n);
            if (!last_was_matmul_no_bias || layers.empty() || n.inputs.size() != 2) {
                throw std::runtime_error(
                    "ONNX import: Add is only supported immediately after MatMul with a bias initializer");
            }
            std::string bias_name;
            if (n.inputs[0] == cur_tensor && initializers.count(n.inputs[1])) {
                bias_name = n.inputs[1];
            } else if (n.inputs[1] == cur_tensor && initializers.count(n.inputs[0])) {
                bias_name = n.inputs[0];
            } else {
                throw std::runtime_error(
                    "ONNX import: Add must combine the preceding MatMul output with a bias initializer");
            }
            const auto& bt = initializers[bias_name];
            int64_t out_f = layers.back().out_features;
            auto bd = load_linear_bias(bt, out_f, 1.0,
                                       "ONNX import: Add bias '" + bt.name + "'");
            layers.back().bias = Tensor::from_flat({1, out_f}, bd, DType::F32, true);
            cur_tensor = n.outputs[0];
            last_was_matmul_no_bias = false;
        } else if (n.op_type == "Relu" || n.op_type == "Sigmoid" ||
                   n.op_type == "Tanh" || n.op_type == "Softmax") {
            if (n.inputs.size() != 1 || n.inputs[0] != cur_tensor) {
                throw std::runtime_error("ONNX import: non-sequential graph at " + n.op_type +
                                         " (expected single input '" + cur_tensor + "')");
            }
            if (n.op_type == "Softmax") {
                for (const auto& kv : n.attrs) {
                    if (kv.first == "axis") {
                        int64_t axis = read_int_attr(kv.second, "ONNX import: Softmax");
                        bool is_last = (axis == -1) ||
                                       (cur_rank == 2 && axis == 1) ||
                                       (cur_rank == 1 && axis == 0);
                        if (!is_last) {
                            throw std::runtime_error(
                                "ONNX import: Softmax only supports the last axis (axis=-1)");
                        }
                    } else {
                        throw std::runtime_error("ONNX import: unsupported Softmax attribute '" +
                                                 kv.first + "'");
                    }
                }
                layers.push_back(Layer::make_activation(LayerKind::Softmax));
            } else {
                require_no_attrs(n);
                LayerKind lk = LayerKind::ReLU;
                if (n.op_type == "Sigmoid") lk = LayerKind::Sigmoid;
                else if (n.op_type == "Tanh") lk = LayerKind::Tanh;
                layers.push_back(Layer::make_activation(lk));
            }
            cur_tensor = n.outputs[0];
            last_was_matmul_no_bias = false;
        } else {
            throw std::runtime_error("ONNX import: unsupported operator '" + n.op_type + "'");
        }
    }

    if (graph_outputs.size() == 1 && graph_outputs[0].name != cur_tensor) {
        throw std::runtime_error("ONNX import: graph output '" + graph_outputs[0].name +
                                 "' does not match final node output '" + cur_tensor + "'");
    }
    return ModelValue::create(model_name, std::move(layers));
}

} // namespace rex

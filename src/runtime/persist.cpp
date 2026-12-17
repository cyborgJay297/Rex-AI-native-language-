#include "runtime/persist.hpp"
#include "runtime/int_math.hpp"
#include "version.hpp"

#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace rex {

namespace {

uint64_t fnv1a_64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

void append_u8(std::vector<uint8_t>& buf, uint8_t v) { buf.push_back(v); }

void append_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}

void append_u64_le(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}

void append_i64_le(std::vector<uint8_t>& buf, int64_t v) {
    append_u64_le(buf, static_cast<uint64_t>(v));
}

void append_f64_le(std::vector<uint8_t>& buf, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    append_u64_le(buf, bits);
}

void append_str(std::vector<uint8_t>& buf, const std::string& s) {
    append_u32_le(buf, static_cast<uint32_t>(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
}

void append_tensor(std::vector<uint8_t>& buf, const TensorPtr& t) {
    if (!t) {
        append_u8(buf, 0);
        return;
    }
    append_u8(buf, 1);
    append_u32_le(buf, static_cast<uint32_t>(t->shape.size()));
    for (int64_t d : t->shape) append_i64_le(buf, d);
    for (size_t i = 0; i < t->numel(); ++i) append_f64_le(buf, t->get_flat(i));
}

uint8_t read_u8(const std::vector<uint8_t>& buf, size_t& pos) {
    if (pos + 1 > buf.size()) throw std::runtime_error("Unexpected EOF in model file");
    return buf[pos++];
}

uint32_t read_u32_le(const std::vector<uint8_t>& buf, size_t& pos) {
    if (pos + 4 > buf.size()) throw std::runtime_error("Unexpected EOF in model file");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(buf[pos++]) << (i * 8);
    return v;
}

uint64_t read_u64_le(const std::vector<uint8_t>& buf, size_t& pos) {
    if (pos + 8 > buf.size()) throw std::runtime_error("Unexpected EOF in model file");
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(buf[pos++]) << (i * 8);
    return v;
}

int64_t read_i64_le(const std::vector<uint8_t>& buf, size_t& pos) {
    return static_cast<int64_t>(read_u64_le(buf, pos));
}

double read_f64_le(const std::vector<uint8_t>& buf, size_t& pos) {
    uint64_t bits = read_u64_le(buf, pos);
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

std::string read_str(const std::vector<uint8_t>& buf, size_t& pos) {
    uint32_t len = read_u32_le(buf, pos);
    if (len > 10000000U || pos + len > buf.size()) {
        throw std::runtime_error("Corrupt string length in model file");
    }
    std::string s(reinterpret_cast<const char*>(buf.data() + pos), len);
    pos += len;
    return s;
}

TensorPtr read_tensor(const std::vector<uint8_t>& buf, size_t& pos, bool req_grad) {
    uint8_t present = read_u8(buf, pos);
    if (!present) return nullptr;
    uint32_t nd = read_u32_le(buf, pos);
    if (nd > 16) throw std::runtime_error("Corrupt tensor rank in model file");
    std::vector<int64_t> shape(nd);
    for (uint32_t i = 0; i < nd; ++i) {
        shape[i] = read_i64_le(buf, pos);
        if (shape[i] < 0) throw std::runtime_error("Corrupt negative tensor dimension in model file");
    }
    size_t n = safe_shape_numel(shape);
    if (pos + n * 8 > buf.size()) throw std::runtime_error("Truncated tensor payload in model file");
    std::vector<double> vals(n);
    for (size_t i = 0; i < n; ++i) vals[i] = read_f64_le(buf, pos);
    return Tensor::from_flat(shape, vals, DType::F64, req_grad);
}

std::string json_escape(const std::string& s) {
    std::ostringstream o;
    for (char c : s) {
        if (c == '"') o << "\\\"";
        else if (c == '\\') o << "\\\\";
        else o << c;
    }
    return o.str();
}

} // namespace

void save_model_binary(const ModelPtr& model, const std::string& path) {
    if (!model) throw std::runtime_error("Cannot save null model");
    std::vector<uint8_t> buf;
    buf.push_back('R'); buf.push_back('E'); buf.push_back('X'); buf.push_back('M');
    append_u32_le(buf, 2); // REXM format version 2 (portable little-endian)
    append_str(buf, model->name);
    append_u32_le(buf, static_cast<uint32_t>(model->layers.size()));

    for (const auto& l : model->layers) {
        append_u8(buf, static_cast<uint8_t>(l.kind));
        append_i64_le(buf, l.in_features);
        append_i64_le(buf, l.out_features);
        append_i64_le(buf, l.kernel_size);
        append_i64_le(buf, l.stride);
        append_i64_le(buf, l.padding);
        append_f64_le(buf, l.param_scalar);
        append_tensor(buf, l.weight);
        append_tensor(buf, l.bias);
        append_tensor(buf, l.running_mean);
        append_tensor(buf, l.running_var);
    }

    uint64_t checksum = fnv1a_64(buf.data(), buf.size());
    append_u64_le(buf, checksum);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Failed to open model file for writing: " + path);
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!out) throw std::runtime_error("Failed to write model file: " + path);
}

ModelPtr load_model_binary(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Failed to open model file: " + path);
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (buf.size() < 16) {
        throw std::runtime_error("Invalid or truncated REX model file: " + path);
    }
    if (buf[0] != 'R' || buf[1] != 'E' || buf[2] != 'X' || buf[3] != 'M') {
        throw std::runtime_error("Invalid model file magic header (expected REXM): " + path);
    }

    size_t payload_len = buf.size() - 8;
    size_t csum_pos = payload_len;
    uint64_t stored_checksum = read_u64_le(buf, csum_pos);
    uint64_t computed_checksum = fnv1a_64(buf.data(), payload_len);
    if (stored_checksum != computed_checksum) {
        throw std::runtime_error("Model file checksum mismatch (corrupted file): " + path);
    }

    size_t pos = 4;
    uint32_t version = read_u32_le(buf, pos);
    if (version != 1 && version != 2) {
        throw std::runtime_error("Unsupported REX model format version: " + std::to_string(version));
    }

    std::string name = read_str(buf, pos);
    uint32_t n_layers = read_u32_le(buf, pos);
    if (n_layers > 10000U) throw std::runtime_error("Corrupt layer count in model file");

    std::vector<Layer> layers;
    layers.reserve(n_layers);

    if (version == 1) {
        // Backward-compatible REXM v1 loader
        for (uint32_t i = 0; i < n_layers; ++i) {
            uint8_t k = read_u8(buf, pos);
            int64_t in_f = read_i64_le(buf, pos);
            int64_t out_f = read_i64_le(buf, pos);
            if (k == static_cast<uint8_t>(LayerKind::Linear)) {
                if (in_f <= 0 || out_f <= 0 || in_f > 1000000 || out_f > 1000000) {
                    throw std::runtime_error("Corrupt Linear layer dimensions in v1 model file");
                }
                Layer l = Layer::make_linear(in_f, out_f);
                size_t wn = static_cast<size_t>(in_f * out_f);
                size_t bn = static_cast<size_t>(out_f);
                for (size_t j = 0; j < wn; ++j) l.weight->set_flat(j, read_f64_le(buf, pos));
                for (size_t j = 0; j < bn; ++j) l.bias->set_flat(j, read_f64_le(buf, pos));
                layers.push_back(std::move(l));
            } else if (k >= 2 && k <= 5) {
                layers.push_back(Layer::make_activation(static_cast<LayerKind>(k)));
            } else {
                throw std::runtime_error("Unknown layer kind in v1 model file");
            }
        }
    } else {
        // REXM v2 loader
        for (uint32_t i = 0; i < n_layers; ++i) {
            uint8_t k = read_u8(buf, pos);
            if (k < 1 || k > 14) throw std::runtime_error("Unknown layer kind in v2 model file");
            Layer l;
            l.kind = static_cast<LayerKind>(k);
            l.in_features = read_i64_le(buf, pos);
            l.out_features = read_i64_le(buf, pos);
            l.kernel_size = read_i64_le(buf, pos);
            l.stride = read_i64_le(buf, pos);
            l.padding = read_i64_le(buf, pos);
            l.param_scalar = read_f64_le(buf, pos);
            l.weight = read_tensor(buf, pos, true);
            l.bias = read_tensor(buf, pos, true);
            l.running_mean = read_tensor(buf, pos, false);
            l.running_var = read_tensor(buf, pos, false);
            layers.push_back(std::move(l));
        }
    }

    if (pos != payload_len) {
        throw std::runtime_error("Model file payload size mismatch (trailing/missing bytes): " + path);
    }
    return ModelValue::create(std::move(name), std::move(layers));
}

void save_checkpoint(const ModelPtr& model, const OptimizerPtr& opt, int64_t epoch, const std::string& path) {
    save_model_binary(model, path);
    std::string meta_path = path + ".ckpt";
    std::ofstream out(meta_path, std::ios::trunc);
    if (!out) throw std::runtime_error("Failed to open checkpoint metadata file: " + meta_path);
    out << "epoch=" << epoch << "\n";
    if (opt) {
        out << "lr=" << std::setprecision(17) << opt->lr << "\n";
        out << "step=" << opt->t << "\n";
    }
}

int64_t load_checkpoint(const ModelPtr& model, const OptimizerPtr& opt, const std::string& path) {
    ModelPtr loaded = load_model_binary(path);
    if (model) {
        model->layers = std::move(loaded->layers);
    }
    std::string meta_path = path + ".ckpt";
    std::ifstream in(meta_path);
    int64_t epoch = 0;
    if (in) {
        std::string line;
        while (std::getline(in, line)) {
            auto eq = line.find('=');
            if (eq == std::string::npos) continue;
            std::string k = line.substr(0, eq);
            std::string v = line.substr(eq + 1);
            if (k == "epoch") {
                int64_t parsed = 0;
                if (parse_decimal_i64(v, parsed) != ParseNumStatus::Ok) {
                    throw std::runtime_error("Invalid checkpoint epoch value: '" + v + "'");
                }
                epoch = parsed;
            } else if (k == "lr" && opt) {
                double parsed = 0.0;
                if (parse_decimal_f64(v, parsed) != ParseNumStatus::Ok) {
                    throw std::runtime_error("Invalid checkpoint lr value: '" + v + "'");
                }
                opt->lr = parsed;
            } else if (k == "step" && opt) {
                int64_t parsed = 0;
                if (parse_decimal_i64(v, parsed) != ParseNumStatus::Ok) {
                    throw std::runtime_error("Invalid checkpoint step value: '" + v + "'");
                }
                opt->t = parsed;
            }
        }
    }
    return epoch;
}

void export_model_onnx_json(const ModelPtr& model, const std::string& path) {
    if (!model) throw std::runtime_error("Cannot export null model");
    std::ofstream out(path, std::ios::trunc);
    if (!out) throw std::runtime_error("Failed to open ONNX-JSON export path: " + path);

    out << "{\n";
    out << "  \"ir_version\": 8,\n";
    out << "  \"producer_name\": \"REX\",\n";
    out << "  \"producer_version\": \"2.0.0\",\n";
    out << "  \"opset_import\": [{\"domain\": \"\", \"version\": 13}],\n";
    out << "  \"graph\": {\n";
    out << "    \"name\": \"" << json_escape(model->name.empty() ? "rex_model" : model->name) << "\",\n";
    out << "    \"nodes\": [\n";

    std::string prev = "input";
    for (size_t i = 0; i < model->layers.size(); ++i) {
        const auto& l = model->layers[i];
        std::string out_name = "h_" + std::to_string(i);
        std::string op_type = "Identity";
        if (l.kind == LayerKind::Linear) op_type = "Gemm";
        else if (l.kind == LayerKind::ReLU) op_type = "Relu";
        else if (l.kind == LayerKind::Sigmoid) op_type = "Sigmoid";
        else if (l.kind == LayerKind::Tanh) op_type = "Tanh";
        else if (l.kind == LayerKind::Softmax) op_type = "Softmax";
        else if (l.kind == LayerKind::Conv2D) op_type = "Conv";
        else if (l.kind == LayerKind::MaxPool2D) op_type = "MaxPool";
        else if (l.kind == LayerKind::AvgPool2D) op_type = "AveragePool";
        else if (l.kind == LayerKind::BatchNorm) op_type = "BatchNormalization";
        else if (l.kind == LayerKind::Dropout) op_type = "Dropout";
        else if (l.kind == LayerKind::Embedding) op_type = "Gather";

        out << "      {\"op_type\": \"" << op_type << "\", \"inputs\": [\"" << prev << "\"";
        if (l.weight) out << ", \"w_" << i << "\"";
        if (l.bias) out << ", \"b_" << i << "\"";
        out << "], \"outputs\": [\"" << out_name << "\"]}";
        if (i + 1 < model->layers.size()) out << ",";
        out << "\n";
        prev = out_name;
    }

    out << "    ],\n";
    out << "    \"initializers\": [\n";
    bool first_init = true;
    auto write_init = [&](const std::string& name, const TensorPtr& t) {
        if (!t) return;
        if (!first_init) out << ",\n";
        first_init = false;
        out << "      {\"name\": \"" << name << "\", \"dims\": [";
        for (size_t d = 0; d < t->shape.size(); ++d) {
            if (d > 0) out << ", ";
            out << t->shape[d];
        }
        out << "], \"dtype\": \"" << dtype_name(t->dtype) << "\", \"numel\": " << t->numel() << "}";
    };
    for (size_t i = 0; i < model->layers.size(); ++i) {
        write_init("w_" + std::to_string(i), model->layers[i].weight);
        write_init("b_" + std::to_string(i), model->layers[i].bias);
    }
    out << "\n    ]\n";
    out << "  }\n";
    out << "}\n";
}

} // namespace rex

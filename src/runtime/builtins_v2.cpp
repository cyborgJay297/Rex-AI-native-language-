#include "runtime/builtins.hpp"
#include "runtime/dataset.hpp"
#include "runtime/gpu.hpp"
#include "runtime/interpreter.hpp"
#include "runtime/json.hpp"
#include "runtime/net.hpp"
#include "runtime/nn.hpp"
#include "runtime/persist.hpp"
#include "runtime/tensor.hpp"

#include <cstdlib>
#include <iostream>
#include <map>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace rex {

namespace {

std::vector<int64_t> to_i64_vec(const Value& v, const std::string& ctx) {
    if (!v.is_array()) throw RuntimeError(ctx + ": expected array of integers");
    std::vector<int64_t> out;
    for (const auto& el : *std::get<ArrayPtr>(v.data)) {
        if (!el.is_int()) throw RuntimeError(ctx + ": expected integer element");
        out.push_back(std::get<int64_t>(el.data));
    }
    return out;
}

double to_double(const Value& v, const std::string& ctx) {
    if (v.is_float()) return std::get<double>(v.data);
    if (v.is_int()) return static_cast<double>(std::get<int64_t>(v.data));
    throw RuntimeError(ctx + ": expected number");
}

int64_t to_int(const Value& v, const std::string& ctx) {
    if (v.is_int()) return std::get<int64_t>(v.data);
    throw RuntimeError(ctx + ": expected integer");
}

Value json_to_value(const JsonValue& j) {
    if (j.is_null()) return Value{};
    if (j.is_bool()) return Value(std::get<bool>(j.data));
    if (j.is_int()) return Value(std::get<int64_t>(j.data));
    if (j.is_double()) return Value(std::get<double>(j.data));
    if (j.is_string()) return Value(std::get<std::string>(j.data));
    if (j.is_array()) {
        auto arr = std::make_shared<std::vector<Value>>();
        for (const auto& el : std::get<JsonArray>(j.data)) arr->push_back(json_to_value(el));
        return Value(arr);
    }
    auto mp = std::make_shared<std::map<std::string, Value>>();
    for (const auto& [k, v] : std::get<JsonObject>(j.data)) {
        (*mp)[k] = json_to_value(v);
    }
    return Value(mp);
}

class JsonVisitGuard {
public:
    JsonVisitGuard(std::unordered_set<const void*>& active, const void* value)
        : active_(active), value_(value) {
        if (!active_.insert(value_).second) {
            throw RuntimeError("json_stringify cannot serialize cyclic values");
        }
    }
    ~JsonVisitGuard() { active_.erase(value_); }

private:
    std::unordered_set<const void*>& active_;
    const void* value_;
};

JsonValue value_to_json_impl(const Value& v, std::unordered_set<const void*>& active, size_t depth) {
    if (depth >= 256) throw RuntimeError("json_stringify maximum nesting depth exceeded");
    if (v.is_null()) return JsonValue(nullptr);
    if (v.is_bool()) return JsonValue(std::get<bool>(v.data));
    if (v.is_int()) return JsonValue(std::get<int64_t>(v.data));
    if (v.is_float()) return JsonValue(std::get<double>(v.data));
    if (v.is_string()) return JsonValue(std::get<std::string>(v.data));
    if (v.is_array()) {
        const auto& values = std::get<ArrayPtr>(v.data);
        if (!values) throw RuntimeError("json_stringify cannot serialize a null array");
        JsonVisitGuard guard(active, values.get());
        JsonArray arr;
        for (const auto& el : *values) arr.push_back(value_to_json_impl(el, active, depth + 1));
        return JsonValue(std::move(arr));
    }
    if (v.is_map()) {
        const auto& values = std::get<MapPtr>(v.data);
        if (!values) throw RuntimeError("json_stringify cannot serialize a null map");
        JsonVisitGuard guard(active, values.get());
        if (values->size() == 2) {
            auto kind_it = values->find("_kind");
            auto val_it = values->find("value");
            if (kind_it != values->end() && val_it != values->end() && kind_it->second.is_string()) {
                const auto& kind = std::get<std::string>(kind_it->second.data);
                if (kind == "None") return JsonValue(nullptr);
                if (kind == "Some") return value_to_json_impl(val_it->second, active, depth + 1);
                if (kind == "Ok") {
                    JsonObject obj;
                    obj["ok"] = value_to_json_impl(val_it->second, active, depth + 1);
                    return JsonValue(std::move(obj));
                }
                if (kind == "Err") {
                    JsonObject obj;
                    obj["err"] = value_to_json_impl(val_it->second, active, depth + 1);
                    return JsonValue(std::move(obj));
                }
            }
        }
        JsonObject obj;
        for (const auto& [k, val] : *values) {
            obj[k] = value_to_json_impl(val, active, depth + 1);
        }
        return JsonValue(std::move(obj));
    }
    if (v.is_struct()) {
        const auto& value = std::get<StructPtr>(v.data);
        if (!value) throw RuntimeError("json_stringify cannot serialize a null struct");
        JsonVisitGuard guard(active, value.get());
        JsonObject obj;
        for (const auto& [k, val] : value->fields) {
            obj[k] = value_to_json_impl(val, active, depth + 1);
        }
        return JsonValue(std::move(obj));
    }
    return JsonValue(v.to_string());
}

JsonValue value_to_json(const Value& value) {
    std::unordered_set<const void*> active;
    return value_to_json_impl(value, active, 0);
}

std::map<std::string, std::string> map_to_headers(const Value& v) {
    std::map<std::string, std::string> out;
    if (v.is_null()) return out;
    if (!v.is_map()) throw RuntimeError("Expected map of headers");
    for (const auto& [k, val] : *std::get<MapPtr>(v.data)) {
        out[k] = val.to_string();
    }
    return out;
}

Value http_response_to_map(const HttpResponse& resp) {
    auto mp = std::make_shared<std::map<std::string, Value>>();
    (*mp)["status"] = Value(static_cast<int64_t>(resp.status));
    (*mp)["body"] = Value(resp.body);
    (*mp)["final_url"] = Value(resp.final_url);
    auto hdrs = std::make_shared<std::map<std::string, Value>>();
    for (const auto& [k, v] : resp.headers) (*hdrs)[k] = Value(v);
    (*mp)["headers"] = Value(hdrs);
    return Value(mp);
}

std::string body_from_value(const Value& v, std::map<std::string, std::string>& headers) {
    if (v.is_null()) return "";
    if (v.is_string()) return std::get<std::string>(v.data);
    if (v.is_map() || v.is_array()) {
        if (headers.find("Content-Type") == headers.end() && headers.find("content-type") == headers.end()) {
            headers["Content-Type"] = "application/json";
        }
        return value_to_json(v).stringify();
    }
    return v.to_string();
}

} // namespace

void register_v2_builtins(const std::shared_ptr<Environment>& env) {
    auto def = [&](const std::string& name, std::function<Value(const std::vector<Value>&)> fn) {
        FunctionValue fv;
        fv.name = name;
        fv.native_fn = std::move(fn);
        env->define(name, Value(std::move(fv)), false);
    };

    // --- Memory & Tensor v2 ---
    def("tensor_memory_bytes", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("tensor_memory_bytes(t) expects 1 tensor");
        const auto& t = std::get<TensorPtr>(args[0].data);
        return Value(static_cast<int64_t>(t->storage_bytes() + t->grad_bytes()));
    });

    def("runtime_memory_stats", [](const std::vector<Value>&) -> Value {
        auto mp = std::make_shared<std::map<std::string, Value>>();
        (*mp)["live_tensor_bytes"] = Value(static_cast<int64_t>(rex_live_tensor_bytes()));
        (*mp)["peak_tensor_bytes"] = Value(static_cast<int64_t>(rex_peak_tensor_bytes()));
        auto gstats = GpuRuntime::instance().memory_stats();
        (*mp)["gpu_allocated_bytes"] = Value(static_cast<int64_t>(gstats.allocated_bytes));
        (*mp)["gpu_peak_bytes"] = Value(static_cast<int64_t>(gstats.peak_bytes));
        return Value(mp);
    });

    def("tensor_kaiming", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 3) throw RuntimeError("tensor_kaiming(shape, dtype?, req_grad?)");
        auto sh = to_i64_vec(args[0], "tensor_kaiming");
        DType dt = (args.size() >= 2 && args[1].is_string()) ? parse_dtype(std::get<std::string>(args[1].data)) : DType::F64;
        bool rg = (args.size() >= 3 && args[2].is_bool()) ? std::get<bool>(args[2].data) : false;
        return Value(Tensor::kaiming_uniform(sh, dt, rg));
    });

    def("tensor_xavier", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 3) throw RuntimeError("tensor_xavier(shape, dtype?, req_grad?)");
        auto sh = to_i64_vec(args[0], "tensor_xavier");
        DType dt = (args.size() >= 2 && args[1].is_string()) ? parse_dtype(std::get<std::string>(args[1].data)) : DType::F64;
        bool rg = (args.size() >= 3 && args[2].is_bool()) ? std::get<bool>(args[2].data) : false;
        return Value(Tensor::xavier_uniform(sh, dt, rg));
    });

    def("tensor_gelu", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("tensor_gelu(t) expects 1 tensor");
        return Value(tensor_gelu(std::get<TensorPtr>(args[0].data)));
    });

    def("tensor_silu", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("tensor_silu(t) expects 1 tensor");
        return Value(tensor_silu(std::get<TensorPtr>(args[0].data)));
    });

    def("tensor_leaky_relu", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 2 || !args[0].is_tensor()) throw RuntimeError("tensor_leaky_relu(t, alpha?)");
        double alpha = (args.size() == 2) ? to_double(args[1], "tensor_leaky_relu") : 0.01;
        return Value(tensor_leaky_relu(std::get<TensorPtr>(args[0].data), alpha));
    });

    def("conv2d", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 5 || !args[0].is_tensor() || !args[1].is_tensor()) {
            throw RuntimeError("conv2d(input, weight, bias?, stride?, padding?)");
        }
        TensorPtr bias = (args.size() >= 3 && args[2].is_tensor()) ? std::get<TensorPtr>(args[2].data) : nullptr;
        int64_t stride = (args.size() >= 4) ? to_int(args[3], "conv2d") : 1;
        int64_t pad = (args.size() >= 5) ? to_int(args[4], "conv2d") : 0;
        return Value(tensor_conv2d(std::get<TensorPtr>(args[0].data), std::get<TensorPtr>(args[1].data), bias, stride, pad));
    });

    def("max_pool2d", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 3 || !args[0].is_tensor()) {
            throw RuntimeError("max_pool2d(input, kernel_size, stride?)");
        }
        int64_t k = to_int(args[1], "max_pool2d");
        int64_t s = (args.size() == 3) ? to_int(args[2], "max_pool2d") : -1;
        return Value(tensor_max_pool2d(std::get<TensorPtr>(args[0].data), k, s));
    });

    def("avg_pool2d", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 3 || !args[0].is_tensor()) {
            throw RuntimeError("avg_pool2d(input, kernel_size, stride?)");
        }
        int64_t k = to_int(args[1], "avg_pool2d");
        int64_t s = (args.size() == 3) ? to_int(args[2], "avg_pool2d") : -1;
        return Value(tensor_avg_pool2d(std::get<TensorPtr>(args[0].data), k, s));
    });

    def("batch_norm", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 5 || args.size() > 6 || !args[0].is_tensor()) {
            throw RuntimeError("batch_norm(x, gamma, beta, running_mean, running_var, training?)");
        }
        auto optional_tensor = [](const Value& value, const char* name) -> TensorPtr {
            if (value.is_null()) return nullptr;
            if (!value.is_tensor()) {
                throw RuntimeError(std::string("batch_norm ") + name + " must be a tensor or null");
            }
            return std::get<TensorPtr>(value.data);
        };
        if (args.size() == 6 && !args[5].is_bool()) {
            throw RuntimeError("batch_norm training flag must be bool");
        }
        bool tr = args.size() == 6 ? std::get<bool>(args[5].data) : true;
        return Value(tensor_batch_norm(
            std::get<TensorPtr>(args[0].data),
            optional_tensor(args[1], "gamma"),
            optional_tensor(args[2], "beta"),
            optional_tensor(args[3], "running_mean"),
            optional_tensor(args[4], "running_var"),
            tr
        ));
    });

    def("dropout", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 3 || !args[0].is_tensor()) {
            throw RuntimeError("dropout(x, p?, training?)");
        }
        double p = (args.size() >= 2) ? to_double(args[1], "dropout") : 0.5;
        bool tr = (args.size() >= 3 && args[2].is_bool()) ? std::get<bool>(args[2].data) : true;
        return Value(tensor_dropout(std::get<TensorPtr>(args[0].data), p, tr));
    });

    def("embedding", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_tensor() || !args[1].is_tensor()) {
            throw RuntimeError("embedding(weight, indices)");
        }
        return Value(tensor_embedding(std::get<TensorPtr>(args[0].data), std::get<TensorPtr>(args[1].data)));
    });

    def("attention", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 3 || !args[0].is_tensor() || !args[1].is_tensor() || !args[2].is_tensor()) {
            throw RuntimeError("attention(q, k, v)");
        }
        return Value(tensor_attention(
            std::get<TensorPtr>(args[0].data),
            std::get<TensorPtr>(args[1].data),
            std::get<TensorPtr>(args[2].data)
        ));
    });

    def("bce_loss", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_tensor() || !args[1].is_tensor()) {
            throw RuntimeError("bce_loss(pred, target)");
        }
        return Value(tensor_bce_loss(std::get<TensorPtr>(args[0].data), std::get<TensorPtr>(args[1].data)));
    });

    def("huber_loss", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 3 || !args[0].is_tensor() || !args[1].is_tensor()) {
            throw RuntimeError("huber_loss(pred, target, delta?)");
        }
        double delta = (args.size() == 3) ? to_double(args[2], "huber_loss") : 1.0;
        return Value(tensor_huber_loss(std::get<TensorPtr>(args[0].data), std::get<TensorPtr>(args[1].data), delta));
    });

    def("clip_grad_norm", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_array()) throw RuntimeError("clip_grad_norm(params, max_norm)");
        std::vector<TensorPtr> ps;
        for (const auto& el : *std::get<ArrayPtr>(args[0].data)) {
            if (el.is_tensor()) ps.push_back(std::get<TensorPtr>(el.data));
        }
        return Value(tensor_clip_grad_norm(ps, to_double(args[1], "clip_grad_norm")));
    });

    // --- GPU Discovery & Explicit Placement ---
    def("gpu_devices", [](const std::vector<Value>&) -> Value {
        auto arr = std::make_shared<std::vector<Value>>();
        for (const auto& d : GpuRuntime::instance().discover_devices()) {
            auto mp = std::make_shared<std::map<std::string, Value>>();
            (*mp)["backend"] = Value(backend_name(d.backend));
            (*mp)["device_id"] = Value(static_cast<int64_t>(d.device_id));
            (*mp)["name"] = Value(d.name);
            (*mp)["available"] = Value(d.available);
            (*mp)["status"] = Value(d.driver_or_status);
            (*mp)["total_memory_bytes"] = Value(static_cast<int64_t>(d.total_memory_bytes));
            arr->push_back(Value(mp));
        }
        return Value(arr);
    });

    def("gpu_is_available", [](const std::vector<Value>& args) -> Value {
        if (args.empty()) {
            return Value(GpuRuntime::instance().is_backend_available(BackendKind::CUDA) ||
                         GpuRuntime::instance().is_backend_available(BackendKind::Vulkan));
        }
        if (!args[0].is_string()) throw RuntimeError("gpu_is_available(backend?) expects string");
        return Value(GpuRuntime::instance().is_backend_available(parse_backend(std::get<std::string>(args[0].data))));
    });

    def("gpu_memory_info", [](const std::vector<Value>&) -> Value {
        auto st = GpuRuntime::instance().memory_stats();
        auto mp = std::make_shared<std::map<std::string, Value>>();
        (*mp)["allocated_bytes"] = Value(static_cast<int64_t>(st.allocated_bytes));
        (*mp)["peak_bytes"] = Value(static_cast<int64_t>(st.peak_bytes));
        (*mp)["active_allocations"] = Value(static_cast<int64_t>(st.active_allocations));
        return Value(mp);
    });

    def("tensor_to_device", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 3 || !args[0].is_tensor() || !args[1].is_string()) {
            throw RuntimeError("tensor_to_device(t, backend, device_id?)");
        }
        DeviceSpec spec;
        spec.backend = parse_backend(std::get<std::string>(args[1].data));
        spec.device_id = (args.size() == 3) ? static_cast<int>(to_int(args[2], "tensor_to_device")) : 0;
        return Value(std::get<TensorPtr>(args[0].data)->to_device(spec));
    });

    def("tensor_device", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("tensor_device(t) expects 1 tensor");
        return Value(std::get<TensorPtr>(args[0].data)->device.to_string());
    });

    // --- NN Layers, Optimizers, Schedulers & Checkpoints ---
    def("layer_gelu", [](const std::vector<Value>&) -> Value {
        return Value(std::make_shared<Layer>(Layer::make_activation(LayerKind::GELU)));
    });
    def("layer_silu", [](const std::vector<Value>&) -> Value {
        return Value(std::make_shared<Layer>(Layer::make_activation(LayerKind::SiLU)));
    });
    def("layer_leaky_relu", [](const std::vector<Value>& args) -> Value {
        double a = args.empty() ? 0.01 : to_double(args[0], "layer_leaky_relu");
        return Value(std::make_shared<Layer>(Layer::make_activation(LayerKind::LeakyReLU, a)));
    });
    def("layer_conv2d", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 3 || args.size() > 5) throw RuntimeError("layer_conv2d(in_c, out_c, k, stride?, pad?)");
        return Value(std::make_shared<Layer>(Layer::make_conv2d(
            to_int(args[0], "layer_conv2d"), to_int(args[1], "layer_conv2d"), to_int(args[2], "layer_conv2d"),
            args.size() >= 4 ? to_int(args[3], "layer_conv2d") : 1,
            args.size() >= 5 ? to_int(args[4], "layer_conv2d") : 0)));
    });
    def("layer_max_pool2d", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 2) throw RuntimeError("layer_max_pool2d(k, stride?)");
        return Value(std::make_shared<Layer>(Layer::make_pool2d(
            LayerKind::MaxPool2D, to_int(args[0], "layer_max_pool2d"),
            args.size() == 2 ? to_int(args[1], "layer_max_pool2d") : -1)));
    });
    def("layer_avg_pool2d", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 2) throw RuntimeError("layer_avg_pool2d(k, stride?)");
        return Value(std::make_shared<Layer>(Layer::make_pool2d(
            LayerKind::AvgPool2D, to_int(args[0], "layer_avg_pool2d"),
            args.size() == 2 ? to_int(args[1], "layer_avg_pool2d") : -1)));
    });
    def("layer_batch_norm", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 2) throw RuntimeError("layer_batch_norm(num_features, momentum?)");
        return Value(std::make_shared<Layer>(Layer::make_batch_norm(
            to_int(args[0], "layer_batch_norm"),
            args.size() == 2 ? to_double(args[1], "layer_batch_norm") : 0.1)));
    });
    def("layer_dropout", [](const std::vector<Value>& args) -> Value {
        double p = args.empty() ? 0.5 : to_double(args[0], "layer_dropout");
        return Value(std::make_shared<Layer>(Layer::make_dropout(p)));
    });
    def("layer_embedding", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2) throw RuntimeError("layer_embedding(vocab_size, embed_dim)");
        return Value(std::make_shared<Layer>(Layer::make_embedding(
            to_int(args[0], "layer_embedding"), to_int(args[1], "layer_embedding"))));
    });

    def("model_eval", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_model()) throw RuntimeError("model_eval(m) expects 1 model");
        std::get<ModelPtr>(args[0].data)->set_training(false);
        return Value{};
    });
    def("model_train", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_model()) throw RuntimeError("model_train(m) expects 1 model");
        std::get<ModelPtr>(args[0].data)->set_training(true);
        return Value{};
    });

    def("adamw", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 3 || !args[0].is_array()) throw RuntimeError("adamw(params, lr?, weight_decay?)");
        std::vector<TensorPtr> ps;
        for (const auto& el : *std::get<ArrayPtr>(args[0].data)) {
            if (el.is_tensor()) ps.push_back(std::get<TensorPtr>(el.data));
        }
        double lr = args.size() >= 2 ? to_double(args[1], "adamw") : 0.001;
        double wd = args.size() >= 3 ? to_double(args[2], "adamw") : 0.01;
        return Value(OptimizerValue::make_adamw(std::move(ps), lr, wd));
    });

    def("rmsprop", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 3 || !args[0].is_array()) throw RuntimeError("rmsprop(params, lr?, alpha?)");
        std::vector<TensorPtr> ps;
        for (const auto& el : *std::get<ArrayPtr>(args[0].data)) {
            if (el.is_tensor()) ps.push_back(std::get<TensorPtr>(el.data));
        }
        double lr = args.size() >= 2 ? to_double(args[1], "rmsprop") : 0.01;
        double alpha = args.size() >= 3 ? to_double(args[2], "rmsprop") : 0.99;
        return Value(OptimizerValue::make_rmsprop(std::move(ps), lr, alpha));
    });

    def("opt_set_lr", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_optimizer()) throw RuntimeError("opt_set_lr(opt, lr)");
        std::get<OptimizerPtr>(args[0].data)->set_lr(to_double(args[1], "opt_set_lr"));
        return Value{};
    });
    def("lr_step", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 4 || !args[0].is_optimizer()) throw RuntimeError("lr_step(opt, epoch, step_size, gamma)");
        return Value(std::get<OptimizerPtr>(args[0].data)->step_lr_schedule(
            to_int(args[1], "lr_step"), to_int(args[2], "lr_step"), to_double(args[3], "lr_step")));
    });
    def("lr_cosine", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 3 || args.size() > 4 || !args[0].is_optimizer()) throw RuntimeError("lr_cosine(opt, epoch, t_max, eta_min?)");
        double eta_min = args.size() == 4 ? to_double(args[3], "lr_cosine") : 0.0;
        return Value(std::get<OptimizerPtr>(args[0].data)->cosine_lr_schedule(
            to_int(args[1], "lr_cosine"), to_int(args[2], "lr_cosine"), eta_min));
    });

    def("save_checkpoint", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 4 || !args[0].is_model() || !args[1].is_optimizer() || !args[3].is_string()) {
            throw RuntimeError("save_checkpoint(model, opt, epoch, path)");
        }
        save_checkpoint(std::get<ModelPtr>(args[0].data), std::get<OptimizerPtr>(args[1].data),
                        to_int(args[2], "save_checkpoint"), std::get<std::string>(args[3].data));
        return Value{};
    });
    def("load_checkpoint", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 3 || !args[0].is_model() || !args[1].is_optimizer() || !args[2].is_string()) {
            throw RuntimeError("load_checkpoint(model, opt, path)");
        }
        return Value(load_checkpoint(std::get<ModelPtr>(args[0].data), std::get<OptimizerPtr>(args[1].data),
                                     std::get<std::string>(args[2].data)));
    });
    def("export_onnx_json", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_model() || !args[1].is_string()) {
            throw RuntimeError("export_onnx_json(model, path)");
        }
        export_model_onnx_json(std::get<ModelPtr>(args[0].data), std::get<std::string>(args[1].data));
        return Value{};
    });

    // --- Streaming Datasets ---
    def("dataset_split3", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 3 || args.size() > 4 || !args[0].is_dataset()) {
            throw RuntimeError("dataset_split3(ds, train_ratio, val_ratio, seed?)");
        }
        uint64_t seed = args.size() == 4 ? static_cast<uint64_t>(to_int(args[3], "dataset_split3")) : 42ULL;
        auto [tr, va, te] = std::get<DatasetPtr>(args[0].data)->split3(
            to_double(args[1], "dataset_split3"), to_double(args[2], "dataset_split3"), seed);
        auto arr = std::make_shared<std::vector<Value>>();
        arr->push_back(Value(tr));
        arr->push_back(Value(va));
        arr->push_back(Value(te));
        return Value(arr);
    });

    def("dataset_stream", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 5 || !args[0].is_dataset()) {
            throw RuntimeError("dataset_stream(ds, batch_size, shuffle?, seed?, memory_limit_bytes?)");
        }
        int64_t bs = to_int(args[1], "dataset_stream");
        bool shuf = (args.size() >= 3 && args[2].is_bool()) ? std::get<bool>(args[2].data) : false;
        uint64_t seed = (args.size() >= 4) ? static_cast<uint64_t>(to_int(args[3], "dataset_stream")) : 42ULL;
        size_t lim = (args.size() >= 5) ? static_cast<size_t>(to_int(args[4], "dataset_stream")) : 0;
        return Value(DatasetStream::from_dataset(std::get<DatasetPtr>(args[0].data), bs, shuf, seed, lim));
    });

    def("dataset_stream_csv", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 5 || !args[0].is_string()) {
            throw RuntimeError("dataset_stream_csv(path, batch_size, has_header?, label_col?, memory_limit_bytes?)");
        }
        int64_t bs = to_int(args[1], "dataset_stream_csv");
        bool hdr = (args.size() >= 3 && args[2].is_bool()) ? std::get<bool>(args[2].data) : true;
        int64_t lcol = (args.size() >= 4) ? to_int(args[3], "dataset_stream_csv") : -1;
        size_t lim = (args.size() >= 5) ? static_cast<size_t>(to_int(args[4], "dataset_stream_csv")) : 0;
        return Value(DatasetStream::from_csv(std::get<std::string>(args[0].data), bs, hdr, lcol, lim));
    });

    def("stream_has_next", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_dataset_stream()) throw RuntimeError("stream_has_next(stream)");
        return Value(std::get<DatasetStreamPtr>(args[0].data)->has_next());
    });
    def("stream_next", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_dataset_stream()) throw RuntimeError("stream_next(stream)");
        auto [x, y] = std::get<DatasetStreamPtr>(args[0].data)->next_batch();
        auto arr = std::make_shared<std::vector<Value>>();
        arr->push_back(Value(x));
        arr->push_back(Value(y));
        return Value(arr);
    });
    def("stream_reset", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_dataset_stream()) throw RuntimeError("stream_reset(stream)");
        std::get<DatasetStreamPtr>(args[0].data)->reset();
        return Value{};
    });
    def("stream_close", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_dataset_stream()) throw RuntimeError("stream_close(stream)");
        std::get<DatasetStreamPtr>(args[0].data)->close();
        return Value{};
    });

    // --- JSON & Map Helpers ---
    def("json_parse", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_string()) throw RuntimeError("json_parse(str)");
        return json_to_value(JsonValue::parse(std::get<std::string>(args[0].data)));
    });
    def("json_stringify", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 2) throw RuntimeError("json_stringify(val, indent?)");
        int ind = args.size() == 2 ? static_cast<int>(to_int(args[1], "json_stringify")) : -1;
        return Value(value_to_json(args[0]).stringify(ind));
    });
    def("map_keys", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_map()) throw RuntimeError("map_keys(m)");
        auto arr = std::make_shared<std::vector<Value>>();
        for (const auto& [k, _] : *std::get<MapPtr>(args[0].data)) arr->push_back(Value(k));
        return Value(arr);
    });
    def("map_has", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_map() || !args[1].is_string()) throw RuntimeError("map_has(m, key)");
        const auto& m = *std::get<MapPtr>(args[0].data);
        return Value(m.find(std::get<std::string>(args[1].data)) != m.end());
    });

    // --- HTTP/HTTPS Networking, Downloads, SHA-256 & API ---
    auto do_http = [](const std::string& method, const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 4 || !args[0].is_string()) {
            throw RuntimeError("http_" + method + "(url, headers?, body?, opts?)");
        }
        HttpRequest req;
        req.method = method;
        req.url = std::get<std::string>(args[0].data);
        if (args.size() >= 2 && !args[1].is_null()) req.headers = map_to_headers(args[1]);
        if (args.size() >= 3 && !args[2].is_null()) req.body = body_from_value(args[2], req.headers);
        if (args.size() >= 4 && args[3].is_map()) {
            const auto& opts = *std::get<MapPtr>(args[3].data);
            if (opts.count("timeout_ms")) req.timeout_ms = static_cast<int>(to_int(opts.at("timeout_ms"), "http"));
            if (opts.count("ca_file") && opts.at("ca_file").is_string()) req.ca_file = std::get<std::string>(opts.at("ca_file").data);
            if (opts.count("verify_tls") && opts.at("verify_tls").is_bool()) req.verify_tls = std::get<bool>(opts.at("verify_tls").data);
        }
        return http_response_to_map(http_request(req));
    };

    def("http_get", [&](const std::vector<Value>& args) -> Value { return do_http("GET", args); });
    def("http_post", [&](const std::vector<Value>& args) -> Value { return do_http("POST", args); });
    def("http_put", [&](const std::vector<Value>& args) -> Value { return do_http("PUT", args); });
    def("http_patch", [&](const std::vector<Value>& args) -> Value { return do_http("PATCH", args); });
    def("http_delete", [&](const std::vector<Value>& args) -> Value { return do_http("DELETE", args); });
    def("http_head", [&](const std::vector<Value>& args) -> Value { return do_http("HEAD", args); });

    def("http_request", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_map()) throw RuntimeError("http_request(config_map)");
        const auto& cfg = *std::get<MapPtr>(args[0].data);
        HttpRequest req;
        req.method = cfg.count("method") ? cfg.at("method").to_string() : "GET";
        if (!cfg.count("url")) throw RuntimeError("http_request config missing 'url'");
        req.url = cfg.at("url").to_string();
        if (cfg.count("headers")) req.headers = map_to_headers(cfg.at("headers"));
        if (cfg.count("query")) req.query_params = map_to_headers(cfg.at("query"));
        if (cfg.count("body")) req.body = body_from_value(cfg.at("body"), req.headers);
        if (cfg.count("timeout_ms")) req.timeout_ms = static_cast<int>(to_int(cfg.at("timeout_ms"), "http_request"));
        if (cfg.count("max_redirects")) req.max_redirects = static_cast<int>(to_int(cfg.at("max_redirects"), "http_request"));
        if (cfg.count("max_response_bytes")) req.max_response_bytes = static_cast<size_t>(to_int(cfg.at("max_response_bytes"), "http_request"));
        if (cfg.count("ca_file")) req.ca_file = cfg.at("ca_file").to_string();
        if (cfg.count("verify_tls") && cfg.at("verify_tls").is_bool()) req.verify_tls = std::get<bool>(cfg.at("verify_tls").data);
        return http_response_to_map(http_request(req));
    });

    def("download_file", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 3 || !args[0].is_string() || !args[1].is_string()) {
            throw RuntimeError("download_file(url, dest_path, opts?)");
        }
        DownloadOptions opts;
        if (args.size() == 3 && args[2].is_map()) {
            const auto& m = *std::get<MapPtr>(args[2].data);
            if (m.count("sha256")) opts.expected_sha256 = m.at("sha256").to_string();
            if (m.count("resume") && m.at("resume").is_bool()) opts.resume = std::get<bool>(m.at("resume").data);
            if (m.count("overwrite") && m.at("overwrite").is_bool()) opts.overwrite = std::get<bool>(m.at("overwrite").data);
            if (m.count("timeout_ms")) opts.timeout_ms = static_cast<int>(to_int(m.at("timeout_ms"), "download_file"));
            if (m.count("max_bytes")) opts.max_bytes = static_cast<size_t>(to_int(m.at("max_bytes"), "download_file"));
            if (m.count("ca_file")) opts.ca_file = m.at("ca_file").to_string();
            if (m.count("verify_tls") && m.at("verify_tls").is_bool()) opts.verify_tls = std::get<bool>(m.at("verify_tls").data);
        }
        DownloadResult r = download_file(std::get<std::string>(args[0].data), std::get<std::string>(args[1].data), opts);
        if (!r.ok) throw RuntimeError("download_file failed: " + r.error);
        auto mp = std::make_shared<std::map<std::string, Value>>();
        (*mp)["ok"] = Value(r.ok);
        (*mp)["status"] = Value(static_cast<int64_t>(r.status));
        (*mp)["bytes_written"] = Value(static_cast<int64_t>(r.bytes_written));
        (*mp)["path"] = Value(r.path);
        (*mp)["sha256"] = Value(r.sha256);
        return Value(mp);
    });

    def("upload_file", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 4 || !args[0].is_string() || !args[1].is_string()) {
            throw RuntimeError("upload_file(url, file_path, headers?, ca_file?)");
        }
        auto hdrs = (args.size() >= 3 && !args[2].is_null()) ? map_to_headers(args[2]) : std::map<std::string, std::string>{};
        std::string ca = (args.size() >= 4 && args[3].is_string()) ? std::get<std::string>(args[3].data) : "";
        return http_response_to_map(upload_file(std::get<std::string>(args[0].data), std::get<std::string>(args[1].data), hdrs, "POST", 30000, ca));
    });

    def("sha256_file", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_string()) throw RuntimeError("sha256_file(path)");
        return Value(sha256_file(std::get<std::string>(args[0].data)));
    });
    def("sha256_str", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_string()) throw RuntimeError("sha256_str(text)");
        return Value(sha256_string(std::get<std::string>(args[0].data)));
    });

    def("env_get", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 2 || !args[0].is_string()) throw RuntimeError("env_get(name, default?)");
        const char* val = std::getenv(std::get<std::string>(args[0].data).c_str());
        if (val) return Value(std::string(val));
        if (args.size() == 2) return args[1];
        return Value{};
    });

    def("api_request", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_map()) throw RuntimeError("api_request(config_map)");
        const auto& cfg = *std::get<MapPtr>(args[0].data);
        HttpRequest req;
        req.method = cfg.count("method") ? cfg.at("method").to_string() : "GET";
        if (!cfg.count("url")) throw RuntimeError("api_request config missing 'url'");
        req.url = cfg.at("url").to_string();
        if (cfg.count("headers")) req.headers = map_to_headers(cfg.at("headers"));
        if (cfg.count("query")) req.query_params = map_to_headers(cfg.at("query"));
        if (cfg.count("body")) req.body = body_from_value(cfg.at("body"), req.headers);
        if (cfg.count("ca_file")) req.ca_file = cfg.at("ca_file").to_string();
        if (cfg.count("verify_tls") && cfg.at("verify_tls").is_bool()) req.verify_tls = std::get<bool>(cfg.at("verify_tls").data);

        ApiRetryOptions ro;
        if (cfg.count("max_retries")) ro.max_retries = static_cast<int>(to_int(cfg.at("max_retries"), "api_request"));
        if (cfg.count("backoff_ms")) ro.base_backoff_ms = static_cast<int>(to_int(cfg.at("backoff_ms"), "api_request"));
        if (cfg.count("token")) ro.bearer_token = cfg.at("token").to_string();
        if (cfg.count("log") && cfg.at("log").is_bool()) ro.log_requests = std::get<bool>(cfg.at("log").data);

        std::vector<std::string> logs;
        HttpResponse resp = api_request(req, ro, &logs);
        Value out = http_response_to_map(resp);
        auto arr = std::make_shared<std::vector<Value>>();
        for (const auto& l : logs) arr->push_back(Value(l));
        (*std::get<MapPtr>(out.data))["logs"] = Value(arr);
        return out;
    });
}

} // namespace rex

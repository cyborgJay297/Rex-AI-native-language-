#include "runtime/builtins.hpp"
#include "runtime/cpu_backend.hpp"
#include "runtime/data_net_v4.hpp"
#include "runtime/ffi_onnx.hpp"
#include "runtime/gc.hpp"
#include "runtime/gpu.hpp"
#include "runtime/nn_v4.hpp"
#include "runtime/tensor.hpp"

#include <map>
#include <stdexcept>
#include <vector>

namespace rex {

void register_v4_builtins(std::shared_ptr<Environment> globals) {
    auto def = [&](const std::string& name, std::function<Value(const std::vector<Value>&)> fn) {
        FunctionValue fv;
        fv.name = name;
        fv.native_fn = std::move(fn);
        globals->define(name, Value(std::move(fv)), false);
    };

    // --- Phase C: Universal CPU & ThreadPool ---
    def("cpu_info", [](const std::vector<Value>&) -> Value {
        const auto& c = detect_cpu_info();
        auto mp = make_map();
        (*mp)["arch"] = Value(c.arch);
        (*mp)["vendor"] = Value(c.vendor);
        (*mp)["model"] = Value(c.model_name);
        (*mp)["logical_cores"] = Value(static_cast<int64_t>(c.logical_cores));
        (*mp)["sse2"] = Value(c.has_sse2);
        (*mp)["sse41"] = Value(c.has_sse41);
        (*mp)["sse42"] = Value(c.has_sse42);
        (*mp)["avx"] = Value(c.has_avx);
        (*mp)["avx2"] = Value(c.has_avx2);
        (*mp)["fma"] = Value(c.has_fma);
        (*mp)["avx512f"] = Value(c.has_avx512f);
        (*mp)["neon"] = Value(c.has_neon);
        (*mp)["active_simd"] = Value(std::string(simd_kind_name(get_active_simd())));
        return Value(mp);
    });

    def("cpu_set_threads", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_int()) throw RuntimeError("cpu_set_threads(n)");
        int64_t n = std::get<int64_t>(args[0].data);
        if (n <= 0) throw RuntimeError("cpu_set_threads: n must be > 0");
        CpuThreadPool::instance().set_num_threads(static_cast<size_t>(n));
        return Value(static_cast<int64_t>(CpuThreadPool::instance().num_threads()));
    });

    def("cpu_num_threads", [](const std::vector<Value>&) -> Value {
        return Value(static_cast<int64_t>(CpuThreadPool::instance().num_threads()));
    });

    def("cpu_set_simd", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_string()) throw RuntimeError("cpu_set_simd(mode)");
        std::string m = std::get<std::string>(args[0].data);
        if (m == "auto") clear_simd_override();
        else if (m == "generic") set_simd_override(SimdKind::Generic);
        else if (m == "sse2") set_simd_override(SimdKind::SSE2);
        else if (m == "avx2") set_simd_override(SimdKind::AVX2);
        else if (m == "avx512f") set_simd_override(SimdKind::AVX512F);
        else throw RuntimeError("Unknown SIMD mode '" + m + "'");
        return Value(std::string(simd_kind_name(get_active_simd())));
    });

    // --- Phase D: GPU Capability Matrix ---
    def("gpu_capability_matrix", [](const std::vector<Value>&) -> Value {
        auto arr = make_array();
        for (const auto& cap : GpuRuntime::instance().capability_matrix()) {
            auto mp = make_map();
            (*mp)["backend"] = Value(cap.backend_str);
            (*mp)["vendor"] = Value(cap.vendor);
            (*mp)["device"] = Value(cap.device_name);
            (*mp)["runtime_detected"] = Value(cap.runtime_detected);
            (*mp)["allocation_ok"] = Value(cap.allocation_ok);
            (*mp)["kernels_ok"] = Value(cap.kernels_ok);
            (*mp)["compute_ready"] = Value(cap.compute_ready);
            (*mp)["status"] = Value(cap.status_detail);
            arr->push_back(Value(mp));
        }
        return Value(arr);
    });

    def("gpu_auto_select", [](const std::vector<Value>&) -> Value {
        return Value(GpuRuntime::instance().auto_select_device().to_string());
    });

    // --- Phase E & F: Tensor v4 & Autograd ---
    def("tensor_cat", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 2 || !args[0].is_array()) throw RuntimeError("tensor_cat(tensors, axis?)");
        std::vector<TensorPtr> ts;
        for (const auto& v : *std::get<ArrayPtr>(args[0].data)) {
            if (!v.is_tensor()) throw RuntimeError("tensor_cat: expected tensor element");
            ts.push_back(std::get<TensorPtr>(v.data));
        }
        int64_t axis = (args.size() == 2 && args[1].is_int()) ? std::get<int64_t>(args[1].data) : 0;
        return Value(tensor_cat(ts, axis));
    });

    def("tensor_stack", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 2 || !args[0].is_array()) throw RuntimeError("tensor_stack(tensors, axis?)");
        std::vector<TensorPtr> ts;
        for (const auto& v : *std::get<ArrayPtr>(args[0].data)) {
            if (!v.is_tensor()) throw RuntimeError("tensor_stack: expected tensor element");
            ts.push_back(std::get<TensorPtr>(v.data));
        }
        int64_t axis = (args.size() == 2 && args[1].is_int()) ? std::get<int64_t>(args[1].data) : 0;
        return Value(tensor_stack(ts, axis));
    });

    def("bmm", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_tensor() || !args[1].is_tensor()) throw RuntimeError("bmm(a, b)");
        return Value(tensor_bmm(std::get<TensorPtr>(args[0].data), std::get<TensorPtr>(args[1].data)));
    });

    def("layer_norm", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 2 || !args[0].is_tensor()) throw RuntimeError("layer_norm(x, eps?)");
        double eps = (args.size() == 2) ? args[1].as_double() : 1e-5;
        return Value(tensor_layer_norm(std::get<TensorPtr>(args[0].data), eps));
    });

    def("masked_fill", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 3 || !args[0].is_tensor() || !args[1].is_tensor()) throw RuntimeError("masked_fill(x, mask, val)");
        return Value(tensor_masked_fill(std::get<TensorPtr>(args[0].data), std::get<TensorPtr>(args[1].data), args[2].as_double()));
    });

    def("tensor_is_finite", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("tensor_is_finite(x)");
        return Value(tensor_is_finite(std::get<TensorPtr>(args[0].data)));
    });

    def("tensor_gather", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 3 || !args[0].is_tensor() || !args[1].is_int() || !args[2].is_tensor()) {
            throw RuntimeError("tensor_gather(x, dim, index)");
        }
        return Value(tensor_gather(std::get<TensorPtr>(args[0].data), std::get<int64_t>(args[1].data), std::get<TensorPtr>(args[2].data)));
    });

    def("tensor_scatter", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 4 || !args[0].is_tensor() || !args[1].is_int() || !args[2].is_tensor() || !args[3].is_tensor()) {
            throw RuntimeError("tensor_scatter(x, dim, index, src)");
        }
        return Value(tensor_scatter(std::get<TensorPtr>(args[0].data), std::get<int64_t>(args[1].data),
                                    std::get<TensorPtr>(args[2].data), std::get<TensorPtr>(args[3].data)));
    });

    def("set_grad_enabled", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_bool()) throw RuntimeError("set_grad_enabled(bool)");
        rex_set_grad_enabled(std::get<bool>(args[0].data));
        return Value(rex_grad_enabled());
    });

    def("is_grad_enabled", [](const std::vector<Value>&) -> Value {
        return Value(rex_grad_enabled());
    });

    // --- Phase G: Deep Learning v4 ---
    def("positional_encoding", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_int() || !args[1].is_int()) {
            throw RuntimeError("positional_encoding(seq_len, d_model)");
        }
        return Value(positional_encoding(std::get<int64_t>(args[0].data), std::get<int64_t>(args[1].data)));
    });

    def("multi_head_attention", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 4 || args.size() > 5 || !args[0].is_tensor() || !args[1].is_tensor() ||
            !args[2].is_tensor() || !args[3].is_int()) {
            throw RuntimeError("multi_head_attention(q, k, v, num_heads, w_o?)");
        }
        TensorPtr wo = (args.size() == 5 && args[4].is_tensor()) ? std::get<TensorPtr>(args[4].data) : nullptr;
        return Value(multi_head_attention(std::get<TensorPtr>(args[0].data), std::get<TensorPtr>(args[1].data),
                                          std::get<TensorPtr>(args[2].data), std::get<int64_t>(args[3].data), wo));
    });

    // --- Phase I: Data Engine v4 ---
    def("dataset_load_jsonl", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 3 || !args[0].is_string() || !args[1].is_array()) {
            throw RuntimeError("dataset_load_jsonl(path, feature_keys, label_key?)");
        }
        std::vector<std::string> fkeys;
        for (const auto& v : *std::get<ArrayPtr>(args[1].data)) {
            if (!v.is_string()) throw RuntimeError("dataset_load_jsonl feature keys must be strings");
            fkeys.push_back(std::get<std::string>(v.data));
        }
        if (args.size() == 3 && !args[2].is_string()) {
            throw RuntimeError("dataset_load_jsonl label_key must be a string");
        }
        std::string lkey = args.size() == 3 ? std::get<std::string>(args[2].data) : "";
        return Value(dataset_load_jsonl(std::get<std::string>(args[0].data), fkeys, lkey));
    });

    def("dataset_save_rexd", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_dataset() || !args[1].is_string()) {
            throw RuntimeError("dataset_save_rexd(ds, path)");
        }
        dataset_save_rexd(std::get<DatasetPtr>(args[0].data), std::get<std::string>(args[1].data));
        return Value(true);
    });

    def("dataset_load_rexd", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_string()) throw RuntimeError("dataset_load_rexd(path)");
        return Value(dataset_load_rexd(std::get<std::string>(args[0].data)));
    });

    def("load_ppm", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_string()) throw RuntimeError("load_ppm(path)");
        return Value(load_ppm_image(std::get<std::string>(args[0].data)));
    });

    def("load_wav", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_string()) throw RuntimeError("load_wav(path)");
        return Value(load_wav_audio(std::get<std::string>(args[0].data)));
    });

    // --- Phase J: WebSocket ---
    def("ws_connect", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 3 || !args[0].is_string()) {
            throw RuntimeError("ws_connect(url, timeout_ms?, ca_file?)");
        }
        int tmo = (args.size() >= 2 && args[1].is_int()) ? static_cast<int>(std::get<int64_t>(args[1].data)) : 5000;
        std::string ca = (args.size() >= 3 && args[2].is_string()) ? std::get<std::string>(args[2].data) : "";
        return Value(ws_connect(std::get<std::string>(args[0].data), tmo, ca));
    });

    def("ws_send", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_int() || !args[1].is_string()) throw RuntimeError("ws_send(handle, msg)");
        ws_send_text(std::get<int64_t>(args[0].data), std::get<std::string>(args[1].data));
        return Value(true);
    });

    def("ws_recv", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_int()) throw RuntimeError("ws_recv(handle)");
        return Value(ws_recv_text(std::get<int64_t>(args[0].data)));
    });

    def("ws_close", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_int()) throw RuntimeError("ws_close(handle)");
        ws_close(std::get<int64_t>(args[0].data));
        return Value(true);
    });

    // --- Phase M: FFI & Binary ONNX ---
    def("ffi_open", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_string()) throw RuntimeError("ffi_open(path)");
        return Value(ffi_open_lib(std::get<std::string>(args[0].data)));
    });

    def("ffi_close", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_int()) throw RuntimeError("ffi_close(handle)");
        ffi_close_lib(std::get<int64_t>(args[0].data));
        return Value(true);
    });

    def("ffi_call_i64", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 3 || !args[0].is_int() || !args[1].is_string() || !args[2].is_array()) {
            throw RuntimeError("ffi_call_i64(handle, symbol, args_array)");
        }
        std::vector<int64_t> fargs;
        for (const auto& v : *std::get<ArrayPtr>(args[2].data)) {
            if (!v.is_int()) throw RuntimeError("ffi_call_i64: expected int args");
            fargs.push_back(std::get<int64_t>(v.data));
        }
        return Value(ffi_call_i64(std::get<int64_t>(args[0].data), std::get<std::string>(args[1].data), fargs));
    });

    def("ffi_call_f64", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 3 || !args[0].is_int() || !args[1].is_string() || !args[2].is_array()) {
            throw RuntimeError("ffi_call_f64(handle, symbol, args_array)");
        }
        std::vector<double> fargs;
        for (const auto& v : *std::get<ArrayPtr>(args[2].data)) fargs.push_back(v.as_double());
        return Value(ffi_call_f64(std::get<int64_t>(args[0].data), std::get<std::string>(args[1].data), fargs));
    });

    def("export_onnx", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_model() || !args[1].is_string()) {
            throw RuntimeError("export_onnx(model, path)");
        }
        export_onnx_binary(std::get<ModelPtr>(args[0].data), std::get<std::string>(args[1].data));
        return Value(true);
    });

    def("import_onnx", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_string()) throw RuntimeError("import_onnx(path)");
        return Value(import_onnx_binary(std::get<std::string>(args[0].data)));
    });

    // --- Phase N: Concurrency ---
    def("chan_create", [](const std::vector<Value>& args) -> Value {
        size_t cap = (args.size() == 1 && args[0].is_int()) ? static_cast<size_t>(std::get<int64_t>(args[0].data)) : 0;
        return Value(chan_create(cap));
    });
    def("chan_send", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_int()) throw RuntimeError("chan_send(ch, val)");
        chan_send(std::get<int64_t>(args[0].data), args[1]);
        return Value(true);
    });
    def("chan_recv", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_int()) throw RuntimeError("chan_recv(ch)");
        return chan_recv(std::get<int64_t>(args[0].data));
    });
    def("chan_close", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_int()) throw RuntimeError("chan_close(ch)");
        chan_close(std::get<int64_t>(args[0].data));
        return Value(true);
    });
    def("mutex_create", [](const std::vector<Value>&) -> Value { return Value(mutex_create()); });
    def("mutex_lock", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_int()) throw RuntimeError("mutex_lock() expects (handle: i64)");
        mutex_lock(std::get<int64_t>(args[0].data));
        return Value(true);
    });
    def("mutex_unlock", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_int()) throw RuntimeError("mutex_unlock() expects (handle: i64)");
        mutex_unlock(std::get<int64_t>(args[0].data));
        return Value(true);
    });
    def("atomic_create", [](const std::vector<Value>& args) -> Value {
        if (args.size() > 1 || (args.size() == 1 && !args[0].is_int())) {
            throw RuntimeError("atomic_create() expects optional (initial: i64)");
        }
        int64_t init = (args.size() == 1) ? std::get<int64_t>(args[0].data) : 0;
        return Value(atomic_create(init));
    });
    def("atomic_load", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_int()) throw RuntimeError("atomic_load() expects (handle: i64)");
        return Value(atomic_load(std::get<int64_t>(args[0].data)));
    });
    def("atomic_add", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_int() || !args[1].is_int()) {
            throw RuntimeError("atomic_add() expects (handle: i64, delta: i64)");
        }
        return Value(atomic_add(std::get<int64_t>(args[0].data), std::get<int64_t>(args[1].data)));
    });
    def("atomic_cas", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 3 || !args[0].is_int() || !args[1].is_int() || !args[2].is_int()) {
            throw RuntimeError("atomic_cas() expects (handle: i64, expected: i64, desired: i64)");
        }
        return Value(atomic_cas(std::get<int64_t>(args[0].data), std::get<int64_t>(args[1].data), std::get<int64_t>(args[2].data)));
    });

    def("gc_collect", [](const std::vector<Value>& args) -> Value {
        if (!args.empty()) throw RuntimeError("gc_collect() takes no arguments");
        return Value(static_cast<int64_t>(gc_collect()));
    });

    // --- Phase A: Result & Option constructors/helpers ---
    def("ok", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1) throw RuntimeError("ok(val)");
        auto mp = make_map();
        (*mp)["_kind"] = Value(std::string("Ok"));
        (*mp)["value"] = args[0];
        return Value(mp);
    });
    def("err", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1) throw RuntimeError("err(msg)");
        auto mp = make_map();
        (*mp)["_kind"] = Value(std::string("Err"));
        (*mp)["value"] = args[0];
        return Value(mp);
    });
    def("some", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1) throw RuntimeError("some(val)");
        auto mp = make_map();
        (*mp)["_kind"] = Value(std::string("Some"));
        (*mp)["value"] = args[0];
        return Value(mp);
    });
    def("none", [](const std::vector<Value>&) -> Value {
        auto mp = make_map();
        (*mp)["_kind"] = Value(std::string("None"));
        (*mp)["value"] = Value{};
        return Value(mp);
    });
    def("is_ok", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_map()) return Value(false);
        const auto& mp = *std::get<MapPtr>(args[0].data);
        return Value(mp.count("_kind") && mp.at("_kind").to_string() == "Ok");
    });
    def("is_err", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_map()) return Value(false);
        const auto& mp = *std::get<MapPtr>(args[0].data);
        return Value(mp.count("_kind") && mp.at("_kind").to_string() == "Err");
    });
    def("is_some", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_map()) return Value(false);
        const auto& mp = *std::get<MapPtr>(args[0].data);
        return Value(mp.count("_kind") && mp.at("_kind").to_string() == "Some");
    });
    def("is_none", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_map()) return Value(false);
        const auto& mp = *std::get<MapPtr>(args[0].data);
        return Value(mp.count("_kind") && mp.at("_kind").to_string() == "None");
    });
    def("unwrap", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_map()) throw RuntimeError("unwrap: expected Result or Option");
        const auto& mp = *std::get<MapPtr>(args[0].data);
        std::string k = mp.count("_kind") ? mp.at("_kind").to_string() : "";
        if (k == "Ok" || k == "Some") return mp.at("value");
        throw RuntimeError("unwrap() called on " + (k.empty() ? "invalid value" : k));
    });
    def("unwrap_or", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_map()) return args.size() == 2 ? args[1] : Value{};
        const auto& mp = *std::get<MapPtr>(args[0].data);
        std::string k = mp.count("_kind") ? mp.at("_kind").to_string() : "";
        if (k == "Ok" || k == "Some") return mp.at("value");
        return args[1];
    });
}

} // namespace rex

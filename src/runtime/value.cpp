#include "runtime/value.hpp"

#include <sstream>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rex {

namespace detail {

namespace {
struct DeferredNode {
    void* ptr;
    void (*destroy)(void*);
};
} // namespace

void deferred_delete(void* ptr, void (*destroy)(void*)) noexcept {
    if (!ptr) return;
    thread_local bool draining = false;
    thread_local std::vector<DeferredNode> pending;
    if (draining) {
        try {
            pending.push_back(DeferredNode{ptr, destroy});
            return;
        } catch (...) {
            destroy(ptr);
            return;
        }
    }
    draining = true;
    destroy(ptr);
    while (!pending.empty()) {
        DeferredNode node = pending.back();
        pending.pop_back();
        node.destroy(node.ptr);
    }
    if (pending.capacity() > 4096) {
        std::vector<DeferredNode>().swap(pending);
    }
    draining = false;
}

} // namespace detail

namespace {

std::string scalar_to_string(const Value& value) {
    if (value.is_null()) return "null";
    if (value.is_bool()) return std::get<bool>(value.data) ? "true" : "false";
    if (value.is_int()) return std::to_string(std::get<int64_t>(value.data));
    if (value.is_float()) {
        std::ostringstream oss;
        oss << std::get<double>(value.data);
        return oss.str();
    }
    if (value.is_string()) return std::get<std::string>(value.data);
    if (value.is_function()) return "<fn " + std::get<FunctionValue>(value.data).name + ">";
    if (value.is_struct()) {
        const auto& s = *std::get<StructPtr>(value.data);
        return s.type_name + "{...}";
    }
    if (value.is_enum()) {
        const auto& e = std::get<EnumValue>(value.data);
        return e.enum_name + "." + e.variant_name;
    }
    if (value.is_module()) return "<module " + std::get<ModuleNamespacePtr>(value.data)->name + ">";
    if (value.is_tensor()) return std::get<TensorPtr>(value.data)->to_string();
    if (value.is_dataset()) return std::get<DatasetPtr>(value.data)->to_string();
    if (value.is_model()) return std::get<ModelPtr>(value.data)->to_string();
    if (value.is_optimizer()) return std::get<OptimizerPtr>(value.data)->to_string();
    if (value.is_layer()) return std::get<LayerPtr>(value.data)->describe();
    if (value.is_dataset_stream()) return std::get<DatasetStreamPtr>(value.data)->to_string();
    return "<unknown>";
}

std::string value_to_string_iterative(const Value& root) {
    struct Frame {
        enum class Kind : uint8_t { Array, Map };
        Kind kind;
        const std::vector<Value>* arr = nullptr;
        size_t index = 0;
        const std::map<std::string, Value>* map = nullptr;
        std::map<std::string, Value>::const_iterator it{};
        bool first = true;
    };

    std::string out;
    std::unordered_set<const void*> active;
    std::vector<Frame> stack;

    auto push_value = [&](const Value& v) {
        if (v.is_array()) {
            const auto& a = std::get<ArrayPtr>(v.data);
            if (!a) { out += "[]"; return; }
            if (!active.insert(a.get()).second) { out += "[<cycle>]"; return; }
            out.push_back('[');
            Frame f;
            f.kind = Frame::Kind::Array;
            f.arr = a.get();
            f.index = 0;
            stack.push_back(f);
            return;
        }
        if (v.is_map()) {
            const auto& m = std::get<MapPtr>(v.data);
            if (!m) { out += "{}"; return; }
            if (!active.insert(m.get()).second) { out += "{<cycle>}"; return; }
            out.push_back('{');
            Frame f;
            f.kind = Frame::Kind::Map;
            f.map = m.get();
            f.it = m->begin();
            f.first = true;
            stack.push_back(f);
            return;
        }
        out += scalar_to_string(v);
    };

    push_value(root);
    while (!stack.empty()) {
        Frame& top = stack.back();
        if (top.kind == Frame::Kind::Array) {
            if (top.index >= top.arr->size()) {
                out.push_back(']');
                active.erase(top.arr);
                stack.pop_back();
                continue;
            }
            if (top.index > 0) out += ", ";
            const Value& child = (*top.arr)[top.index++];
            push_value(child);
        } else {
            if (top.it == top.map->end()) {
                out.push_back('}');
                active.erase(top.map);
                stack.pop_back();
                continue;
            }
            if (!top.first) out += ", ";
            top.first = false;
            out.push_back('"');
            out += top.it->first;
            out += "\": ";
            const Value& child = top.it->second;
            ++top.it;
            push_value(child);
        }
    }
    return out;
}

} // namespace

bool Value::is_truthy() const {
    if (is_null()) return false;
    if (is_bool()) return std::get<bool>(data);
    if (is_int()) return std::get<int64_t>(data) != 0;
    if (is_float()) return std::get<double>(data) != 0.0;
    if (is_string()) return !std::get<std::string>(data).empty();
    if (is_array()) return !std::get<ArrayPtr>(data)->empty();
    if (is_map()) return !std::get<MapPtr>(data)->empty();
    return true;
}

std::string Value::type_name() const {
    if (is_null()) return "null";
    if (is_bool()) return "bool";
    if (is_int()) return "i64";
    if (is_float()) return "f64";
    if (is_string()) return "str";
    if (is_array()) return "array";
    if (is_function()) return "fn";
    if (is_struct()) return std::get<StructPtr>(data)->type_name;
    if (is_enum()) return std::get<EnumValue>(data).enum_name;
    if (is_module()) return "module";
    if (is_tensor()) return "tensor";
    if (is_dataset()) return "dataset";
    if (is_model()) return "model";
    if (is_optimizer()) return "optimizer";
    if (is_layer()) return "layer";
    if (is_map()) return "map";
    if (is_dataset_stream()) return "dataset_stream";
    return "unknown";
}

std::string Value::to_string() const {
    if (is_array() || is_map()) {
        return value_to_string_iterative(*this);
    }
    return scalar_to_string(*this);
}

bool is_result_or_option_map(const MapPtr& mp, std::string* kind_out) {
    if (!mp || mp->size() != 2) return false;
    auto kind_it = mp->find("_kind");
    if (kind_it == mp->end() || !kind_it->second.is_string()) return false;
    if (mp->find("value") == mp->end()) return false;
    const auto& kind = std::get<std::string>(kind_it->second.data);
    if (kind != "Ok" && kind != "Err" && kind != "Some" && kind != "None") return false;
    if (kind_out) *kind_out = kind;
    return true;
}

namespace {

struct PtrPairHash {
    size_t operator()(const std::pair<const void*, const void*>& p) const noexcept {
        size_t h1 = std::hash<const void*>{}(p.first);
        size_t h2 = std::hash<const void*>{}(p.second);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

using EqActiveSet = std::unordered_set<std::pair<const void*, const void*>, PtrPairHash>;

bool leaves_equal(const Value& l, const Value& r) {
    if (l.is_null() && r.is_null()) return true;
    if (l.is_int() && r.is_int()) return std::get<int64_t>(l.data) == std::get<int64_t>(r.data);
    if (l.is_number() && r.is_number()) return l.as_double() == r.as_double();
    if (l.is_bool() && r.is_bool()) return std::get<bool>(l.data) == std::get<bool>(r.data);
    if (l.is_string() && r.is_string()) return std::get<std::string>(l.data) == std::get<std::string>(r.data);
    if (l.is_enum() && r.is_enum()) {
        const auto& le = std::get<EnumValue>(l.data);
        const auto& re = std::get<EnumValue>(r.data);
        return le.enum_name == re.enum_name && le.variant_name == re.variant_name;
    }
    if (l.is_tensor() && r.is_tensor()) {
        auto lt = std::get<TensorPtr>(l.data);
        auto rt = std::get<TensorPtr>(r.data);
        if (!lt || !rt) return lt.get() == rt.get();
        if (lt->dtype != rt->dtype || lt->shape != rt->shape || lt->numel() != rt->numel()) return false;
        if (lt->device.backend != BackendKind::CPU) lt = lt->to_device(DeviceSpec{BackendKind::CPU, 0});
        if (rt->device.backend != BackendKind::CPU) rt = rt->to_device(DeviceSpec{BackendKind::CPU, 0});
        auto lc = lt->contiguous();
        auto rc = rt->contiguous();
        const size_t n = lc->numel();
        if (lc->dtype == DType::I64) {
            const auto* lp = lc->storage->ptr<int64_t>();
            const auto* rp = rc->storage->ptr<int64_t>();
            for (size_t i = 0; i < n; ++i) {
                if (lp[i] != rp[i]) return false;
            }
            return true;
        }
        if (lc->dtype == DType::U64) {
            const auto* lp = lc->storage->ptr<uint64_t>();
            const auto* rp = rc->storage->ptr<uint64_t>();
            for (size_t i = 0; i < n; ++i) {
                if (lp[i] != rp[i]) return false;
            }
            return true;
        }
        for (size_t i = 0; i < n; ++i) {
            if (lc->get_flat(i) != rc->get_flat(i)) return false;
        }
        return true;
    }
    if (l.is_function() && r.is_function()) {
        const auto& lf = std::get<FunctionValue>(l.data);
        const auto& rf = std::get<FunctionValue>(r.data);
        if (lf.native_fn || rf.native_fn) {
            return static_cast<bool>(lf.native_fn) && static_cast<bool>(rf.native_fn) && lf.name == rf.name;
        }
        auto l_env = lf.closure ? lf.closure : lf.weak_closure.lock();
        auto r_env = rf.closure ? rf.closure : rf.weak_closure.lock();
        if (lf.decl || rf.decl) return lf.decl == rf.decl && l_env.get() == r_env.get();
        if (lf.bc_fn_index >= 0 || rf.bc_fn_index >= 0) {
            return lf.bc_fn_index == rf.bc_fn_index && l_env.get() == r_env.get();
        }
        return false;
    }
    if (l.is_module() && r.is_module()) return std::get<ModuleNamespacePtr>(l.data).get() == std::get<ModuleNamespacePtr>(r.data).get();
    if (l.is_dataset() && r.is_dataset()) return std::get<DatasetPtr>(l.data).get() == std::get<DatasetPtr>(r.data).get();
    if (l.is_model() && r.is_model()) return std::get<ModelPtr>(l.data).get() == std::get<ModelPtr>(r.data).get();
    if (l.is_optimizer() && r.is_optimizer()) return std::get<OptimizerPtr>(l.data).get() == std::get<OptimizerPtr>(r.data).get();
    if (l.is_layer() && r.is_layer()) return std::get<LayerPtr>(l.data).get() == std::get<LayerPtr>(r.data).get();
    if (l.is_dataset_stream() && r.is_dataset_stream()) return std::get<DatasetStreamPtr>(l.data).get() == std::get<DatasetStreamPtr>(r.data).get();
    return false;
}

} // namespace

bool values_equal(const Value& root_l, const Value& root_r) {
    struct Frame {
        enum class Kind : uint8_t { Array, Map, Struct };
        Kind kind;
        std::pair<const void*, const void*> key{nullptr, nullptr};
        const std::vector<Value>* la = nullptr;
        const std::vector<Value>* ra = nullptr;
        size_t index = 0;
        const std::map<std::string, Value>* lm = nullptr;
        const std::map<std::string, Value>* rm = nullptr;
        std::map<std::string, Value>::const_iterator mit{};
        const std::unordered_map<std::string, Value>* ls = nullptr;
        const std::unordered_map<std::string, Value>* rs = nullptr;
        std::unordered_map<std::string, Value>::const_iterator sit{};
    };

    EqActiveSet active;
    std::vector<Frame> stack;

    auto push_pair = [&](const Value& l, const Value& r) -> bool {
        if (l.is_array() || r.is_array()) {
            if (!l.is_array() || !r.is_array()) return false;
            const auto& la = std::get<ArrayPtr>(l.data);
            const auto& ra = std::get<ArrayPtr>(r.data);
            if (la.get() == ra.get()) return true;
            if (!la || !ra || la->size() != ra->size()) return false;
            auto key = std::make_pair<const void*, const void*>(la.get(), ra.get());
            if (!active.insert(key).second) return true;
            Frame f;
            f.kind = Frame::Kind::Array;
            f.key = key;
            f.la = la.get();
            f.ra = ra.get();
            stack.push_back(f);
            return true;
        }
        if (l.is_map() || r.is_map()) {
            if (!l.is_map() || !r.is_map()) return false;
            const auto& lm = std::get<MapPtr>(l.data);
            const auto& rm = std::get<MapPtr>(r.data);
            if (lm.get() == rm.get()) return true;
            if (!lm || !rm || lm->size() != rm->size()) return false;
            auto key = std::make_pair<const void*, const void*>(lm.get(), rm.get());
            if (!active.insert(key).second) return true;
            Frame f;
            f.kind = Frame::Kind::Map;
            f.key = key;
            f.lm = lm.get();
            f.rm = rm.get();
            f.mit = lm->begin();
            stack.push_back(f);
            return true;
        }
        if (l.is_struct() || r.is_struct()) {
            if (!l.is_struct() || !r.is_struct()) return false;
            const auto& ls = std::get<StructPtr>(l.data);
            const auto& rs = std::get<StructPtr>(r.data);
            if (ls.get() == rs.get()) return true;
            if (!ls || !rs || ls->type_name != rs->type_name || ls->fields.size() != rs->fields.size()) return false;
            auto key = std::make_pair<const void*, const void*>(ls.get(), rs.get());
            if (!active.insert(key).second) return true;
            Frame f;
            f.kind = Frame::Kind::Struct;
            f.key = key;
            f.ls = &ls->fields;
            f.rs = &rs->fields;
            f.sit = ls->fields.begin();
            stack.push_back(f);
            return true;
        }
        return leaves_equal(l, r);
    };

    if (!push_pair(root_l, root_r)) return false;
    while (!stack.empty()) {
        Frame& top = stack.back();
        if (top.kind == Frame::Kind::Array) {
            if (top.index >= top.la->size()) {
                active.erase(top.key);
                stack.pop_back();
                continue;
            }
            const size_t i = top.index++;
            const Value& cl = (*top.la)[i];
            const Value& cr = (*top.ra)[i];
            if (!push_pair(cl, cr)) return false;
        } else if (top.kind == Frame::Kind::Map) {
            if (top.mit == top.lm->end()) {
                active.erase(top.key);
                stack.pop_back();
                continue;
            }
            auto it = top.mit++;
            auto rit = top.rm->find(it->first);
            if (rit == top.rm->end()) return false;
            if (!push_pair(it->second, rit->second)) return false;
        } else {
            if (top.sit == top.ls->end()) {
                active.erase(top.key);
                stack.pop_back();
                continue;
            }
            auto it = top.sit++;
            auto rit = top.rs->find(it->first);
            if (rit == top.rs->end()) return false;
            if (!push_pair(it->second, rit->second)) return false;
        }
    }
    return true;
}

} // namespace rex

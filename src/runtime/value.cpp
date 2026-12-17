#include "runtime/value.hpp"

#include <sstream>
#include <unordered_set>
#include <utility>

namespace rex {

namespace {

std::string value_to_string(const Value& value, std::unordered_set<const void*>& active) {
    if (value.is_array()) {
        const auto& array = std::get<ArrayPtr>(value.data);
        if (!array) return "[]";
        if (!active.insert(array.get()).second) return "[<cycle>]";
        std::ostringstream oss;
        oss << "[";
        for (size_t i = 0; i < array->size(); ++i) {
            if (i > 0) oss << ", ";
            oss << value_to_string((*array)[i], active);
        }
        oss << "]";
        active.erase(array.get());
        return oss.str();
    }
    if (value.is_map()) {
        const auto& map = std::get<MapPtr>(value.data);
        if (!map) return "{}";
        if (!active.insert(map.get()).second) return "{<cycle>}";
        std::ostringstream oss;
        oss << "{";
        bool first = true;
        for (const auto& [key, nested] : *map) {
            if (!first) oss << ", ";
            first = false;
            oss << "\"" << key << "\": " << value_to_string(nested, active);
        }
        oss << "}";
        active.erase(map.get());
        return oss.str();
    }
    return value.to_string();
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
        std::unordered_set<const void*> active;
        return value_to_string(*this, active);
    }
    if (is_null()) return "null";
    if (is_bool()) return std::get<bool>(data) ? "true" : "false";
    if (is_int()) return std::to_string(std::get<int64_t>(data));
    if (is_float()) {
        std::ostringstream oss;
        oss << std::get<double>(data);
        return oss.str();
    }
    if (is_string()) return std::get<std::string>(data);
    if (is_function()) return "<fn " + std::get<FunctionValue>(data).name + ">";
    if (is_struct()) {
        const auto& s = *std::get<StructPtr>(data);
        return s.type_name + "{...}";
    }
    if (is_enum()) {
        const auto& e = std::get<EnumValue>(data);
        return e.enum_name + "." + e.variant_name;
    }
    if (is_module()) return "<module " + std::get<ModuleNamespacePtr>(data)->name + ">";
    if (is_tensor()) return std::get<TensorPtr>(data)->to_string();
    if (is_dataset()) return std::get<DatasetPtr>(data)->to_string();
    if (is_model()) return std::get<ModelPtr>(data)->to_string();
    if (is_optimizer()) return std::get<OptimizerPtr>(data)->to_string();
    if (is_layer()) return std::get<LayerPtr>(data)->describe();
    if (is_dataset_stream()) return std::get<DatasetStreamPtr>(data)->to_string();
    return "<unknown>";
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

bool values_equal_impl(const Value& l, const Value& r, EqActiveSet& active) {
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
    if (l.is_array() && r.is_array()) {
        const auto& la = std::get<ArrayPtr>(l.data);
        const auto& ra = std::get<ArrayPtr>(r.data);
        if (la.get() == ra.get()) return true;
        if (!la || !ra || la->size() != ra->size()) return false;
        auto key = std::make_pair<const void*, const void*>(la.get(), ra.get());
        if (!active.insert(key).second) return true;
        bool eq = true;
        for (size_t i = 0; i < la->size(); ++i) {
            if (!values_equal_impl((*la)[i], (*ra)[i], active)) {
                eq = false;
                break;
            }
        }
        active.erase(key);
        return eq;
    }
    if (l.is_map() && r.is_map()) {
        const auto& lm = std::get<MapPtr>(l.data);
        const auto& rm = std::get<MapPtr>(r.data);
        if (lm.get() == rm.get()) return true;
        if (!lm || !rm || lm->size() != rm->size()) return false;
        auto key = std::make_pair<const void*, const void*>(lm.get(), rm.get());
        if (!active.insert(key).second) return true;
        bool eq = true;
        for (const auto& [k, lv] : *lm) {
            auto it = rm->find(k);
            if (it == rm->end() || !values_equal_impl(lv, it->second, active)) {
                eq = false;
                break;
            }
        }
        active.erase(key);
        return eq;
    }
    if (l.is_struct() && r.is_struct()) {
        const auto& ls = std::get<StructPtr>(l.data);
        const auto& rs = std::get<StructPtr>(r.data);
        if (ls.get() == rs.get()) return true;
        if (!ls || !rs || ls->type_name != rs->type_name || ls->fields.size() != rs->fields.size()) return false;
        auto key = std::make_pair<const void*, const void*>(ls.get(), rs.get());
        if (!active.insert(key).second) return true;
        bool eq = true;
        for (const auto& [k, lv] : ls->fields) {
            auto it = rs->fields.find(k);
            if (it == rs->fields.end() || !values_equal_impl(lv, it->second, active)) {
                eq = false;
                break;
            }
        }
        active.erase(key);
        return eq;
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

bool values_equal(const Value& l, const Value& r) {
    EqActiveSet active;
    return values_equal_impl(l, r, active);
}

} // namespace rex

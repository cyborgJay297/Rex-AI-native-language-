#include "runtime/value.hpp"

#include <sstream>
#include <unordered_set>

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

} // namespace rex

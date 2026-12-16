#include "runtime/value.hpp"

#include <sstream>

namespace rex {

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
    if (is_null()) return "null";
    if (is_bool()) return std::get<bool>(data) ? "true" : "false";
    if (is_int()) return std::to_string(std::get<int64_t>(data));
    if (is_float()) {
        std::ostringstream oss;
        oss << std::get<double>(data);
        return oss.str();
    }
    if (is_string()) return std::get<std::string>(data);
    if (is_array()) {
        const auto& vec = *std::get<ArrayPtr>(data);
        std::ostringstream oss;
        oss << "[";
        for (size_t i = 0; i < vec.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << vec[i].to_string();
        }
        oss << "]";
        return oss.str();
    }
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
    if (is_map()) {
        const auto& m = *std::get<MapPtr>(data);
        std::ostringstream oss;
        oss << "{";
        bool first = true;
        for (const auto& [k, v] : m) {
            if (!first) oss << ", ";
            first = false;
            oss << "\"" << k << "\": " << v.to_string();
        }
        oss << "}";
        return oss.str();
    }
    if (is_dataset_stream()) return std::get<DatasetStreamPtr>(data)->to_string();
    return "<unknown>";
}

} // namespace rex

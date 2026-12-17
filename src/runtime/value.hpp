#pragma once

#include "runtime/dataset.hpp"
#include "runtime/nn.hpp"
#include "runtime/tensor.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <map>
#include <unordered_map>
#include <variant>
#include <vector>

namespace rex {

struct FnDecl;
class Environment;

struct Value;
using ArrayPtr = std::shared_ptr<std::vector<Value>>;
using MapPtr = std::shared_ptr<std::map<std::string, Value>>;

struct FunctionValue {
    std::string name;
    const FnDecl* decl = nullptr;
    std::shared_ptr<Environment> closure;
    std::function<Value(const std::vector<Value>&)> native_fn;
    std::weak_ptr<Environment> weak_closure;
    int32_t bc_fn_index = -1;
};

struct StructInstance {
    std::string type_name;
    std::unordered_map<std::string, Value> fields;
};
using StructPtr = std::shared_ptr<StructInstance>;

struct EnumValue {
    std::string enum_name;
    std::string variant_name;
    int64_t ordinal = 0;
};

struct ModuleNamespace {
    std::string name;
    std::unordered_map<std::string, Value> exports;
};
using ModuleNamespacePtr = std::shared_ptr<ModuleNamespace>;

using LayerPtr = std::shared_ptr<Layer>;

struct Value {
    using Variant = std::variant<
        std::monostate,
        bool,
        int64_t,
        double,
        std::string,
        ArrayPtr,
        FunctionValue,
        StructPtr,
        EnumValue,
        ModuleNamespacePtr,
        TensorPtr,
        DatasetPtr,
        ModelPtr,
        OptimizerPtr,
        LayerPtr,
        MapPtr,
        DatasetStreamPtr
    >;

    Variant data;

    Value() : data(std::monostate{}) {}
    Value(bool b) : data(b) {}
    Value(int64_t i) : data(i) {}
    Value(double d) : data(d) {}
    Value(std::string s) : data(std::move(s)) {}
    Value(ArrayPtr a) : data(std::move(a)) {}
    Value(FunctionValue f) : data(std::move(f)) {}
    Value(StructPtr s) : data(std::move(s)) {}
    Value(EnumValue e) : data(std::move(e)) {}
    Value(ModuleNamespacePtr m) : data(std::move(m)) {}
    Value(TensorPtr t) : data(std::move(t)) {}
    Value(DatasetPtr ds) : data(std::move(ds)) {}
    Value(ModelPtr m) : data(std::move(m)) {}
    Value(OptimizerPtr o) : data(std::move(o)) {}
    Value(LayerPtr l) : data(std::move(l)) {}
    Value(MapPtr m) : data(std::move(m)) {}
    Value(DatasetStreamPtr ds) : data(std::move(ds)) {}

    bool is_null() const { return std::holds_alternative<std::monostate>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_int() const { return std::holds_alternative<int64_t>(data); }
    bool is_float() const { return std::holds_alternative<double>(data); }
    bool is_number() const { return is_int() || is_float(); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_array() const { return std::holds_alternative<ArrayPtr>(data); }
    bool is_function() const { return std::holds_alternative<FunctionValue>(data); }
    bool is_struct() const { return std::holds_alternative<StructPtr>(data); }
    bool is_enum() const { return std::holds_alternative<EnumValue>(data); }
    bool is_module() const { return std::holds_alternative<ModuleNamespacePtr>(data); }
    bool is_tensor() const { return std::holds_alternative<TensorPtr>(data); }
    bool is_dataset() const { return std::holds_alternative<DatasetPtr>(data); }
    bool is_model() const { return std::holds_alternative<ModelPtr>(data); }
    bool is_optimizer() const { return std::holds_alternative<OptimizerPtr>(data); }
    bool is_layer() const { return std::holds_alternative<LayerPtr>(data); }
    bool is_map() const { return std::holds_alternative<MapPtr>(data); }
    bool is_dataset_stream() const { return std::holds_alternative<DatasetStreamPtr>(data); }

    double as_double() const {
        if (is_int()) return static_cast<double>(std::get<int64_t>(data));
        return std::get<double>(data);
    }

    int64_t as_int() const {
        if (is_int()) return std::get<int64_t>(data);
        return static_cast<int64_t>(std::get<double>(data));
    }

    bool is_truthy() const;
    std::string type_name() const;
    std::string to_string() const;
};

bool values_equal(const Value& l, const Value& r);
bool is_result_or_option_map(const MapPtr& mp, std::string* kind_out = nullptr);

// Iterative (O(1) call-stack) destruction for arbitrarily nested runtime containers.
namespace detail {
void deferred_delete(void* ptr, void (*destroy)(void*)) noexcept;

template <typename T>
struct DeferredDeleter {
    void operator()(T* ptr) const noexcept {
        if (!ptr) return;
        deferred_delete(ptr, [](void* raw) noexcept { delete static_cast<T*>(raw); });
    }
};
} // namespace detail

template <typename... Args>
ArrayPtr make_array(Args&&... args) {
    return ArrayPtr(new std::vector<Value>(std::forward<Args>(args)...),
                    detail::DeferredDeleter<std::vector<Value>>{});
}

template <typename... Args>
MapPtr make_map(Args&&... args) {
    return MapPtr(new std::map<std::string, Value>(std::forward<Args>(args)...),
                  detail::DeferredDeleter<std::map<std::string, Value>>{});
}

template <typename... Args>
StructPtr make_struct(Args&&... args) {
    return StructPtr(new StructInstance(std::forward<Args>(args)...),
                     detail::DeferredDeleter<StructInstance>{});
}

template <typename... Args>
ModuleNamespacePtr make_module(Args&&... args) {
    return ModuleNamespacePtr(new ModuleNamespace(std::forward<Args>(args)...),
                              detail::DeferredDeleter<ModuleNamespace>{});
}

} // namespace rex

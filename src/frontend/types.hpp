#pragma once

#include "frontend/diagnostics.hpp"
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace rex {

enum class TypeKind {
    Unknown,
    Any,
    Null,
    Bool,
    I64,
    F64,
    Str,
    Array,
    Map,
    Tensor,
    Function,
    Model,
    Dataset,
    Struct,
    Enum,
    Optimizer,
    Agent,
    Option,
    Result
};

struct Type;
using TypePtr = std::shared_ptr<Type>;

struct Type {
    TypeKind kind = TypeKind::Unknown;

    // For Array / Map / Option / Result (ok payload)
    TypePtr elem_type;
    // For Result (error payload)
    TypePtr err_type;

    // For Tensor
    std::string tensor_dtype;
    std::vector<std::string> tensor_shape;

    // For Function
    std::vector<TypePtr> param_types;
    TypePtr return_type;

    // For Struct / Enum
    std::string user_name;
    std::unordered_map<std::string, TypePtr> fields;
    std::vector<std::string> variants;

    bool is_numeric() const { return kind == TypeKind::I64 || kind == TypeKind::F64; }
    std::string to_string() const;

    static TypePtr make(TypeKind k);
    static TypePtr make_array(TypePtr elem);
    static TypePtr make_map(TypePtr value);
    static TypePtr make_tensor(std::string dtype, std::vector<std::string> shape);
    static TypePtr make_function(std::vector<TypePtr> params, TypePtr ret);
    static TypePtr make_struct(std::string name, std::unordered_map<std::string, TypePtr> fields);
    static TypePtr make_enum(std::string name, std::vector<std::string> variants);
    static TypePtr make_option(TypePtr inner);
    static TypePtr make_result(TypePtr ok_type, TypePtr err_type);
};

TypePtr parse_type_string(const std::string& raw,
                          DiagnosticEngine& diags,
                          const SourceSpan& span,
                          const std::unordered_map<std::string, TypePtr>* user_types = nullptr);
bool is_assignable(const TypePtr& target, const TypePtr& source);
TypePtr common_numeric_type(const TypePtr& a, const TypePtr& b);

} // namespace rex

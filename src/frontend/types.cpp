#include "frontend/types.hpp"

#include <algorithm>
#include <sstream>

namespace rex {

namespace {

std::string trim(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t')) ++start;
    size_t end = s.size();
    while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t')) --end;
    return s.substr(start, end - start);
}


constexpr const char* kSupportedTensorDtypes =
    "bool, i8, u8, i16, u16, i32, u32, i64, u64, f16, bf16, f32, f64";

bool is_supported_tensor_dtype(const std::string& dtype) {
    return dtype == "bool" ||
           dtype == "i8"  || dtype == "u8"  ||
           dtype == "i16" || dtype == "u16" ||
           dtype == "i32" || dtype == "u32" ||
           dtype == "i64" || dtype == "u64" ||
           dtype == "f16" || dtype == "bf16" || dtype == "f32" || dtype == "f64";
}

size_t find_top_level_comma(const std::string& inner) {
    size_t nesting = 0;
    for (size_t i = 0; i < inner.size(); ++i) {
        if (inner[i] == '<' || inner[i] == '[') ++nesting;
        else if ((inner[i] == '>' || inner[i] == ']') && nesting > 0) --nesting;
        else if (inner[i] == ',' && nesting == 0) return i;
    }
    return std::string::npos;
}

bool is_valid_dim(const std::string& dim) {
    if (dim.empty()) return false;
    bool all_digits = true;
    for (unsigned char c : dim) {
        if (!std::isdigit(c)) {
            all_digits = false;
            break;
        }
    }
    if (all_digits) {
        try {
            return std::stoll(dim) > 0;
        } catch (...) {
            return false;
        }
    }
    // Symbolic dimension identifier (e.g. B, N, seq_len)
    if (!std::isalpha(static_cast<unsigned char>(dim[0])) && dim[0] != '_') return false;
    for (unsigned char c : dim) {
        if (!std::isalnum(c) && c != '_') return false;
    }
    return true;
}

bool validate_tensor_shape(const std::string& shape_inner,
                           std::vector<std::string>& out_dims,
                           DiagnosticEngine& diags,
                           const SourceSpan& span) {
    std::string trimmed_inner = trim(shape_inner);
    if (trimmed_inner.empty()) {
        diags.error("E2007", "Tensor shape cannot be empty '[]'", span);
        return false;
    }
    // Reject trailing/leading/empty commas like "[3, ]" or "[, 3]"
    std::stringstream ss(shape_inner);
    std::string item;
    while (std::getline(ss, item, ',')) {
        std::string t = trim(item);
        if (!is_valid_dim(t)) {
            diags.error("E2007", "Invalid tensor dimension '" + t + "' (expected positive integer or symbolic identifier)", span);
            return false;
        }
        out_dims.push_back(t);
    }
    if (!trimmed_inner.empty() && trimmed_inner.back() == ',') {
        diags.error("E2007", "Trailing comma in tensor shape", span);
        return false;
    }
    return !out_dims.empty();
}

} // namespace

TypePtr Type::make(TypeKind k) {
    auto t = std::make_shared<Type>();
    t->kind = k;
    return t;
}

TypePtr Type::make_array(TypePtr elem) {
    auto t = std::make_shared<Type>();
    t->kind = TypeKind::Array;
    t->elem_type = std::move(elem);
    return t;
}

TypePtr Type::make_map(TypePtr value) {
    auto t = std::make_shared<Type>();
    t->kind = TypeKind::Map;
    t->elem_type = std::move(value);
    return t;
}

TypePtr Type::make_tensor(std::string dtype, std::vector<std::string> shape) {
    auto t = std::make_shared<Type>();
    t->kind = TypeKind::Tensor;
    t->tensor_dtype = std::move(dtype);
    t->tensor_shape = std::move(shape);
    return t;
}

TypePtr Type::make_struct(std::string name, std::unordered_map<std::string, TypePtr> fields) {
    auto t = std::make_shared<Type>();
    t->kind = TypeKind::Struct;
    t->user_name = std::move(name);
    t->fields = std::move(fields);
    return t;
}

TypePtr Type::make_enum(std::string name, std::vector<std::string> variants) {
    auto t = std::make_shared<Type>();
    t->kind = TypeKind::Enum;
    t->user_name = std::move(name);
    t->variants = std::move(variants);
    return t;
}

TypePtr Type::make_option(TypePtr inner) {
    auto t = std::make_shared<Type>();
    t->kind = TypeKind::Option;
    t->elem_type = std::move(inner);
    return t;
}

TypePtr Type::make_result(TypePtr ok_type, TypePtr err_type) {
    auto t = std::make_shared<Type>();
    t->kind = TypeKind::Result;
    t->elem_type = std::move(ok_type);
    t->err_type = std::move(err_type);
    return t;
}

TypePtr Type::make_function(std::vector<TypePtr> params, TypePtr ret) {
    auto t = std::make_shared<Type>();
    t->kind = TypeKind::Function;
    t->param_types = std::move(params);
    t->return_type = std::move(ret);
    return t;
}

std::string Type::to_string() const {
    switch (kind) {
        case TypeKind::Unknown: return "<unknown>";
        case TypeKind::Any: return "any";
        case TypeKind::Null: return "null";
        case TypeKind::Bool: return "bool";
        case TypeKind::I64: return "i64";
        case TypeKind::F64: return "f64";
        case TypeKind::Str: return "str";
        case TypeKind::Model: return "model";
        case TypeKind::Dataset: return "dataset";
        case TypeKind::Optimizer: return "optimizer";
        case TypeKind::Agent: return "agent";
        case TypeKind::Struct: return user_name.empty() ? "struct" : user_name;
        case TypeKind::Enum: return user_name.empty() ? "enum" : user_name;
        case TypeKind::Array: {
            if (!elem_type || elem_type->kind == TypeKind::Unknown) return "array";
            return "array<" + elem_type->to_string() + ">";
        }
        case TypeKind::Map:
            return "map<str, " + (elem_type ? elem_type->to_string() : std::string("any")) + ">";
        case TypeKind::Option:
            return "Option<" + (elem_type ? elem_type->to_string() : std::string("any")) + ">";
        case TypeKind::Result:
            return "Result<" + (elem_type ? elem_type->to_string() : std::string("any")) + ", " +
                   (err_type ? err_type->to_string() : std::string("any")) + ">";
        case TypeKind::Tensor: {
            std::ostringstream oss;
            oss << "tensor<" << (tensor_dtype.empty() ? "f32" : tensor_dtype) << ">[";
            for (size_t i = 0; i < tensor_shape.size(); ++i) {
                if (i > 0) oss << ", ";
                oss << tensor_shape[i];
            }
            oss << "]";
            return oss.str();
        }
        case TypeKind::Function: {
            std::ostringstream oss;
            oss << "fn(";
            for (size_t i = 0; i < param_types.size(); ++i) {
                if (i > 0) oss << ", ";
                oss << (param_types[i] ? param_types[i]->to_string() : "any");
            }
            oss << ") -> " << (return_type ? return_type->to_string() : "null");
            return oss.str();
        }
    }
    return "<unknown>";
}

TypePtr parse_type_string(const std::string& raw, DiagnosticEngine& diags, const SourceSpan& span,
                          const std::unordered_map<std::string, TypePtr>* user_types) {
    std::string s = trim(raw);
    if (s == "i64" || s == "i32" || s == "int") return Type::make(TypeKind::I64);
    if (s == "f64" || s == "f32" || s == "float") return Type::make(TypeKind::F64);
    if (s == "bool") return Type::make(TypeKind::Bool);
    if (s == "str" || s == "string") return Type::make(TypeKind::Str);
    if (s == "null" || s == "void") return Type::make(TypeKind::Null);
    if (s == "any") return Type::make(TypeKind::Any);
    if (s == "array") return Type::make_array(Type::make(TypeKind::Any));
    if (s == "model") return Type::make(TypeKind::Model);
    if (s == "dataset") return Type::make(TypeKind::Dataset);
    if (s == "optimizer") return Type::make(TypeKind::Optimizer);
    if (s == "agent") return Type::make(TypeKind::Agent);
    if (user_types) {
        auto it = user_types->find(s);
        if (it != user_types->end()) return it->second;
    }

    if (s.rfind("array<", 0) == 0 && s.back() == '>') {
        std::string inner = s.substr(6, s.size() - 7);
        return Type::make_array(parse_type_string(inner, diags, span, user_types));
    }

    if (s.rfind("map<", 0) == 0 && s.back() == '>') {
        std::string inner = s.substr(4, s.size() - 5);
        size_t comma = find_top_level_comma(inner);
        if (comma == std::string::npos) {
            diags.error("E2005", "Map type must be written as map<str, V>", span);
            return Type::make(TypeKind::Unknown);
        }
        TypePtr key_type = parse_type_string(inner.substr(0, comma), diags, span, user_types);
        TypePtr value_type = parse_type_string(inner.substr(comma + 1), diags, span, user_types);
        if (key_type->kind != TypeKind::Str) {
            diags.error("E2005", "Map keys must have type 'str'", span);
            return Type::make(TypeKind::Unknown);
        }
        return Type::make_map(std::move(value_type));
    }

    if (s == "Option") {
        return Type::make_option(Type::make(TypeKind::Any));
    }
    if (s.rfind("Option<", 0) == 0 && s.back() == '>') {
        std::string inner = trim(s.substr(7, s.size() - 8));
        if (inner.empty() || find_top_level_comma(inner) != std::string::npos) {
            diags.error("E2005", "Option type must be written as Option<T>", span);
            return Type::make(TypeKind::Unknown);
        }
        return Type::make_option(parse_type_string(inner, diags, span, user_types));
    }

    if (s == "Result") {
        return Type::make_result(Type::make(TypeKind::Any), Type::make(TypeKind::Any));
    }
    if (s.rfind("Result<", 0) == 0 && s.back() == '>') {
        std::string inner = s.substr(7, s.size() - 8);
        size_t comma = find_top_level_comma(inner);
        if (comma == std::string::npos) {
            diags.error("E2005", "Result type must be written as Result<T, E>", span);
            return Type::make(TypeKind::Unknown);
        }
        TypePtr ok_type = parse_type_string(inner.substr(0, comma), diags, span, user_types);
        TypePtr err_type = parse_type_string(inner.substr(comma + 1), diags, span, user_types);
        return Type::make_result(std::move(ok_type), std::move(err_type));
    }

    if (s == "tensor" || s.rfind("tensor<", 0) == 0 || s.rfind("tensor[", 0) == 0) {
        if (s.rfind("tensor<", 0) != 0) {
            diags.error("E2007", "Malformed tensor type '" + s + "' (expected tensor<dtype>[dims...])", span);
            return Type::make(TypeKind::Unknown);
        }
        size_t lt = 6; // index of '<'
        size_t gt = s.find('>', lt + 1);
        if (gt == std::string::npos) {
            diags.error("E2007", "Malformed tensor type '" + s + "' (missing '>')", span);
            return Type::make(TypeKind::Unknown);
        }
        std::string dtype = trim(s.substr(lt + 1, gt - lt - 1));
        if (!is_supported_tensor_dtype(dtype)) {
            diags.error("E2006",
                "Unsupported tensor dtype '" + dtype + "' (supported: " + kSupportedTensorDtypes + ")",
                span);
            return Type::make(TypeKind::Unknown);
        }
        std::string rest = trim(s.substr(gt + 1));
        if (rest.empty() || rest.front() != '[' || rest.back() != ']') {
            diags.error("E2007", "Tensor type '" + s + "' must specify shape dimensions in '[...]'", span);
            return Type::make(TypeKind::Unknown);
        }
        std::vector<std::string> shape;
        if (!validate_tensor_shape(rest.substr(1, rest.size() - 2), shape, diags, span)) {
            return Type::make(TypeKind::Unknown);
        }
        return Type::make_tensor(dtype, std::move(shape));
    }

    // Shorthand tensor syntax: f32[224, 224, 3]
    size_t lb = s.find('[');
    size_t rb = s.find(']');
    if (lb != std::string::npos && rb == s.size() - 1 && rb > lb) {
        std::string dtype = trim(s.substr(0, lb));
        if (!is_supported_tensor_dtype(dtype)) {
            diags.error("E2006",
                "Unsupported tensor dtype '" + dtype + "' (supported: " + kSupportedTensorDtypes + ")",
                span);
            return Type::make(TypeKind::Unknown);
        }
        std::vector<std::string> shape;
        if (!validate_tensor_shape(s.substr(lb + 1, rb - lb - 1), shape, diags, span)) {
            return Type::make(TypeKind::Unknown);
        }
        return Type::make_tensor(dtype, std::move(shape));
    }

    diags.error("E2005", "Unknown type '" + s + "'", span);
    return Type::make(TypeKind::Unknown);
}

bool is_assignable(const TypePtr& target, const TypePtr& source) {
    if (!target || !source) return true;
    if (target->kind == TypeKind::Unknown || source->kind == TypeKind::Unknown) return true;
    if (target->kind == TypeKind::Any || source->kind == TypeKind::Any) return true;

    // Implicit widening from i64 to f64
    if (target->kind == TypeKind::F64 && source->kind == TypeKind::I64) return true;

    if (target->kind != source->kind) return false;
    if (target->kind == TypeKind::Struct || target->kind == TypeKind::Enum) {
        return target->user_name == source->user_name;
    }

    if (target->kind == TypeKind::Array) {
        if (!source->elem_type || source->elem_type->kind == TypeKind::Unknown) return true;
        if (!target->elem_type || target->elem_type->kind == TypeKind::Any) return true;
        return is_assignable(target->elem_type, source->elem_type);
    }

    if (target->kind == TypeKind::Map) {
        if (!source->elem_type || source->elem_type->kind == TypeKind::Unknown) return true;
        if (!target->elem_type || target->elem_type->kind == TypeKind::Any) return true;
        return is_assignable(target->elem_type, source->elem_type);
    }

    if (target->kind == TypeKind::Option) {
        return is_assignable(target->elem_type, source->elem_type);
    }

    if (target->kind == TypeKind::Result) {
        return is_assignable(target->elem_type, source->elem_type) &&
               is_assignable(target->err_type, source->err_type);
    }

    if (target->kind == TypeKind::Tensor) {
        if (target->tensor_dtype != source->tensor_dtype) return false;
        if (target->tensor_shape.size() != source->tensor_shape.size()) return false;
        for (size_t i = 0; i < target->tensor_shape.size(); ++i) {
            const auto& td = target->tensor_shape[i];
            const auto& sd = source->tensor_shape[i];
            if (td != sd && !std::isdigit(static_cast<unsigned char>(td[0]))) continue;
            if (td != sd && !std::isdigit(static_cast<unsigned char>(sd[0]))) continue;
            if (td != sd) return false;
        }
        return true;
    }

    if (target->kind == TypeKind::Function) {
        if (target->param_types.size() != source->param_types.size()) return false;
        for (size_t i = 0; i < target->param_types.size(); ++i) {
            if (!is_assignable(target->param_types[i], source->param_types[i])) return false;
        }
        return is_assignable(target->return_type, source->return_type);
    }

    return true;
}

TypePtr common_numeric_type(const TypePtr& a, const TypePtr& b) {
    if (!a || !b) return Type::make(TypeKind::Unknown);
    if (a->kind == TypeKind::F64 || b->kind == TypeKind::F64) return Type::make(TypeKind::F64);
    if (a->kind == TypeKind::I64 && b->kind == TypeKind::I64) return Type::make(TypeKind::I64);
    return Type::make(TypeKind::Unknown);
}

} // namespace rex

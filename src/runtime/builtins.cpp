#include "runtime/builtins.hpp"

#include "runtime/dataset.hpp"
#include "runtime/gc.hpp"
#include "runtime/nn.hpp"
#include "runtime/persist.hpp"
#include "runtime/tensor.hpp"
#include "runtime/int_math.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <new>
#include <sstream>
#include <stdexcept>

namespace rex {

namespace {

std::vector<int64_t> expect_int_array(const Value& v, const char* fn_name) {
    if (!v.is_array()) {
        throw RuntimeError(std::string(fn_name) + " expected an array of integers");
    }
    const auto& vec = *std::get<ArrayPtr>(v.data);
    std::vector<int64_t> out;
    out.reserve(vec.size());
    for (const auto& item : vec) {
        if (!item.is_int()) {
            throw RuntimeError(std::string(fn_name) + " expected integer elements in array");
        }
        out.push_back(std::get<int64_t>(item.data));
    }
    return out;
}

DType parse_opt_dtype(const std::vector<Value>& args, size_t idx) {
    if (idx >= args.size()) return DType::F64;
    if (!args[idx].is_string()) {
        throw RuntimeError("dtype argument must be a string (e.g. \"f32\", \"f64\", \"i32\", \"i64\")");
    }
    return parse_dtype(std::get<std::string>(args[idx].data));
}

void flatten_nested_array(const Value& v,
                          const std::vector<int64_t>& shape,
                          std::vector<double>& flat,
                          size_t depth,
                          bool& all_bool,
                          bool* all_int = nullptr,
                          std::vector<int64_t>* flat_i64 = nullptr) {
    if (v.is_bool()) {
        if (depth != shape.size()) {
            throw RuntimeError("tensor_from(): inconsistent nesting depth");
        }
        bool bv = std::get<bool>(v.data);
        flat.push_back(bv ? 1.0 : 0.0);
        if (flat_i64) flat_i64->push_back(bv ? 1 : 0);
        return;
    }
    if (v.is_number()) {
        if (depth != shape.size()) {
            throw RuntimeError("tensor_from(): inconsistent nesting depth");
        }
        all_bool = false;
        if (v.is_int()) {
            int64_t iv = std::get<int64_t>(v.data);
            flat.push_back(static_cast<double>(iv));
            if (flat_i64) flat_i64->push_back(iv);
        } else {
            if (all_int) *all_int = false;
            flat.push_back(std::get<double>(v.data));
        }
        return;
    }
    if (!v.is_array()) {
        throw RuntimeError("tensor_from(): elements must be numbers, booleans, or nested arrays");
    }
    if (depth >= shape.size()) {
        throw RuntimeError("tensor_from(): inconsistent nesting depth");
    }
    const auto& vec = *std::get<ArrayPtr>(v.data);
    if (vec.empty()) {
        throw RuntimeError("tensor_from(): empty inner array not allowed");
    }
    if (shape[depth] != static_cast<int64_t>(vec.size())) {
        throw RuntimeError("tensor_from(): ragged/non-rectangular array");
    }
    for (const auto& el : vec) {
        flatten_nested_array(el, shape, flat, depth + 1, all_bool, all_int, flat_i64);
    }
}

void infer_shape_first(const Value& v, std::vector<int64_t>& shape) {
    if (v.is_array()) {
        const auto& vec = *std::get<ArrayPtr>(v.data);
        if (vec.empty()) throw RuntimeError("tensor_from(): empty array not allowed");
        shape.push_back(static_cast<int64_t>(vec.size()));
        infer_shape_first(vec[0], shape);
    }
}

} // namespace

void register_v2_builtins(const std::shared_ptr<Environment>& env);
void register_v4_builtins(std::shared_ptr<Environment> globals);

void register_all_builtins(std::shared_ptr<Environment> globals) {
    auto def = [&](const std::string& name, std::function<Value(const std::vector<Value>&)> fn) {
        globals->define(name, Value(FunctionValue{name, nullptr, nullptr, std::move(fn), {}}), false);
    };

    // --- Core & Collection Builtins ---
    def("len", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1) throw RuntimeError("len() expects 1 argument");
        if (args[0].is_array()) return Value(static_cast<int64_t>(std::get<ArrayPtr>(args[0].data)->size()));
        if (args[0].is_string()) return Value(static_cast<int64_t>(std::get<std::string>(args[0].data).size()));
        if (args[0].is_tensor()) return Value(static_cast<int64_t>(std::get<TensorPtr>(args[0].data)->numel()));
        if (args[0].is_dataset()) return Value(std::get<DatasetPtr>(args[0].data)->size());
        throw RuntimeError("len() unsupported for type '" + args[0].type_name() + "'");
    });

    def("type_of", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1) throw RuntimeError("type_of() expects 1 argument");
        return Value(args[0].type_name());
    });

    def("range", [](const std::vector<Value>& args) -> Value {
        int64_t start = 0, end = 0;
        if (args.size() == 1 && args[0].is_int()) {
            end = std::get<int64_t>(args[0].data);
        } else if (args.size() == 2 && args[0].is_int() && args[1].is_int()) {
            start = std::get<int64_t>(args[0].data);
            end = std::get<int64_t>(args[1].data);
        } else {
            throw RuntimeError("range() expects (end) or (start, end) integer arguments");
        }
        auto vec = make_array();
        if (start < end) {
            const uint64_t count = static_cast<uint64_t>(end) - static_cast<uint64_t>(start);
            constexpr uint64_t kMaxRangeElements = 10000000ULL;
            if (count > kMaxRangeElements) {
                throw RuntimeError("range(): requested size " + std::to_string(count) +
                                   " exceeds maximum allowed size of " + std::to_string(kMaxRangeElements));
            }
            try {
                vec->reserve(static_cast<size_t>(count));
                for (uint64_t k = 0; k < count; ++k) {
                    vec->emplace_back(static_cast<int64_t>(static_cast<uint64_t>(start) + k));
                }
            } catch (const std::bad_alloc&) {
                throw RuntimeError("range(): out of memory allocating " + std::to_string(count) + " elements");
            } catch (const std::length_error&) {
                throw RuntimeError("range(): requested size " + std::to_string(count) + " exceeds maximum vector length");
            }
        }
        return Value(vec);
    });

    def("push", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_array()) throw RuntimeError("push() expects (array, value)");
        auto arr = std::get<ArrayPtr>(args[0].data);
        const bool may_cycle = value_may_cycle(args[1]);
        arr->push_back(args[1]);
        if (may_cycle) {
            gc_track(arr);
            gc_maybe_collect();
        }
        return Value(static_cast<int64_t>(arr->size()));
    });

    def("pop", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_array()) throw RuntimeError("pop() expects (array)");
        auto arr = std::get<ArrayPtr>(args[0].data);
        if (arr->empty()) throw RuntimeError("pop() on empty array");
        Value v = arr->back();
        arr->pop_back();
        return v;
    });

    def("slice", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 3 || !args[0].is_array() || !args[1].is_int() || !args[2].is_int()) {
            throw RuntimeError("slice() expects (array, start, end)");
        }
        const auto& vec = *std::get<ArrayPtr>(args[0].data);
        int64_t s = std::get<int64_t>(args[1].data);
        int64_t e = std::get<int64_t>(args[2].data);
        if (s < 0 || e > static_cast<int64_t>(vec.size()) || s > e) {
            throw RuntimeError("slice() indices out of range");
        }
        auto out = make_array(vec.begin() + s, vec.begin() + e);
        return Value(out);
    });

    def("concat", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_array() || !args[1].is_array()) {
            throw RuntimeError("concat() expects two arrays");
        }
        const auto& a = *std::get<ArrayPtr>(args[0].data);
        const auto& b = *std::get<ArrayPtr>(args[1].data);
        auto out = make_array(a.begin(), a.end());
        out->insert(out->end(), b.begin(), b.end());
        return Value(out);
    });

    def("to_int", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1) throw RuntimeError("to_int() expects 1 argument");
        if (args[0].is_int()) return args[0];
        if (args[0].is_float()) {
            int64_t out = 0;
            if (!checked_double_to_i64(std::get<double>(args[0].data), out)) {
                throw RuntimeError("to_int(): value out of i64 range");
            }
            return Value(out);
        }
        if (args[0].is_bool()) return Value(static_cast<int64_t>(std::get<bool>(args[0].data) ? 1 : 0));
        if (args[0].is_string()) {
            int64_t out = 0;
            const ParseNumStatus st = parse_decimal_i64(std::get<std::string>(args[0].data), out);
            if (st == ParseNumStatus::OutOfRange) {
                throw RuntimeError("to_int(): value out of i64 range");
            }
            if (st != ParseNumStatus::Ok) {
                throw RuntimeError("to_int(): invalid integer string");
            }
            return Value(out);
        }
        throw RuntimeError("to_int() unsupported for type '" + args[0].type_name() + "'");
    });

    def("to_float", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1) throw RuntimeError("to_float() expects 1 argument");
        if (args[0].is_number()) return Value(args[0].as_double());
        if (args[0].is_string()) {
            double out = 0.0;
            const ParseNumStatus st = parse_decimal_f64(std::get<std::string>(args[0].data), out);
            if (st == ParseNumStatus::OutOfRange) {
                throw RuntimeError("to_float(): value out of f64 range");
            }
            if (st != ParseNumStatus::Ok) {
                throw RuntimeError("to_float(): invalid float string");
            }
            return Value(out);
        }
        throw RuntimeError("to_float() unsupported for type '" + args[0].type_name() + "'");
    });

    def("to_str", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1) throw RuntimeError("to_str() expects 1 argument");
        return Value(args[0].to_string());
    });

    // --- String Builtins ---
    def("str_split", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_string() || !args[1].is_string()) {
            throw RuntimeError("str_split() expects (str, delimiter)");
        }
        const auto& s = std::get<std::string>(args[0].data);
        const auto& delim = std::get<std::string>(args[1].data);
        if (delim.empty()) throw RuntimeError("str_split() delimiter cannot be empty");
        auto out = make_array();
        size_t start = 0;
        while (true) {
            size_t pos = s.find(delim, start);
            if (pos == std::string::npos) {
                out->emplace_back(s.substr(start));
                break;
            }
            out->emplace_back(s.substr(start, pos - start));
            start = pos + delim.size();
        }
        return Value(out);
    });

    def("str_trim", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_string()) throw RuntimeError("str_trim() expects (str)");
        const auto& s = std::get<std::string>(args[0].data);
        size_t a = 0;
        while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
        size_t b = s.size();
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
        return Value(s.substr(a, b - a));
    });

    def("str_contains", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_string() || !args[1].is_string()) {
            throw RuntimeError("str_contains() expects (str, substr)");
        }
        return Value(std::get<std::string>(args[0].data).find(std::get<std::string>(args[1].data)) != std::string::npos);
    });

    // --- Scalar Math Builtins ---
    def("abs", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_number()) throw RuntimeError("abs() expects 1 numeric argument");
        if (args[0].is_int()) {
            int64_t result = 0;
            if (!checked_i64_abs(std::get<int64_t>(args[0].data), result)) {
                throw RuntimeError("Integer overflow in abs()");
            }
            return Value(result);
        }
        return Value(std::abs(std::get<double>(args[0].data)));
    });

    def("sqrt", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_number()) throw RuntimeError("sqrt() expects 1 numeric argument");
        double v = args[0].as_double();
        if (v < 0.0) throw RuntimeError("sqrt() domain error: negative value");
        return Value(std::sqrt(v));
    });

    def("min", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_number() || !args[1].is_number()) throw RuntimeError("min() expects 2 numeric args");
        if (args[0].is_int() && args[1].is_int()) return Value(std::min(args[0].as_int(), args[1].as_int()));
        return Value(std::min(args[0].as_double(), args[1].as_double()));
    });

    def("max", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_number() || !args[1].is_number()) throw RuntimeError("max() expects 2 numeric args");
        if (args[0].is_int() && args[1].is_int()) return Value(std::max(args[0].as_int(), args[1].as_int()));
        return Value(std::max(args[0].as_double(), args[1].as_double()));
    });

    def("exp", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_number()) throw RuntimeError("exp() expects 1 numeric arg");
        return Value(std::exp(args[0].as_double()));
    });

    def("log", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_number()) throw RuntimeError("log() expects 1 numeric arg");
        double v = args[0].as_double();
        if (v <= 0.0) throw RuntimeError("log() domain error: input must be > 0");
        return Value(std::log(v));
    });

    def("pow", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_number() || !args[1].is_number()) throw RuntimeError("pow() expects 2 numeric args");
        const double base = args[0].as_double();
        const double exp = args[1].as_double();
        if (base < 0.0 && std::isfinite(exp) && std::trunc(exp) != exp) {
            throw RuntimeError("pow() domain error: negative base with fractional exponent");
        }
        if (base == 0.0 && exp < 0.0) {
            throw RuntimeError("pow() domain error: zero cannot be raised to a negative power");
        }
        return Value(std::pow(base, exp));
    });

    def("seed_rng", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_int()) throw RuntimeError("seed_rng() expects 1 integer seed");
        set_rng_seed(static_cast<uint64_t>(args[0].as_int()));
        return Value{};
    });

    // --- Native Tensor Builtins ---
    def("tensor_zeros", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 2) throw RuntimeError("tensor_zeros() expects (shape, [dtype])");
        return Value(Tensor::zeros(expect_int_array(args[0], "tensor_zeros"), parse_opt_dtype(args, 1)));
    });

    def("tensor_ones", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 2) throw RuntimeError("tensor_ones() expects (shape, [dtype])");
        return Value(Tensor::ones(expect_int_array(args[0], "tensor_ones"), parse_opt_dtype(args, 1)));
    });

    def("tensor_full", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 3 || !args[1].is_number()) {
            throw RuntimeError("tensor_full() expects (shape, value, [dtype])");
        }
        return Value(Tensor::full(expect_int_array(args[0], "tensor_full"), args[1].as_double(), parse_opt_dtype(args, 2)));
    });

    def("tensor_from", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 2) throw RuntimeError("tensor_from() expects (nested_array, [dtype])");
        std::vector<int64_t> shape;
        infer_shape_first(args[0], shape);
        std::vector<double> flat;
        std::vector<int64_t> flat_i64;
        bool all_bool = true;
        bool all_int = true;
        flatten_nested_array(args[0], shape, flat, 0, all_bool, &all_int, &flat_i64);
        DType dt = (args.size() >= 2) ? parse_opt_dtype(args, 1)
                 : ((!flat.empty() && all_bool) ? DType::Bool : DType::F64);
        if (all_int && (dt == DType::I64 || dt == DType::U64)) {
            auto t = Tensor::zeros(shape, dt, false);
            for (size_t i = 0; i < flat_i64.size(); ++i) {
                if (dt == DType::I64) {
                    t->storage->ptr<int64_t>()[i] = flat_i64[i];
                } else {
                    if (flat_i64[i] < 0) {
                        throw RuntimeError("Integer overflow/underflow for tensor dtype 'u64'");
                    }
                    t->storage->ptr<uint64_t>()[i] = static_cast<uint64_t>(flat_i64[i]);
                }
            }
            return Value(t);
        }
        return Value(Tensor::from_flat(shape, std::move(flat), dt));
    });

    def("tensor_arange", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 4 || !args[0].is_number() || !args[1].is_number()) {
            throw RuntimeError("tensor_arange() expects (start, end, [step], [dtype])");
        }
        double step = (args.size() >= 3 && args[2].is_number()) ? args[2].as_double() : 1.0;
        DType dt = (args.size() == 4) ? parse_opt_dtype(args, 3)
                 : ((args.size() == 3 && args[2].is_string()) ? parse_opt_dtype(args, 2) : DType::F64);
        return Value(Tensor::arange(args[0].as_double(), args[1].as_double(), step, dt));
    });

    def("tensor_rand", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 2) throw RuntimeError("tensor_rand() expects (shape, [dtype])");
        return Value(Tensor::rand_uniform(expect_int_array(args[0], "tensor_rand"), parse_opt_dtype(args, 1)));
    });

    def("tensor_randn", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 4) throw RuntimeError("tensor_randn() expects (shape, [mean], [std], [dtype])");
        double mean = (args.size() >= 2 && args[1].is_number()) ? args[1].as_double() : 0.0;
        double std_v = (args.size() >= 3 && args[2].is_number()) ? args[2].as_double() : 1.0;
        DType dt = (args.size() == 4) ? parse_opt_dtype(args, 3) : DType::F64;
        return Value(Tensor::rand_normal(expect_int_array(args[0], "tensor_randn"), mean, std_v, dt));
    });

    def("tensor_param", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("tensor_param() expects (tensor)");
        auto t = std::get<TensorPtr>(args[0].data)->detach();
        t->requires_grad = true;
        return Value(t);
    });

    def("requires_grad", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_tensor() || !args[1].is_bool()) {
            throw RuntimeError("requires_grad() expects (tensor, bool)");
        }
        auto t = std::get<TensorPtr>(args[0].data);
        t->requires_grad = std::get<bool>(args[1].data);
        return Value(t);
    });

    def("shape", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("shape() expects (tensor)");
        auto out = make_array();
        for (int64_t d : std::get<TensorPtr>(args[0].data)->shape) out->emplace_back(d);
        return Value(out);
    });

    def("dtype", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("dtype() expects (tensor)");
        return Value(dtype_name(std::get<TensorPtr>(args[0].data)->dtype));
    });

    def("ndim", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("ndim() expects (tensor)");
        return Value(static_cast<int64_t>(std::get<TensorPtr>(args[0].data)->ndim()));
    });

    def("numel", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("numel() expects (tensor)");
        return Value(static_cast<int64_t>(std::get<TensorPtr>(args[0].data)->numel()));
    });

    def("t_get", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_tensor()) throw RuntimeError("t_get() expects (tensor, indices_array)");
        auto t = std::get<TensorPtr>(args[0].data);
        double v = t->at(expect_int_array(args[1], "t_get"));
        if (t->dtype == DType::I32 || t->dtype == DType::I64) return Value(static_cast<int64_t>(v));
        return Value(v);
    });

    def("t_set", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 3 || !args[0].is_tensor() || !args[2].is_number()) {
            throw RuntimeError("t_set() expects (tensor, indices_array, number)");
        }
        auto t = std::get<TensorPtr>(args[0].data);
        t->set(expect_int_array(args[1], "t_set"), args[2].as_double());
        return Value(t);
    });

    def("to_dtype", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_tensor() || !args[1].is_string()) {
            throw RuntimeError("to_dtype() expects (tensor, dtype_str)");
        }
        return Value(std::get<TensorPtr>(args[0].data)->to_dtype(parse_dtype(std::get<std::string>(args[1].data))));
    });

    def("matmul", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_tensor() || !args[1].is_tensor()) {
            throw RuntimeError("matmul() expects two tensors");
        }
        return Value(tensor_matmul(std::get<TensorPtr>(args[0].data), std::get<TensorPtr>(args[1].data)));
    });

    def("sum", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("sum() expects (tensor)");
        return Value(tensor_sum(std::get<TensorPtr>(args[0].data)));
    });

    def("mean", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("mean() expects (tensor)");
        return Value(tensor_mean(std::get<TensorPtr>(args[0].data)));
    });

    def("sum_axis", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_tensor() || !args[1].is_int()) {
            throw RuntimeError("sum_axis() expects (tensor, axis)");
        }
        return Value(tensor_sum_axis(std::get<TensorPtr>(args[0].data), args[1].as_int()));
    });

    def("max_val", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("max_val() expects (tensor)");
        return Value(tensor_max(std::get<TensorPtr>(args[0].data)));
    });

    def("min_val", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("min_val() expects (tensor)");
        return Value(tensor_min(std::get<TensorPtr>(args[0].data)));
    });

    def("argmax", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 2 || !args[0].is_tensor()) throw RuntimeError("argmax() expects (tensor, [axis])");
        int64_t axis = (args.size() == 2 && args[1].is_int()) ? args[1].as_int() : -1;
        return Value(tensor_argmax(std::get<TensorPtr>(args[0].data), axis));
    });

    def("reshape", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_tensor()) throw RuntimeError("reshape() expects (tensor, new_shape)");
        return Value(tensor_reshape(std::get<TensorPtr>(args[0].data), expect_int_array(args[1], "reshape")));
    });

    def("transpose", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("transpose() expects (tensor)");
        return Value(tensor_transpose(std::get<TensorPtr>(args[0].data)));
    });

    def("t_slice", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 4 || !args[0].is_tensor() || !args[1].is_int() || !args[2].is_int() || !args[3].is_int()) {
            throw RuntimeError("t_slice() expects (tensor, dim, start, end)");
        }
        return Value(tensor_slice(std::get<TensorPtr>(args[0].data), args[1].as_int(), args[2].as_int(), args[3].as_int()));
    });

    def("t_exp", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("t_exp() expects (tensor)");
        return Value(tensor_exp(std::get<TensorPtr>(args[0].data)));
    });

    def("t_log", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("t_log() expects (tensor)");
        return Value(tensor_log(std::get<TensorPtr>(args[0].data)));
    });

    def("t_sqrt", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("t_sqrt() expects (tensor)");
        return Value(tensor_sqrt(std::get<TensorPtr>(args[0].data)));
    });

    def("t_tanh", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("t_tanh() expects (tensor)");
        return Value(tensor_tanh(std::get<TensorPtr>(args[0].data)));
    });

    def("t_relu", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("t_relu() expects (tensor)");
        return Value(tensor_relu(std::get<TensorPtr>(args[0].data)));
    });

    def("t_sigmoid", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("t_sigmoid() expects (tensor)");
        return Value(tensor_sigmoid(std::get<TensorPtr>(args[0].data)));
    });

    def("t_softmax", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("t_softmax() expects (tensor)");
        return Value(tensor_softmax(std::get<TensorPtr>(args[0].data)));
    });

    // --- Autograd Builtins ---
    def("backward", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("backward() expects (scalar_tensor)");
        tensor_backward(std::get<TensorPtr>(args[0].data));
        return Value{};
    });

    def("grad", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("grad() expects (tensor)");
        return Value(std::get<TensorPtr>(args[0].data)->grad_tensor());
    });

    def("zero_grad", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("zero_grad() expects (tensor)");
        std::get<TensorPtr>(args[0].data)->zero_grad();
        return Value{};
    });

    def("detach", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_tensor()) throw RuntimeError("detach() expects (tensor)");
        return Value(std::get<TensorPtr>(args[0].data)->detach());
    });

    // --- Dataset Builtins ---
    def("dataset_from", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 3 || !args[0].is_tensor() || !args[1].is_tensor()) {
            throw RuntimeError("dataset_from() expects (features_tensor, labels_tensor, [col_names])");
        }
        std::vector<std::string> cols;
        if (args.size() == 3) {
            if (!args[2].is_array()) throw RuntimeError("dataset_from() col_names must be an array of strings");
            for (const auto& c : *std::get<ArrayPtr>(args[2].data)) {
                if (!c.is_string()) throw RuntimeError("dataset_from() col_names must be strings");
                cols.push_back(std::get<std::string>(c.data));
            }
        }
        return Value(DatasetValue::from_tensors(std::get<TensorPtr>(args[0].data), std::get<TensorPtr>(args[1].data), std::move(cols)));
    });

    def("dataset_load_csv", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 3 || !args[0].is_string()) {
            throw RuntimeError("dataset_load_csv() expects (path, [has_header], [label_col])");
        }
        bool has_header = true;
        if (args.size() >= 2) {
            if (!args[1].is_bool()) {
                throw RuntimeError("dataset_load_csv(): has_header must be a bool");
            }
            has_header = std::get<bool>(args[1].data);
        }
        int64_t label_col = -1;
        if (args.size() >= 3) {
            if (!args[2].is_int()) {
                throw RuntimeError("dataset_load_csv(): label_col must be an integer");
            }
            label_col = std::get<int64_t>(args[2].data);
        }
        return Value(DatasetValue::load_csv(std::get<std::string>(args[0].data), has_header, label_col));
    });

    def("dataset_columns", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_dataset()) throw RuntimeError("dataset_columns() expects (dataset)");
        auto out = make_array();
        for (const auto& c : std::get<DatasetPtr>(args[0].data)->columns) out->emplace_back(c);
        return Value(out);
    });

    def("dataset_column", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_dataset()) throw RuntimeError("dataset_column() expects (dataset, name_or_index)");
        auto ds = std::get<DatasetPtr>(args[0].data);
        if (args[1].is_string()) return Value(ds->get_column(std::get<std::string>(args[1].data)));
        if (args[1].is_int()) return Value(ds->get_column_by_index(args[1].as_int()));
        throw RuntimeError("dataset_column() second argument must be string or int");
    });

    def("dataset_row", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_dataset() || !args[1].is_int()) {
            throw RuntimeError("dataset_row() expects (dataset, row_index)");
        }
        auto pair = std::get<DatasetPtr>(args[0].data)->get_row(args[1].as_int());
        auto out = make_array();
        out->emplace_back(pair.first);
        out->emplace_back(pair.second);
        return Value(out);
    });

    def("dataset_normalize", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_dataset()) throw RuntimeError("dataset_normalize() expects (dataset)");
        return Value(std::get<DatasetPtr>(args[0].data)->normalize());
    });

    def("dataset_split", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 3 || !args[0].is_dataset() || !args[1].is_number()) {
            throw RuntimeError("dataset_split() expects (dataset, train_ratio, [seed])");
        }
        uint64_t seed = (args.size() == 3 && args[2].is_int()) ? static_cast<uint64_t>(args[2].as_int()) : 42ULL;
        auto pair = std::get<DatasetPtr>(args[0].data)->split(args[1].as_double(), seed);
        auto out = make_array();
        out->emplace_back(pair.first);
        out->emplace_back(pair.second);
        return Value(out);
    });

    def("dataset_batches", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 4 || !args[0].is_dataset() || !args[1].is_int()) {
            throw RuntimeError("dataset_batches() expects (dataset, batch_size, [shuffle], [seed])");
        }
        bool shuffle = (args.size() >= 3 && args[2].is_bool()) ? std::get<bool>(args[2].data) : false;
        uint64_t seed = (args.size() == 4 && args[3].is_int()) ? static_cast<uint64_t>(args[3].as_int()) : 42ULL;
        auto batches = std::get<DatasetPtr>(args[0].data)->batches(args[1].as_int(), shuffle, seed);
        auto out = make_array();
        for (auto& b : batches) {
            auto pair = make_array();
            pair->emplace_back(b.first);
            pair->emplace_back(b.second);
            out->emplace_back(pair);
        }
        return Value(out);
    });

    // --- Neural Network, Loss & Optimizer Builtins ---
    def("layer_linear", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_int() || !args[1].is_int()) {
            throw RuntimeError("layer_linear() expects (in_features, out_features)");
        }
        return Value(std::make_shared<Layer>(Layer::make_linear(args[0].as_int(), args[1].as_int())));
    });

    def("layer_relu", [](const std::vector<Value>& args) -> Value {
        if (!args.empty()) throw RuntimeError("layer_relu() takes no arguments");
        return Value(std::make_shared<Layer>(Layer::make_activation(LayerKind::ReLU)));
    });

    def("layer_sigmoid", [](const std::vector<Value>& args) -> Value {
        if (!args.empty()) throw RuntimeError("layer_sigmoid() takes no arguments");
        return Value(std::make_shared<Layer>(Layer::make_activation(LayerKind::Sigmoid)));
    });

    def("layer_tanh", [](const std::vector<Value>& args) -> Value {
        if (!args.empty()) throw RuntimeError("layer_tanh() takes no arguments");
        return Value(std::make_shared<Layer>(Layer::make_activation(LayerKind::Tanh)));
    });

    def("layer_softmax", [](const std::vector<Value>& args) -> Value {
        if (!args.empty()) throw RuntimeError("layer_softmax() takes no arguments");
        return Value(std::make_shared<Layer>(Layer::make_activation(LayerKind::Softmax)));
    });

    def("nn_sequential", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 2 || !args[0].is_array()) {
            throw RuntimeError("nn_sequential() expects (layers_array, [name])");
        }
        std::vector<Layer> layers;
        for (const auto& lv : *std::get<ArrayPtr>(args[0].data)) {
            if (!lv.is_layer()) throw RuntimeError("nn_sequential() array elements must be layers");
            layers.push_back(*std::get<LayerPtr>(lv.data));
        }
        std::string name = (args.size() == 2 && args[1].is_string()) ? std::get<std::string>(args[1].data) : "Sequential";
        return Value(ModelValue::create(std::move(name), std::move(layers)));
    });

    def("forward", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_model() || !args[1].is_tensor()) {
            throw RuntimeError("forward() expects (model, input_tensor)");
        }
        return Value(std::get<ModelPtr>(args[0].data)->forward(std::get<TensorPtr>(args[1].data)));
    });

    def("parameters", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_model()) throw RuntimeError("parameters() expects (model)");
        auto out = make_array();
        for (const auto& p : std::get<ModelPtr>(args[0].data)->parameters()) out->emplace_back(p);
        return Value(out);
    });

    def("mse_loss", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_tensor() || !args[1].is_tensor()) {
            throw RuntimeError("mse_loss() expects (prediction_tensor, target_tensor)");
        }
        return Value(tensor_mse_loss(std::get<TensorPtr>(args[0].data), std::get<TensorPtr>(args[1].data)));
    });

    def("cross_entropy_loss", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_tensor() || !args[1].is_tensor()) {
            throw RuntimeError("cross_entropy_loss() expects (logits_tensor, target_indices_tensor)");
        }
        return Value(tensor_cross_entropy_loss(std::get<TensorPtr>(args[0].data), std::get<TensorPtr>(args[1].data)));
    });

    def("sgd", [](const std::vector<Value>& args) -> Value {
        if (args.size() < 2 || args.size() > 3 || !args[0].is_array() || !args[1].is_number()) {
            throw RuntimeError("sgd() expects (params_array, lr, [momentum])");
        }
        std::vector<TensorPtr> ps;
        for (const auto& v : *std::get<ArrayPtr>(args[0].data)) {
            if (!v.is_tensor()) throw RuntimeError("sgd() params must be tensors");
            ps.push_back(std::get<TensorPtr>(v.data));
        }
        double mom = (args.size() == 3 && args[2].is_number()) ? args[2].as_double() : 0.0;
        return Value(OptimizerValue::make_sgd(std::move(ps), args[1].as_double(), mom));
    });

    def("adam", [](const std::vector<Value>& args) -> Value {
        if (args.empty() || args.size() > 5 || !args[0].is_array()) {
            throw RuntimeError("adam() expects (params_array, [lr], [beta1], [beta2], [eps])");
        }
        std::vector<TensorPtr> ps;
        for (const auto& v : *std::get<ArrayPtr>(args[0].data)) {
            if (!v.is_tensor()) throw RuntimeError("adam() params must be tensors");
            ps.push_back(std::get<TensorPtr>(v.data));
        }
        double lr = (args.size() >= 2 && args[1].is_number()) ? args[1].as_double() : 0.001;
        double b1 = (args.size() >= 3 && args[2].is_number()) ? args[2].as_double() : 0.9;
        double b2 = (args.size() >= 4 && args[3].is_number()) ? args[3].as_double() : 0.999;
        double eps = (args.size() == 5 && args[4].is_number()) ? args[4].as_double() : 1e-8;
        return Value(OptimizerValue::make_adam(std::move(ps), lr, b1, b2, eps));
    });

    def("step", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_optimizer()) throw RuntimeError("step() expects (optimizer)");
        std::get<OptimizerPtr>(args[0].data)->step();
        return Value{};
    });

    def("opt_zero_grad", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_optimizer()) throw RuntimeError("opt_zero_grad() expects (optimizer)");
        std::get<OptimizerPtr>(args[0].data)->zero_grad();
        return Value{};
    });

    def("accuracy", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_tensor() || !args[1].is_tensor()) {
            throw RuntimeError("accuracy() expects (logits_2d, target_indices)");
        }
        auto preds = tensor_argmax(std::get<TensorPtr>(args[0].data), 1);
        auto targets = std::get<TensorPtr>(args[1].data);
        if (preds->numel() != targets->numel()) {
            throw RuntimeError("accuracy() batch size mismatch");
        }
        size_t correct = 0;
        for (size_t i = 0; i < preds->numel(); ++i) {
            if (static_cast<int64_t>(preds->get_flat(i)) == static_cast<int64_t>(targets->get_flat(i))) {
                ++correct;
            }
        }
        return Value(static_cast<double>(correct) / static_cast<double>(preds->numel()));
    });

    // --- Model Persistence Builtins ---
    def("save_model", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 2 || !args[0].is_model() || !args[1].is_string()) {
            throw RuntimeError("save_model() expects (model, file_path)");
        }
        save_model_binary(std::get<ModelPtr>(args[0].data), std::get<std::string>(args[1].data));
        return Value{};
    });

    def("load_model", [](const std::vector<Value>& args) -> Value {
        if (args.size() != 1 || !args[0].is_string()) {
            throw RuntimeError("load_model() expects (file_path)");
        }
        return Value(load_model_binary(std::get<std::string>(args[0].data)));
    });

    register_v2_builtins(globals);
    register_v4_builtins(globals);
}

} // namespace rex

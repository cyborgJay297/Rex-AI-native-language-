#include "runtime/tensor.hpp"
#include "runtime/cpu_backend.hpp"
#include "runtime/int_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace rex {

namespace {
std::mt19937_64& rng_engine() {
    static std::mt19937_64 gen(42);
    return gen;
}

std::atomic<size_t> g_live_tensor_bytes{0};
std::atomic<size_t> g_peak_tensor_bytes{0};
thread_local bool g_grad_enabled = true;

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}
float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}
float f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) u = sign;
    else if (exp == 31) u = sign | 0x7F800000u | (mant << 13);
    else u = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void record_alloc_bytes(size_t b) {
    size_t cur = g_live_tensor_bytes.fetch_add(b, std::memory_order_relaxed) + b;
    size_t prev_peak = g_peak_tensor_bytes.load(std::memory_order_relaxed);
    while (cur > prev_peak &&
           !g_peak_tensor_bytes.compare_exchange_weak(prev_peak, cur, std::memory_order_relaxed)) {
    }
}

void record_free_bytes(size_t b) {
    g_live_tensor_bytes.fetch_sub(b, std::memory_order_relaxed);
}

std::vector<int64_t> compute_contiguous_strides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] =
            strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
    }
    return strides;
}

size_t compute_numel_checked(const std::vector<int64_t>& shape) {
    return safe_shape_numel(shape);
}

template <typename IntT>
IntT checked_double_to_int(double v, DType dt) {
    if constexpr (std::is_same_v<IntT, int64_t>) {
        int64_t out = 0;
        if (!checked_double_to_i64(v, out)) {
            throw std::runtime_error("Integer overflow/underflow for tensor dtype '" + std::string(dtype_name(dt)) + "'");
        }
        return out;
    } else if constexpr (std::is_same_v<IntT, uint64_t>) {
        uint64_t out = 0;
        if (!checked_double_to_u64(v, out)) {
            throw std::runtime_error("Integer overflow/underflow for tensor dtype '" + std::string(dtype_name(dt)) + "'");
        }
        return out;
    } else {
        if (!std::isfinite(v)) {
            throw std::runtime_error("Integer overflow/underflow for tensor dtype '" + std::string(dtype_name(dt)) + "'");
        }
        double t = std::trunc(v);
        if (t < static_cast<double>(std::numeric_limits<IntT>::min()) ||
            t > static_cast<double>(std::numeric_limits<IntT>::max())) {
            throw std::runtime_error("Integer overflow/underflow for tensor dtype '" + std::string(dtype_name(dt)) + "'");
        }
        return static_cast<IntT>(t);
    }
}

double cast_scalar(double v, DType dt) {
    switch (dt) {
        case DType::Bool: return (v != 0.0) ? 1.0 : 0.0;
        case DType::I8: return static_cast<double>(checked_double_to_int<int8_t>(v, dt));
        case DType::U8: return static_cast<double>(checked_double_to_int<uint8_t>(v, dt));
        case DType::I16: return static_cast<double>(checked_double_to_int<int16_t>(v, dt));
        case DType::U16: return static_cast<double>(checked_double_to_int<uint16_t>(v, dt));
        case DType::I32: return static_cast<double>(checked_double_to_int<int32_t>(v, dt));
        case DType::U32: return static_cast<double>(checked_double_to_int<uint32_t>(v, dt));
        case DType::I64: return static_cast<double>(checked_double_to_int<int64_t>(v, dt));
        case DType::U64: return static_cast<double>(checked_double_to_int<uint64_t>(v, dt));
        case DType::F16: return static_cast<double>(f16_to_f32(f32_to_f16(static_cast<float>(v))));
        case DType::BF16: return static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(v))));
        case DType::F32: return static_cast<double>(static_cast<float>(v));
        case DType::F64: return v;
    }
    return v;
}

DType promote_dtype(DType a, DType b) {
    if (a == b) return a;
    if (dtype_is_float(a) || dtype_is_float(b)) {
        if (a == DType::F64 || b == DType::F64) return DType::F64;
        if (a == DType::I64 || b == DType::I64 || a == DType::U64 || b == DType::U64) return DType::F64;
        return DType::F32;
    }
    auto is_unsigned = [](DType d) {
        return d == DType::Bool || d == DType::U8 || d == DType::U16 || d == DType::U32 || d == DType::U64;
    };
    if (a == DType::U64 || b == DType::U64) {
        return (is_unsigned(a) && is_unsigned(b)) ? DType::U64 : DType::I64;
    }
    if (a == DType::I64 || b == DType::I64) return DType::I64;
    if (a == DType::U32 || b == DType::U32) {
        return (is_unsigned(a) && is_unsigned(b)) ? DType::U32 : DType::I64;
    }
    return DType::I32;
}

TensorPtr make_cpu_tensor(const std::vector<int64_t>& shape, DType dt, bool req_grad) {
    if (req_grad && !dtype_is_float(dt)) {
        throw std::runtime_error("Only floating-point tensors (f32, f64) can require gradients");
    }
    size_t n = compute_numel_checked(shape);
    auto t = std::make_shared<Tensor>();
    t->shape = shape;
    t->strides = compute_contiguous_strides(shape);
    t->offset = 0;
    t->numel_cached = n;
    t->dtype = dt;
    t->storage = std::make_shared<TensorBuffer>(dt, n);
    t->device = DeviceSpec{BackendKind::CPU, 0};
    bool eff_grad = req_grad && g_grad_enabled;
    t->requires_grad = eff_grad;
    if (eff_grad) {
        t->grad_storage = std::make_shared<TensorBuffer>(dt, n);
    }
    return t;
}

} // namespace

std::vector<int64_t> broadcast_shapes(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    size_t nd = std::max(a.size(), b.size());
    std::vector<int64_t> out(nd, 1);
    for (size_t i = 0; i < nd; ++i) {
        int64_t da = (i < nd - a.size()) ? 1 : a[i - (nd - a.size())];
        int64_t db = (i < nd - b.size()) ? 1 : b[i - (nd - b.size())];
        if (da != db && da != 1 && db != 1) {
            throw std::runtime_error("Incompatible tensor shapes for broadcasting");
        }
        out[i] = std::max(da, db);
    }
    return out;
}

size_t broadcast_flat_index(size_t out_flat,
                            const std::vector<int64_t>& out_shape,
                            const std::vector<int64_t>& out_strides,
                            const TensorPtr& t) {
    size_t nd_out = out_shape.size();
    size_t nd_t = t->shape.size();
    size_t rem = out_flat;
    size_t phys = t->offset;
    for (size_t i = 0; i < nd_out; ++i) {
        int64_t coord = static_cast<int64_t>(rem / static_cast<size_t>(out_strides[i]));
        rem %= static_cast<size_t>(out_strides[i]);
        if (i >= nd_out - nd_t) {
            size_t ti = i - (nd_out - nd_t);
            int64_t tc = (t->shape[ti] == 1) ? 0 : coord;
            phys += static_cast<size_t>(tc * t->strides[ti]);
        }
    }
    return phys;
}

std::string dtype_name(DType dt) {
    switch (dt) {
        case DType::Bool: return "bool";
        case DType::I8: return "i8";
        case DType::U8: return "u8";
        case DType::I16: return "i16";
        case DType::U16: return "u16";
        case DType::I32: return "i32";
        case DType::U32: return "u32";
        case DType::I64: return "i64";
        case DType::U64: return "u64";
        case DType::F16: return "f16";
        case DType::BF16: return "bf16";
        case DType::F32: return "f32";
        case DType::F64: return "f64";
    }
    return "f64";
}

DType parse_dtype(const std::string& name) {
    if (name == "bool") return DType::Bool;
    if (name == "i8") return DType::I8;
    if (name == "u8") return DType::U8;
    if (name == "i16") return DType::I16;
    if (name == "u16") return DType::U16;
    if (name == "i32") return DType::I32;
    if (name == "u32") return DType::U32;
    if (name == "i64") return DType::I64;
    if (name == "u64") return DType::U64;
    if (name == "f16") return DType::F16;
    if (name == "bf16") return DType::BF16;
    if (name == "f32") return DType::F32;
    if (name == "f64") return DType::F64;
    throw std::runtime_error("Unsupported tensor dtype '" + name + "'");
}

size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::Bool:
        case DType::I8:
        case DType::U8: return 1;
        case DType::I16:
        case DType::U16:
        case DType::F16:
        case DType::BF16: return 2;
        case DType::I32:
        case DType::U32:
        case DType::F32: return 4;
        case DType::I64:
        case DType::U64:
        case DType::F64: return 8;
    }
    return 8;
}

bool dtype_is_float(DType dt) {
    return dt == DType::F16 || dt == DType::BF16 || dt == DType::F32 || dt == DType::F64;
}

bool rex_grad_enabled() { return g_grad_enabled; }
void rex_set_grad_enabled(bool enabled) { g_grad_enabled = enabled; }

size_t rex_live_tensor_bytes() {
    return g_live_tensor_bytes.load(std::memory_order_relaxed);
}

size_t rex_peak_tensor_bytes() {
    return g_peak_tensor_bytes.load(std::memory_order_relaxed);
}

void rex_reset_peak_tensor_bytes() {
    g_peak_tensor_bytes.store(g_live_tensor_bytes.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

size_t safe_shape_numel(const std::vector<int64_t>& shape) {
    size_t n = 1;
    for (int64_t d : shape) {
        if (d < 0) throw std::runtime_error("Tensor dimension cannot be negative");
        size_t ud = static_cast<size_t>(d);
        if (ud != 0 && n > std::numeric_limits<size_t>::max() / ud) {
            throw std::runtime_error("Tensor shape overflows size_t");
        }
        n *= ud;
    }
    return n;
}

TensorBuffer::TensorBuffer(DType dt, size_t n) : dtype(dt), count(n) {
    size_t elem_sz = dtype_size(dt);
    if (n > std::numeric_limits<size_t>::max() / elem_sz) {
        throw std::runtime_error("Tensor byte allocation overflows size_t");
    }
    size_t bytes_needed = n * elem_sz;
    raw.assign(bytes_needed, 0);
    record_alloc_bytes(bytes_needed);
}

TensorBuffer::~TensorBuffer() {
    record_free_bytes(raw.size());
}

double TensorBuffer::get(size_t idx) const {
    if (idx >= count) throw std::runtime_error("TensorBuffer index out of bounds");
    switch (dtype) {
        case DType::Bool: return ptr<uint8_t>()[idx] ? 1.0 : 0.0;
        case DType::I8: return static_cast<double>(ptr<int8_t>()[idx]);
        case DType::U8: return static_cast<double>(ptr<uint8_t>()[idx]);
        case DType::I16: return static_cast<double>(ptr<int16_t>()[idx]);
        case DType::U16: return static_cast<double>(ptr<uint16_t>()[idx]);
        case DType::I32: return static_cast<double>(ptr<int32_t>()[idx]);
        case DType::U32: return static_cast<double>(ptr<uint32_t>()[idx]);
        case DType::I64: return static_cast<double>(ptr<int64_t>()[idx]);
        case DType::U64: return static_cast<double>(ptr<uint64_t>()[idx]);
        case DType::F16: return static_cast<double>(f16_to_f32(ptr<uint16_t>()[idx]));
        case DType::BF16: return static_cast<double>(bf16_to_f32(ptr<uint16_t>()[idx]));
        case DType::F32: return static_cast<double>(ptr<float>()[idx]);
        case DType::F64: return ptr<double>()[idx];
    }
    return 0.0;
}

void TensorBuffer::set(size_t idx, double val) {
    if (idx >= count) throw std::runtime_error("TensorBuffer index out of bounds");
    switch (dtype) {
        case DType::Bool: ptr<uint8_t>()[idx] = (val != 0.0) ? 1 : 0; break;
        case DType::I8: ptr<int8_t>()[idx] = checked_double_to_int<int8_t>(val, dtype); break;
        case DType::U8: ptr<uint8_t>()[idx] = checked_double_to_int<uint8_t>(val, dtype); break;
        case DType::I16: ptr<int16_t>()[idx] = checked_double_to_int<int16_t>(val, dtype); break;
        case DType::U16: ptr<uint16_t>()[idx] = checked_double_to_int<uint16_t>(val, dtype); break;
        case DType::I32: ptr<int32_t>()[idx] = checked_double_to_int<int32_t>(val, dtype); break;
        case DType::U32: ptr<uint32_t>()[idx] = checked_double_to_int<uint32_t>(val, dtype); break;
        case DType::I64: ptr<int64_t>()[idx] = checked_double_to_int<int64_t>(val, dtype); break;
        case DType::U64: ptr<uint64_t>()[idx] = checked_double_to_int<uint64_t>(val, dtype); break;
        case DType::F16: ptr<uint16_t>()[idx] = f32_to_f16(static_cast<float>(val)); break;
        case DType::BF16: ptr<uint16_t>()[idx] = f32_to_bf16(static_cast<float>(val)); break;
        case DType::F32: ptr<float>()[idx] = static_cast<float>(val); break;
        case DType::F64: ptr<double>()[idx] = val; break;
    }
}

void TensorBuffer::add(size_t idx, double delta) {
    if (idx >= count) throw std::runtime_error("TensorBuffer index out of bounds");
    switch (dtype) {
        case DType::F32: ptr<float>()[idx] += static_cast<float>(delta); break;
        case DType::F64: ptr<double>()[idx] += delta; break;
        case DType::I64: {
            int64_t d = checked_double_to_int<int64_t>(delta, dtype);
            int64_t sum = 0;
            if (!checked_i64_add(ptr<int64_t>()[idx], d, sum)) {
                throw std::runtime_error("Integer overflow/underflow for tensor dtype 'i64'");
            }
            ptr<int64_t>()[idx] = sum;
            break;
        }
        default: set(idx, get(idx) + delta); break;
    }
}

void TensorBuffer::fill_zero() {
    std::fill(raw.begin(), raw.end(), uint8_t{0});
}

void set_rng_seed(uint64_t seed) {
    rng_engine().seed(seed);
}

TensorPtr Tensor::zeros(const std::vector<int64_t>& shape, DType dt, bool req_grad) {
    return make_cpu_tensor(shape, dt, req_grad);
}

TensorPtr Tensor::ones(const std::vector<int64_t>& shape, DType dt, bool req_grad) {
    return full(shape, 1.0, dt, req_grad);
}

TensorPtr Tensor::full(const std::vector<int64_t>& shape, double val, DType dt, bool req_grad) {
    auto t = make_cpu_tensor(shape, dt, req_grad);
    double cv = cast_scalar(val, dt);
    for (size_t i = 0; i < t->numel(); ++i) {
        t->storage->set(i, cv);
    }
    return t;
}

namespace {
template <typename IntT>
IntT checked_i64_to_int(int64_t v, DType dt) {
    if constexpr (std::is_signed_v<IntT>) {
        if (v < static_cast<int64_t>(std::numeric_limits<IntT>::min()) ||
            v > static_cast<int64_t>(std::numeric_limits<IntT>::max())) {
            throw std::runtime_error("Integer overflow/underflow for tensor dtype '" + std::string(dtype_name(dt)) + "'");
        }
        return static_cast<IntT>(v);
    } else {
        if (v < 0 || static_cast<uint64_t>(v) > static_cast<uint64_t>(std::numeric_limits<IntT>::max())) {
            throw std::runtime_error("Integer overflow/underflow for tensor dtype '" + std::string(dtype_name(dt)) + "'");
        }
        return static_cast<IntT>(v);
    }
}

void write_i64_elem(TensorBuffer& buf, size_t idx, int64_t val) {
    switch (buf.dtype) {
        case DType::Bool: buf.ptr<uint8_t>()[idx] = (val != 0) ? 1 : 0; break;
        case DType::I8: buf.ptr<int8_t>()[idx] = checked_i64_to_int<int8_t>(val, buf.dtype); break;
        case DType::U8: buf.ptr<uint8_t>()[idx] = checked_i64_to_int<uint8_t>(val, buf.dtype); break;
        case DType::I16: buf.ptr<int16_t>()[idx] = checked_i64_to_int<int16_t>(val, buf.dtype); break;
        case DType::U16: buf.ptr<uint16_t>()[idx] = checked_i64_to_int<uint16_t>(val, buf.dtype); break;
        case DType::I32: buf.ptr<int32_t>()[idx] = checked_i64_to_int<int32_t>(val, buf.dtype); break;
        case DType::U32: buf.ptr<uint32_t>()[idx] = checked_i64_to_int<uint32_t>(val, buf.dtype); break;
        case DType::I64: buf.ptr<int64_t>()[idx] = val; break;
        case DType::U64: buf.ptr<uint64_t>()[idx] = checked_i64_to_int<uint64_t>(val, buf.dtype); break;
        default: buf.set(idx, static_cast<double>(val)); break;
    }
}

int64_t read_i64_elem(const TensorBuffer& buf, size_t idx) {
    switch (buf.dtype) {
        case DType::Bool: return buf.ptr<uint8_t>()[idx] ? 1 : 0;
        case DType::I8: return buf.ptr<int8_t>()[idx];
        case DType::U8: return buf.ptr<uint8_t>()[idx];
        case DType::I16: return buf.ptr<int16_t>()[idx];
        case DType::U16: return buf.ptr<uint16_t>()[idx];
        case DType::I32: return buf.ptr<int32_t>()[idx];
        case DType::U32: return static_cast<int64_t>(buf.ptr<uint32_t>()[idx]);
        case DType::I64: return buf.ptr<int64_t>()[idx];
        case DType::U64: {
            uint64_t u = buf.ptr<uint64_t>()[idx];
            if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                throw std::runtime_error("Integer overflow/underflow for tensor dtype 'i64'");
            }
            return static_cast<int64_t>(u);
        }
        default: return static_cast<int64_t>(buf.get(idx));
    }
}

uint64_t read_u64_elem(const TensorBuffer& buf, size_t idx) {
    int64_t v = (buf.dtype == DType::U64) ? 0 : read_i64_elem(buf, idx);
    if (buf.dtype == DType::U64) return buf.ptr<uint64_t>()[idx];
    if (v < 0) throw std::runtime_error("Integer overflow/underflow for tensor dtype 'u64'");
    return static_cast<uint64_t>(v);
}

enum class IntBinOp { Add, Sub, Mul, Div };

TensorPtr int_binary_op(const TensorPtr& a_in, const TensorPtr& b_in, IntBinOp op) {
    if (a_in->device != b_in->device) {
        throw std::runtime_error("Tensors must reside on the same device (" +
                                 a_in->device.to_string() + " vs " + b_in->device.to_string() + ")");
    }
    auto a = a_in->contiguous();
    auto b = b_in->contiguous();
    auto out_shape = broadcast_shapes(a->shape, b->shape);
    DType out_dt = promote_dtype(a->dtype, b->dtype);
    auto out = make_cpu_tensor(out_shape, out_dt, false);
    const size_t n = out->numel();
    for (size_t i = 0; i < n; ++i) {
        size_t ia = broadcast_flat_index(i, out_shape, out->strides, a);
        size_t ib = broadcast_flat_index(i, out_shape, out->strides, b);
        if (out_dt == DType::U64) {
            uint64_t lhs = read_u64_elem(*a->storage, ia);
            uint64_t rhs = read_u64_elem(*b->storage, ib);
            uint64_t res = 0;
            bool ok = true;
            switch (op) {
                case IntBinOp::Add: ok = checked_u64_add(lhs, rhs, res); break;
                case IntBinOp::Sub: ok = checked_u64_sub(lhs, rhs, res); break;
                case IntBinOp::Mul: ok = checked_u64_mul(lhs, rhs, res); break;
                case IntBinOp::Div:
                    if (rhs == 0) throw std::runtime_error("Division by zero in tensor division");
                    res = lhs / rhs;
                    break;
            }
            if (!ok) throw std::runtime_error("Integer overflow/underflow for tensor dtype 'u64'");
            out->storage->ptr<uint64_t>()[i] = res;
        } else {
            int64_t lhs = read_i64_elem(*a->storage, ia);
            int64_t rhs = read_i64_elem(*b->storage, ib);
            int64_t res = 0;
            bool ok = true;
            switch (op) {
                case IntBinOp::Add: ok = checked_i64_add(lhs, rhs, res); break;
                case IntBinOp::Sub: ok = checked_i64_sub(lhs, rhs, res); break;
                case IntBinOp::Mul: ok = checked_i64_mul(lhs, rhs, res); break;
                case IntBinOp::Div:
                    if (rhs == 0) throw std::runtime_error("Division by zero in tensor division");
                    ok = checked_i64_div(lhs, rhs, res);
                    break;
            }
            if (!ok) throw std::runtime_error("Integer overflow/underflow for tensor dtype '" + std::string(dtype_name(out_dt)) + "'");
            write_i64_elem(*out->storage, i, res);
        }
    }
    return out;
}
} // namespace

TensorPtr Tensor::full_i64(const std::vector<int64_t>& shape, int64_t val, DType dt) {
    auto t = make_cpu_tensor(shape, dt, false);
    for (size_t i = 0; i < t->numel(); ++i) {
        write_i64_elem(*t->storage, i, val);
    }
    return t;
}

TensorPtr Tensor::from_flat(const std::vector<int64_t>& shape, const std::vector<double>& data, DType dt, bool req_grad) {
    size_t n = compute_numel_checked(shape);
    if (data.size() != n) {
        throw std::runtime_error("Tensor data length (" + std::to_string(data.size()) +
                                 ") does not match shape size (" + std::to_string(n) + ")");
    }
    auto t = make_cpu_tensor(shape, dt, req_grad);
    for (size_t i = 0; i < n; ++i) {
        t->storage->set(i, data[i]);
    }
    return t;
}

TensorPtr Tensor::arange(double start, double end, double step, DType dt) {
    if (step == 0.0) throw std::runtime_error("tensor_arange step cannot be 0");
    std::vector<double> vals;
    if (step > 0) {
        for (double x = start; x < end; x += step) vals.push_back(x);
    } else {
        for (double x = start; x > end; x += step) vals.push_back(x);
    }
    return from_flat({static_cast<int64_t>(vals.size())}, vals, dt, false);
}

TensorPtr Tensor::rand_uniform(const std::vector<int64_t>& shape, DType dt, bool req_grad) {
    auto t = make_cpu_tensor(shape, dt, req_grad);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < t->numel(); ++i) {
        t->storage->set(i, dist(rng_engine()));
    }
    return t;
}

TensorPtr Tensor::rand_normal(const std::vector<int64_t>& shape, double mean, double std_dev, DType dt, bool req_grad) {
    auto t = make_cpu_tensor(shape, dt, req_grad);
    std::normal_distribution<double> dist(mean, std_dev);
    for (size_t i = 0; i < t->numel(); ++i) {
        t->storage->set(i, dist(rng_engine()));
    }
    return t;
}

TensorPtr Tensor::kaiming_uniform(const std::vector<int64_t>& shape, DType dt, bool req_grad) {
    int64_t fan_in = shape.empty() ? 1 : shape.front();
    if (shape.size() >= 2) {
        fan_in = shape[0];
        if (shape.size() == 4) {
            fan_in = shape[1] * shape[2] * shape[3];
        }
    }
    double bound = std::sqrt(6.0 / static_cast<double>(std::max<int64_t>(1, fan_in)));
    auto t = make_cpu_tensor(shape, dt, req_grad);
    std::uniform_real_distribution<double> dist(-bound, bound);
    for (size_t i = 0; i < t->numel(); ++i) {
        t->storage->set(i, dist(rng_engine()));
    }
    return t;
}

TensorPtr Tensor::xavier_uniform(const std::vector<int64_t>& shape, DType dt, bool req_grad) {
    int64_t fan_in = shape.size() >= 1 ? shape[0] : 1;
    int64_t fan_out = shape.size() >= 2 ? shape[1] : 1;
    double bound = std::sqrt(6.0 / static_cast<double>(std::max<int64_t>(1, fan_in + fan_out)));
    auto t = make_cpu_tensor(shape, dt, req_grad);
    std::uniform_real_distribution<double> dist(-bound, bound);
    for (size_t i = 0; i < t->numel(); ++i) {
        t->storage->set(i, dist(rng_engine()));
    }
    return t;
}

bool Tensor::is_contiguous() const {
    if (offset != 0) return false;
    auto expected = compute_contiguous_strides(shape);
    return strides == expected;
}

TensorPtr Tensor::contiguous() const {
    if (device.backend != BackendKind::CPU) {
        return to_device(DeviceSpec{BackendKind::CPU, 0});
    }
    if (is_contiguous() && storage && storage->count == numel_cached) {
        return std::const_pointer_cast<Tensor>(shared_from_this());
    }
    auto out = make_cpu_tensor(shape, dtype, requires_grad);
    if (dtype == DType::I64) {
        for (size_t i = 0; i < numel_cached; ++i) {
            out->storage->ptr<int64_t>()[i] = storage->ptr<int64_t>()[logical_to_physical(i)];
        }
    } else if (dtype == DType::U64) {
        for (size_t i = 0; i < numel_cached; ++i) {
            out->storage->ptr<uint64_t>()[i] = storage->ptr<uint64_t>()[logical_to_physical(i)];
        }
    } else {
        for (size_t i = 0; i < numel_cached; ++i) {
            out->storage->set(i, get_flat(i));
        }
    }
    if (out->grad_storage && grad_storage) {
        for (size_t i = 0; i < numel_cached; ++i) {
            out->grad_storage->set(i, grad_get_flat(i));
        }
    }
    if (out->requires_grad) {
        auto parent = std::const_pointer_cast<Tensor>(shared_from_this());
        auto node = std::make_shared<GradNode>();
        node->inputs = {parent};
        node->backward_fn = [parent](const TensorPtr& grad) {
            parent->ensure_grad();
            for (size_t i = 0; i < grad->numel(); ++i) {
                parent->grad_add_flat(i, grad->get_flat(i));
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

size_t Tensor::physical_index(const std::vector<int64_t>& indices) const {
    if (indices.size() != shape.size()) {
        throw std::runtime_error("Index rank (" + std::to_string(indices.size()) +
                                 ") does not match tensor rank (" + std::to_string(shape.size()) + ")");
    }
    size_t idx = offset;
    for (size_t i = 0; i < shape.size(); ++i) {
        int64_t k = indices[i];
        if (k < 0) k += shape[i];
        if (k < 0 || k >= shape[i]) {
            throw std::runtime_error("Tensor index out of bounds at axis " + std::to_string(i));
        }
        idx += static_cast<size_t>(k * strides[i]);
    }
    return idx;
}

size_t Tensor::logical_to_physical(size_t logical_idx) const {
    if (logical_idx >= numel_cached) {
        throw std::runtime_error("Logical tensor index out of bounds");
    }
    if (is_contiguous()) return logical_idx;
    size_t phys = offset;
    size_t rem = logical_idx;
    auto cstrides = compute_contiguous_strides(shape);
    for (size_t i = 0; i < shape.size(); ++i) {
        int64_t coord = static_cast<int64_t>(rem / static_cast<size_t>(cstrides[i]));
        rem %= static_cast<size_t>(cstrides[i]);
        phys += static_cast<size_t>(coord * strides[i]);
    }
    return phys;
}

double Tensor::get_flat(size_t logical_idx) const {
    if (device.backend != BackendKind::CPU) {
        return to_device(DeviceSpec{BackendKind::CPU, 0})->get_flat(logical_idx);
    }
    return storage->get(logical_to_physical(logical_idx));
}

void Tensor::set_flat(size_t logical_idx, double val) {
    if (device.backend != BackendKind::CPU) {
        throw std::runtime_error("Cannot mutate GPU tensor element directly on host; move to CPU first");
    }
    storage->set(logical_to_physical(logical_idx), val);
}

double Tensor::at(const std::vector<int64_t>& indices) const {
    if (device.backend != BackendKind::CPU) {
        return to_device(DeviceSpec{BackendKind::CPU, 0})->at(indices);
    }
    return storage->get(physical_index(indices));
}

void Tensor::set(const std::vector<int64_t>& indices, double val) {
    if (device.backend != BackendKind::CPU) {
        throw std::runtime_error("Cannot mutate GPU tensor element directly on host; move to CPU first");
    }
    storage->set(physical_index(indices), val);
}

void Tensor::ensure_grad() {
    if (!dtype_is_float(dtype)) {
        throw std::runtime_error("Integer tensors cannot accumulate gradients");
    }
    if (!grad_storage) {
        grad_storage = std::make_shared<TensorBuffer>(dtype, numel_cached);
    }
}

double Tensor::grad_get_flat(size_t idx) const {
    if (!grad_storage) return 0.0;
    return grad_storage->get(idx);
}

void Tensor::grad_set_flat(size_t idx, double val) {
    ensure_grad();
    grad_storage->set(idx, val);
}

void Tensor::grad_add_flat(size_t idx, double delta) {
    ensure_grad();
    grad_storage->add(idx, delta);
}

void Tensor::zero_grad() {
    if (grad_storage) grad_storage->fill_zero();
}

TensorPtr Tensor::grad_tensor() const {
    if (!grad_storage) {
        return zeros(shape, dtype_is_float(dtype) ? dtype : DType::F64, false);
    }
    auto t = make_cpu_tensor(shape, dtype, false);
    for (size_t i = 0; i < numel_cached; ++i) {
        t->storage->set(i, grad_storage->get(i));
    }
    return t;
}

TensorPtr Tensor::detach() const {
    auto c = contiguous();
    auto out = make_cpu_tensor(shape, dtype, false);
    if (c->storage && !c->storage->raw.empty()) {
        std::memcpy(out->storage->raw.data(), c->storage->raw.data(), out->storage->bytes());
    }
    return out;
}

TensorPtr Tensor::clone() const {
    auto c = contiguous();
    bool rg = requires_grad && dtype_is_float(dtype);
    auto out = make_cpu_tensor(shape, dtype, rg);
    if (c->storage && !c->storage->raw.empty()) {
        std::memcpy(out->storage->raw.data(), c->storage->raw.data(), out->storage->bytes());
    }
    if (rg && rex_grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {c};
        node->backward_fn = [c](const TensorPtr& g) {
            c->ensure_grad();
            for (size_t i = 0; i < g->numel(); ++i) {
                c->grad_add_flat(i, g->get_flat(i));
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr Tensor::to_dtype(DType target) const {
    auto c = contiguous();
    bool rg = requires_grad && dtype_is_float(target);
    auto out = make_cpu_tensor(shape, target, rg);
    if (dtype == target) {
        if (c->storage && !c->storage->raw.empty()) {
            std::memcpy(out->storage->raw.data(), c->storage->raw.data(), out->storage->bytes());
        }
    } else {
        for (size_t i = 0; i < numel_cached; ++i) {
            out->storage->set(i, c->storage->get(i));
        }
    }
    if (rg && rex_grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {c};
        node->backward_fn = [c](const TensorPtr& g) {
            c->ensure_grad();
            for (size_t i = 0; i < g->numel(); ++i) {
                c->grad_add_flat(i, g->get_flat(i));
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr Tensor::to_device(const DeviceSpec& dev) const {
    if (dev == device) {
        return std::const_pointer_cast<Tensor>(shared_from_this());
    }
    auto attach_device_grad = [&](const TensorPtr& out) {
        if (out->requires_grad && rex_grad_enabled()) {
            auto self = std::const_pointer_cast<Tensor>(shared_from_this());
            auto node = std::make_shared<GradNode>();
            node->inputs = {self};
            node->backward_fn = [self](const TensorPtr& g) {
                auto gc = (g->device.backend == BackendKind::CPU) ? g : g->to_device(DeviceSpec{BackendKind::CPU, 0});
                self->ensure_grad();
                for (size_t i = 0; i < gc->numel(); ++i) {
                    self->grad_add_flat(i, gc->get_flat(i));
                }
            };
            out->grad_node = std::move(node);
        }
    };
    if (dev.backend == BackendKind::CPU) {
        auto out = make_cpu_tensor(shape, dtype, requires_grad);
        if (device.backend != BackendKind::CPU && gpu_buf) {
            if (dtype == DType::F32) {
                GpuRuntime::instance().copy_d2h(out->storage->raw.data(), gpu_buf, out->storage->bytes());
            } else {
                std::vector<float> tmp(numel_cached);
                GpuRuntime::instance().copy_d2h(tmp.data(), gpu_buf, tmp.size() * sizeof(float));
                for (size_t i = 0; i < numel_cached; ++i) out->storage->set(i, static_cast<double>(tmp[i]));
            }
        }
        attach_device_grad(out);
        return out;
    }

    // Moving to GPU: validate backend availability explicitly (never fake GPU on CPU)
    auto c = contiguous();
    size_t bytes = numel_cached * sizeof(float);
    auto gbuf = GpuRuntime::instance().allocate(dev.backend, dev.device_id, bytes);
    std::vector<float> host_f32(numel_cached);
    for (size_t i = 0; i < numel_cached; ++i) host_f32[i] = static_cast<float>(c->storage->get(i));
    GpuRuntime::instance().copy_h2d(gbuf, host_f32.data(), bytes);

    auto out = std::make_shared<Tensor>();
    out->shape = shape;
    out->strides = compute_contiguous_strides(shape);
    out->offset = 0;
    out->numel_cached = numel_cached;
    out->dtype = DType::F32;
    out->device = dev;
    out->gpu_buf = std::move(gbuf);
    out->requires_grad = requires_grad && dtype_is_float(dtype);
    attach_device_grad(out);
    return out;
}

std::string Tensor::to_string() const {
    if (device.backend != BackendKind::CPU) {
        return to_device(DeviceSpec{BackendKind::CPU, 0})->to_string();
    }
    std::ostringstream oss;
    oss << "tensor<" << dtype_name(dtype) << ">[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << shape[i];
    }
    oss << "](";
    size_t limit = std::min<size_t>(numel_cached, 12);
    if (numel_cached > 1) oss << "[";
    for (size_t i = 0; i < limit; ++i) {
        if (i > 0) oss << ", ";
        if (dtype == DType::I64) {
            oss << storage->ptr<int64_t>()[logical_to_physical(i)];
        } else if (dtype == DType::U64) {
            oss << storage->ptr<uint64_t>()[logical_to_physical(i)];
        } else {
            oss << get_flat(i);
        }
    }
    if (numel_cached > limit) oss << ", ...";
    if (numel_cached > 1) oss << "]";
    oss << ")";
    return oss.str();
}

// ---------- Elementwise Binary Ops with Broadcasting & Autograd ----------

namespace {
template <typename Fwd, typename GradA, typename GradB>
TensorPtr binary_op(const TensorPtr& a_in, const TensorPtr& b_in, Fwd fwd, GradA grad_a_fn, GradB grad_b_fn) {
    if (a_in->device != b_in->device) {
        throw std::runtime_error("Tensors must reside on the same device (" +
                                 a_in->device.to_string() + " vs " + b_in->device.to_string() + ")");
    }
    auto a = a_in->contiguous();
    auto b = b_in->contiguous();
    auto out_shape = broadcast_shapes(a->shape, b->shape);
    DType out_dt = promote_dtype(a->dtype, b->dtype);
    bool req_grad = (a->requires_grad || b->requires_grad) && dtype_is_float(out_dt);

    auto out = make_cpu_tensor(out_shape, out_dt, req_grad);
    size_t n = out->numel();
    for (size_t i = 0; i < n; ++i) {
        size_t ia = broadcast_flat_index(i, out_shape, out->strides, a);
        size_t ib = broadcast_flat_index(i, out_shape, out->strides, b);
        out->storage->set(i, fwd(a->storage->get(ia), b->storage->get(ib)));
    }

    if (out->requires_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {a, b};
        node->backward_fn = [a, b, out_shape, out_strides = out->strides, grad_a_fn, grad_b_fn](const TensorPtr& g) {
            if (a->requires_grad) a->ensure_grad();
            if (b->requires_grad) b->ensure_grad();
            for (size_t i = 0; i < g->numel(); ++i) {
                size_t ia = broadcast_flat_index(i, out_shape, out_strides, a);
                size_t ib = broadcast_flat_index(i, out_shape, out_strides, b);
                double gv = g->get_flat(i);
                if (a->requires_grad) a->grad_add_flat(ia, gv * grad_a_fn(a->storage->get(ia), b->storage->get(ib)));
                if (b->requires_grad) b->grad_add_flat(ib, gv * grad_b_fn(a->storage->get(ia), b->storage->get(ib)));
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}
} // namespace

TensorPtr tensor_add(const TensorPtr& a, const TensorPtr& b) {
    if (a->device.backend != BackendKind::CPU && a->device == b->device && a->shape == b->shape &&
        a->dtype == DType::F32 && b->dtype == DType::F32) {
        auto out = std::make_shared<Tensor>();
        out->shape = a->shape;
        out->strides = a->strides;
        out->numel_cached = a->numel();
        out->dtype = DType::F32;
        out->device = a->device;
        out->gpu_buf = GpuRuntime::instance().allocate(a->device.backend, a->device.device_id, a->numel() * sizeof(float));
        GpuRuntime::instance().add_f32(a->gpu_buf, b->gpu_buf, out->gpu_buf, a->numel(), a->device.device_id, a->device.backend);
        return out;
    }
    if (a->device.backend == BackendKind::CPU && b->device.backend == BackendKind::CPU &&
        a->shape == b->shape && a->dtype == b->dtype && !a->requires_grad && !b->requires_grad &&
        a->is_contiguous() && b->is_contiguous()) {
        if (a->dtype == DType::F32) {
            auto out = make_cpu_tensor(a->shape, DType::F32, false);
            simd_add_f32(a->storage->ptr<float>(), b->storage->ptr<float>(), out->storage->ptr<float>(), a->numel());
            return out;
        }
        if (a->dtype == DType::F64) {
            auto out = make_cpu_tensor(a->shape, DType::F64, false);
            simd_add_f64(a->storage->ptr<double>(), b->storage->ptr<double>(), out->storage->ptr<double>(), a->numel());
            return out;
        }
    }
    if (a->device.backend == BackendKind::CPU && b->device.backend == BackendKind::CPU &&
        !dtype_is_float(a->dtype) && !dtype_is_float(b->dtype)) {
        return int_binary_op(a, b, IntBinOp::Add);
    }
    return binary_op(a, b,
        [](double x, double y) { return x + y; },
        [](double, double) { return 1.0; },
        [](double, double) { return 1.0; });
}

TensorPtr tensor_sub(const TensorPtr& a, const TensorPtr& b) {
    if (a->device.backend == BackendKind::CPU && b->device.backend == BackendKind::CPU &&
        !dtype_is_float(a->dtype) && !dtype_is_float(b->dtype)) {
        return int_binary_op(a, b, IntBinOp::Sub);
    }
    return binary_op(a, b,
        [](double x, double y) { return x - y; },
        [](double, double) { return 1.0; },
        [](double, double) { return -1.0; });
}

TensorPtr tensor_mul(const TensorPtr& a, const TensorPtr& b) {
    if (a->device.backend != BackendKind::CPU && a->device == b->device && a->shape == b->shape &&
        a->dtype == DType::F32 && b->dtype == DType::F32) {
        auto out = std::make_shared<Tensor>();
        out->shape = a->shape;
        out->strides = a->strides;
        out->numel_cached = a->numel();
        out->dtype = DType::F32;
        out->device = a->device;
        out->gpu_buf = GpuRuntime::instance().allocate(a->device.backend, a->device.device_id, a->numel() * sizeof(float));
        GpuRuntime::instance().mul_f32(a->gpu_buf, b->gpu_buf, out->gpu_buf, a->numel(), a->device.device_id, a->device.backend);
        return out;
    }
    if (a->device.backend == BackendKind::CPU && b->device.backend == BackendKind::CPU &&
        a->shape == b->shape && a->dtype == b->dtype && !a->requires_grad && !b->requires_grad &&
        a->is_contiguous() && b->is_contiguous()) {
        if (a->dtype == DType::F32) {
            auto out = make_cpu_tensor(a->shape, DType::F32, false);
            simd_mul_f32(a->storage->ptr<float>(), b->storage->ptr<float>(), out->storage->ptr<float>(), a->numel());
            return out;
        }
        if (a->dtype == DType::F64) {
            auto out = make_cpu_tensor(a->shape, DType::F64, false);
            simd_mul_f64(a->storage->ptr<double>(), b->storage->ptr<double>(), out->storage->ptr<double>(), a->numel());
            return out;
        }
    }
    if (a->device.backend == BackendKind::CPU && b->device.backend == BackendKind::CPU &&
        !dtype_is_float(a->dtype) && !dtype_is_float(b->dtype)) {
        return int_binary_op(a, b, IntBinOp::Mul);
    }
    return binary_op(a, b,
        [](double x, double y) { return x * y; },
        [](double, double y) { return y; },
        [](double x, double) { return x; });
}

TensorPtr tensor_div(const TensorPtr& a, const TensorPtr& b) {
    if (a->device.backend == BackendKind::CPU && b->device.backend == BackendKind::CPU &&
        !dtype_is_float(a->dtype) && !dtype_is_float(b->dtype)) {
        return int_binary_op(a, b, IntBinOp::Div);
    }
    return binary_op(a, b,
        [](double x, double y) {
            if (y == 0.0) throw std::runtime_error("Division by zero in tensor division");
            return x / y;
        },
        [](double, double y) { return 1.0 / y; },
        [](double x, double y) { return -x / (y * y); });
}

TensorPtr tensor_neg(const TensorPtr& a_in) {
    auto a = a_in->contiguous();
    auto out = make_cpu_tensor(a->shape, a->dtype, a->requires_grad);
    for (size_t i = 0; i < a->numel(); ++i) out->storage->set(i, -a->storage->get(i));
    if (out->requires_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {a};
        node->backward_fn = [a](const TensorPtr& g) {
            a->ensure_grad();
            for (size_t i = 0; i < g->numel(); ++i) a->grad_add_flat(i, -g->get_flat(i));
        };
        out->grad_node = std::move(node);
    }
    return out;
}

// ---------- Matmul (2D) ----------

TensorPtr tensor_matmul(const TensorPtr& a_in, const TensorPtr& b_in) {
    if (a_in->device != b_in->device) {
        throw std::runtime_error("Tensors in matmul must be on the same device");
    }
    if (a_in->ndim() != 2 || b_in->ndim() != 2) {
        throw std::runtime_error("matmul requires 2D tensors, got " +
                                 std::to_string(a_in->ndim()) + "D and " + std::to_string(b_in->ndim()) + "D");
    }
    int64_t M = a_in->shape[0], K = a_in->shape[1], K2 = b_in->shape[0], N = b_in->shape[1];
    if (K != K2) {
        throw std::runtime_error("matmul shape mismatch: [" + std::to_string(M) + ", " + std::to_string(K) +
                                 "] x [" + std::to_string(K2) + ", " + std::to_string(N) + "]");
    }
    if (a_in->device.backend != BackendKind::CPU) {
        auto out = std::make_shared<Tensor>();
        out->shape = {M, N};
        out->strides = {N, 1};
        out->numel_cached = static_cast<size_t>(M * N);
        out->dtype = DType::F32;
        out->device = a_in->device;
        out->gpu_buf = GpuRuntime::instance().allocate(a_in->device.backend, a_in->device.device_id,
                                                       out->numel_cached * sizeof(float));
        GpuRuntime::instance().matmul_f32(a_in->gpu_buf, b_in->gpu_buf, out->gpu_buf,
                                          M, K, N, a_in->device.device_id, a_in->device.backend);
        return out;
    }

    auto a = a_in->contiguous();
    auto b = b_in->contiguous();
    DType out_dt = promote_dtype(a->dtype, b->dtype);
    bool req_grad = (a->requires_grad || b->requires_grad) && dtype_is_float(out_dt);
    auto out = make_cpu_tensor({M, N}, out_dt, req_grad);

    if (a->dtype == DType::F32 && b->dtype == DType::F32 && out_dt == DType::F32) {
        simd_matmul_f32(a->storage->ptr<float>(), b->storage->ptr<float>(), out->storage->ptr<float>(),
                        static_cast<size_t>(M), static_cast<size_t>(K), static_cast<size_t>(N));
    } else if (a->dtype == DType::F64 && b->dtype == DType::F64 && out_dt == DType::F64) {
        simd_matmul_f64(a->storage->ptr<double>(), b->storage->ptr<double>(), out->storage->ptr<double>(),
                        static_cast<size_t>(M), static_cast<size_t>(K), static_cast<size_t>(N));
    } else {
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t k = 0; k < K; ++k) {
                double aik = a->storage->get(static_cast<size_t>(i * K + k));
                for (int64_t j = 0; j < N; ++j) {
                    size_t oidx = static_cast<size_t>(i * N + j);
                    out->storage->set(oidx, out->storage->get(oidx) + aik * b->storage->get(static_cast<size_t>(k * N + j)));
                }
            }
        }
    }

    if (out->requires_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {a, b};
        node->backward_fn = [a, b, M, K, N](const TensorPtr& g) {
            if (a->requires_grad) {
                a->ensure_grad();
                for (int64_t i = 0; i < M; ++i) {
                    for (int64_t k = 0; k < K; ++k) {
                        double acc = 0.0;
                        for (int64_t j = 0; j < N; ++j) {
                            acc += g->get_flat(static_cast<size_t>(i * N + j)) *
                                   b->storage->get(static_cast<size_t>(k * N + j));
                        }
                        a->grad_add_flat(static_cast<size_t>(i * K + k), acc);
                    }
                }
            }
            if (b->requires_grad) {
                b->ensure_grad();
                for (int64_t k = 0; k < K; ++k) {
                    for (int64_t j = 0; j < N; ++j) {
                        double acc = 0.0;
                        for (int64_t i = 0; i < M; ++i) {
                            acc += a->storage->get(static_cast<size_t>(i * K + k)) *
                                   g->get_flat(static_cast<size_t>(i * N + j));
                        }
                        b->grad_add_flat(static_cast<size_t>(k * N + j), acc);
                    }
                }
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

// ---------- Reductions ----------

TensorPtr tensor_sum(const TensorPtr& a_in) {
    if (a_in->device.backend != BackendKind::CPU) {
        double s = GpuRuntime::instance().sum_f32(a_in->gpu_buf, a_in->numel(), a_in->device.device_id, a_in->device.backend);
        return Tensor::from_flat({}, {s}, DType::F32, false);
    }
    auto a = a_in->contiguous();
    double s = 0.0;
    for (size_t i = 0; i < a->numel(); ++i) s += a->storage->get(i);
    auto out = Tensor::from_flat({}, {s}, a->dtype, a->requires_grad);
    if (out->requires_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {a};
        node->backward_fn = [a](const TensorPtr& g) {
            a->ensure_grad();
            double gv = g->get_flat(0);
            for (size_t i = 0; i < a->numel(); ++i) a->grad_add_flat(i, gv);
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr tensor_mean(const TensorPtr& a_in) {
    if (a_in->numel() == 0) throw std::runtime_error("Cannot compute mean of empty tensor");
    auto a = a_in->contiguous();
    double s = 0.0;
    for (size_t i = 0; i < a->numel(); ++i) s += a->storage->get(i);
    DType dt = dtype_is_float(a->dtype) ? a->dtype : DType::F64;
    auto out = Tensor::from_flat({}, {s / static_cast<double>(a->numel())}, dt, a->requires_grad);
    if (out->requires_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {a};
        node->backward_fn = [a](const TensorPtr& g) {
            a->ensure_grad();
            double scale = g->get_flat(0) / static_cast<double>(a->numel());
            for (size_t i = 0; i < a->numel(); ++i) a->grad_add_flat(i, scale);
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr tensor_sum_axis(const TensorPtr& a_in, int64_t axis) {
    auto a = a_in->contiguous();
    if (a->ndim() != 2) throw std::runtime_error("sum_axis currently supports 2D tensors");
    if (axis < 0) axis += 2;
    if (axis != 0 && axis != 1) throw std::runtime_error("sum_axis out of range");
    int64_t R = a->shape[0], C = a->shape[1];
    std::vector<double> vals(static_cast<size_t>(axis == 0 ? C : R), 0.0);
    for (int64_t r = 0; r < R; ++r) {
        for (int64_t c = 0; c < C; ++c) {
            double v = a->storage->get(static_cast<size_t>(r * C + c));
            if (axis == 0) vals[static_cast<size_t>(c)] += v;
            else vals[static_cast<size_t>(r)] += v;
        }
    }
    bool req_grad = a_in->requires_grad && rex_grad_enabled() && dtype_is_float(a->dtype);
    auto out = Tensor::from_flat({static_cast<int64_t>(vals.size())}, vals, a->dtype, req_grad);
    if (out->requires_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {a_in};
        node->backward_fn = [a_in, axis, R, C](const TensorPtr& g) {
            a_in->ensure_grad();
            for (int64_t r = 0; r < R; ++r) {
                for (int64_t c = 0; c < C; ++c) {
                    size_t grad_idx = static_cast<size_t>(axis == 0 ? c : r);
                    a_in->grad_add_flat(static_cast<size_t>(r * C + c), g->get_flat(grad_idx));
                }
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr tensor_max(const TensorPtr& a_in) {
    if (a_in->numel() == 0) throw std::runtime_error("max of empty tensor");
    double m = a_in->get_flat(0);
    for (size_t i = 1; i < a_in->numel(); ++i) m = std::max(m, a_in->get_flat(i));
    return Tensor::from_flat({}, {m}, a_in->dtype, false);
}

TensorPtr tensor_min(const TensorPtr& a_in) {
    if (a_in->numel() == 0) throw std::runtime_error("min of empty tensor");
    double m = a_in->get_flat(0);
    for (size_t i = 1; i < a_in->numel(); ++i) m = std::min(m, a_in->get_flat(i));
    return Tensor::from_flat({}, {m}, a_in->dtype, false);
}

TensorPtr tensor_argmax(const TensorPtr& a_in, int64_t axis) {
    if (a_in->numel() == 0) throw std::runtime_error("argmax of empty tensor");
    auto a = a_in->contiguous();
    if (axis == -1 && a->ndim() == 1) {
        size_t best = 0;
        double bv = a->storage->get(0);
        for (size_t i = 1; i < a->numel(); ++i) {
            double v = a->storage->get(i);
            if (v > bv) { bv = v; best = i; }
        }
        return Tensor::from_flat({}, {static_cast<double>(best)}, DType::I64, false);
    }
    if (a->ndim() == 2 && (axis == 1 || axis == -1)) {
        int64_t R = a->shape[0], C = a->shape[1];
        std::vector<double> out(static_cast<size_t>(R), 0.0);
        for (int64_t r = 0; r < R; ++r) {
            int64_t best_c = 0;
            double best_v = a->storage->get(static_cast<size_t>(r * C));
            for (int64_t c = 1; c < C; ++c) {
                double v = a->storage->get(static_cast<size_t>(r * C + c));
                if (v > best_v) { best_v = v; best_c = c; }
            }
            out[static_cast<size_t>(r)] = static_cast<double>(best_c);
        }
        return Tensor::from_flat({R}, out, DType::I64, false);
    }
    throw std::runtime_error("argmax unsupported for given tensor rank/axis");
}

// ---------- Views & Shape Manipulation (Zero-Copy when possible) ----------

TensorPtr tensor_reshape(const TensorPtr& a_in, const std::vector<int64_t>& new_shape) {
    int64_t infer_idx = -1;
    int64_t known_prod = 1;
    for (size_t i = 0; i < new_shape.size(); ++i) {
        if (new_shape[i] == -1) {
            if (infer_idx != -1) throw std::runtime_error("reshape: only one dimension can be -1");
            infer_idx = static_cast<int64_t>(i);
        } else if (new_shape[i] < 0) {
            throw std::runtime_error("reshape: negative dimension other than -1");
        } else {
            known_prod *= new_shape[i];
        }
    }
    std::vector<int64_t> resolved = new_shape;
    if (infer_idx != -1) {
        if (known_prod == 0 || static_cast<int64_t>(a_in->numel()) % known_prod != 0) {
            throw std::runtime_error("reshape: cannot infer -1 dimension");
        }
        resolved[static_cast<size_t>(infer_idx)] = static_cast<int64_t>(a_in->numel()) / known_prod;
    }
    if (safe_shape_numel(resolved) != a_in->numel()) {
        throw std::runtime_error("reshape: total elements mismatch");
    }

    auto a = a_in->contiguous();
    auto out = std::make_shared<Tensor>();
    out->shape = resolved;
    out->strides = compute_contiguous_strides(resolved);
    out->offset = a->offset;
    out->numel_cached = a->numel();
    out->dtype = a->dtype;
    out->storage = a->storage; // zero-copy view!
    out->device = a->device;
    out->requires_grad = a->requires_grad && rex_grad_enabled() && dtype_is_float(a->dtype);
    if (out->requires_grad) {
        out->grad_storage = std::make_shared<TensorBuffer>(a->dtype, a->numel());
        auto node = std::make_shared<GradNode>();
        node->inputs = {a};
        node->backward_fn = [a](const TensorPtr& g) {
            a->ensure_grad();
            for (size_t i = 0; i < g->numel(); ++i) a->grad_add_flat(i, g->get_flat(i));
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr tensor_transpose(const TensorPtr& a_in) {
    if (a_in->ndim() != 2) throw std::runtime_error("transpose requires a 2D tensor");
    // Zero-copy strided view!
    auto out = std::make_shared<Tensor>();
    out->shape = {a_in->shape[1], a_in->shape[0]};
    out->strides = {a_in->strides[1], a_in->strides[0]};
    out->offset = a_in->offset;
    out->numel_cached = a_in->numel();
    out->dtype = a_in->dtype;
    out->storage = a_in->storage;
    out->device = a_in->device;
    out->requires_grad = a_in->requires_grad && rex_grad_enabled() && dtype_is_float(a_in->dtype);
    if (out->requires_grad) {
        out->grad_storage = std::make_shared<TensorBuffer>(a_in->dtype, out->numel());
        int64_t R = a_in->shape[0], C = a_in->shape[1];
        auto node = std::make_shared<GradNode>();
        node->inputs = {a_in};
        node->backward_fn = [a_in, R, C](const TensorPtr& g) {
            a_in->ensure_grad();
            for (int64_t r = 0; r < R; ++r) {
                for (int64_t c = 0; c < C; ++c) {
                    a_in->grad_add_flat(static_cast<size_t>(r * C + c), g->get_flat(static_cast<size_t>(c * R + r)));
                }
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr tensor_slice(const TensorPtr& a_in, int64_t dim, int64_t start, int64_t end) {
    if (dim < 0) dim += static_cast<int64_t>(a_in->ndim());
    if (dim < 0 || dim >= static_cast<int64_t>(a_in->ndim())) throw std::runtime_error("t_slice dim out of range");
    int64_t dsize = a_in->shape[static_cast<size_t>(dim)];
    if (start < 0) start += dsize;
    if (end < 0) end += dsize;
    if (start < 0 || end > dsize || start > end) throw std::runtime_error("t_slice indices out of bounds");

    // Zero-copy strided view!
    auto out = std::make_shared<Tensor>();
    out->shape = a_in->shape;
    out->shape[static_cast<size_t>(dim)] = end - start;
    out->strides = a_in->strides;
    out->offset = a_in->offset + static_cast<size_t>(start * a_in->strides[static_cast<size_t>(dim)]);
    out->numel_cached = safe_shape_numel(out->shape);
    out->dtype = a_in->dtype;
    out->storage = a_in->storage;
    out->device = a_in->device;
    out->requires_grad = a_in->requires_grad && rex_grad_enabled() && dtype_is_float(a_in->dtype);
    if (out->requires_grad) {
        out->grad_storage = std::make_shared<TensorBuffer>(a_in->dtype, out->numel());
        auto node = std::make_shared<GradNode>();
        node->inputs = {a_in};
        node->backward_fn = [a_in, out_shape = out->shape, dim, start](const TensorPtr& g) {
            a_in->ensure_grad();
            std::vector<int64_t> coords(out_shape.size(), 0);
            for (size_t flat = 0; flat < g->numel(); ++flat) {
                size_t remainder = flat;
                for (size_t d = out_shape.size(); d-- > 0;) {
                    const size_t extent = static_cast<size_t>(out_shape[d]);
                    coords[d] = extent == 0 ? 0 : static_cast<int64_t>(remainder % extent);
                    if (extent != 0) remainder /= extent;
                }
                coords[static_cast<size_t>(dim)] += start;
                size_t input_flat = 0;
                size_t stride = 1;
                for (size_t d = coords.size(); d-- > 0;) {
                    input_flat += static_cast<size_t>(coords[d]) * stride;
                    stride *= static_cast<size_t>(a_in->shape[d]);
                }
                a_in->grad_add_flat(input_flat, g->get_flat(flat));
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

// ---------- Elementwise Activations & Math ----------

namespace {
template <typename Fwd, typename Bwd>
TensorPtr unary_op(const TensorPtr& a_in, Fwd fwd, Bwd bwd) {
    auto a = a_in->contiguous();
    DType out_dt = dtype_is_float(a->dtype) ? a->dtype : DType::F64;
    auto out = make_cpu_tensor(a->shape, out_dt, a->requires_grad);
    size_t n = a->numel();
    for (size_t i = 0; i < n; ++i) {
        out->storage->set(i, fwd(a->storage->get(i)));
    }
    if (out->requires_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {a};
        std::weak_ptr<Tensor> weak_out = out;
        node->backward_fn = [a, weak_out, bwd](const TensorPtr& g) {
            auto out = weak_out.lock();
            if (!out) throw std::runtime_error("autograd output tensor expired before backward");
            a->ensure_grad();
            for (size_t i = 0; i < g->numel(); ++i) {
                a->grad_add_flat(i, g->get_flat(i) * bwd(a->storage->get(i), out->storage->get(i)));
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}
} // namespace

TensorPtr tensor_exp(const TensorPtr& a) {
    return unary_op(a, [](double x) { return std::exp(x); }, [](double, double y) { return y; });
}

TensorPtr tensor_log(const TensorPtr& a) {
    return unary_op(a,
        [](double x) {
            if (x <= 0.0) throw std::runtime_error("tensor log domain error (x <= 0)");
            return std::log(x);
        },
        [](double x, double) { return 1.0 / x; });
}

TensorPtr tensor_sqrt(const TensorPtr& a) {
    return unary_op(a,
        [](double x) {
            if (x < 0.0) throw std::runtime_error("tensor sqrt domain error (x < 0)");
            return std::sqrt(x);
        },
        [](double, double y) { return 0.5 / std::max(y, 1e-12); });
}

TensorPtr tensor_tanh(const TensorPtr& a) {
    return unary_op(a, [](double x) { return std::tanh(x); }, [](double, double y) { return 1.0 - y * y; });
}

TensorPtr tensor_relu(const TensorPtr& a) {
    return unary_op(a, [](double x) { return x > 0.0 ? x : 0.0; }, [](double x, double) { return x > 0.0 ? 1.0 : 0.0; });
}

TensorPtr tensor_sigmoid(const TensorPtr& a) {
    return unary_op(a,
        [](double x) {
            if (x >= 0) return 1.0 / (1.0 + std::exp(-x));
            double e = std::exp(x);
            return e / (1.0 + e);
        },
        [](double, double y) { return y * (1.0 - y); });
}

TensorPtr tensor_gelu(const TensorPtr& a) {
    constexpr double kSqrt2OverPi = 0.7978845608028654;
    return unary_op(a,
        [&](double x) {
            double c = kSqrt2OverPi * (x + 0.044715 * x * x * x);
            return 0.5 * x * (1.0 + std::tanh(c));
        },
        [&](double x, double) {
            double x2 = x * x;
            double c = kSqrt2OverPi * (x + 0.044715 * x * x2);
            double th = std::tanh(c);
            double sech2 = 1.0 - th * th;
            double dc = kSqrt2OverPi * (1.0 + 3.0 * 0.044715 * x2);
            return 0.5 * (1.0 + th) + 0.5 * x * sech2 * dc;
        });
}

TensorPtr tensor_silu(const TensorPtr& a) {
    return unary_op(a,
        [](double x) {
            double sig = 1.0 / (1.0 + std::exp(-x));
            return x * sig;
        },
        [](double x, double) {
            double sig = 1.0 / (1.0 + std::exp(-x));
            return sig * (1.0 + x * (1.0 - sig));
        });
}

TensorPtr tensor_leaky_relu(const TensorPtr& a, double alpha) {
    return unary_op(a,
        [alpha](double x) { return x >= 0.0 ? x : alpha * x; },
        [alpha](double x, double) { return x >= 0.0 ? 1.0 : alpha; });
}

TensorPtr tensor_softmax(const TensorPtr& a_in) {
    auto a = a_in->contiguous();
    if (a->ndim() != 1 && a->ndim() != 2) {
        throw std::runtime_error("softmax expects 1D or 2D tensor");
    }
    int64_t rows = (a->ndim() == 1) ? 1 : a->shape[0];
    int64_t cols = (a->ndim() == 1) ? a->shape[0] : a->shape[1];
    DType dt = dtype_is_float(a->dtype) ? a->dtype : DType::F64;
    auto out = make_cpu_tensor(a->shape, dt, a->requires_grad);

    for (int64_t r = 0; r < rows; ++r) {
        size_t off = static_cast<size_t>(r * cols);
        double max_v = a->storage->get(off);
        for (int64_t c = 1; c < cols; ++c) max_v = std::max(max_v, a->storage->get(off + static_cast<size_t>(c)));
        double sum_e = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            double e = std::exp(a->storage->get(off + static_cast<size_t>(c)) - max_v);
            out->storage->set(off + static_cast<size_t>(c), e);
            sum_e += e;
        }
        for (int64_t c = 0; c < cols; ++c) {
            size_t idx = off + static_cast<size_t>(c);
            out->storage->set(idx, out->storage->get(idx) / sum_e);
        }
    }

    if (out->requires_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {a};
        std::weak_ptr<Tensor> weak_out = out;
        node->backward_fn = [a, weak_out, rows, cols](const TensorPtr& g) {
            auto out = weak_out.lock();
            if (!out) throw std::runtime_error("autograd output tensor expired before backward");
            a->ensure_grad();
            for (int64_t r = 0; r < rows; ++r) {
                size_t off = static_cast<size_t>(r * cols);
                double dot = 0.0;
                for (int64_t c = 0; c < cols; ++c) {
                    dot += g->get_flat(off + static_cast<size_t>(c)) * out->storage->get(off + static_cast<size_t>(c));
                }
                for (int64_t c = 0; c < cols; ++c) {
                    size_t idx = off + static_cast<size_t>(c);
                    double yi = out->storage->get(idx);
                    a->grad_add_flat(idx, yi * (g->get_flat(idx) - dot));
                }
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

// ---------- Phase 3 ML Building Blocks ----------

TensorPtr tensor_conv2d(const TensorPtr& input_in, const TensorPtr& weight_in, const TensorPtr& bias_in,
                        int64_t stride, int64_t padding) {
    auto x = input_in->contiguous();
    auto w = weight_in->contiguous();
    if (stride <= 0) throw std::runtime_error("conv2d stride must be > 0");
    if (padding < 0) throw std::runtime_error("conv2d padding must be >= 0");
    if (x->ndim() != 4 || w->ndim() != 4) {
        throw std::runtime_error("conv2d requires 4D input [N, C_in, H, W] and weight [C_out, C_in, KH, KW]");
    }
    int64_t N = x->shape[0], C_in = x->shape[1], H = x->shape[2], W = x->shape[3];
    int64_t C_out = w->shape[0], W_Cin = w->shape[1], KH = w->shape[2], KW = w->shape[3];
    if (C_in != W_Cin) throw std::runtime_error("conv2d input channel mismatch");
    int64_t H_out = (H + 2 * padding - KH) / stride + 1;
    int64_t W_out = (W + 2 * padding - KW) / stride + 1;
    if (H_out <= 0 || W_out <= 0) throw std::runtime_error("conv2d output dimensions <= 0");

    DType dt = promote_dtype(x->dtype, w->dtype);
    bool req_grad = (x->requires_grad || w->requires_grad || (bias_in && bias_in->requires_grad)) &&
                    dtype_is_float(dt) && rex_grad_enabled();
    auto out = make_cpu_tensor({N, C_out, H_out, W_out}, dt, req_grad);

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t oc = 0; oc < C_out; ++oc) {
            double bval = bias_in ? bias_in->get_flat(static_cast<size_t>(oc)) : 0.0;
            for (int64_t oh = 0; oh < H_out; ++oh) {
                for (int64_t ow = 0; ow < W_out; ++ow) {
                    double acc = bval;
                    for (int64_t ic = 0; ic < C_in; ++ic) {
                        for (int64_t kh = 0; kh < KH; ++kh) {
                            int64_t ih = oh * stride - padding + kh;
                            if (ih < 0 || ih >= H) continue;
                            for (int64_t kw = 0; kw < KW; ++kw) {
                                int64_t iw = ow * stride - padding + kw;
                                if (iw < 0 || iw >= W) continue;
                                double xv = x->at({n, ic, ih, iw});
                                double wv = w->at({oc, ic, kh, kw});
                                acc += xv * wv;
                            }
                        }
                    }
                    out->set({n, oc, oh, ow}, acc);
                }
            }
        }
    }

    if (out->requires_grad) {
        auto b_contig = bias_in ? bias_in->contiguous() : nullptr;
        auto node = std::make_shared<GradNode>();
        node->inputs = {x, w};
        if (b_contig) node->inputs.push_back(b_contig);
        node->backward_fn = [x, w, b_contig, N, C_in, H, W, C_out, KH, KW, H_out, W_out, stride, padding](const TensorPtr& g) {
            if (x->requires_grad) x->ensure_grad();
            if (w->requires_grad) w->ensure_grad();
            if (b_contig && b_contig->requires_grad) b_contig->ensure_grad();
            for (int64_t n = 0; n < N; ++n) {
                for (int64_t oc = 0; oc < C_out; ++oc) {
                    for (int64_t oh = 0; oh < H_out; ++oh) {
                        for (int64_t ow = 0; ow < W_out; ++ow) {
                            double gv = g->at({n, oc, oh, ow});
                            if (b_contig && b_contig->requires_grad) {
                                b_contig->grad_add_flat(static_cast<size_t>(oc), gv);
                            }
                            for (int64_t ic = 0; ic < C_in; ++ic) {
                                for (int64_t kh = 0; kh < KH; ++kh) {
                                    int64_t ih = oh * stride - padding + kh;
                                    if (ih < 0 || ih >= H) continue;
                                    for (int64_t kw = 0; kw < KW; ++kw) {
                                        int64_t iw = ow * stride - padding + kw;
                                        if (iw < 0 || iw >= W) continue;
                                        if (x->requires_grad) {
                                            size_t xi = x->physical_index({n, ic, ih, iw});
                                            x->grad_add_flat(xi, gv * w->at({oc, ic, kh, kw}));
                                        }
                                        if (w->requires_grad) {
                                            size_t wi = w->physical_index({oc, ic, kh, kw});
                                            w->grad_add_flat(wi, gv * x->at({n, ic, ih, iw}));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr tensor_max_pool2d(const TensorPtr& input_in, int64_t kernel_size, int64_t stride) {
    auto x = input_in->contiguous();
    if (x->ndim() != 4) throw std::runtime_error("max_pool2d requires 4D input [N, C, H, W]");
    if (stride <= 0) stride = kernel_size;
    int64_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    int64_t H_out = (H - kernel_size) / stride + 1;
    int64_t W_out = (W - kernel_size) / stride + 1;
    if (H_out <= 0 || W_out <= 0) throw std::runtime_error("max_pool2d output dimensions <= 0");
    auto out = make_cpu_tensor({N, C, H_out, W_out}, x->dtype, false);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t oh = 0; oh < H_out; ++oh) {
                for (int64_t ow = 0; ow < W_out; ++ow) {
                    double best = -std::numeric_limits<double>::infinity();
                    for (int64_t kh = 0; kh < kernel_size; ++kh) {
                        for (int64_t kw = 0; kw < kernel_size; ++kw) {
                            best = std::max(best, x->at({n, c, oh * stride + kh, ow * stride + kw}));
                        }
                    }
                    out->set({n, c, oh, ow}, best);
                }
            }
        }
    }
    return out;
}

TensorPtr tensor_avg_pool2d(const TensorPtr& input_in, int64_t kernel_size, int64_t stride) {
    auto x = input_in->contiguous();
    if (x->ndim() != 4) throw std::runtime_error("avg_pool2d requires 4D input [N, C, H, W]");
    if (stride <= 0) stride = kernel_size;
    int64_t N = x->shape[0], C = x->shape[1], H = x->shape[2], W = x->shape[3];
    int64_t H_out = (H - kernel_size) / stride + 1;
    int64_t W_out = (W - kernel_size) / stride + 1;
    if (H_out <= 0 || W_out <= 0) throw std::runtime_error("avg_pool2d output dimensions <= 0");
    auto out = make_cpu_tensor({N, C, H_out, W_out}, dtype_is_float(x->dtype) ? x->dtype : DType::F64, false);
    double denom = static_cast<double>(kernel_size * kernel_size);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t oh = 0; oh < H_out; ++oh) {
                for (int64_t ow = 0; ow < W_out; ++ow) {
                    double sum = 0.0;
                    for (int64_t kh = 0; kh < kernel_size; ++kh) {
                        for (int64_t kw = 0; kw < kernel_size; ++kw) {
                            sum += x->at({n, c, oh * stride + kh, ow * stride + kw});
                        }
                    }
                    out->set({n, c, oh, ow}, sum / denom);
                }
            }
        }
    }
    return out;
}

TensorPtr tensor_batch_norm(const TensorPtr& input_in, const TensorPtr& gamma, const TensorPtr& beta,
                            const TensorPtr& running_mean, const TensorPtr& running_var,
                            bool training, double momentum, double eps) {
    auto x = input_in->contiguous();
    if (x->ndim() != 2) throw std::runtime_error("batch_norm currently supports 2D [N, F] tensors");
    int64_t N = x->shape[0], F = x->shape[1];
    auto validate_feature_vector = [F](const TensorPtr& tensor, const char* name) {
        if (tensor && (tensor->ndim() != 1 || tensor->shape[0] != F)) {
            throw std::runtime_error(std::string("batch_norm ") + name + " must have shape [F]");
        }
    };
    validate_feature_vector(gamma, "gamma");
    validate_feature_vector(beta, "beta");
    validate_feature_vector(running_mean, "running_mean");
    validate_feature_vector(running_var, "running_var");
    if (eps <= 0.0 || !std::isfinite(eps)) throw std::runtime_error("batch_norm eps must be finite and positive");
    if (momentum < 0.0 || momentum > 1.0 || !std::isfinite(momentum)) {
        throw std::runtime_error("batch_norm momentum must be finite and in [0, 1]");
    }
    auto out = make_cpu_tensor({N, F}, dtype_is_float(x->dtype) ? x->dtype : DType::F64,
                               input_in->requires_grad || (gamma && gamma->requires_grad) || (beta && beta->requires_grad));
    std::vector<double> means(static_cast<size_t>(F), 0.0);
    std::vector<double> inv_stds(static_cast<size_t>(F), 1.0);
    std::vector<double> gammas(static_cast<size_t>(F), 1.0);

    for (int64_t f = 0; f < F; ++f) {
        double mean = 0.0, var = 1.0;
        if (training) {
            for (int64_t n = 0; n < N; ++n) mean += x->at({n, f});
            mean /= static_cast<double>(std::max<int64_t>(1, N));
            var = 0.0;
            for (int64_t n = 0; n < N; ++n) {
                double d = x->at({n, f}) - mean;
                var += d * d;
            }
            var /= static_cast<double>(std::max<int64_t>(1, N));
            if (running_mean) {
                running_mean->set_flat(static_cast<size_t>(f),
                    (1.0 - momentum) * running_mean->get_flat(static_cast<size_t>(f)) + momentum * mean);
            }
            if (running_var) {
                running_var->set_flat(static_cast<size_t>(f),
                    (1.0 - momentum) * running_var->get_flat(static_cast<size_t>(f)) + momentum * var);
            }
        } else {
            mean = running_mean ? running_mean->get_flat(static_cast<size_t>(f)) : 0.0;
            var = running_var ? running_var->get_flat(static_cast<size_t>(f)) : 1.0;
        }
        double inv_std = 1.0 / std::sqrt(var + eps);
        double g = gamma ? gamma->get_flat(static_cast<size_t>(f)) : 1.0;
        double b = beta ? beta->get_flat(static_cast<size_t>(f)) : 0.0;
        means[static_cast<size_t>(f)] = mean;
        inv_stds[static_cast<size_t>(f)] = inv_std;
        gammas[static_cast<size_t>(f)] = g;
        for (int64_t n = 0; n < N; ++n) {
            double norm = (x->at({n, f}) - mean) * inv_std;
            out->set({n, f}, g * norm + b);
        }
    }
    if (out->requires_grad) {
        auto node = std::make_shared<GradNode>();
        if (input_in->requires_grad) node->inputs.push_back(input_in);
        if (gamma && gamma->requires_grad) node->inputs.push_back(gamma);
        if (beta && beta->requires_grad) node->inputs.push_back(beta);
        node->backward_fn = [input_in, gamma, beta, x, means, inv_stds, gammas, N, F, training](const TensorPtr& grad) {
            if (input_in->requires_grad) input_in->ensure_grad();
            if (gamma && gamma->requires_grad) gamma->ensure_grad();
            if (beta && beta->requires_grad) beta->ensure_grad();
            for (int64_t f = 0; f < F; ++f) {
                const double mean = means[static_cast<size_t>(f)];
                const double inv_std = inv_stds[static_cast<size_t>(f)];
                double sum_grad = 0.0;
                double sum_grad_xhat = 0.0;
                for (int64_t n = 0; n < N; ++n) {
                    const size_t idx = static_cast<size_t>(n * F + f);
                    const double g = grad->get_flat(idx);
                    const double xhat = (x->get_flat(idx) - mean) * inv_std;
                    sum_grad += g;
                    sum_grad_xhat += g * xhat;
                }
                for (int64_t n = 0; n < N; ++n) {
                    const size_t idx = static_cast<size_t>(n * F + f);
                    const double g = grad->get_flat(idx);
                    const double xhat = (x->get_flat(idx) - mean) * inv_std;
                    if (input_in->requires_grad) {
                        double dx = g * gammas[static_cast<size_t>(f)] * inv_std;
                        if (training && N > 0) {
                            dx = gammas[static_cast<size_t>(f)] * inv_std / static_cast<double>(N) *
                                 (static_cast<double>(N) * g - sum_grad - xhat * sum_grad_xhat);
                        }
                        input_in->grad_add_flat(idx, dx);
                    }
                }
                if (gamma && gamma->requires_grad) gamma->grad_add_flat(static_cast<size_t>(f), sum_grad_xhat);
                if (beta && beta->requires_grad) beta->grad_add_flat(static_cast<size_t>(f), sum_grad);
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr tensor_dropout(const TensorPtr& input_in, double p, bool training) {
    if (p < 0.0 || p >= 1.0) throw std::runtime_error("dropout probability must be in [0, 1)");
    if (!training || p == 0.0) return input_in->clone();
    auto x = input_in->contiguous();
    auto out = make_cpu_tensor(x->shape, x->dtype, x->requires_grad);
    std::bernoulli_distribution keep_dist(1.0 - p);
    double scale = 1.0 / (1.0 - p);
    std::vector<uint8_t> mask(x->numel(), 0);
    for (size_t i = 0; i < x->numel(); ++i) {
        if (keep_dist(rng_engine())) {
            mask[i] = 1;
            out->storage->set(i, x->storage->get(i) * scale);
        } else {
            out->storage->set(i, 0.0);
        }
    }
    if (out->requires_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {x};
        node->backward_fn = [x, mask, scale](const TensorPtr& g) {
            x->ensure_grad();
            for (size_t i = 0; i < g->numel(); ++i) {
                if (mask[i]) x->grad_add_flat(i, g->get_flat(i) * scale);
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr tensor_embedding(const TensorPtr& weight_in, const TensorPtr& indices_in) {
    auto w = weight_in->contiguous();
    auto idx = indices_in->contiguous();
    if (w->ndim() != 2) throw std::runtime_error("embedding weight must be 2D [vocab, dim]");
    int64_t V = w->shape[0], D = w->shape[1];
    std::vector<int64_t> out_shape = idx->shape;
    out_shape.push_back(D);
    auto out = make_cpu_tensor(out_shape, w->dtype, w->requires_grad);
    for (size_t i = 0; i < idx->numel(); ++i) {
        int64_t row = static_cast<int64_t>(idx->storage->get(i));
        if (row < 0 || row >= V) throw std::runtime_error("embedding index out of range");
        for (int64_t d = 0; d < D; ++d) {
            out->storage->set(i * static_cast<size_t>(D) + static_cast<size_t>(d),
                              w->storage->get(static_cast<size_t>(row * D + d)));
        }
    }
    if (out->requires_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {w};
        node->backward_fn = [w, idx, D](const TensorPtr& g) {
            w->ensure_grad();
            for (size_t i = 0; i < idx->numel(); ++i) {
                int64_t row = static_cast<int64_t>(idx->storage->get(i));
                for (int64_t d = 0; d < D; ++d) {
                    w->grad_add_flat(static_cast<size_t>(row * D + d),
                                     g->get_flat(i * static_cast<size_t>(D) + static_cast<size_t>(d)));
                }
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr tensor_attention(const TensorPtr& q, const TensorPtr& k, const TensorPtr& v) {
    if (q->ndim() != 2 || k->ndim() != 2 || v->ndim() != 2) {
        throw std::runtime_error("attention expects 2D [seq_len, d_k] tensors for Q, K, V");
    }
    int64_t dk = q->shape[1];
    double scale = 1.0 / std::sqrt(static_cast<double>(std::max<int64_t>(1, dk)));
    auto scores = tensor_matmul(q, tensor_transpose(k));
    auto scale_t = Tensor::full({1, 1}, scale, scores->dtype, false);
    auto scaled = tensor_mul(scores, scale_t);
    auto probs = tensor_softmax(scaled);
    return tensor_matmul(probs, v);
}

// ---------- Differentiable Losses ----------

TensorPtr tensor_mse_loss(const TensorPtr& pred_in, const TensorPtr& target_in) {
    auto pred = pred_in->contiguous();
    auto target = target_in->contiguous();
    if (pred->shape != target->shape) throw std::runtime_error("mse_loss: shape mismatch");
    double sum_sq = 0.0;
    size_t n = pred->numel();
    if (n == 0) throw std::runtime_error("mse_loss requires non-empty tensors");
    for (size_t i = 0; i < n; ++i) {
        double diff = pred->storage->get(i) - target->storage->get(i);
        sum_sq += diff * diff;
    }
    DType dt = dtype_is_float(pred->dtype) ? pred->dtype : DType::F64;
    auto out = Tensor::from_flat({}, {sum_sq / static_cast<double>(n)}, dt, pred->requires_grad);
    if (out->requires_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {pred};
        node->backward_fn = [pred, target, n](const TensorPtr& g) {
            pred->ensure_grad();
            double scale = (2.0 / static_cast<double>(n)) * g->get_flat(0);
            for (size_t i = 0; i < n; ++i) {
                pred->grad_add_flat(i, scale * (pred->storage->get(i) - target->storage->get(i)));
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr tensor_cross_entropy_loss(const TensorPtr& logits_in, const TensorPtr& target_in) {
    auto logits = logits_in->contiguous();
    auto target_indices = target_in->contiguous();
    if (logits->ndim() != 2 || target_indices->ndim() != 1 || logits->shape[0] != target_indices->shape[0]) {
        throw std::runtime_error("cross_entropy_loss expects logits [N, C] and target_indices [N]");
    }
    int64_t N = logits->shape[0], C = logits->shape[1];
    if (N == 0) throw std::runtime_error("cross_entropy_loss requires a non-empty batch");
    std::vector<double> probs(static_cast<size_t>(N * C), 0.0);
    double total_loss = 0.0;

    for (int64_t b = 0; b < N; ++b) {
        int64_t cls = static_cast<int64_t>(target_indices->storage->get(static_cast<size_t>(b)));
        if (cls < 0 || cls >= C) throw std::runtime_error("cross_entropy_loss target class out of range");
        size_t off = static_cast<size_t>(b * C);
        double max_v = logits->storage->get(off);
        for (int64_t c = 1; c < C; ++c) max_v = std::max(max_v, logits->storage->get(off + static_cast<size_t>(c)));
        double sum_e = 0.0;
        for (int64_t c = 0; c < C; ++c) {
            double e = std::exp(logits->storage->get(off + static_cast<size_t>(c)) - max_v);
            probs[off + static_cast<size_t>(c)] = e;
            sum_e += e;
        }
        for (int64_t c = 0; c < C; ++c) probs[off + static_cast<size_t>(c)] /= sum_e;
        total_loss -= std::log(std::max(probs[off + static_cast<size_t>(cls)], 1e-12));
    }

    DType dt = dtype_is_float(logits->dtype) ? logits->dtype : DType::F64;
    auto out = Tensor::from_flat({}, {total_loss / static_cast<double>(N)}, dt, logits->requires_grad);
    if (out->requires_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {logits};
        node->backward_fn = [logits, target_indices, probs = std::move(probs), N, C](const TensorPtr& g) {
            logits->ensure_grad();
            double scale = g->get_flat(0) / static_cast<double>(N);
            for (int64_t b = 0; b < N; ++b) {
                int64_t cls = static_cast<int64_t>(target_indices->storage->get(static_cast<size_t>(b)));
                size_t off = static_cast<size_t>(b * C);
                for (int64_t c = 0; c < C; ++c) {
                    double y = (c == cls) ? 1.0 : 0.0;
                    logits->grad_add_flat(off + static_cast<size_t>(c), scale * (probs[off + static_cast<size_t>(c)] - y));
                }
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr tensor_bce_loss(const TensorPtr& pred_in, const TensorPtr& target_in) {
    auto pred = pred_in->contiguous();
    auto target = target_in->contiguous();
    if (pred->shape != target->shape) throw std::runtime_error("bce_loss: shape mismatch");
    size_t n = pred->numel();
    if (n == 0) throw std::runtime_error("bce_loss requires non-empty tensors");
    double total = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double p = std::clamp(pred->storage->get(i), 1e-7, 1.0 - 1e-7);
        double y = target->storage->get(i);
        total -= (y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
    }
    DType dt = dtype_is_float(pred->dtype) ? pred->dtype : DType::F64;
    auto out = Tensor::from_flat({}, {total / static_cast<double>(n)}, dt, pred->requires_grad);
    if (out->requires_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {pred};
        node->backward_fn = [pred, target, n](const TensorPtr& g) {
            pred->ensure_grad();
            double scale = g->get_flat(0) / static_cast<double>(n);
            for (size_t i = 0; i < n; ++i) {
                double p = std::clamp(pred->storage->get(i), 1e-7, 1.0 - 1e-7);
                double y = target->storage->get(i);
                pred->grad_add_flat(i, scale * ((p - y) / (p * (1.0 - p))));
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr tensor_huber_loss(const TensorPtr& pred_in, const TensorPtr& target_in, double delta) {
    auto pred = pred_in->contiguous();
    auto target = target_in->contiguous();
    if (pred->shape != target->shape) throw std::runtime_error("huber_loss: shape mismatch");
    size_t n = pred->numel();
    if (n == 0) throw std::runtime_error("huber_loss requires non-empty tensors");
    double total = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double diff = std::abs(pred->storage->get(i) - target->storage->get(i));
        if (diff <= delta) total += 0.5 * diff * diff;
        else total += delta * (diff - 0.5 * delta);
    }
    DType dt = dtype_is_float(pred->dtype) ? pred->dtype : DType::F64;
    auto out = Tensor::from_flat({}, {total / static_cast<double>(n)}, dt, pred->requires_grad);
    if (out->requires_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {pred};
        node->backward_fn = [pred, target, n, delta](const TensorPtr& g) {
            pred->ensure_grad();
            double scale = g->get_flat(0) / static_cast<double>(n);
            for (size_t i = 0; i < n; ++i) {
                double diff = pred->storage->get(i) - target->storage->get(i);
                double d = std::abs(diff) <= delta ? diff : (diff > 0 ? delta : -delta);
                pred->grad_add_flat(i, scale * d);
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

double tensor_clip_grad_norm(const std::vector<TensorPtr>& params, double max_norm) {
    double total_sq = 0.0;
    for (const auto& p : params) {
        if (!p || !p->has_grad()) continue;
        for (size_t i = 0; i < p->numel(); ++i) {
            double g = p->grad_get_flat(i);
            total_sq += g * g;
        }
    }
    double total_norm = std::sqrt(total_sq);
    if (total_norm > max_norm && total_norm > 0.0) {
        double coef = max_norm / (total_norm + 1e-12);
        for (const auto& p : params) {
            if (!p || !p->has_grad()) continue;
            for (size_t i = 0; i < p->numel(); ++i) {
                p->grad_set_flat(i, p->grad_get_flat(i) * coef);
            }
        }
    }
    return total_norm;
}

// ---------- Reverse-Mode Autograd Engine ----------

namespace {
void build_topo(const TensorPtr& t, std::unordered_set<const Tensor*>& visited, std::vector<TensorPtr>& topo) {
    if (!t || visited.count(t.get())) return;
    visited.insert(t.get());
    if (t->grad_node) {
        for (const auto& inp : t->grad_node->inputs) {
            build_topo(inp, visited, topo);
        }
    }
    topo.push_back(t);
}
} // namespace

void tensor_backward(const TensorPtr& loss) {
    if (!loss || loss->numel() != 1) {
        throw std::runtime_error("backward() requires a scalar (1-element) loss tensor");
    }
    if (!loss->requires_grad) {
        throw std::runtime_error("backward() called on tensor with requires_grad == false");
    }
    loss->ensure_grad();
    loss->grad_set_flat(0, 1.0);

    std::unordered_set<const Tensor*> visited;
    std::vector<TensorPtr> topo;
    build_topo(loss, visited, topo);

    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
        const auto& t = *it;
        if (t->grad_node && t->has_grad()) {
            t->grad_node->backward_fn(t->grad_tensor());
        }
    }
}

} // namespace rex

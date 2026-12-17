#pragma once

#include "runtime/gpu.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rex {

enum class DType {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F16,
    BF16,
    F32,
    F64
};

std::string dtype_name(DType dt);
DType parse_dtype(const std::string& name);
size_t dtype_size(DType dt);
bool dtype_is_float(DType dt);

// Global physical tensor memory telemetry (bytes)
size_t rex_live_tensor_bytes();
size_t rex_peak_tensor_bytes();
void rex_reset_peak_tensor_bytes();

// Overflow-safe shape product
size_t safe_shape_numel(const std::vector<int64_t>& shape);

// Compact, typed physical storage buffer
struct TensorBuffer {
    DType dtype;
    size_t count;
    std::vector<uint8_t> raw;

    TensorBuffer(DType dt, size_t n);
    ~TensorBuffer();

    TensorBuffer(const TensorBuffer&) = delete;
    TensorBuffer& operator=(const TensorBuffer&) = delete;

    size_t bytes() const { return raw.size(); }
    double get(size_t idx) const;
    void set(size_t idx, double val);
    void add(size_t idx, double delta);
    void fill_zero();

    template <typename T>
    T* ptr() { return reinterpret_cast<T*>(raw.data()); }
    template <typename T>
    const T* ptr() const { return reinterpret_cast<const T*>(raw.data()); }
};

struct Tensor;
using TensorPtr = std::shared_ptr<Tensor>;

struct GradNode {
    std::vector<TensorPtr> inputs;
    std::function<void(const TensorPtr& out_grad)> backward_fn;
};

struct Tensor : public std::enable_shared_from_this<Tensor> {
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
    size_t offset = 0;
    size_t numel_cached = 0;
    DType dtype = DType::F64;

    std::shared_ptr<TensorBuffer> storage;
    DeviceSpec device;
    std::shared_ptr<GpuBuffer> gpu_buf;

    // Autograd state: gradient buffer uses the tensor's own float dtype (f32 -> f32, f64 -> f64)
    bool requires_grad = false;
    std::shared_ptr<TensorBuffer> grad_storage;
    std::shared_ptr<GradNode> grad_node;

    static TensorPtr zeros(const std::vector<int64_t>& shape, DType dt = DType::F64, bool req_grad = false);
    static TensorPtr ones(const std::vector<int64_t>& shape, DType dt = DType::F64, bool req_grad = false);
    static TensorPtr full(const std::vector<int64_t>& shape, double val, DType dt = DType::F64, bool req_grad = false);
    static TensorPtr full_i64(const std::vector<int64_t>& shape, int64_t val, DType dt = DType::I64);
    static TensorPtr from_flat(const std::vector<int64_t>& shape, const std::vector<double>& data, DType dt = DType::F64, bool req_grad = false);
    static TensorPtr arange(double start, double end, double step = 1.0, DType dt = DType::F64);
    static TensorPtr rand_uniform(const std::vector<int64_t>& shape, DType dt = DType::F64, bool req_grad = false);
    static TensorPtr rand_normal(const std::vector<int64_t>& shape, double mean = 0.0, double std = 1.0, DType dt = DType::F64, bool req_grad = false);
    static TensorPtr kaiming_uniform(const std::vector<int64_t>& shape, DType dt = DType::F64, bool req_grad = false);
    static TensorPtr xavier_uniform(const std::vector<int64_t>& shape, DType dt = DType::F64, bool req_grad = false);

    size_t numel() const { return numel_cached; }
    size_t ndim() const { return shape.size(); }
    size_t storage_bytes() const { return storage ? storage->bytes() : 0; }
    size_t grad_bytes() const { return grad_storage ? grad_storage->bytes() : 0; }
    bool is_contiguous() const;
    TensorPtr contiguous() const;

    size_t physical_index(const std::vector<int64_t>& indices) const;
    size_t logical_to_physical(size_t logical_idx) const;
    double get_flat(size_t logical_idx) const;
    void set_flat(size_t logical_idx, double val);

    double at(const std::vector<int64_t>& indices) const;
    void set(const std::vector<int64_t>& indices, double val);

    void ensure_grad();
    bool has_grad() const { return grad_storage != nullptr; }
    double grad_get_flat(size_t idx) const;
    void grad_set_flat(size_t idx, double val);
    void grad_add_flat(size_t idx, double delta);
    void zero_grad();
    TensorPtr grad_tensor() const;
    TensorPtr detach() const;
    TensorPtr clone() const;
    TensorPtr to_dtype(DType target) const;
    TensorPtr to_device(const DeviceSpec& dev) const;

    std::string to_string() const;
};

void set_rng_seed(uint64_t seed);

// Core tensor operations (with autograd support when any input has requires_grad == true)
TensorPtr tensor_add(const TensorPtr& a, const TensorPtr& b);
TensorPtr tensor_sub(const TensorPtr& a, const TensorPtr& b);
TensorPtr tensor_mul(const TensorPtr& a, const TensorPtr& b);
TensorPtr tensor_div(const TensorPtr& a, const TensorPtr& b);
TensorPtr tensor_neg(const TensorPtr& a);

TensorPtr tensor_matmul(const TensorPtr& a, const TensorPtr& b);
TensorPtr tensor_sum(const TensorPtr& a);
TensorPtr tensor_mean(const TensorPtr& a);
TensorPtr tensor_sum_axis(const TensorPtr& a, int64_t axis);
TensorPtr tensor_max(const TensorPtr& a);
TensorPtr tensor_min(const TensorPtr& a);
TensorPtr tensor_argmax(const TensorPtr& a, int64_t axis = -1);

// Views & shape manipulation (zero-copy when contiguous/strided)
std::vector<int64_t> broadcast_shapes(const std::vector<int64_t>& a, const std::vector<int64_t>& b);
size_t broadcast_flat_index(size_t out_flat,
                            const std::vector<int64_t>& out_shape,
                            const std::vector<int64_t>& out_strides,
                            const TensorPtr& t);
TensorPtr tensor_reshape(const TensorPtr& a, const std::vector<int64_t>& new_shape);
TensorPtr tensor_transpose(const TensorPtr& a);
TensorPtr tensor_slice(const TensorPtr& a, int64_t dim, int64_t start, int64_t end);

// Elementwise & activations
TensorPtr tensor_exp(const TensorPtr& a);
TensorPtr tensor_log(const TensorPtr& a);
TensorPtr tensor_sqrt(const TensorPtr& a);
TensorPtr tensor_tanh(const TensorPtr& a);
TensorPtr tensor_relu(const TensorPtr& a);
TensorPtr tensor_sigmoid(const TensorPtr& a);
TensorPtr tensor_softmax(const TensorPtr& a);
TensorPtr tensor_gelu(const TensorPtr& a);
TensorPtr tensor_silu(const TensorPtr& a);
TensorPtr tensor_leaky_relu(const TensorPtr& a, double alpha = 0.01);

// Neural network building-block ops (Phase 3)
TensorPtr tensor_conv2d(const TensorPtr& input, const TensorPtr& weight, const TensorPtr& bias = nullptr,
                        int64_t stride = 1, int64_t padding = 0);
TensorPtr tensor_max_pool2d(const TensorPtr& input, int64_t kernel_size, int64_t stride = -1);
TensorPtr tensor_avg_pool2d(const TensorPtr& input, int64_t kernel_size, int64_t stride = -1);
TensorPtr tensor_batch_norm(const TensorPtr& input, const TensorPtr& gamma, const TensorPtr& beta,
                            const TensorPtr& running_mean, const TensorPtr& running_var,
                            bool training = true, double momentum = 0.1, double eps = 1e-5);
TensorPtr tensor_dropout(const TensorPtr& input, double p = 0.5, bool training = true);
TensorPtr tensor_embedding(const TensorPtr& weight, const TensorPtr& indices);
TensorPtr tensor_attention(const TensorPtr& q, const TensorPtr& k, const TensorPtr& v);

// Differentiable loss functions
TensorPtr tensor_mse_loss(const TensorPtr& pred, const TensorPtr& target);
TensorPtr tensor_cross_entropy_loss(const TensorPtr& logits, const TensorPtr& target_indices);
TensorPtr tensor_bce_loss(const TensorPtr& pred, const TensorPtr& target);
TensorPtr tensor_huber_loss(const TensorPtr& pred, const TensorPtr& target, double delta = 1.0);

// Gradient utilities & autograd engine
double tensor_clip_grad_norm(const std::vector<TensorPtr>& params, double max_norm);
void tensor_backward(const TensorPtr& loss);

// Autograd global context (no_grad)
bool rex_grad_enabled();
void rex_set_grad_enabled(bool enabled);

// v4.0.0 Tensor operations
TensorPtr tensor_cat(const std::vector<TensorPtr>& tensors, int64_t axis = 0);
TensorPtr tensor_stack(const std::vector<TensorPtr>& tensors, int64_t axis = 0);
TensorPtr tensor_bmm(const TensorPtr& a, const TensorPtr& b);
TensorPtr tensor_layer_norm(const TensorPtr& x, double eps = 1e-5);
TensorPtr tensor_masked_fill(const TensorPtr& x, const TensorPtr& mask, double val);
bool tensor_is_finite(const TensorPtr& x);
TensorPtr tensor_gather(const TensorPtr& x, int64_t dim, const TensorPtr& index);
TensorPtr tensor_scatter(const TensorPtr& x, int64_t dim, const TensorPtr& index, const TensorPtr& src);
TensorPtr tensor_jvp_fd(const std::function<TensorPtr(const TensorPtr&)>& fn,
                        const TensorPtr& x, const TensorPtr& v, double eps = 1e-5);

} // namespace rex

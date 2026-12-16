#include "runtime/nn_v4.hpp"

#include <cmath>
#include <stdexcept>

namespace rex {

TensorPtr positional_encoding(int64_t seq_len, int64_t d_model, DType dt) {
    if (seq_len <= 0 || d_model <= 0) throw std::runtime_error("positional_encoding requires positive seq_len and d_model");
    auto pe = Tensor::zeros({seq_len, d_model}, dt, false);
    for (int64_t pos = 0; pos < seq_len; ++pos) {
        for (int64_t i = 0; i < d_model; i += 2) {
            double div_term = std::pow(10000.0, static_cast<double>(i) / static_cast<double>(d_model));
            double angle = static_cast<double>(pos) / div_term;
            pe->set({pos, i}, std::sin(angle));
            if (i + 1 < d_model) {
                pe->set({pos, i + 1}, std::cos(angle));
            }
        }
    }
    return pe;
}

TensorPtr multi_head_attention(const TensorPtr& q, const TensorPtr& k, const TensorPtr& v,
                               int64_t num_heads, const TensorPtr& w_o) {
    if (q->ndim() != 2 || k->ndim() != 2 || v->ndim() != 2) {
        throw std::runtime_error("multi_head_attention requires 2D tensors [seq_len, d_model]");
    }
    int64_t d_model = q->shape[1];
    if (num_heads <= 0 || d_model % num_heads != 0) {
        throw std::runtime_error("d_model must be divisible by num_heads");
    }
    int64_t head_dim = d_model / num_heads;
    std::vector<TensorPtr> heads;
    heads.reserve(static_cast<size_t>(num_heads));
    for (int64_t h = 0; h < num_heads; ++h) {
        int64_t s = h * head_dim;
        int64_t e = s + head_dim;
        auto qh = tensor_slice(q, 1, s, e);
        auto kh = tensor_slice(k, 1, s, e);
        auto vh = tensor_slice(v, 1, s, e);
        heads.push_back(tensor_attention(qh, kh, vh));
    }
    auto concat = tensor_cat(heads, 1);
    if (w_o) return tensor_matmul(concat, w_o);
    return concat;
}

TransformerBlock TransformerBlock::create(int64_t d_model, int64_t num_heads, int64_t d_ff) {
    if (d_model <= 0 || num_heads <= 0 || d_model % num_heads != 0 || d_ff <= 0) {
        throw std::runtime_error("Invalid TransformerBlock dimensions");
    }
    TransformerBlock tb;
    tb.d_model = d_model;
    tb.num_heads = num_heads;
    tb.d_ff = d_ff;
    tb.w_q = Tensor::xavier_uniform({d_model, d_model}, DType::F32, true);
    tb.w_k = Tensor::xavier_uniform({d_model, d_model}, DType::F32, true);
    tb.w_v = Tensor::xavier_uniform({d_model, d_model}, DType::F32, true);
    tb.w_o = Tensor::xavier_uniform({d_model, d_model}, DType::F32, true);
    tb.w_ff1 = Tensor::kaiming_uniform({d_model, d_ff}, DType::F32, true);
    tb.b_ff1 = Tensor::zeros({1, d_ff}, DType::F32, true);
    tb.w_ff2 = Tensor::kaiming_uniform({d_ff, d_model}, DType::F32, true);
    tb.b_ff2 = Tensor::zeros({1, d_model}, DType::F32, true);
    return tb;
}

TensorPtr TransformerBlock::forward(const TensorPtr& x) const {
    auto ln1 = tensor_layer_norm(x);
    auto q = tensor_matmul(ln1, w_q);
    auto k = tensor_matmul(ln1, w_k);
    auto v = tensor_matmul(ln1, w_v);
    auto attn_out = multi_head_attention(q, k, v, num_heads, w_o);
    auto x1 = tensor_add(x, attn_out);

    auto ln2 = tensor_layer_norm(x1);
    auto h = tensor_gelu(tensor_add(tensor_matmul(ln2, w_ff1), b_ff1));
    auto ffn_out = tensor_add(tensor_matmul(h, w_ff2), b_ff2);
    return tensor_add(x1, ffn_out);
}

std::vector<TensorPtr> TransformerBlock::parameters() const {
    return {w_q, w_k, w_v, w_o, w_ff1, b_ff1, w_ff2, b_ff2};
}

LSTMCell LSTMCell::create(int64_t input_size, int64_t hidden_size) {
    LSTMCell cell;
    cell.input_size = input_size;
    cell.hidden_size = hidden_size;
    cell.w_ih = Tensor::xavier_uniform({input_size, 4 * hidden_size}, DType::F32, true);
    cell.w_hh = Tensor::xavier_uniform({hidden_size, 4 * hidden_size}, DType::F32, true);
    cell.b_ih = Tensor::zeros({1, 4 * hidden_size}, DType::F32, true);
    cell.b_hh = Tensor::zeros({1, 4 * hidden_size}, DType::F32, true);
    return cell;
}

std::pair<TensorPtr, TensorPtr> LSTMCell::forward(const TensorPtr& x, const TensorPtr& h, const TensorPtr& c) const {
    auto gates = tensor_add(tensor_add(tensor_matmul(x, w_ih), b_ih),
                            tensor_add(tensor_matmul(h, w_hh), b_hh));
    int64_t H = hidden_size;
    auto i_gate = tensor_sigmoid(tensor_slice(gates, 1, 0, H));
    auto f_gate = tensor_sigmoid(tensor_slice(gates, 1, H, 2 * H));
    auto g_gate = tensor_tanh(tensor_slice(gates, 1, 2 * H, 3 * H));
    auto o_gate = tensor_sigmoid(tensor_slice(gates, 1, 3 * H, 4 * H));

    auto c_next = tensor_add(tensor_mul(f_gate, c), tensor_mul(i_gate, g_gate));
    auto h_next = tensor_mul(o_gate, tensor_tanh(c_next));
    return {h_next, c_next};
}

std::vector<TensorPtr> LSTMCell::parameters() const {
    return {w_ih, w_hh, b_ih, b_hh};
}

GRUCell GRUCell::create(int64_t input_size, int64_t hidden_size) {
    GRUCell cell;
    cell.input_size = input_size;
    cell.hidden_size = hidden_size;
    cell.w_ih = Tensor::xavier_uniform({input_size, 3 * hidden_size}, DType::F32, true);
    cell.w_hh = Tensor::xavier_uniform({hidden_size, 3 * hidden_size}, DType::F32, true);
    cell.b_ih = Tensor::zeros({1, 3 * hidden_size}, DType::F32, true);
    cell.b_hh = Tensor::zeros({1, 3 * hidden_size}, DType::F32, true);
    return cell;
}

TensorPtr GRUCell::forward(const TensorPtr& x, const TensorPtr& h) const {
    auto gx = tensor_add(tensor_matmul(x, w_ih), b_ih);
    auto gh = tensor_add(tensor_matmul(h, w_hh), b_hh);
    int64_t H = hidden_size;

    auto z = tensor_sigmoid(tensor_add(tensor_slice(gx, 1, 0, H), tensor_slice(gh, 1, 0, H)));
    auto r = tensor_sigmoid(tensor_add(tensor_slice(gx, 1, H, 2 * H), tensor_slice(gh, 1, H, 2 * H)));
    auto n = tensor_tanh(tensor_add(tensor_slice(gx, 1, 2 * H, 3 * H),
                                    tensor_mul(r, tensor_slice(gh, 1, 2 * H, 3 * H))));
    auto ones = Tensor::ones(z->shape, z->dtype, false);
    auto one_minus_z = tensor_sub(ones, z);
    return tensor_add(tensor_mul(one_minus_z, n), tensor_mul(z, h));
}

std::vector<TensorPtr> GRUCell::parameters() const {
    return {w_ih, w_hh, b_ih, b_hh};
}

bool EarlyStopping::step(double val_loss) {
    if (val_loss < best_loss - min_delta) {
        best_loss = val_loss;
        bad_epochs = 0;
        stopped = false;
    } else {
        ++bad_epochs;
        if (bad_epochs >= patience) stopped = true;
    }
    return stopped;
}

void distributed_all_reduce_grads(const std::vector<std::vector<TensorPtr>>& worker_params) {
    if (worker_params.empty()) return;
    size_t num_workers = worker_params.size();
    size_t num_params = worker_params[0].size();
    for (size_t w = 1; w < num_workers; ++w) {
        if (worker_params[w].size() != num_params) {
            throw std::runtime_error("distributed_all_reduce_grads: worker parameter count mismatch");
        }
    }
    for (size_t p = 0; p < num_params; ++p) {
        size_t n = worker_params[0][p]->numel();
        for (size_t i = 0; i < n; ++i) {
            double sum = 0.0;
            for (size_t w = 0; w < num_workers; ++w) {
                if (worker_params[w][p]->has_grad()) {
                    sum += worker_params[w][p]->grad_get_flat(i);
                }
            }
            double avg = sum / static_cast<double>(num_workers);
            for (size_t w = 0; w < num_workers; ++w) {
                worker_params[w][p]->ensure_grad();
                worker_params[w][p]->grad_set_flat(i, avg);
            }
        }
    }
}

} // namespace rex

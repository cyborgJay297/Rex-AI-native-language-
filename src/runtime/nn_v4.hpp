#pragma once

#include "runtime/nn.hpp"
#include "runtime/tensor.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace rex {

// Sinusoidal Positional Encoding [seq_len, d_model]
TensorPtr positional_encoding(int64_t seq_len, int64_t d_model, DType dt = DType::F32);

// Multi-Head Attention: Q, K, V [seq_len, d_model] -> [seq_len, d_model]
TensorPtr multi_head_attention(const TensorPtr& q, const TensorPtr& k, const TensorPtr& v,
                               int64_t num_heads, const TensorPtr& w_o = nullptr);

// Transformer Encoder Block (Pre-LN: x + Attention(LN(x)) -> x + FFN(LN(x)))
struct TransformerBlock {
    int64_t d_model = 0;
    int64_t num_heads = 1;
    int64_t d_ff = 0;
    TensorPtr w_q, w_k, w_v, w_o;
    TensorPtr w_ff1, b_ff1, w_ff2, b_ff2;

    static TransformerBlock create(int64_t d_model, int64_t num_heads, int64_t d_ff);
    TensorPtr forward(const TensorPtr& x) const;
    std::vector<TensorPtr> parameters() const;
};

// LSTM Step: x [batch, input_size], h [batch, hidden_size], c [batch, hidden_size] -> {h_next, c_next}
struct LSTMCell {
    int64_t input_size = 0;
    int64_t hidden_size = 0;
    TensorPtr w_ih, w_hh, b_ih, b_hh; // 4 * hidden_size

    static LSTMCell create(int64_t input_size, int64_t hidden_size);
    std::pair<TensorPtr, TensorPtr> forward(const TensorPtr& x, const TensorPtr& h, const TensorPtr& c) const;
    std::vector<TensorPtr> parameters() const;
};

// GRU Step: x [batch, input_size], h [batch, hidden_size] -> h_next
struct GRUCell {
    int64_t input_size = 0;
    int64_t hidden_size = 0;
    TensorPtr w_ih, w_hh, b_ih, b_hh; // 3 * hidden_size

    static GRUCell create(int64_t input_size, int64_t hidden_size);
    TensorPtr forward(const TensorPtr& x, const TensorPtr& h) const;
    std::vector<TensorPtr> parameters() const;
};

// Early Stopping helper
struct EarlyStopping {
    int64_t patience = 5;
    double min_delta = 1e-4;
    double best_loss = 1e30;
    int64_t bad_epochs = 0;
    bool stopped = false;

    bool step(double val_loss);
};

// CPU Multi-Worker Data-Parallel Gradient Synchronization (AllReduce average across worker parameter lists)
void distributed_all_reduce_grads(const std::vector<std::vector<TensorPtr>>& worker_params);

} // namespace rex

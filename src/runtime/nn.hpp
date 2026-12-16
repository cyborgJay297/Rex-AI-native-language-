#pragma once

#include "runtime/tensor.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rex {

enum class LayerKind : uint8_t {
    Linear = 1,
    ReLU = 2,
    Sigmoid = 3,
    Tanh = 4,
    Softmax = 5,
    GELU = 6,
    SiLU = 7,
    LeakyReLU = 8,
    Conv2D = 9,
    MaxPool2D = 10,
    AvgPool2D = 11,
    BatchNorm = 12,
    Dropout = 13,
    Embedding = 14
};

struct Layer {
    LayerKind kind = LayerKind::ReLU;
    int64_t in_features = 0;
    int64_t out_features = 0;
    int64_t kernel_size = 0;
    int64_t stride = 1;
    int64_t padding = 0;
    double param_scalar = 0.0; // alpha for LeakyReLU, p for Dropout, momentum for BatchNorm

    TensorPtr weight;
    TensorPtr bias;
    TensorPtr running_mean;
    TensorPtr running_var;

    static Layer make_linear(int64_t in_f, int64_t out_f);
    static Layer make_activation(LayerKind k, double scalar = 0.01);
    static Layer make_conv2d(int64_t in_c, int64_t out_c, int64_t kernel_size, int64_t stride = 1, int64_t padding = 0);
    static Layer make_pool2d(LayerKind k, int64_t kernel_size, int64_t stride = -1);
    static Layer make_batch_norm(int64_t num_features, double momentum = 0.1);
    static Layer make_dropout(double p = 0.5);
    static Layer make_embedding(int64_t vocab_size, int64_t embed_dim);

    TensorPtr forward(const TensorPtr& x, bool training = true) const;
    std::string describe() const;
};

struct ModelValue;
using ModelPtr = std::shared_ptr<ModelValue>;

struct ModelValue {
    std::string name;
    std::vector<Layer> layers;
    bool training = true;

    static ModelPtr create(std::string name, std::vector<Layer> layers);
    void set_training(bool mode) { training = mode; }
    TensorPtr forward(const TensorPtr& x) const;
    std::vector<TensorPtr> parameters() const;
    std::string to_string() const;
};

struct OptimizerValue;
using OptimizerPtr = std::shared_ptr<OptimizerValue>;

struct OptimizerValue {
    enum class Kind { SGD, Adam, AdamW, RMSprop };
    Kind kind = Kind::SGD;
    std::vector<TensorPtr> params;
    double lr = 0.01;
    double initial_lr = 0.01;
    double momentum = 0.0;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double alpha = 0.99; // RMSprop smoothing
    double weight_decay = 0.0;
    double eps = 1e-8;
    int64_t t = 0;

    std::vector<std::vector<double>> m_buf;
    std::vector<std::vector<double>> v_buf;

    static OptimizerPtr make_sgd(std::vector<TensorPtr> params, double lr, double momentum = 0.0);
    static OptimizerPtr make_adam(std::vector<TensorPtr> params, double lr = 0.001, double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8);
    static OptimizerPtr make_adamw(std::vector<TensorPtr> params, double lr = 0.001, double weight_decay = 0.01, double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8);
    static OptimizerPtr make_rmsprop(std::vector<TensorPtr> params, double lr = 0.01, double alpha = 0.99, double eps = 1e-8);

    void step();
    void zero_grad();
    void set_lr(double new_lr);
    double step_lr_schedule(int64_t epoch, int64_t step_size, double gamma);
    double cosine_lr_schedule(int64_t epoch, int64_t t_max, double eta_min = 0.0);
    std::string to_string() const;
};

} // namespace rex

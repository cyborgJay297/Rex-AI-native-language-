#include "runtime/nn.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>

namespace rex {

Layer Layer::make_linear(int64_t in_f, int64_t out_f) {
    if (in_f <= 0 || out_f <= 0) {
        throw std::runtime_error("Linear layer dimensions must be positive");
    }
    Layer l;
    l.kind = LayerKind::Linear;
    l.in_features = in_f;
    l.out_features = out_f;
    double std_dev = std::sqrt(2.0 / static_cast<double>(in_f));
    l.weight = Tensor::rand_normal({in_f, out_f}, 0.0, std_dev, DType::F64, true);
    l.bias = Tensor::zeros({1, out_f}, DType::F64, true);
    return l;
}

Layer Layer::make_activation(LayerKind k, double scalar) {
    Layer l;
    l.kind = k;
    l.param_scalar = scalar;
    return l;
}

Layer Layer::make_conv2d(int64_t in_c, int64_t out_c, int64_t kernel_size, int64_t stride, int64_t padding) {
    if (in_c <= 0 || out_c <= 0 || kernel_size <= 0 || stride <= 0 || padding < 0) {
        throw std::runtime_error("Invalid Conv2D parameters");
    }
    Layer l;
    l.kind = LayerKind::Conv2D;
    l.in_features = in_c;
    l.out_features = out_c;
    l.kernel_size = kernel_size;
    l.stride = stride;
    l.padding = padding;
    l.weight = Tensor::kaiming_uniform({out_c, in_c, kernel_size, kernel_size}, DType::F64, true);
    l.bias = Tensor::zeros({out_c}, DType::F64, true);
    return l;
}

Layer Layer::make_pool2d(LayerKind k, int64_t kernel_size, int64_t stride) {
    if (kernel_size <= 0) throw std::runtime_error("Pool2D kernel_size must be > 0");
    Layer l;
    l.kind = k;
    l.kernel_size = kernel_size;
    l.stride = stride > 0 ? stride : kernel_size;
    return l;
}

Layer Layer::make_batch_norm(int64_t num_features, double momentum) {
    if (num_features <= 0) throw std::runtime_error("BatchNorm num_features must be > 0");
    Layer l;
    l.kind = LayerKind::BatchNorm;
    l.in_features = num_features;
    l.out_features = num_features;
    l.param_scalar = momentum;
    l.weight = Tensor::ones({num_features}, DType::F64, true);
    l.bias = Tensor::zeros({num_features}, DType::F64, true);
    l.running_mean = Tensor::zeros({num_features}, DType::F64, false);
    l.running_var = Tensor::ones({num_features}, DType::F64, false);
    return l;
}

Layer Layer::make_dropout(double p) {
    if (p < 0.0 || p >= 1.0) throw std::runtime_error("Dropout p must be in [0, 1)");
    Layer l;
    l.kind = LayerKind::Dropout;
    l.param_scalar = p;
    return l;
}

Layer Layer::make_embedding(int64_t vocab_size, int64_t embed_dim) {
    if (vocab_size <= 0 || embed_dim <= 0) throw std::runtime_error("Embedding dimensions must be > 0");
    Layer l;
    l.kind = LayerKind::Embedding;
    l.in_features = vocab_size;
    l.out_features = embed_dim;
    l.weight = Tensor::rand_normal({vocab_size, embed_dim}, 0.0, 0.1, DType::F64, true);
    return l;
}

TensorPtr Layer::forward(const TensorPtr& x, bool training) const {
    switch (kind) {
        case LayerKind::Linear: {
            if (x->ndim() != 2 || x->shape[1] != in_features) {
                throw std::runtime_error("Linear layer expected input [batch, " + std::to_string(in_features) + "]");
            }
            return tensor_add(tensor_matmul(x, weight), bias);
        }
        case LayerKind::ReLU: return tensor_relu(x);
        case LayerKind::Sigmoid: return tensor_sigmoid(x);
        case LayerKind::Tanh: return tensor_tanh(x);
        case LayerKind::Softmax: return tensor_softmax(x);
        case LayerKind::GELU: return tensor_gelu(x);
        case LayerKind::SiLU: return tensor_silu(x);
        case LayerKind::LeakyReLU: return tensor_leaky_relu(x, param_scalar);
        case LayerKind::Conv2D: return tensor_conv2d(x, weight, bias, stride, padding);
        case LayerKind::MaxPool2D: return tensor_max_pool2d(x, kernel_size, stride);
        case LayerKind::AvgPool2D: return tensor_avg_pool2d(x, kernel_size, stride);
        case LayerKind::BatchNorm: return tensor_batch_norm(x, weight, bias, running_mean, running_var, training, param_scalar);
        case LayerKind::Dropout: return tensor_dropout(x, param_scalar, training);
        case LayerKind::Embedding: return tensor_embedding(weight, x);
    }
    throw std::runtime_error("Unknown layer kind");
}

std::string Layer::describe() const {
    switch (kind) {
        case LayerKind::Linear:
            return "Linear(" + std::to_string(in_features) + " -> " + std::to_string(out_features) + ")";
        case LayerKind::ReLU: return "ReLU()";
        case LayerKind::Sigmoid: return "Sigmoid()";
        case LayerKind::Tanh: return "Tanh()";
        case LayerKind::Softmax: return "Softmax()";
        case LayerKind::GELU: return "GELU()";
        case LayerKind::SiLU: return "SiLU()";
        case LayerKind::LeakyReLU: return "LeakyReLU(" + std::to_string(param_scalar) + ")";
        case LayerKind::Conv2D:
            return "Conv2D(" + std::to_string(in_features) + " -> " + std::to_string(out_features) +
                   ", k=" + std::to_string(kernel_size) + ")";
        case LayerKind::MaxPool2D: return "MaxPool2D(k=" + std::to_string(kernel_size) + ")";
        case LayerKind::AvgPool2D: return "AvgPool2D(k=" + std::to_string(kernel_size) + ")";
        case LayerKind::BatchNorm: return "BatchNorm(" + std::to_string(in_features) + ")";
        case LayerKind::Dropout: return "Dropout(p=" + std::to_string(param_scalar) + ")";
        case LayerKind::Embedding:
            return "Embedding(" + std::to_string(in_features) + ", " + std::to_string(out_features) + ")";
    }
    return "UnknownLayer";
}

ModelPtr ModelValue::create(std::string name, std::vector<Layer> layers) {
    auto m = std::make_shared<ModelValue>();
    m->name = std::move(name);
    m->layers = std::move(layers);
    return m;
}

TensorPtr ModelValue::forward(const TensorPtr& x) const {
    TensorPtr cur = x;
    for (const auto& l : layers) {
        cur = l.forward(cur, training);
    }
    return cur;
}

std::vector<TensorPtr> ModelValue::parameters() const {
    std::vector<TensorPtr> ps;
    for (const auto& l : layers) {
        if (l.kind == LayerKind::Linear || l.kind == LayerKind::Conv2D ||
            l.kind == LayerKind::BatchNorm || l.kind == LayerKind::Embedding) {
            if (l.weight) ps.push_back(l.weight);
            if (l.bias) ps.push_back(l.bias);
        }
    }
    return ps;
}

std::string ModelValue::to_string() const {
    std::ostringstream oss;
    oss << "model " << (name.empty() ? "<anonymous>" : name) << "(" << layers.size() << " layers, "
        << (training ? "train" : "eval") << ")";
    return oss.str();
}

OptimizerPtr OptimizerValue::make_sgd(std::vector<TensorPtr> params, double lr, double momentum) {
    if (lr <= 0.0) throw std::runtime_error("Optimizer learning rate must be > 0");
    auto opt = std::make_shared<OptimizerValue>();
    opt->kind = Kind::SGD;
    opt->params = std::move(params);
    opt->lr = lr;
    opt->initial_lr = lr;
    opt->momentum = momentum;
    opt->m_buf.resize(opt->params.size());
    for (size_t i = 0; i < opt->params.size(); ++i) {
        opt->m_buf[i].assign(opt->params[i]->numel(), 0.0);
    }
    return opt;
}

OptimizerPtr OptimizerValue::make_adam(std::vector<TensorPtr> params, double lr, double beta1, double beta2, double eps) {
    if (lr <= 0.0) throw std::runtime_error("Optimizer learning rate must be > 0");
    auto opt = std::make_shared<OptimizerValue>();
    opt->kind = Kind::Adam;
    opt->params = std::move(params);
    opt->lr = lr;
    opt->initial_lr = lr;
    opt->beta1 = beta1;
    opt->beta2 = beta2;
    opt->eps = eps;
    opt->m_buf.resize(opt->params.size());
    opt->v_buf.resize(opt->params.size());
    for (size_t i = 0; i < opt->params.size(); ++i) {
        opt->m_buf[i].assign(opt->params[i]->numel(), 0.0);
        opt->v_buf[i].assign(opt->params[i]->numel(), 0.0);
    }
    return opt;
}

OptimizerPtr OptimizerValue::make_adamw(std::vector<TensorPtr> params, double lr, double weight_decay, double beta1, double beta2, double eps) {
    auto opt = make_adam(std::move(params), lr, beta1, beta2, eps);
    opt->kind = Kind::AdamW;
    opt->weight_decay = weight_decay;
    return opt;
}

OptimizerPtr OptimizerValue::make_rmsprop(std::vector<TensorPtr> params, double lr, double alpha, double eps) {
    if (lr <= 0.0) throw std::runtime_error("Optimizer learning rate must be > 0");
    auto opt = std::make_shared<OptimizerValue>();
    opt->kind = Kind::RMSprop;
    opt->params = std::move(params);
    opt->lr = lr;
    opt->initial_lr = lr;
    opt->alpha = alpha;
    opt->eps = eps;
    opt->v_buf.resize(opt->params.size());
    for (size_t i = 0; i < opt->params.size(); ++i) {
        opt->v_buf[i].assign(opt->params[i]->numel(), 0.0);
    }
    return opt;
}

void OptimizerValue::step() {
    ++t;
    for (size_t p_idx = 0; p_idx < params.size(); ++p_idx) {
        TensorPtr& p = params[p_idx];
        if (!p->has_grad()) continue;
        size_t n = p->numel();
        if (kind == Kind::SGD) {
            auto& vel = m_buf[p_idx];
            for (size_t i = 0; i < n; ++i) {
                double g = p->grad_get_flat(i);
                if (momentum > 0.0) {
                    vel[i] = momentum * vel[i] + g;
                    p->set_flat(i, p->get_flat(i) - lr * vel[i]);
                } else {
                    p->set_flat(i, p->get_flat(i) - lr * g);
                }
            }
        } else if (kind == Kind::RMSprop) {
            auto& v = v_buf[p_idx];
            for (size_t i = 0; i < n; ++i) {
                double g = p->grad_get_flat(i);
                v[i] = alpha * v[i] + (1.0 - alpha) * g * g;
                p->set_flat(i, p->get_flat(i) - lr * g / (std::sqrt(v[i]) + eps));
            }
        } else {
            auto& m = m_buf[p_idx];
            auto& v = v_buf[p_idx];
            double b1_corr = 1.0 - std::pow(beta1, static_cast<double>(t));
            double b2_corr = 1.0 - std::pow(beta2, static_cast<double>(t));
            for (size_t i = 0; i < n; ++i) {
                double w = p->get_flat(i);
                if (kind == Kind::AdamW && weight_decay > 0.0) {
                    w -= lr * weight_decay * w;
                }
                double g = p->grad_get_flat(i);
                m[i] = beta1 * m[i] + (1.0 - beta1) * g;
                v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
                double m_hat = m[i] / b1_corr;
                double v_hat = v[i] / b2_corr;
                p->set_flat(i, w - lr * m_hat / (std::sqrt(v_hat) + eps));
            }
        }
    }
}

void OptimizerValue::zero_grad() {
    for (auto& p : params) {
        p->zero_grad();
    }
}

void OptimizerValue::set_lr(double new_lr) {
    if (new_lr <= 0.0) throw std::runtime_error("Learning rate must be > 0");
    lr = new_lr;
}

double OptimizerValue::step_lr_schedule(int64_t epoch, int64_t step_size, double gamma) {
    if (step_size <= 0) throw std::runtime_error("step_size must be > 0");
    int64_t factor = epoch / step_size;
    lr = initial_lr * std::pow(gamma, static_cast<double>(factor));
    return lr;
}

double OptimizerValue::cosine_lr_schedule(int64_t epoch, int64_t t_max, double eta_min) {
    if (t_max <= 0) throw std::runtime_error("t_max must be > 0");
    double progress = std::min(1.0, static_cast<double>(epoch) / static_cast<double>(t_max));
    constexpr double kPi = 3.14159265358979323846;
    lr = eta_min + 0.5 * (initial_lr - eta_min) * (1.0 + std::cos(kPi * progress));
    return lr;
}

std::string OptimizerValue::to_string() const {
    const char* kname = "SGD";
    if (kind == Kind::Adam) kname = "Adam";
    else if (kind == Kind::AdamW) kname = "AdamW";
    else if (kind == Kind::RMSprop) kname = "RMSprop";
    return std::string("optimizer(") + kname + ", lr=" + std::to_string(lr) + ")";
}

} // namespace rex

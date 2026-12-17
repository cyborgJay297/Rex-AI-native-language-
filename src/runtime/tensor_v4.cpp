#include "runtime/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace rex {

TensorPtr tensor_cat(const std::vector<TensorPtr>& tensors, int64_t axis) {
    if (tensors.empty()) throw std::runtime_error("tensor_cat: empty tensor list");
    for (const auto& t : tensors) {
        if (!t) throw std::runtime_error("tensor_cat: null tensor");
    }
    auto first = tensors[0]->contiguous();
    int64_t nd = static_cast<int64_t>(first->ndim());
    if (axis < 0) axis += nd;
    if (axis < 0 || axis >= nd) throw std::runtime_error("tensor_cat: axis out of range");

    int64_t total_axis = 0;
    bool req_grad = false;
    for (const auto& t : tensors) {
        if (static_cast<int64_t>(t->ndim()) != nd) throw std::runtime_error("tensor_cat: rank mismatch");
        if (t->dtype != first->dtype) throw std::runtime_error("tensor_cat: dtype mismatch");
        req_grad = req_grad || t->requires_grad;
        for (int64_t d = 0; d < nd; ++d) {
            if (d != axis && t->shape[static_cast<size_t>(d)] != first->shape[static_cast<size_t>(d)]) {
                throw std::runtime_error("tensor_cat: shape mismatch on non-concat axis");
            }
        }
        total_axis += t->shape[static_cast<size_t>(axis)];
    }

    std::vector<int64_t> out_shape = first->shape;
    out_shape[static_cast<size_t>(axis)] = total_axis;
    auto out = Tensor::zeros(out_shape, first->dtype, req_grad);

    int64_t outer = 1;
    for (int64_t d = 0; d < axis; ++d) outer *= out_shape[static_cast<size_t>(d)];
    int64_t inner = 1;
    for (int64_t d = axis + 1; d < nd; ++d) inner *= out_shape[static_cast<size_t>(d)];

    int64_t axis_offset = 0;
    for (const auto& t_in : tensors) {
        auto t = t_in->contiguous();
        int64_t cur_axis = t->shape[static_cast<size_t>(axis)];
        for (int64_t o = 0; o < outer; ++o) {
            for (int64_t a = 0; a < cur_axis; ++a) {
                for (int64_t i = 0; i < inner; ++i) {
                    size_t src_idx = static_cast<size_t>((o * cur_axis + a) * inner + i);
                    size_t dst_idx = static_cast<size_t>((o * total_axis + (axis_offset + a)) * inner + i);
                    out->set_flat(dst_idx, t->get_flat(src_idx));
                }
            }
        }
        axis_offset += cur_axis;
    }
    if (out->requires_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = tensors;
        node->backward_fn = [tensors, axis, outer, inner, total_axis](const TensorPtr& grad) {
            int64_t axis_offset = 0;
            for (const auto& tensor : tensors) {
                const int64_t cur_axis = tensor->shape[static_cast<size_t>(axis)];
                if (tensor->requires_grad) tensor->ensure_grad();
                for (int64_t o = 0; o < outer; ++o) {
                    for (int64_t a = 0; a < cur_axis; ++a) {
                        for (int64_t i = 0; i < inner; ++i) {
                            const size_t src_idx = static_cast<size_t>((o * total_axis + (axis_offset + a)) * inner + i);
                            const size_t dst_idx = static_cast<size_t>((o * cur_axis + a) * inner + i);
                            if (tensor->requires_grad) tensor->grad_add_flat(dst_idx, grad->get_flat(src_idx));
                        }
                    }
                }
                axis_offset += cur_axis;
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr tensor_stack(const std::vector<TensorPtr>& tensors, int64_t axis) {
    if (tensors.empty()) throw std::runtime_error("tensor_stack: empty tensor list");
    int64_t nd = static_cast<int64_t>(tensors[0]->ndim());
    if (axis < 0) axis += nd + 1;
    if (axis < 0 || axis > nd) throw std::runtime_error("tensor_stack: axis out of range");

    std::vector<TensorPtr> expanded;
    expanded.reserve(tensors.size());
    for (const auto& t : tensors) {
        if (t->shape != tensors[0]->shape) throw std::runtime_error("tensor_stack: all tensors must have the same shape");
        std::vector<int64_t> ns = t->shape;
        ns.insert(ns.begin() + axis, 1);
        expanded.push_back(tensor_reshape(t, ns));
    }
    return tensor_cat(expanded, axis);
}

TensorPtr tensor_bmm(const TensorPtr& a_in, const TensorPtr& b_in) {
    if (a_in->ndim() != 3 || b_in->ndim() != 3) {
        throw std::runtime_error("tensor_bmm requires 3D tensors [B, M, K] and [B, K, N]");
    }
    int64_t B = a_in->shape[0], M = a_in->shape[1], K = a_in->shape[2];
    if (b_in->shape[0] != B || b_in->shape[1] != K) {
        throw std::runtime_error("tensor_bmm shape mismatch");
    }
    int64_t N = b_in->shape[2];
    auto a = a_in->contiguous();
    auto b = b_in->contiguous();
    bool req_grad = (a->requires_grad || b->requires_grad) && rex_grad_enabled() && dtype_is_float(a->dtype);
    auto out = Tensor::zeros({B, M, N}, a->dtype, req_grad);

    for (int64_t batch = 0; batch < B; ++batch) {
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t k = 0; k < K; ++k) {
                double aik = a->get_flat(static_cast<size_t>((batch * M + i) * K + k));
                for (int64_t j = 0; j < N; ++j) {
                    size_t oidx = static_cast<size_t>((batch * M + i) * N + j);
                    double bkj = b->get_flat(static_cast<size_t>((batch * K + k) * N + j));
                    out->set_flat(oidx, out->get_flat(oidx) + aik * bkj);
                }
            }
        }
    }
    if (req_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {a, b};
        node->backward_fn = [a, b, B, M, K, N](const TensorPtr& g) {
            if (a->requires_grad) {
                a->ensure_grad();
                for (int64_t batch = 0; batch < B; ++batch) {
                    for (int64_t i = 0; i < M; ++i) {
                        for (int64_t k = 0; k < K; ++k) {
                            double acc = 0.0;
                            for (int64_t j = 0; j < N; ++j) {
                                acc += g->get_flat(static_cast<size_t>((batch * M + i) * N + j)) *
                                       b->get_flat(static_cast<size_t>((batch * K + k) * N + j));
                            }
                            a->grad_add_flat(static_cast<size_t>((batch * M + i) * K + k), acc);
                        }
                    }
                }
            }
            if (b->requires_grad) {
                b->ensure_grad();
                for (int64_t batch = 0; batch < B; ++batch) {
                    for (int64_t k = 0; k < K; ++k) {
                        for (int64_t j = 0; j < N; ++j) {
                            double acc = 0.0;
                            for (int64_t i = 0; i < M; ++i) {
                                acc += a->get_flat(static_cast<size_t>((batch * M + i) * K + k)) *
                                       g->get_flat(static_cast<size_t>((batch * M + i) * N + j));
                            }
                            b->grad_add_flat(static_cast<size_t>((batch * K + k) * N + j), acc);
                        }
                    }
                }
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr tensor_layer_norm(const TensorPtr& x_in, double eps) {
    auto x = x_in->contiguous();
    if (x->ndim() < 1) throw std::runtime_error("tensor_layer_norm requires at least 1D tensor");
    int64_t last_dim = x->shape.back();
    if (last_dim <= 0) throw std::runtime_error("tensor_layer_norm: last dim must be > 0");
    size_t rows = x->numel() / static_cast<size_t>(last_dim);
    bool req_grad = x->requires_grad && rex_grad_enabled() && dtype_is_float(x->dtype);
    auto out = Tensor::zeros(x->shape, x->dtype, req_grad);

    std::vector<double> means(rows, 0.0);
    std::vector<double> inv_stds(rows, 1.0);
    for (size_t r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int64_t c = 0; c < last_dim; ++c) sum += x->get_flat(r * static_cast<size_t>(last_dim) + static_cast<size_t>(c));
        double mean = sum / static_cast<double>(last_dim);
        means[r] = mean;
        double var = 0.0;
        for (int64_t c = 0; c < last_dim; ++c) {
            double d = x->get_flat(r * static_cast<size_t>(last_dim) + static_cast<size_t>(c)) - mean;
            var += d * d;
        }
        var /= static_cast<double>(last_dim);
        double inv_std = 1.0 / std::sqrt(var + eps);
        inv_stds[r] = inv_std;
        for (int64_t c = 0; c < last_dim; ++c) {
            size_t idx = r * static_cast<size_t>(last_dim) + static_cast<size_t>(c);
            out->set_flat(idx, (x->get_flat(idx) - mean) * inv_std);
        }
    }

    if (req_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {x};
        std::weak_ptr<Tensor> weak_out = out;
        node->backward_fn = [x, weak_out, rows, last_dim, inv_stds](const TensorPtr& g) {
            auto out = weak_out.lock();
            if (!out) throw std::runtime_error("autograd output tensor expired before backward");
            x->ensure_grad();
            double N = static_cast<double>(last_dim);
            for (size_t r = 0; r < rows; ++r) {
                double sum_g = 0.0;
                double sum_gy = 0.0;
                for (int64_t c = 0; c < last_dim; ++c) {
                    size_t idx = r * static_cast<size_t>(last_dim) + static_cast<size_t>(c);
                    double gi = g->get_flat(idx);
                    double yi = out->get_flat(idx);
                    sum_g += gi;
                    sum_gy += gi * yi;
                }
                for (int64_t c = 0; c < last_dim; ++c) {
                    size_t idx = r * static_cast<size_t>(last_dim) + static_cast<size_t>(c);
                    double gi = g->get_flat(idx);
                    double yi = out->get_flat(idx);
                    double dx = (inv_stds[r] / N) * (N * gi - sum_g - yi * sum_gy);
                    x->grad_add_flat(idx, dx);
                }
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr tensor_masked_fill(const TensorPtr& x_in, const TensorPtr& mask_in, double val) {
    auto x = x_in->contiguous();
    auto mask = mask_in->contiguous();
    std::vector<int64_t> out_shape;
    try {
        out_shape = broadcast_shapes(x->shape, mask->shape);
    } catch (const std::runtime_error&) {
        throw std::runtime_error("tensor_masked_fill: mask shape is not broadcastable with tensor shape");
    }
    bool req_grad = x->requires_grad && rex_grad_enabled() && dtype_is_float(x->dtype);
    auto out = Tensor::zeros(out_shape, x->dtype, req_grad);
    const size_t n = out->numel();
    for (size_t i = 0; i < n; ++i) {
        size_t ix = broadcast_flat_index(i, out_shape, out->strides, x);
        size_t im = broadcast_flat_index(i, out_shape, out->strides, mask);
        out->set_flat(i, (mask->get_flat(im) != 0.0) ? val : x->get_flat(ix));
    }
    if (req_grad) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {x};
        node->backward_fn = [x, mask, out_shape, out_strides = out->strides](const TensorPtr& g) {
            x->ensure_grad();
            for (size_t i = 0; i < g->numel(); ++i) {
                size_t ix = broadcast_flat_index(i, out_shape, out_strides, x);
                size_t im = broadcast_flat_index(i, out_shape, out_strides, mask);
                if (mask->get_flat(im) == 0.0) x->grad_add_flat(ix, g->get_flat(i));
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

bool tensor_is_finite(const TensorPtr& x) {
    if (!x) return false;
    auto c = x->contiguous();
    for (size_t i = 0; i < c->numel(); ++i) {
        if (!std::isfinite(c->get_flat(i))) return false;
    }
    return true;
}

TensorPtr tensor_gather(const TensorPtr& x_in, int64_t dim, const TensorPtr& index_in) {
    auto x = x_in->contiguous();
    auto idx = index_in->contiguous();
    if (x->ndim() != 2 || idx->ndim() != 2 || (dim != 0 && dim != 1)) {
        throw std::runtime_error("tensor_gather currently supports 2D tensors with dim 0 or 1");
    }
    auto out = Tensor::zeros(idx->shape, x->dtype, false);
    int64_t R = idx->shape[0], C = idx->shape[1];
    for (int64_t r = 0; r < R; ++r) {
        for (int64_t c = 0; c < C; ++c) {
            int64_t k = static_cast<int64_t>(idx->at({r, c}));
            if (dim == 0) {
                if (k < 0 || k >= x->shape[0]) throw std::runtime_error("tensor_gather index out of bounds");
                out->set({r, c}, x->at({k, c}));
            } else {
                if (k < 0 || k >= x->shape[1]) throw std::runtime_error("tensor_gather index out of bounds");
                out->set({r, c}, x->at({r, k}));
            }
        }
    }
    return out;
}

TensorPtr tensor_scatter(const TensorPtr& x_in, int64_t dim, const TensorPtr& index_in, const TensorPtr& src_in) {
    auto x = x_in->contiguous();
    auto idx = index_in->contiguous();
    auto src = src_in->contiguous();
    if (x->ndim() != 2 || idx->ndim() != 2 || src->shape != idx->shape || (dim != 0 && dim != 1)) {
        throw std::runtime_error("tensor_scatter requires 2D tensors with matching index/src shapes and dim 0 or 1");
    }
    auto out = x->detach();
    const bool req_grad = (x->requires_grad || src->requires_grad) && dtype_is_float(x->dtype);
    out->requires_grad = req_grad;
    const int64_t out_cols = out->shape[1];
    std::vector<int64_t> owner;
    if (req_grad && rex_grad_enabled()) owner.assign(out->numel(), -1);
    int64_t R = idx->shape[0], C = idx->shape[1];
    for (int64_t r = 0; r < R; ++r) {
        for (int64_t c = 0; c < C; ++c) {
            int64_t k = static_cast<int64_t>(idx->at({r, c}));
            double v = src->at({r, c});
            int64_t orow = r, ocol = c;
            if (dim == 0) {
                if (k < 0 || k >= out->shape[0]) throw std::runtime_error("tensor_scatter index out of bounds");
                orow = k;
            } else {
                if (k < 0 || k >= out->shape[1]) throw std::runtime_error("tensor_scatter index out of bounds");
                ocol = k;
            }
            const size_t pos = static_cast<size_t>(orow * out_cols + ocol);
            out->storage->set(pos, v);
            if (!owner.empty()) owner[pos] = r * C + c;
        }
    }
    if (req_grad && rex_grad_enabled()) {
        auto node = std::make_shared<GradNode>();
        node->inputs = {x, src};
        node->backward_fn = [x, src, owner = std::move(owner)](const TensorPtr& g_in) {
            auto g = g_in->contiguous();
            if (x->requires_grad) x->ensure_grad();
            if (src->requires_grad) src->ensure_grad();
            for (size_t pos = 0; pos < owner.size(); ++pos) {
                double gv = g->get_flat(pos);
                if (owner[pos] < 0) {
                    if (x->requires_grad) x->grad_add_flat(pos, gv);
                } else {
                    if (src->requires_grad) src->grad_add_flat(static_cast<size_t>(owner[pos]), gv);
                }
            }
        };
        out->grad_node = std::move(node);
    }
    return out;
}

TensorPtr tensor_jvp_fd(const std::function<TensorPtr(const TensorPtr&)>& fn,
                        const TensorPtr& x_in, const TensorPtr& v_in, double eps) {
    auto x = x_in->contiguous();
    auto v = v_in->contiguous();
    if (x->shape != v->shape) throw std::runtime_error("tensor_jvp_fd: x and v must have the same shape");
    auto xp = Tensor::zeros(x->shape, DType::F64, false);
    auto xm = Tensor::zeros(x->shape, DType::F64, false);
    for (size_t i = 0; i < x->numel(); ++i) {
        xp->set_flat(i, x->get_flat(i) + eps * v->get_flat(i));
        xm->set_flat(i, x->get_flat(i) - eps * v->get_flat(i));
    }
    auto fp = fn(xp)->contiguous();
    auto fm = fn(xm)->contiguous();
    auto jvp = Tensor::zeros(fp->shape, DType::F64, false);
    for (size_t i = 0; i < fp->numel(); ++i) {
        jvp->set_flat(i, (fp->get_flat(i) - fm->get_flat(i)) / (2.0 * eps));
    }
    return jvp;
}

} // namespace rex

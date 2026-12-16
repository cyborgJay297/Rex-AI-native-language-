#include "runtime/dataset.hpp"
#include "runtime/gpu.hpp"
#include "runtime/nn.hpp"
#include "runtime/persist.hpp"
#include "runtime/tensor.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int main() {
    std::cout << "=== REX v2.0.0 Reproducible CPU Benchmark Suite ===\n";
    std::cout << "Backends detected:\n";
    for (const auto& d : rex::GpuRuntime::instance().discover_devices()) {
        std::cout << "  - " << rex::backend_name(d.backend) << ":" << d.device_id
                  << " (" << d.name << ") [" << (d.available ? "AVAILABLE" : "UNAVAILABLE")
                  << ": " << d.driver_or_status << "]\n";
    }
    std::cout << "\n";

    // 1. Tensor f32 vs f64 memory footprint & elementwise add
    {
        rex::rex_reset_peak_tensor_bytes();
        auto a64 = rex::Tensor::ones({1000, 1000}, rex::DType::F64, false);
        auto b64 = rex::Tensor::ones({1000, 1000}, rex::DType::F64, false);
        auto t0 = Clock::now();
        auto c64 = rex::tensor_add(a64, b64);
        double add64_ms = ms_since(t0);

        auto a32 = rex::Tensor::ones({1000, 1000}, rex::DType::F32, false);
        auto b32 = rex::Tensor::ones({1000, 1000}, rex::DType::F32, false);
        t0 = Clock::now();
        auto c32 = rex::tensor_add(a32, b32);
        double add32_ms = ms_since(t0);

        std::cout << "[1] Tensor [1000, 1000] Memory & Elementwise Add:\n";
        std::cout << "    f64 storage_bytes = " << a64->storage_bytes()
                  << " bytes, add time = " << std::fixed << std::setprecision(2) << add64_ms << " ms\n";
        std::cout << "    f32 storage_bytes = " << a32->storage_bytes()
                  << " bytes (50.0% of f64), add time = " << add32_ms << " ms\n";
    }

    // 2. Matmul [256, 256] x [256, 256]
    {
        auto m1 = rex::Tensor::rand_uniform({256, 256}, rex::DType::F32, false);
        auto m2 = rex::Tensor::rand_uniform({256, 256}, rex::DType::F32, false);
        auto t0 = Clock::now();
        auto m3 = rex::tensor_matmul(m1, m2);
        double mm_ms = ms_since(t0);
        std::cout << "[2] Matmul [256, 256] x [256, 256] (f32): "
                  << std::fixed << std::setprecision(2) << mm_ms << " ms\n";
    }

    // 3. Neural network training (MLP + GELU + AdamW, 100 steps on batch=64, in=16, hid=32, out=4)
    {
        auto x = rex::Tensor::rand_normal({64, 16}, 0.0, 1.0, rex::DType::F32, false);
        auto y = rex::Tensor::zeros({64, 4}, rex::DType::F32, false);
        for (size_t i = 0; i < 64; ++i) y->set_flat(i * 4 + (i % 4), 1.0);

        auto model = rex::ModelValue::create("BenchMLP", {
            rex::Layer::make_linear(16, 32),
            rex::Layer::make_activation(rex::LayerKind::GELU),
            rex::Layer::make_linear(32, 4),
            rex::Layer::make_activation(rex::LayerKind::Sigmoid)
        });

        auto opt = rex::OptimizerValue::make_adamw(model->parameters(), 0.01, 0.01);

        auto t0 = Clock::now();
        double final_loss = 0.0;
        for (int step = 0; step < 100; ++step) {
            opt->zero_grad();
            auto pred = model->forward(x);
            auto loss = rex::tensor_mse_loss(pred, y);
            final_loss = loss->get_flat(0);
            rex::tensor_backward(loss);
            opt->step();
        }
        double train_ms = ms_since(t0);
        std::cout << "[3] NN Training (100 steps, Linear(16->32)->GELU->Linear(32->4)->Sigmoid, AdamW): "
                  << std::fixed << std::setprecision(2) << train_ms << " ms, final_loss=" << std::setprecision(4) << final_loss << "\n";

        // 4. Model serialization v2 (save + load)
        fs::path tmp_model = fs::temp_directory_path() / "rex_bench_model.rexm";
        auto t_save = Clock::now();
        rex::save_model_binary(model, tmp_model.string());
        double save_ms = ms_since(t_save);

        auto t_load = Clock::now();
        auto loaded = rex::load_model_binary(tmp_model.string());
        double load_ms = ms_since(t_load);
        auto file_bytes = fs::file_size(tmp_model);
        fs::remove(tmp_model);

        std::cout << "[4] Model Serialization (REXM v2, " << file_bytes << " bytes): save="
                  << std::fixed << std::setprecision(2) << save_ms << " ms, load=" << load_ms << " ms\n";
    }

    // 5. Eager CSV load vs Streaming CSV batching (20,000 rows, batch_size=500)
    {
        fs::path tmp_csv = fs::temp_directory_path() / "rex_bench_20k.csv";
        {
            std::ofstream f(tmp_csv);
            f << "x1,x2,y\n";
            for (int i = 0; i < 20000; ++i) {
                f << (i % 10) * 0.1 << "," << (i % 5) * 0.2 << "," << (i % 2) << "\n";
            }
        }

        rex::rex_reset_peak_tensor_bytes();
        size_t base_eager = rex::rex_live_tensor_bytes();
        auto t0 = Clock::now();
        auto ds = rex::DatasetValue::load_csv(tmp_csv.string(), -1);
        double eager_ms = ms_since(t0);
        size_t eager_peak = rex::rex_peak_tensor_bytes() - base_eager;
        ds.reset();

        rex::rex_reset_peak_tensor_bytes();
        size_t base_stream = rex::rex_live_tensor_bytes();
        t0 = Clock::now();
        auto st = rex::DatasetStream::from_csv(tmp_csv.string(), 500, true, -1, 65536);
        size_t batches = 0;
        while (st->has_next()) {
            auto [bx, by] = st->next_batch();
            ++batches;
        }
        st->close();
        double stream_ms = ms_since(t0);
        size_t stream_peak = rex::rex_peak_tensor_bytes() - base_stream;
        fs::remove(tmp_csv);

        std::cout << "[5] CSV Dataset (20,000 rows x 3 cols): eager_load="
                  << std::fixed << std::setprecision(2) << eager_ms << " ms (peak_tensor=" << eager_peak
                  << " B), stream(batch=500, " << batches << " batches)=" << stream_ms
                  << " ms (peak_tensor=" << stream_peak << " B)\n";
    }

    std::cout << "[6] GPU Benchmarks (CUDA / Vulkan): NOT RUN (no GPU hardware/SDK available on host)\n";
    return 0;
}

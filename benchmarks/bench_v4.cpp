#include "frontend/diagnostics.hpp"
#include "frontend/module.hpp"
#include "frontend/sema.hpp"
#include "runtime/cpu_backend.hpp"
#include "runtime/data_net_v4.hpp"
#include "runtime/dataset.hpp"
#include "runtime/ffi_onnx.hpp"
#include "runtime/gpu.hpp"
#include "runtime/interpreter.hpp"
#include "runtime/nn.hpp"
#include "runtime/nn_v4.hpp"
#include "runtime/tensor.hpp"
#include "version.hpp"
#include "vm/compiler.hpp"
#include "vm/vm.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

namespace fs = std::filesystem;

namespace {

template <typename Fn>
double measure_ms(Fn&& fn, int iters = 1) {
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
}

} // namespace

int main() {
    const auto& cpu = rex::detect_cpu_info();
    std::cout << "=== REX v" << rex::kRexVersion << " Benchmark Suite ===\n";
    std::cout << "CPU: " << cpu.model_name << " (" << cpu.arch << ", " << cpu.logical_cores
              << " logical cores, active_simd=" << rex::simd_kind_name(cpu.active_simd) << ")\n\n";

    // 1. SIMD Add 1M f32
    {
        const size_t N = 1000000;
        std::vector<float> a(N, 1.25f), b(N, 2.5f), c(N, 0.0f);
        std::vector<rex::SimdKind> tiers = {rex::SimdKind::Generic, rex::SimdKind::SSE2};
        if (cpu.has_avx2) tiers.push_back(rex::SimdKind::AVX2);
        if (cpu.has_avx512f) tiers.push_back(rex::SimdKind::AVX512F);
        std::cout << "[1] 1M f32 Vector Add (10 runs avg):\n";
        for (auto k : tiers) {
            rex::set_simd_override(k);
            double ms = measure_ms([&]() { rex::simd_add_f32(a.data(), b.data(), c.data(), N); }, 10);
            std::cout << "  - " << std::setw(8) << rex::simd_kind_name(k) << ": " << std::fixed << std::setprecision(3) << ms << " ms\n";
        }
        rex::clear_simd_override();
    }

    // 2. Matmul [256, 256] f32 across SIMD tiers
    {
        const size_t M = 256;
        std::vector<float> a(M * M, 0.01f), b(M * M, 0.02f), c(M * M, 0.0f);
        std::vector<rex::SimdKind> tiers = {rex::SimdKind::Generic, rex::SimdKind::SSE2};
        if (cpu.has_avx2) tiers.push_back(rex::SimdKind::AVX2);
        if (cpu.has_avx512f) tiers.push_back(rex::SimdKind::AVX512F);
        std::cout << "\n[2] Matmul [256, 256] f32 (3 runs avg):\n";
        for (auto k : tiers) {
            rex::set_simd_override(k);
            double ms = measure_ms([&]() { rex::simd_matmul_f32(a.data(), b.data(), c.data(), M, M, M); }, 3);
            std::cout << "  - " << std::setw(8) << rex::simd_kind_name(k) << ": " << std::fixed << std::setprecision(3) << ms << " ms\n";
        }
        rex::clear_simd_override();
    }

    // 3. Tree-Walk Interpreter vs BytecodeVM (fib(24))
    {
        fs::path tmp = fs::temp_directory_path() / "rex_bench_fib.rex";
        {
            std::ofstream f(tmp);
            f << "fn fib(n: i64) -> i64 {\n"
                 "  if (n <= 1) { return n }\n"
                 "  return fib(n - 1) + fib(n - 2)\n"
                 "}\n"
                 "let r = fib(22)\n";
        }
        rex::DiagnosticEngine diags;
        rex::ModuleLoader loader(diags);
        rex::ModuleGraph graph = loader.load_file(tmp.string());
        rex::SemanticAnalyzer sema(diags);
        sema.analyze_graph(graph);

        std::ostringstream null_out;
        double tw_ms = measure_ms([&]() {
            rex::Interpreter interp(null_out);
            interp.execute_graph(graph);
        }, 1);

        rex::BytecodeCompiler comp;
        rex::BytecodeProgram bc = comp.compile_graph(graph);
        double vm_ms = measure_ms([&]() {
            rex::BytecodeVM vm(null_out);
            vm.execute(bc);
        }, 1);

        std::cout << "\n[3] fib(22) Execution:\n";
        std::cout << "  - Tree-Walk Interpreter: " << std::fixed << std::setprecision(2) << tw_ms << " ms\n";
        std::cout << "  - BytecodeVM:            " << std::fixed << std::setprecision(2) << vm_ms << " ms\n";
        fs::remove(tmp);
    }

    // 4. TransformerBlock Forward [16, 64]
    {
        auto tb = rex::TransformerBlock::create(64, 4, 128);
        auto x = rex::Tensor::ones({16, 64}, rex::DType::F32, false);
        double ms = measure_ms([&]() { auto y = tb.forward(x); (void)y; }, 5);
        std::cout << "\n[4] TransformerBlock forward [16, 64] (4 heads, d_ff=128): " << std::fixed << std::setprecision(3) << ms << " ms\n";
    }

    // 5. CSV vs REXD binary dataset load (5,000 rows)
    {
        fs::path tmp = fs::temp_directory_path() / "rex_bench_data";
        fs::create_directories(tmp);
        fs::path csv_p = tmp / "d.csv";
        fs::path rexd_p = tmp / "d.rexd";
        {
            std::ofstream f(csv_p);
            f << "x1,x2,x3,y\n";
            for (int i = 0; i < 5000; ++i) {
                f << (i * 0.01) << "," << (i * 0.02) << "," << (i * 0.03) << "," << (i % 2) << "\n";
            }
        }
        auto ds = rex::DatasetValue::load_csv(csv_p.string(), true, 3);
        rex::dataset_save_rexd(ds, rexd_p.string());
        double csv_ms = measure_ms([&]() { auto d = rex::DatasetValue::load_csv(csv_p.string(), true, 3); (void)d; }, 3);
        double rexd_ms = measure_ms([&]() { auto d = rex::dataset_load_rexd(rexd_p.string()); (void)d; }, 3);
        std::cout << "\n[5] Dataset 5,000-row Load:\n";
        std::cout << "  - CSV:  " << std::fixed << std::setprecision(3) << csv_ms << " ms\n";
        std::cout << "  - REXD: " << std::fixed << std::setprecision(3) << rexd_ms << " ms\n";
        fs::remove_all(tmp);
    }

    // 6. ONNX Binary Export & Import (64->128->10)
    {
        fs::path tmp = fs::temp_directory_path() / "rex_bench_onnx.onnx";
        auto m = rex::ModelValue::create("mlp", {
            rex::Layer::make_linear(64, 128),
            rex::Layer::make_activation(rex::LayerKind::ReLU),
            rex::Layer::make_linear(128, 10)
        });
        double exp_ms = measure_ms([&]() { rex::export_onnx_binary(m, tmp.string()); }, 3);
        double imp_ms = measure_ms([&]() { auto m2 = rex::import_onnx_binary(tmp.string()); (void)m2; }, 3);
        std::cout << "\n[6] Binary Protobuf ONNX (64->128->10):\n";
        std::cout << "  - Export: " << std::fixed << std::setprecision(3) << exp_ms << " ms\n";
        std::cout << "  - Import: " << std::fixed << std::setprecision(3) << imp_ms << " ms\n";
        fs::remove(tmp);
    }

    // 7. GPU Backends
    std::cout << "\n[7] GPU Benchmarks:\n";
    for (const auto& cap : rex::GpuRuntime::instance().capability_matrix()) {
        if (cap.backend != rex::BackendKind::CPU) {
            std::cout << "  - " << cap.backend_str << ": NOT RUN (" << cap.status_detail << ")\n";
        }
    }

    return 0;
}

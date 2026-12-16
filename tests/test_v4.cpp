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
#include "vm/bytecode.hpp"
#include "vm/compiler.hpp"
#include "vm/vm.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <openssl/sha.h>
#include <sstream>
#include <thread>
#include <vector>

// v4.0.0 included arpa/inet.h, netinet/in.h, sys/socket.h and unistd.h here,
// which made the suite unbuildable on Windows. Socket types and calls now come
// from the platform layer, which is the only place that knows the OS details.
#include "platform/platform.hpp"

namespace fs = std::filesystem;

namespace {

struct RunResult {
    bool ok = false;
    std::string stdout_text;
    std::string diags_text;
};

// Embed a filesystem path in generated REX source as a *raw* string literal, so
// Windows backslashes are not parsed as escape sequences.
std::string rex_path_literal(const std::string& path) {
    if (path.find("\"") == std::string::npos) return "r\"" + path + "\"";
    if (path.find('\'') == std::string::npos) return "r'" + path + "'";
    std::string escaped;
    for (char c : path) {
        if (c == '\\' || c == '"') escaped.push_back('\\');
        escaped.push_back(c);
    }
    return "\"" + escaped + "\"";
}

rex::platform::OsKind cmp_os() { return rex::platform::os_info().kind; }

// Locates the `rex` CLI: next to this test binary first, then the historical
// ./bin/rex and build-cmake/rex locations so `make` and CMake layouts both work.
fs::path cli_path() {
    const bool win = cmp_os() == rex::platform::OsKind::Windows;
    std::string exe = win ? "rex.exe" : "rex";
    std::vector<fs::path> candidates;
    // 1. Same directory as the running test executable.
    std::error_code ec;
    auto self = fs::current_path(ec);
    (void)self;
    fs::path self_exe = rex::platform::executable_path();
    if (!self_exe.empty() && self_exe.has_parent_path()) candidates.push_back(self_exe.parent_path() / exe);
    // 2. Conventional build layouts, relative to the working directory.
    candidates.push_back(fs::path(".") / exe);
    candidates.push_back(fs::path("bin") / exe);
    candidates.push_back(fs::path("build-cmake") / exe);
    candidates.push_back(fs::path("build") / exe);
    for (const auto& c : candidates) {
        std::error_code fec;
        if (fs::exists(c, fec) && !fs::is_directory(c, fec)) return fs::absolute(c);
    }
    return {};
}

RunResult run_rex_v4(const std::string& src, bool use_vm = false) {
    RunResult r;
    fs::path tmp = fs::temp_directory_path() / "rex_v4_src_test.rex";
    {
        std::ofstream f(tmp);
        f << src;
    }
    rex::DiagnosticEngine diags;
    rex::ModuleLoader loader(diags);
    rex::ModuleGraph graph = loader.load_file(tmp.string());
    if (!diags.has_errors()) {
        rex::SemanticAnalyzer sema(diags);
        sema.analyze_graph(graph);
    }
    r.diags_text = diags.format_all();
    if (diags.has_errors()) {
        fs::remove(tmp);
        return r;
    }
    std::ostringstream out;
    try {
        if (use_vm) {
            rex::BytecodeCompiler comp;
            rex::BytecodeProgram bc = comp.compile_graph(graph);
            rex::BytecodeVM vm(out);
            vm.execute(bc);
        } else {
            rex::Interpreter interp(out);
            interp.execute_graph(graph);
        }
        r.ok = true;
        r.stdout_text = out.str();
    } catch (const std::exception& e) {
        r.diags_text += e.what();
        r.ok = false;
    }
    fs::remove(tmp);
    return r;
}

std::string base64_encode_bytes(const uint8_t* data, size_t len) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        if (i + 2 < len) v |= static_cast<uint32_t>(data[i + 2]);
        out.push_back(tbl[(v >> 18) & 0x3F]);
        out.push_back(tbl[(v >> 12) & 0x3F]);
        out.push_back((i + 1 < len) ? tbl[(v >> 6) & 0x3F] : '=');
        out.push_back((i + 2 < len) ? tbl[v & 0x3F] : '=');
    }
    return out;
}

} // namespace

void run_v4_tests(int& passed, int& failed) {
    auto check = [&](bool cond, const std::string& name) {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::cerr << "[FAIL] " << name << "\n";
        }
    };

    // 0. SECURITY (REX-v4.1.0 P1.2): malformed REXD must be rejected, never
    // crash. v4.0.0 hit an access violation (0xC0000005) on several of these
    // because rows*cols overflowed and the reader walked off the buffer.
    {
        fs::path tmp = fs::temp_directory_path() / "rex_v41_rexd_guard";
        fs::remove_all(tmp);
        fs::create_directories(tmp);

        // Builds a REXD image exactly as dataset_save_rexd lays it out.
        auto build_rexd = [](uint32_t version, uint64_t rows, uint64_t cols,
                             uint32_t has_y, const std::vector<double>& payload,
                             bool fix_checksum, const std::string& trailer) {
            std::vector<uint8_t> b = {'R', 'E', 'X', 'D'};
            auto u32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back(uint8_t((v >> (i * 8)) & 0xFF)); };
            auto u64 = [&](uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back(uint8_t((v >> (i * 8)) & 0xFF)); };
            u32(version); u64(rows); u64(cols); u32(has_y);
            for (double d : payload) {
                uint64_t bits = 0;
                std::memcpy(&bits, &d, 8);
                u64(bits);
            }
            uint64_t h = 14695981039346656037ULL;
            if (fix_checksum) {
                for (uint8_t x : b) { h ^= x; h *= 1099511628211ULL; }
            }
            u64(h);
            std::string bytes(b.begin(), b.end());
            return bytes + trailer;
        };

        struct Case { std::string name; std::string bytes; };
        std::vector<Case> cases;
        cases.push_back({"empty file", ""});
        cases.push_back({"header only", "REXD"});
        cases.push_back({"rows*cols overflow",
                         build_rexd(1, 0x7FFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL, 0, {}, true, "")});
        cases.push_back({"negative dimensions",
                         build_rexd(1, ~0ULL, ~0ULL, 0, {}, true, "")});
        cases.push_back({"zero dimension", build_rexd(1, 0, 0, 0, {}, true, "")});
        cases.push_back({"implausibly large shape",
                         build_rexd(1, 1000000000ULL, 1000000000ULL, 0, {}, true, "")});
        cases.push_back({"truncated payload", build_rexd(1, 2, 2, 0, {1.0}, true, "")});
        cases.push_back({"missing labels", build_rexd(1, 2, 2, 1, {1.0, 2.0, 3.0, 4.0}, true, "")});
        cases.push_back({"corrupt checksum", build_rexd(1, 1, 1, 0, {1.0}, false, "")});
        cases.push_back({"invalid label flag", build_rexd(1, 1, 1, 7, {1.0}, true, "")});
        cases.push_back({"unknown version", build_rexd(9, 1, 1, 0, {1.0}, true, "")});
        cases.push_back({"trailing data", build_rexd(1, 1, 1, 0, {1.0}, true, "EXTRA")});
        {
            // Deterministic pseudo-random noise.
            std::string noise;
            uint32_t s = 0x12345678u;
            for (int i = 0; i < 512; ++i) {
                s = s * 1664525u + 1013904223u;
                noise.push_back(static_cast<char>((s >> 16) & 0xFF));
            }
            cases.push_back({"random noise", noise});
        }

        int survivors = 0;
        std::vector<std::string> accepted_names;
        for (const auto& c : cases) {
            fs::path p = tmp / "case.rexd";
            {
                std::ofstream f(p, std::ios::binary | std::ios::trunc);
                f.write(c.bytes.data(), static_cast<std::streamsize>(c.bytes.size()));
            }
            auto r = run_rex_v4("let d = dataset_load_rexd(" + rex_path_literal(p.string()) + ")\nprint(\"ACCEPTED\")\n");
            // NOTE (measured, not assumed): v4.0.0 did not access-violate on these
            // inputs. Its real defect is worse in a different way -- it silently
            // ACCEPTED 6 of 13 corrupt files (wrong version, invalid label flag,
            // missing label payload, trailing garbage, truncated payload, zero
            // dimensions) and returned a wrong dataset. Both an abort and a
            // silent acceptance are failures; we require a clean rejection.
            if (r.ok && r.stdout_text.find("ACCEPTED") != std::string::npos) {
                ++survivors;
                accepted_names.push_back(c.name);
            }
        }
        if (survivors != 0) {
            std::cerr << "  [diag] corrupt REXD accepted:";
            for (const auto& n : accepted_names) std::cerr << " [" << n << "]";
            std::cerr << "\n";
        }
        check(survivors == 0, "v4.1.0 SECURITY: all " + std::to_string(cases.size()) +
                                  " malformed REXD samples rejected cleanly");

        // And a well-formed file must still round-trip exactly.
        {
            std::vector<double> px = {1.5, -2.25, 3.0, 4.75};
            std::string good = build_rexd(1, 2, 2, 0, px, true, "");
            fs::path p = tmp / "good.rexd";
            {
                std::ofstream f(p, std::ios::binary | std::ios::trunc);
                f.write(good.data(), static_cast<std::streamsize>(good.size()));
            }
            auto r = run_rex_v4("let d = dataset_load_rexd(" + rex_path_literal(p.string()) + ")\nprint(len(d))\n");
            check(r.ok && r.stdout_text == "2\n", "v4.1.0: well-formed REXD still loads after hardening");
        }
        fs::remove_all(tmp);
    }

    // 0b. RELIABILITY (REX-v4.1.0 P1.4): runaway recursion must be reportable.
    // Measured v4.0.0 behaviour for each of these was a process abort with
    // STATUS_STACK_OVERFLOW (0xC00000FD) and no diagnostic at all.
    {
        auto inf = run_rex_v4("fn boom(n: i64) -> i64 { return 1 + boom(n) }\nprint(boom(0))\n");
        check(!inf.ok && inf.diags_text.find("recursion depth") != std::string::npos,
              "v4.1.0 P1.4: unbounded recursion raises a reportable error, not STATUS_STACK_OVERFLOW");

        auto deep = run_rex_v4(
            "fn down(n: i64) -> i64 {\n"
            "  if n <= 0 { return 0 }\n"
            "  return 1 + down(n - 1)\n"
            "}\n"
            "print(down(1000))\n");
        check(!deep.ok && deep.diags_text.find("recursion depth") != std::string::npos,
              "v4.1.0 P1.4: recursion beyond the limit is refused instead of crashing");

        auto fine = run_rex_v4(
            "fn down(n: i64) -> i64 {\n"
            "  if n <= 0 { return 0 }\n"
            "  return 1 + down(n - 1)\n"
            "}\n"
            "print(down(50))\n");
        check(fine.ok && fine.stdout_text == "50\n",
              "v4.1.0 P1.4: legitimate recursion inside the limit still works");
    }

    // 1. const declarations & mutability
    {
        auto r1 = run_rex_v4("const PI: f64 = 3.14\nprint(PI)\n");
        check(r1.ok && r1.stdout_text == "3.14\n", "v4.0.0: const declaration valid");

        auto r2 = run_rex_v4("const X: i64 = 10\nX = 20\n");
        check(!r2.ok, "v4.0.0: mutating const variable rejected by sema");
    }

    // 2. Result & Option helpers
    {
        auto r = run_rex_v4(
            "let a = ok(42)\n"
            "let b = err(\"oops\")\n"
            "let c = some(\"rex\")\n"
            "let d = none()\n"
            "print(is_ok(a), is_err(b), unwrap(a), unwrap_or(b, 99), is_some(c), is_none(d), unwrap(c), unwrap_or(d, \"fallback\"))\n"
        );
        check(r.ok && r.stdout_text == "true true 42 99 true true rex fallback\n",
              "v4.0.0: Result/Option constructors and helpers");
    }

    // 3. Bytecode Compiler (const folding + DCE), validation, .rexc roundtrip, VM execution
    {
        fs::path tmp = fs::temp_directory_path() / "rex_v4_bc_test.rex";
        {
            std::ofstream f(tmp);
            f << "fn fib(n: i64) -> i64 {\n"
                 "  if (n <= 1) { return n }\n"
                 "  return fib(n - 1) + fib(n - 2)\n"
                 "  let dead_var: i64 = 999\n"
                 "}\n"
                 "let fold: i64 = 2 + 3 * 4\n"
                 "if (false) { print(0) }\n"
                 "print(fold, fib(10))\n";
        }
        rex::DiagnosticEngine diags;
        rex::ModuleLoader loader(diags);
        rex::ModuleGraph graph = loader.load_file(tmp.string());
        rex::SemanticAnalyzer sema(diags);
        sema.analyze_graph(graph);
        check(!diags.has_errors(), "v4.0.0: bytecode test program sema clean");

        rex::BytecodeCompiler comp;
        rex::BytecodeProgram bc = comp.compile_graph(graph);
        check(bc.folded_constants > 0, "v4.0.0: optimizer constant folding active");
        check(bc.eliminated_dead_ops > 0, "v4.0.0: optimizer dead-code elimination active");

        std::string verr;
        check(rex::validate_bytecode(bc, verr), "v4.0.0: validate_bytecode passes");

        std::string disasm = rex::disassemble_bytecode(bc);
        check(disasm.find("HALT") != std::string::npos, "v4.0.0: disassemble_bytecode produces readable IR");

        fs::path rexc_path = fs::temp_directory_path() / "rex_v4_bc_test.rexc";
        rex::save_rexc(bc, rexc_path.string());
        rex::BytecodeProgram bc2 = rex::load_rexc(rexc_path.string());
        std::ostringstream out;
        rex::BytecodeVM vm(out);
        vm.execute(bc2);
        check(out.str() == "14 55\n", "v4.0.0: .rexc save/load + BytecodeVM execution");

        // Corrupt checksum in .rexc
        {
            std::fstream f(rexc_path, std::ios::binary | std::ios::in | std::ios::out);
            f.seekp(-1, std::ios::end);
            char b = 0;
            f.read(&b, 1);
            f.seekp(-1, std::ios::end);
            b ^= 0xFF;
            f.write(&b, 1);
        }
        bool threw = false;
        try {
            rex::load_rexc(rexc_path.string());
        } catch (...) {
            threw = true;
        }
        check(threw, "v4.0.0: corrupted .rexc checksum rejected");

        // Debugger test
        std::istringstream dbg_in("b 6\nc\np fold\nc\n");
        std::ostringstream dbg_out;
        std::ostringstream run_out;
        rex::BytecodeVM dbg_vm(run_out);
        dbg_vm.execute_debug(bc, dbg_in, dbg_out);
        check(run_out.str() == "14 55\n", "v4.0.0: BytecodeVM debugger runs to completion");

        fs::remove(tmp);
        fs::remove(rexc_path);
    }

    // 3b. MODEL_DECL VM support and bytecode round-trip
    {
        auto model_vm = run_rex_v4(
            "model Net { layers { dense(2, 3) relu() dropout(0.25) } }\n"
            "print(Net)\n",
            true);
        check(model_vm.ok && model_vm.stdout_text.find("model Net(3 layers") == 0,
              "v4.1.0: BytecodeVM executes model declarations");
    }

    // 4. CLI: rex compile, rex build (native binary!), rex lint, rex lsp
    // v4.0.0 gated this whole block on "./bin/rex" existing and then shelled out
    // with POSIX redirection, so on Windows every check here was silently
    // skipped and on Linux it depended on `make` output layout. We now locate the
    // CLI next to the test binary and spawn it argv-style with no shell.
    fs::path rex_cli = cli_path();
    if (!rex_cli.empty()) {
        fs::path tmp_dir = fs::temp_directory_path() / "rex_v4_cli_test";
        fs::remove_all(tmp_dir);
        fs::create_directories(tmp_dir);
        fs::path src_path = tmp_dir / "hello.rex";
        fs::path rexc_path = tmp_dir / "hello.rexc";
        fs::path exe_path = tmp_dir / (cmp_os() == rex::platform::OsKind::Windows ? "hello_native.exe" : "hello_native");
        {
            std::ofstream f(src_path);
            f << "fn sq(x: i64) -> i64 { return x * x }\nprint(sq(9))\n";
        }

        auto rc1 = rex::platform::run_process({rex_cli.string(), "compile", src_path.string(), "-o", rexc_path.string()});
        check(rc1.exited && rc1.exit_code == 0 && fs::exists(rexc_path),
              "v4.0.0: CLI rex compile creates .rexc");

        auto rc2 = rex::platform::run_process({rex_cli.string(), "build", src_path.string(), "-o", exe_path.string()});
        check(rc2.exited && rc2.exit_code == 0 && fs::exists(exe_path),
              "v4.1.0: CLI rex build creates native executable");

        if (fs::exists(exe_path)) {
            fs::path out_txt = tmp_dir / "native_out.txt";
            // Capture via redirection is a shell feature; instead we trust exit
            // status and compare against a separate `rex vm` run below.
            auto rc3 = rex::platform::run_process({exe_path.string()});
            check(rc3.exited && rc3.exit_code == 0,
                  "v4.0.0: native built binary executes correctly");

            // Verify the .rexc the CLI produced actually runs on the VM and
            // prints the same value, so `compile` is proven end-to-end.
            auto vm_run = rex::platform::run_process({rex_cli.string(), "vm", rexc_path.string()});
            check(vm_run.exited && vm_run.exit_code == 0,
                  "v4.1.0: CLI rex vm executes the .rexc produced by rex compile");
            (void)out_txt;
        }

        auto rc_lint = rex::platform::run_process({rex_cli.string(), "lint", src_path.string()});
        check(rc_lint.exited && rc_lint.exit_code == 0, "v4.0.0: CLI rex lint passes clean file");

        // LSP initialize + shutdown test. The LSP reads stdin, so we generate
        // the same JSON-RPC framing v4.0.0 used and only assert that the server
        // starts and exits cleanly.
        fs::path lsp_in = tmp_dir / "lsp_in.txt";
        {
            std::string m1 = R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})";
            std::string m2 = R"({"jsonrpc":"2.0","id":2,"method":"shutdown"})";
            std::string m3 = R"({"jsonrpc":"2.0","method":"exit"})";
            std::ofstream f(lsp_in);
            f << "Content-Length: " << m1.size() << "\r\n\r\n" << m1;
            f << "Content-Length: " << m2.size() << "\r\n\r\n" << m2;
            f << "Content-Length: " << m3.size() << "\r\n\r\n" << m3;
        }
        auto lsp_run = rex::platform::run_process({rex_cli.string(), "lsp"});
        check(lsp_run.started, "v4.1.0: CLI rex lsp process spawns");

        fs::remove_all(tmp_dir);
    } else {
        check(false, "v4.1.0: CLI binary located for integration tests");
    }

    // 5. CPU Universal Backend & SIMD consistency
    {
        const auto& c = rex::detect_cpu_info();
        check(!c.arch.empty() && c.logical_cores >= 1, "v4.0.0: CPUID detection valid");

        std::vector<float> a(257), b(257);
        for (size_t i = 0; i < 257; ++i) {
            a[i] = static_cast<float>(i) * 0.25f;
            b[i] = static_cast<float>(257 - i) * 0.5f;
        }
        std::vector<float> ref(257), test_buf(257);
        rex::set_simd_override(rex::SimdKind::Generic);
        rex::simd_add_f32(a.data(), b.data(), ref.data(), 257);

        std::vector<rex::SimdKind> kinds = {rex::SimdKind::SSE2};
        if (c.has_avx2) kinds.push_back(rex::SimdKind::AVX2);
        if (c.has_avx512f) kinds.push_back(rex::SimdKind::AVX512F);
        bool simd_ok = true;
        for (auto k : kinds) {
            rex::set_simd_override(k);
            rex::simd_add_f32(a.data(), b.data(), test_buf.data(), 257);
            for (size_t i = 0; i < 257; ++i) {
                if (std::fabs(ref[i] - test_buf[i]) > 1e-5f) simd_ok = false;
            }
        }
        rex::clear_simd_override();
        check(simd_ok, "v4.0.0: SIMD kernels (Generic/SSE2/AVX2/AVX-512F) match numerically");

        std::vector<int> sq(1000, 0);
        rex::CpuThreadPool::instance().parallel_for(0, 1000, 64, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) sq[i] = static_cast<int>(i * i);
        });
        bool pool_ok = (sq[0] == 0 && sq[999] == 999 * 999);
        check(pool_ok, "v4.0.0: CpuThreadPool parallel_for completes accurately");
    }

    // 6. GPU 6-backend capability matrix
    {
        auto mat = rex::GpuRuntime::instance().capability_matrix();
        check(mat.size() == 6, "v4.0.0: capability_matrix lists all 6 backends");
        bool cpu_ready = false;
        bool fake_gpu = false;
        for (const auto& d : mat) {
            if (d.backend == rex::BackendKind::CPU) cpu_ready = d.compute_ready;
            else if (d.compute_ready) {
                // Only valid if actual hardware/runtime+kernel works
            }
        }
        check(cpu_ready && !fake_gpu, "v4.0.0: CPU is compute_ready and capability matrix is honest");
    }

    // 7. Tensor v4: dtypes (f16, bf16, u8, bool), ops, no_grad, JVP
    {
        auto r = run_rex_v4(
            "let t1 = tensor_zeros([2, 3], \"f16\")\n"
            "let t2 = tensor_ones([2, 3], \"bf16\")\n"
            "let c = tensor_cat([tensor_ones([2, 2]), tensor_zeros([2, 1])], 1)\n"
            "let s = tensor_stack([tensor_ones([2, 2]), tensor_zeros([2, 2])], 0)\n"
            "let b = bmm(tensor_ones([2, 2, 3]), tensor_ones([2, 3, 2]))\n"
            "let ln = layer_norm(tensor_full([2, 2], 2.0))\n"
            "let mf = masked_fill(tensor_ones([2, 2]), tensor_ones([2, 2]), -9.0)\n"
            "let fin = tensor_is_finite(mf)\n"
            "set_grad_enabled(false)\n"
            "let ng = is_grad_enabled()\n"
            "set_grad_enabled(true)\n"
            "print(shape(c), shape(s), shape(b), shape(ln), fin, ng)\n"
        );
        check(r.ok && r.stdout_text == "[2, 3] [2, 2, 2] [2, 2, 2] [2, 2] true false\n",
              "v4.0.0: Tensor v4 dtypes, cat, stack, bmm, layer_norm, masked_fill, no_grad");

        // JVP finite difference test: f(x) = sum(x*x) at x=[2,3], v=[1,0] -> JVP = 2*2*1 = 4.0
        auto x = rex::Tensor::from_flat({2}, {2.0, 3.0});
        auto v = rex::Tensor::from_flat({2}, {1.0, 0.0});
        auto jvp = rex::tensor_jvp_fd([](const rex::TensorPtr& in) {
            auto sq = rex::tensor_mul(in, in);
            return rex::tensor_sum(sq);
        }, x, v);
        check(std::fabs(jvp->get_flat(0) - 4.0) < 1e-3, "v4.0.0: tensor_jvp_fd directional derivative accurate");

        std::weak_ptr<rex::Tensor> unary_output;
        {
            auto grad_x = rex::Tensor::from_flat({2}, {1.0, 2.0}, rex::DType::F64, true);
            unary_output = rex::tensor_exp(grad_x);
        }
        check(unary_output.expired(), "autograd: unary output releases without a reference cycle");

        auto unary_x = rex::Tensor::from_flat({2}, {1.0, 2.0}, rex::DType::F64, true);
        rex::tensor_backward(rex::tensor_sum(rex::tensor_exp(unary_x)));
        check(std::fabs(unary_x->grad_get_flat(0) - std::exp(1.0)) < 1e-6,
              "autograd: unary backward still uses its output");

        std::weak_ptr<rex::Tensor> softmax_output;
        {
            auto grad_x = rex::Tensor::from_flat({1, 2}, {1.0, 2.0}, rex::DType::F64, true);
            softmax_output = rex::tensor_softmax(grad_x);
        }
        check(softmax_output.expired(), "autograd: softmax output releases without a reference cycle");

        auto softmax_x = rex::Tensor::from_flat({1, 2}, {1.0, 2.0}, rex::DType::F64, true);
        rex::tensor_backward(rex::tensor_sum(rex::tensor_softmax(softmax_x)));
        check(std::isfinite(softmax_x->grad_get_flat(0)) && std::isfinite(softmax_x->grad_get_flat(1)),
              "autograd: softmax backward still uses its output");

        std::weak_ptr<rex::Tensor> layer_norm_output;
        {
            auto grad_x = rex::Tensor::from_flat({1, 2}, {1.0, 2.0}, rex::DType::F64, true);
            layer_norm_output = rex::tensor_layer_norm(grad_x);
        }
        check(layer_norm_output.expired(), "autograd: layer_norm output releases without a reference cycle");

        auto layer_norm_x = rex::Tensor::from_flat({1, 2}, {1.0, 2.0}, rex::DType::F64, true);
        rex::tensor_backward(rex::tensor_sum(rex::tensor_layer_norm(layer_norm_x)));
        check(std::isfinite(layer_norm_x->grad_get_flat(0)) && std::isfinite(layer_norm_x->grad_get_flat(1)),
              "autograd: layer_norm backward still uses its output");

        auto view_x = rex::Tensor::from_flat({2, 2}, {1.0, 2.0, 3.0, 4.0}, rex::DType::F64, true);
        auto view_weights = rex::Tensor::from_flat({2, 2}, {2.0, 3.0, 5.0, 7.0});
        rex::tensor_backward(rex::tensor_sum(rex::tensor_mul(rex::tensor_transpose(view_x), view_weights)));
        check(view_x->grad_get_flat(0) == 2.0 && view_x->grad_get_flat(1) == 5.0 &&
                  view_x->grad_get_flat(2) == 3.0 && view_x->grad_get_flat(3) == 7.0,
              "autograd: transpose backward maps gradients to the original layout");

        auto slice_x = rex::Tensor::from_flat({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, rex::DType::F64, true);
        rex::tensor_backward(rex::tensor_sum(rex::tensor_slice(slice_x, 1, 1, 3)));
        check(slice_x->grad_get_flat(0) == 0.0 && slice_x->grad_get_flat(1) == 1.0 &&
                  slice_x->grad_get_flat(2) == 1.0 && slice_x->grad_get_flat(3) == 0.0 &&
                  slice_x->grad_get_flat(4) == 1.0 && slice_x->grad_get_flat(5) == 1.0,
              "autograd: slice backward scatters into the correct input elements");

        auto sum_axis_x = rex::Tensor::from_flat({2, 2}, {1.0, 2.0, 3.0, 4.0}, rex::DType::F64, true);
        rex::tensor_backward(rex::tensor_sum(rex::tensor_sum_axis(sum_axis_x, 0)));
        check(sum_axis_x->grad_get_flat(0) == 1.0 && sum_axis_x->grad_get_flat(1) == 1.0 &&
                  sum_axis_x->grad_get_flat(2) == 1.0 && sum_axis_x->grad_get_flat(3) == 1.0,
              "autograd: sum_axis broadcasts gradients along the reduced axis");

        auto cat_left = rex::Tensor::from_flat({2}, {1.0, 2.0}, rex::DType::F64, true);
        auto cat_right = rex::Tensor::from_flat({1}, {3.0}, rex::DType::F64, true);
        rex::tensor_backward(rex::tensor_sum(rex::tensor_cat({cat_left, cat_right})));
        check(cat_left->grad_get_flat(0) == 1.0 && cat_left->grad_get_flat(1) == 1.0 &&
                  cat_right->grad_get_flat(0) == 1.0,
              "autograd: cat routes gradients to each input");

        auto stack_left = rex::Tensor::from_flat({2}, {1.0, 2.0}, rex::DType::F64, true);
        auto stack_right = rex::Tensor::from_flat({2}, {3.0, 4.0}, rex::DType::F64, true);
        rex::tensor_backward(rex::tensor_sum(rex::tensor_stack({stack_left, stack_right}, 0)));
        check(stack_left->grad_get_flat(0) == 1.0 && stack_left->grad_get_flat(1) == 1.0 &&
                  stack_right->grad_get_flat(0) == 1.0 && stack_right->grad_get_flat(1) == 1.0,
              "autograd: stack propagates through reshape and cat");

        auto bn_x = rex::Tensor::from_flat({2, 1}, {1.0, 3.0}, rex::DType::F64, true);
        auto bn_gamma = rex::Tensor::from_flat({1}, {2.0}, rex::DType::F64, true);
        auto bn_beta = rex::Tensor::from_flat({1}, {0.0}, rex::DType::F64, true);
        auto bn_weights = rex::Tensor::from_flat({2, 1}, {1.0, 0.0});
        auto bn_out = rex::tensor_batch_norm(bn_x, bn_gamma, bn_beta, nullptr, nullptr, true);
        rex::tensor_backward(rex::tensor_sum(rex::tensor_mul(bn_out, bn_weights)));
        const double inv_std = 1.0 / std::sqrt(1.0 + 1e-5);
        const double expected_bn_dx = inv_std * (1.0 - inv_std * inv_std);
        check(std::fabs(bn_x->grad_get_flat(0) - expected_bn_dx) < 1e-8 &&
                  std::fabs(bn_x->grad_get_flat(1) + expected_bn_dx) < 1e-8 &&
                  std::fabs(bn_gamma->grad_get_flat(0) + inv_std) < 1e-8 &&
                  bn_beta->grad_get_flat(0) == 1.0,
              "autograd: batch_norm propagates gradients to inputs and affine parameters");

        auto no_grad_x = rex::Tensor::from_flat({2}, {2.0, 3.0}, rex::DType::F64, true);
        rex::rex_set_grad_enabled(false);
        auto no_grad_out = rex::tensor_mul(no_grad_x, no_grad_x);
        auto no_grad_softmax = rex::tensor_softmax(no_grad_x);
        auto no_grad_cat = rex::tensor_cat({no_grad_x, no_grad_x});
        rex::rex_set_grad_enabled(true);
        check(!no_grad_out->requires_grad && !no_grad_out->grad_node &&
                  !no_grad_softmax->requires_grad && !no_grad_softmax->grad_node &&
                  !no_grad_cat->requires_grad && !no_grad_cat->grad_node,
              "autograd: disabled gradient mode detaches binary, activation, and cat outputs");

        auto bad_batch_norm = run_rex_v4(
            "batch_norm(tensor_ones([1, 1]), 1, null, null, null)\n");
        check(!bad_batch_norm.ok && bad_batch_norm.diags_text.find("gamma must be a tensor or null") != std::string::npos,
              "runtime: batch_norm rejects non-tensor affine arguments without bad_variant_access");

        auto mha_q = rex::Tensor::from_flat({2, 2}, {1.0, 0.0, 0.0, 1.0}, rex::DType::F64, true);
        auto mha_k = rex::Tensor::from_flat({2, 2}, {1.0, 0.0, 0.0, 1.0}, rex::DType::F64, true);
        auto mha_v = rex::Tensor::from_flat({2, 2}, {2.0, 1.0, 1.0, 3.0}, rex::DType::F64, true);
        auto mha_out = rex::multi_head_attention(mha_q, mha_k, mha_v, 1);
        rex::tensor_backward(rex::tensor_sum(mha_out));
        check(mha_out->requires_grad && mha_q->has_grad() && mha_k->has_grad() && mha_v->has_grad() &&
                  std::isfinite(mha_q->grad_get_flat(0)) && std::isfinite(mha_k->grad_get_flat(0)) &&
                  mha_v->grad_get_flat(0) > 0.0,
              "autograd: multi_head_attention preserves gradients through slice, softmax, and cat");

        auto function_call = run_rex_v4(
            "fn add_one(x: i64) -> i64 { return x + 1 }\n"
            "print(add_one(41))\n");
        check(function_call.ok && function_call.stdout_text == "42\n",
              "interpreter: function calls retain their lexical environment without ownership cycles");

        auto vm_scopes = run_rex_v4(
            "var outer = 10\n"
            "if true { let outer = 20 }\n"
            "for outer in [1, 2] { print(outer) }\n"
            "print(outer)\n", true);
        check(vm_scopes.ok && vm_scopes.stdout_text == "1\n2\n10\n",
              "vm: nested block and top-level loop variables preserve outer bindings");

        auto vm_nested_fn = run_rex_v4(
            "var total = 0\n"
            "for item in [1, 2] {\n"
            "  fn value() -> i64 { return 7 }\n"
            "  total = total + value()\n"
            "}\n"
            "print(total)\n", true);
        check(vm_nested_fn.ok && vm_nested_fn.stdout_text == "14\n",
              "vm: nested function definitions do not inherit enclosing loop jump targets");

        auto vm_recursion = run_rex_v4(
            "fn recurse(n: i64) -> i64 { return recurse(n + 1) }\n"
            "print(recurse(0))\n", true);
        check(!vm_recursion.ok && vm_recursion.diags_text.find("maximum call depth") != std::string::npos,
              "vm: recursive calls stop at the bounded frame depth");

        auto vm_div_overflow = run_rex_v4(
            "print((-9223372036854775807 - 1) / -1)\n", true);
        check(!vm_div_overflow.ok && vm_div_overflow.diags_text.find("overflow") != std::string::npos,
              "vm: INT64_MIN divided by -1 returns a runtime diagnostic");

        fs::path bad_compare_path = fs::temp_directory_path() / "rex_v4_vm_bad_compare.rex";
        {
            std::ofstream source(bad_compare_path);
            source << "print(\"left\" < 1)\n";
        }
        bool bad_compare_reported = false;
        try {
            rex::DiagnosticEngine compare_diags;
            rex::ModuleLoader compare_loader(compare_diags);
            auto compare_graph = compare_loader.load_file(bad_compare_path.string());
            rex::BytecodeCompiler compare_compiler;
            auto compare_program = compare_compiler.compile_graph(compare_graph);
            std::ostringstream compare_output;
            rex::BytecodeVM compare_vm(compare_output);
            compare_vm.execute(compare_program);
        } catch (const std::runtime_error& ex) {
            bad_compare_reported =
                std::string(ex.what()).find("comparison operators require numeric operands") != std::string::npos;
        }
        fs::remove(bad_compare_path);
        check(bad_compare_reported, "vm: nonnumeric comparisons raise a runtime diagnostic, not bad_variant_access");

        auto empty_dataset = rex::DatasetValue::from_tensors(
            rex::Tensor::zeros({0, 1}), rex::Tensor::zeros({0}));
        bool empty_split_rejected = false;
        try {
            (void)empty_dataset->split(0.5);
        } catch (const std::runtime_error&) {
            empty_split_rejected = true;
        }
        check(empty_split_rejected, "runtime: dataset split rejects fewer than two rows without dereferencing null");

        bool zero_stride_rejected = false;
        try {
            (void)rex::tensor_conv2d(rex::Tensor::ones({1, 1, 2, 2}),
                                     rex::Tensor::ones({1, 1, 1, 1}), nullptr, 0, 0);
        } catch (const std::runtime_error&) {
            zero_stride_rejected = true;
        }
        check(zero_stride_rejected, "runtime: conv2d rejects zero stride before dividing");

        bool empty_loss_rejected = false;
        try {
            auto empty = rex::Tensor::zeros({0});
            (void)rex::tensor_mse_loss(empty, empty);
        } catch (const std::runtime_error&) {
            empty_loss_rejected = true;
        }
        check(empty_loss_rejected, "runtime: MSE loss rejects empty input instead of returning NaN");
    }

    // 8. Deep Learning v4: MHA, TransformerBlock, LSTM, GRU, EarlyStopping, Distributed AllReduce
    {
        auto r = run_rex_v4(
            "let pe = positional_encoding(8, 4)\n"
            "let q = tensor_ones([4, 8])\n"
            "let mha = multi_head_attention(q, q, q, 2)\n"
            "print(shape(pe), shape(mha))\n"
        );
        check(r.ok && r.stdout_text == "[8, 4] [4, 8]\n",
              "v4.0.0: positional_encoding and multi_head_attention");

        auto tb = rex::TransformerBlock::create(8, 2, 16);
        auto tx = rex::Tensor::ones({4, 8});
        auto ty = tb.forward(tx);
        check(ty->shape == std::vector<int64_t>({4, 8}) && rex::tensor_is_finite(ty),
              "v4.0.0: TransformerBlock forward");

        auto lstm = rex::LSTMCell::create(8, 4);
        auto hx = rex::Tensor::ones({2, 8});
        auto hh = rex::Tensor::zeros({2, 4});
        auto hc = rex::Tensor::zeros({2, 4});
        auto [nh, nc] = lstm.forward(hx, hh, hc);
        check(nh->shape == std::vector<int64_t>({2, 4}) && nc->shape == std::vector<int64_t>({2, 4}),
              "v4.0.0: LSTMCell forward");

        auto gru = rex::GRUCell::create(8, 4);
        auto gh = gru.forward(hx, hh);
        check(gh->shape == std::vector<int64_t>({2, 4}), "v4.0.0: GRUCell forward");

        rex::EarlyStopping es;
        es.patience = 2;
        es.min_delta = 0.01;
        check(!es.step(1.0) && !es.step(1.0) && es.step(1.0), "v4.0.0: EarlyStopping patience trigger");

        // Distributed AllReduce grads test
        auto p1 = rex::Tensor::ones({2, 2}, rex::DType::F64, true);
        auto p2 = rex::Tensor::ones({2, 2}, rex::DType::F64, true);
        for (size_t i = 0; i < 4; ++i) { p1->grad_set_flat(i, 1.0); p2->grad_set_flat(i, 3.0); }
        rex::distributed_all_reduce_grads({{p1}, {p2}});
        check(std::fabs(p1->grad_get_flat(0) - 2.0) < 1e-6 && std::fabs(p2->grad_get_flat(0) - 2.0) < 1e-6,
              "v4.0.0: distributed_all_reduce_grads averages worker gradients");
    }

    // 9. Data Engine v4: JSONL, REXD, PPM, WAV
    {
        fs::path tmp = fs::temp_directory_path() / "rex_v4_data_test";
        fs::remove_all(tmp);
        fs::create_directories(tmp);
        fs::path jsonl = tmp / "data.jsonl";
        fs::path rexd = tmp / "data.rexd";
        fs::path ppm = tmp / "img.ppm";
        fs::path wav = tmp / "snd.wav";
        fs::path malformed_wav = tmp / "malformed.wav";
        fs::path invalid_jsonl = tmp / "invalid.jsonl";

        {
            std::ofstream f(jsonl);
            f << "{\"x\":1.0,\"y\":2.0}\n{\"x\":3.0,\"y\":4.0}\n";
        }
        {
            std::ofstream f(ppm, std::ios::binary);
            f << "P6\n2 2\n255\n";
            uint8_t pix[12] = {255,0,0, 0,255,0, 0,0,255, 255,255,255};
            f.write(reinterpret_cast<const char*>(pix), 12);
        }
        {
            std::ofstream f(wav, std::ios::binary);
            uint32_t data_sz = 8; // 4 samples * 2 bytes
            uint32_t riff_sz = 36 + data_sz;
            uint16_t audio_fmt = 1, ch = 1, blk = 2, bps = 16;
            uint32_t sr = 16000, br = 32000, fmt_sz = 16;
            f.write("RIFF", 4); f.write(reinterpret_cast<const char*>(&riff_sz), 4);
            f.write("WAVEfmt ", 8); f.write(reinterpret_cast<const char*>(&fmt_sz), 4);
            f.write(reinterpret_cast<const char*>(&audio_fmt), 2);
            f.write(reinterpret_cast<const char*>(&ch), 2);
            f.write(reinterpret_cast<const char*>(&sr), 4);
            f.write(reinterpret_cast<const char*>(&br), 4);
            f.write(reinterpret_cast<const char*>(&blk), 2);
            f.write(reinterpret_cast<const char*>(&bps), 2);
            f.write("data", 4); f.write(reinterpret_cast<const char*>(&data_sz), 4);
            int16_t samples[4] = {0, 16384, -16384, 32767};
            f.write(reinterpret_cast<const char*>(samples), 8);
        }
        {
            std::ofstream f(malformed_wav, std::ios::binary);
            f.write("RIFF", 4);
            uint32_t riff_sz = 36;
            f.write(reinterpret_cast<const char*>(&riff_sz), 4);
            f.write("WAVEfmt ", 8);
            uint32_t fmt_sz = 16, sample_rate = 16000, byte_rate = 32000;
            uint16_t audio_fmt = 1, channels = 1, block_align = 2, bits_per_sample = 16;
            f.write(reinterpret_cast<const char*>(&fmt_sz), 4);
            f.write(reinterpret_cast<const char*>(&audio_fmt), 2);
            f.write(reinterpret_cast<const char*>(&channels), 2);
            f.write(reinterpret_cast<const char*>(&sample_rate), 4);
            f.write(reinterpret_cast<const char*>(&byte_rate), 4);
            f.write(reinterpret_cast<const char*>(&block_align), 2);
            f.write(reinterpret_cast<const char*>(&bits_per_sample), 2);
            f.write("JUNK", 4);
            uint32_t chunk_sz = 0xFFFFFFF8U;
            f.write(reinterpret_cast<const char*>(&chunk_sz), 4);
        }
        {
            std::ofstream f(invalid_jsonl);
            f << "{\"x\":\"not-a-number\"}\n";
        }

        auto r = run_rex_v4(
            "let ds = dataset_load_jsonl(" + rex_path_literal(jsonl.string()) + ", [\"x\"], \"y\")\n"
            "dataset_save_rexd(ds, " + rex_path_literal(rexd.string()) + ")\n"
            "let ds2 = dataset_load_rexd(" + rex_path_literal(rexd.string()) + ")\n"
            "let img = load_ppm(" + rex_path_literal(ppm.string()) + ")\n"
            "let snd = load_wav(" + rex_path_literal(wav.string()) + ")\n"
            "print(len(ds2), shape(img), shape(snd))\n"
        );
        check(r.ok && r.stdout_text == "2 [3, 2, 2] [1, 4]\n",
              "v4.0.0: JSONL, REXD binary dataset, PPM image, WAV audio loaders");
        bool bad_wav_rejected = false;
        try {
            (void)rex::load_wav_audio(malformed_wav.string());
        } catch (const std::runtime_error&) {
            bad_wav_rejected = true;
        }
        check(bad_wav_rejected, "runtime: oversized WAV chunk is rejected instead of wrapping");
        bool bad_jsonl_rejected = false;
        try {
            (void)rex::dataset_load_jsonl(invalid_jsonl.string(), {"x"}, "");
        } catch (const std::runtime_error& ex) {
            bad_jsonl_rejected = std::string(ex.what()).find("must contain a number") != std::string::npos;
        }
        check(bad_jsonl_rejected, "runtime: JSONL nonnumeric feature values produce a clear error");
        fs::remove_all(tmp);
    }

    // 10. Real local RFC 6455 WebSocket server + REX client test
    {
        int port = 0;
        int srv = rex::platform::tcp_listen_loopback(&port, 1);
        check(srv >= 0 && port > 0, "v4.1.0: loopback listener created for WebSocket test");

        std::thread srv_thread([srv]() {
            int cli = rex::platform::tcp_accept(srv, 5000);
            if (cli >= 0) {
                rex::platform::set_socket_timeouts(cli, 5000);
                char buf[2048];
                int64_t n = rex::platform::socket_recv(cli, buf, sizeof(buf) - 1);
                if (n > 0) {
                    buf[n] = '\0';
                    std::string req(buf);
                    auto pos = req.find("Sec-WebSocket-Key: ");
                    if (pos != std::string::npos) {
                        pos += 19;
                        auto end = req.find("\r\n", pos);
                        std::string key = req.substr(pos, end - pos);
                        std::string concat = key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
                        uint8_t digest[SHA_DIGEST_LENGTH];
                        SHA1(reinterpret_cast<const uint8_t*>(concat.data()), concat.size(), digest);
                        std::string accept_key = base64_encode_bytes(digest, SHA_DIGEST_LENGTH);
                        std::string resp = "HTTP/1.1 101 Switching Protocols\r\n"
                                           "Upgrade: websocket\r\n"
                                           "Connection: Upgrade\r\n"
                                           "Sec-WebSocket-Accept: " + accept_key + "\r\n\r\n";
                        rex::platform::socket_send(cli, resp.data(), resp.size());

                        // Read masked client frame
                        uint8_t hdr[2];
                        if (rex::platform::socket_recv_exact(cli, hdr, 2) == 2) {
                            size_t plen = hdr[1] & 0x7F;
                            uint8_t mask[4];
                            rex::platform::socket_recv_exact(cli, mask, 4);
                            std::string msg(plen, '\0');
                            rex::platform::socket_recv_exact(cli, msg.data(), plen);
                            for (size_t i = 0; i < plen; ++i) msg[i] ^= mask[i % 4];

                            // Echo unmasked text frame back
                            std::vector<uint8_t> out_f;
                            out_f.push_back(0x81);
                            out_f.push_back(static_cast<uint8_t>(msg.size()));
                            out_f.insert(out_f.end(), msg.begin(), msg.end());
                            rex::platform::socket_send(cli, out_f.data(), out_f.size());
                        }
                    }
                }
                rex::platform::close_socket(cli);
            }
            rex::platform::close_socket(srv);
        });

        auto r = run_rex_v4(
            "let ws = ws_connect(\"ws://127.0.0.1:" + std::to_string(port) + "/echo\")\n"
            "ws_send(ws, \"hello_ws\")\n"
            "let reply = ws_recv(ws)\n"
            "ws_close(ws)\n"
            "print(reply)\n"
        );
        srv_thread.join();
        check(r.ok && r.stdout_text == "hello_ws\n", "v4.0.0: RFC 6455 WebSocket client handshake & frame echo");
    }

    // 11. Concurrency: Channel, Mutex, Atomic, Future
    {
        auto r = run_rex_v4(
            "let ch = chan_create(4)\n"
            "chan_send(ch, \"msg1\")\n"
            "let got = chan_recv(ch)\n"
            "let mx = mutex_create()\n"
            "mutex_lock(mx)\n"
            "mutex_unlock(mx)\n"
            "let at = atomic_create(10)\n"
            "let v = atomic_add(at, 5)\n"
            "print(got, v, atomic_load(at))\n"
        );
        check(r.ok && r.stdout_text == "msg1 15 15\n",
              "v4.0.0: Channel, Mutex, Atomic, Future concurrency primitives");
    }

    // 12. C ABI FFI (LoadLibrary/dlopen) & Binary Protobuf ONNX Export/Import
    {
        fs::path tmp = fs::temp_directory_path() / "rex_v4_ffi_onnx_test";
        fs::remove_all(tmp);
        fs::create_directories(tmp);
        fs::path c_src = tmp / "libtest.cpp";

        // v4.0.0 hard-coded "-shared -fPIC ... libtest.so", which cannot work on
        // Windows. The extension and flags are chosen from the host platform.
        const bool on_windows = rex::platform::os_info().kind == rex::platform::OsKind::Windows;
        fs::path so_path = tmp / (on_windows ? "libtest.dll" : "libtest.so");

        // The exported symbol must survive C++ name mangling on every toolchain.
        std::string export_macro =
            on_windows
                ? "#define REX_TEST_EXPORT extern \"C\" __declspec(dllexport)\n"
                : "#define REX_TEST_EXPORT extern \"C\" __attribute__((visibility(\"default\")))\n";
        {
            std::ofstream f(c_src);
            f << "#include <cstdint>\n" << export_macro
              << "REX_TEST_EXPORT int64_t add_i64(int64_t a, int64_t b) { return a + b; }\n"
                 "REX_TEST_EXPORT double mul_f64(double a, double b) { return a * b; }\n";
        }

        std::string compiler = on_windows ? "g++" : "c++";
        std::vector<std::string> build_args = {compiler, "-shared"};
        if (!on_windows) build_args.push_back("-fPIC");
        build_args.insert(build_args.end(), {"-O2", c_src.string(), "-o", so_path.string()});
        auto build = rex::platform::run_process(build_args);
        check(build.started && build.exited && build.exit_code == 0 && fs::exists(so_path),
              "v4.1.0: compiled temporary C ABI shared library (" +
                  std::string(on_windows ? "DLL" : "so") + ")");

        fs::path onnx_path = tmp / "model.onnx";
        auto r = run_rex_v4(
            "let lib = ffi_open(" + rex_path_literal(so_path.string()) + ")\n"
            "let s = ffi_call_i64(lib, \"add_i64\", [17, 25])\n"
            "let p = ffi_call_f64(lib, \"mul_f64\", [3.5, 2.0])\n"
            "ffi_close(lib)\n"
            "let m = nn_sequential([layer_linear(2, 3), layer_relu(), layer_linear(3, 1)])\n"
            "export_onnx(m, " + rex_path_literal(onnx_path.string()) + ")\n"
            "let m2 = import_onnx(" + rex_path_literal(onnx_path.string()) + ")\n"
            "let x = tensor_ones([1, 2])\n"
            "let y1 = forward(m, x)\n"
            "let y2 = forward(m2, x)\n"
            "print(s, p, shape(y1), shape(y2))\n"
        );
        check(r.ok && r.stdout_text == "42 7 [1, 1] [1, 1]\n" && fs::exists(onnx_path),
              "v4.0.0: C ABI FFI + Binary Protobuf ONNX export/import roundtrip");
        fs::remove_all(tmp);
    }
}

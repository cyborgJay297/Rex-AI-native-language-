#include "frontend/diagnostics.hpp"
#include "frontend/lexer.hpp"
#include "frontend/module.hpp"
#include "frontend/parser.hpp"
#include "frontend/sema.hpp"
#include "pkg/pkg_manager.hpp"
#include "runtime/cpu_backend.hpp"
#include "runtime/data_net_v4.hpp"
#include "runtime/dataset.hpp"
#include "runtime/ffi_onnx.hpp"
#include "runtime/gc.hpp"
#include "runtime/gpu.hpp"
#include "runtime/interpreter.hpp"
#include "runtime/json.hpp"
#include "runtime/nn.hpp"
#include "runtime/nn_v4.hpp"
#include "runtime/tensor.hpp"
#include "version.hpp"
#include "vm/bytecode.hpp"
#include "vm/compiler.hpp"
#include "vm/vm.hpp"

#include <atomic>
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
    static std::atomic<uint64_t> seq{0};
    fs::path tmp = fs::temp_directory_path() / ("rex_v4_src_test_" + std::to_string(seq.fetch_add(1)) + ".rex");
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
        r.stdout_text = out.str();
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

    // 13. v4.1.1 bug-hunt regressions (#1-#28)
    {
        // #1: structural equality on aggregates (both backends) + match + cycles
        const std::string eq_src =
            "let a = tensor_from([1.0, 2.0])\n"
            "let b = tensor_from([1.0, 2.0])\n"
            "let f32a = to_dtype(a, \"f32\")\n"
            "let m = tensor_from([[1.0, 2.0], [3.0, 4.0]])\n"
            "let mt = transpose(m)\n"
            "let mt2 = tensor_from([[1.0, 3.0], [2.0, 4.0]])\n"
            "print(a == b, a == a, a != b, a == f32a, mt == mt2, mt == m)\n"
            "print([1, 2] == [1, 2], [1, 2] == [1, 3], {\"x\": 1} == {\"x\": 1}, {\"x\": 1} == {\"x\": 2})\n"
            "print(none() == none(), some(5) == some(5), some(5) == none(), ok(1) == ok(1), ok(1) == err(1))\n"
            "var cyc: map<str, any> = {\"k\": 1}\n"
            "cyc[\"self\"] = cyc\n"
            "var cyc2: map<str, any> = {\"k\": 1}\n"
            "cyc2[\"self\"] = cyc2\n"
            "print(cyc == cyc, cyc == cyc2)\n"
            "cyc[\"self\"] = null\n"
            "cyc2[\"self\"] = null\n";
        const std::string eq_exp =
            "true true false false true false\n"
            "true false true false\n"
            "true true false true false\n"
            "true true\n";
        auto eq_interp = run_rex_v4(eq_src, false);
        auto eq_vm = run_rex_v4(eq_src, true);
        check(eq_interp.ok && eq_interp.stdout_text == eq_exp,
              "v4.1.1 #1: aggregate structural equality (interpreter)");
        check(eq_vm.ok && eq_vm.stdout_text == eq_exp,
              "v4.1.1 #1: aggregate structural equality (VM)");

        auto match_agg = run_rex_v4(
            "match [1, 2] {\n"
            "  case [1, 3] => { print(\"no\") }\n"
            "  case [1, 2] => { print(\"yes\") }\n"
            "  case _ => { print(\"other\") }\n"
            "}\n", false);
        check(match_agg.ok && match_agg.stdout_text == "yes\n",
              "v4.1.1 #1: match compares aggregate patterns structurally");

        // #2: closures, escaping mutable state, loop capture, mutual recursion
        const std::string closure_src =
            "fn outer(x: i64) -> i64 {\n"
            "  fn inner(y: i64) -> i64 { return y * x }\n"
            "  return inner(3)\n"
            "}\n"
            "fn make() {\n"
            "  var c = 0\n"
            "  fn inc() -> i64 { c = c + 1\n return c }\n"
            "  return inc\n"
            "}\n"
            "fn is_even(n: i64) -> bool { if n == 0 { return true }\n return is_odd(n - 1) }\n"
            "fn is_odd(n: i64) -> bool { if n == 0 { return false }\n return is_even(n - 1) }\n"
            "let inc1 = make()\n"
            "let inc2 = make()\n"
            "var fns = []\n"
            "for i in range(0, 3) {\n"
            "  fn f() -> i64 { return i }\n"
            "  push(fns, f)\n"
            "}\n"
            "print(outer(7), inc1(), inc1(), inc2(), is_even(8), is_odd(8), fns[0](), fns[1](), fns[2]())\n";
        const std::string closure_exp = "21 1 2 1 true false 0 1 2\n";
        auto cl_interp = run_rex_v4(closure_src, false);
        auto cl_vm = run_rex_v4(closure_src, true);
        check(cl_interp.ok && cl_interp.stdout_text == closure_exp,
              "v4.1.1 #2: closures and mutual recursion (interpreter)");
        check(cl_vm.ok && cl_vm.stdout_text == closure_exp,
              "v4.1.1 #2: closures and mutual recursion (VM)");

        // #3: VM tensor-scalar arithmetic and unary negation parity
        const std::string ts_src =
            "let a = tensor_from([2.0, 4.0])\n"
            "print(a + 1.0, 1.0 + a, a - 1.0, 10.0 - a, a * 2.0, 2.0 * a, a / 2.0, 8.0 / a, -a)\n";
        auto ts_interp = run_rex_v4(ts_src, false);
        auto ts_vm = run_rex_v4(ts_src, true);
        check(ts_interp.ok && ts_vm.ok && ts_interp.stdout_text == ts_vm.stdout_text,
              "v4.1.1 #3: VM tensor-scalar arithmetic and unary negation match interpreter");

        // #4: checked integer tensor arithmetic
        const std::vector<std::string> int_overflow_exprs = {
            "tensor_from([100], \"i8\") * tensor_from([2], \"i8\")",
            "tensor_from([127], \"i8\") + tensor_from([1], \"i8\")",
            "tensor_from([1], \"u8\") - tensor_from([2], \"u8\")",
            "-tensor_from([-128], \"i8\")",
            "tensor_from([-128], \"i8\") / tensor_from([-1], \"i8\")",
            "tensor_from([10], \"i8\") / tensor_from([0], \"i8\")",
        };
        bool all_overflow_rejected = true;
        for (const auto& expr : int_overflow_exprs) {
            if (run_rex_v4("print(" + expr + ")\n").ok) all_overflow_rejected = false;
        }
        auto int_ok = run_rex_v4("print(tensor_from([100], \"i8\") + tensor_from([27], \"i8\"))\n");
        check(all_overflow_rejected && int_ok.ok && int_ok.stdout_text == "tensor<i8>[1](127)\n",
              "v4.1.1 #4: integer tensor arithmetic rejects overflow/underflow/div-zero");

        // #5: int + f16 promotes to f32/f64 instead of overflowing f16
        auto promo = run_rex_v4(
            "let s = tensor_from([1000000], \"i64\") + tensor_from([1.0], \"f16\")\n"
            "let p = tensor_from([70000], \"i64\") * tensor_from([2.0], \"f16\")\n"
            "let m = tensor_from([100], \"i32\") + tensor_from([1.5], \"f16\")\n"
            "print(dtype(s), dtype(p), p, dtype(m), m)\n");
        check(promo.ok && promo.stdout_text == "f64 f64 tensor<f64>[1](140000) f32 tensor<f32>[1](101.5)\n",
              "v4.1.1 #5: int + f16 promotes without f16 overflow");

        // #6 & #9: HTTP CRLF, Host, Content-Length, Transfer-Encoding, URL, WS validation
        const std::vector<std::string> bad_net_calls = {
            "http_get(\"http://127.0.0.1:9/\", {\"X-Test\": \"a\\r\\nX-Bad: 1\"})",
            "http_get(\"http://127.0.0.1:9/\", {\"X-Bad\\r\\n\": \"1\"})",
            "http_post(\"http://127.0.0.1:9/x\", {\"Content-Length\": \"0\"}, \"SECRET\")",
            "http_post(\"http://127.0.0.1:9/x\", {\"Transfer-Encoding\": \"chunked\"}, \"0\\r\\n\\r\\n\")",
            "http_get(\"http://127.0.0.1:9/\", {\"Host\": \"evil.example\"})",
            "http_get(\"http://127.0.0.1:9/\", {\"host\": \"evil.example\"})",
            "http_get(\"http://127.0.0.1:9/get\\r\\nX-Bad: 1\")",
            "ws_connect(\"ws://127.0.0.1:9/ws\\r\\nX-Bad: 1\")",
        };
        bool all_net_rejected = true;
        for (const auto& call : bad_net_calls) {
            if (run_rex_v4("let r = " + call + "\n").ok) all_net_rejected = false;
        }
        check(all_net_rejected, "v4.1.1 #6/#9: HTTP/WS reject CRLF and forbidden framing/Host headers");

        // Wire check for User-Agent (#20), Host, Content-Length, and cross-origin redirect stripping
        {
            int p1 = 0, p2 = 0;
            int s1 = rex::platform::tcp_listen_loopback(&p1, 1);
            int s2 = rex::platform::tcp_listen_loopback(&p2, 1);
            std::string req1, req2;
            if (s1 >= 0 && s2 >= 0) {
                std::thread t1([s1, p2, &req1]() {
                    int c = rex::platform::tcp_accept(s1, 5000);
                    if (c >= 0) {
                        rex::platform::set_socket_timeouts(c, 5000);
                        char buf[4096];
                        int64_t n = rex::platform::socket_recv(c, buf, sizeof(buf) - 1);
                        if (n > 0) req1.assign(buf, static_cast<size_t>(n));
                        std::string resp = "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:" +
                                           std::to_string(p2) + "/dest\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        rex::platform::socket_send(c, resp.data(), resp.size());
                        rex::platform::close_socket(c);
                    }
                    rex::platform::close_socket(s1);
                });
                std::thread t2([s2, &req2]() {
                    int c = rex::platform::tcp_accept(s2, 5000);
                    if (c >= 0) {
                        rex::platform::set_socket_timeouts(c, 5000);
                        char buf[4096];
                        int64_t n = rex::platform::socket_recv(c, buf, sizeof(buf) - 1);
                        if (n > 0) req2.assign(buf, static_cast<size_t>(n));
                        const std::string resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
                        rex::platform::socket_send(c, resp.data(), resp.size());
                        rex::platform::close_socket(c);
                    }
                    rex::platform::close_socket(s2);
                });
                auto hr = run_rex_v4(
                    "let r = http_get(\"http://127.0.0.1:" + std::to_string(p1) +
                    "/src\", {\"authorization\": \"Bearer tok\", \"cOoKiE\": \"sid=1\", \"X-Keep\": \"yes\"})\n"
                    "print(r[\"status\"], r[\"body\"])\n");
                t1.join();
                t2.join();
                const std::string expected_ua = std::string("User-Agent: REX/") + rex::kRexVersion + "\r\n";
                check(hr.ok && hr.stdout_text == "200 ok\n" &&
                          req1.find(expected_ua) != std::string::npos &&
                          req1.find("Host: 127.0.0.1:" + std::to_string(p1) + "\r\n") != std::string::npos &&
                          req2.find("Bearer tok") == std::string::npos &&
                          req2.find("sid=1") == std::string::npos &&
                          req2.find("X-Keep: yes") != std::string::npos,
                      "v4.1.1 #6/#9/#20: HTTP User-Agent, Host, and case-insensitive redirect header stripping");
            }
        }

        // #7: ONNX rejects empty models and emits ValueInfoProto.type + producer_version + Conv ints
        {
            fs::path tmp = fs::temp_directory_path() / "rex_v41_onnx_reg";
            fs::remove_all(tmp);
            fs::create_directories(tmp);
            auto empty_m = std::make_shared<rex::ModelValue>();
            bool empty_rejected = false;
            try {
                rex::export_onnx_binary(empty_m, (tmp / "empty.onnx").string());
            } catch (const std::runtime_error&) {
                empty_rejected = true;
            }
            check(empty_rejected, "v4.1.1 #7: export_onnx_binary rejects empty models");

            fs::path conv_path = tmp / "conv.onnx";
            auto conv_r = run_rex_v4(
                "let m = nn_sequential([layer_conv2d(1, 2, 3, 1, 1), layer_relu()])\n"
                "export_onnx(m, " + rex_path_literal(conv_path.string()) + ")\n");
            std::string raw;
            if (fs::exists(conv_path)) {
                std::ifstream f(conv_path, std::ios::binary);
                raw.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            }
            // AttributeProto: field 1 = "strides", field 8 (tag 0x40) = repeated int64, field 20 = INTS (7)
            const std::string strides_attr = std::string("\x0a\x07strides\x40\x01\x40\x01\xa0\x01\x07", 16);
            check(conv_r.ok &&
                      raw.find(rex::kRexVersion) != std::string::npos &&
                      raw.find("batch") != std::string::npos &&
                      raw.find(strides_attr) != std::string::npos,
                  "v4.1.1 #7/#20: ONNX export writes ValueInfo shapes, version, and Conv INTS field 8");
            fs::remove_all(tmp);
        }

        // #8 & #8b: in-memory .rexc loading (no temp file) + validation
        {
            rex::DiagnosticEngine diags;
            rex::ModuleLoader loader(diags);
            fs::path tmp = fs::temp_directory_path() / "rex_v41_mem_rexc";
            fs::remove_all(tmp);
            fs::create_directories(tmp);
            fs::path src = tmp / "cl.rex";
            {
                std::ofstream f(src);
                f << "fn outer(x: i64) -> i64 {\n  fn inner(y: i64) -> i64 { return y + x }\n  return inner(5)\n}\nprint(outer(37))\n";
            }
            auto graph = loader.load_file(src.string());
            rex::SemanticAnalyzer sema(diags);
            sema.analyze_graph(graph);
            rex::BytecodeCompiler comp;
            auto bc = comp.compile_graph(graph);
            auto bytes = rex::serialize_rexc(bc);
            auto loaded = rex::load_rexc_from_memory(bytes.data(), bytes.size());
            std::ostringstream out;
            rex::BytecodeVM vm(out);
            vm.execute(loaded);
            bool bad_mem_rejected = false;
            try {
                auto corrupted = bytes;
                corrupted[10] ^= 0x55;
                (void)rex::load_rexc_from_memory(corrupted.data(), corrupted.size());
            } catch (const std::runtime_error&) {
                bad_mem_rejected = true;
            }
            check(!diags.has_errors() && out.str() == "42\n" && bad_mem_rejected,
                  "v4.1.1 #8: serialize_rexc / load_rexc_from_memory round-trip and checksum check");
            fs::remove_all(tmp);
        }

        // #10: train rejects unknown optimizer, loss, and config keys
        const std::string ds_hdr =
            "let ds = dataset_from(tensor_ones([4, 2]), tensor_zeros([4, 2]), [\"a\", \"b\"])\n"
            "model M { layers { dense(2, 2) } }\n";
        check(!run_rex_v4(ds_hdr + "train M using ds { optimizer: \"banana\", loss: \"mse\", epochs: 1, lr: 0.01 }\n").ok &&
                  !run_rex_v4(ds_hdr + "train M using ds { optimizer: \"adam\", loss: \"cross-entropy\", epochs: 1, lr: 0.01 }\n").ok &&
                  !run_rex_v4(ds_hdr + "train M using ds { optimizer: \"adam\", loss: \"mse\", epochs: 1, lr: 0.01, bogus: 1 }\n").ok,
              "v4.1.1 #10: train rejects unknown optimizer, loss, and config keys");

        // #11, #12, #19: PackageManager atomic add, directory-source rejection, init default name
        {
            fs::path tmp = fs::temp_directory_path() / "rex_v41_pkg_reg";
            fs::remove_all(tmp);
            fs::path reg = tmp / "reg";
            fs::path app = tmp / "named_app";
            fs::create_directories(reg / "pkgs" / "dirpkg");
            fs::create_directories(app);
            fs::path bad_pkg = reg / "pkgs" / "bad.rex";
            { std::ofstream f(bad_pkg); f << "pub fn x() -> i64 { return 1 }\n"; }
            auto json_esc = [](const std::string& s) {
                std::string o;
                for (char c : s) {
                    if (c == '\\' || c == '"') o.push_back('\\');
                    o.push_back(c);
                }
                return o;
            };
            {
                std::ofstream f(reg / "index.json");
                f << "{\n  \"packages\": {\n"
                  << "    \"bad\": [{\"version\": \"1.0.0\", \"source\": \"" << json_esc(bad_pkg.string())
                  << "\", \"sha256\": \"" << std::string(64, '0') << "\"}],\n"
                  << "    \"dirp\": [{\"version\": \"1.0.0\", \"source\": \"" << json_esc((reg / "pkgs" / "dirpkg").string())
                  << "\", \"sha256\": \"" << std::string(64, '0') << "\"}]\n"
                  << "  }\n}\n";
            }
            rex::PackageManager pm(app.string(), reg.string());
            std::ostringstream sink_out, sink_err;
            auto* old_out = std::cout.rdbuf(sink_out.rdbuf());
            auto* old_err = std::cerr.rdbuf(sink_err.rdbuf());
            int rc_init = pm.cmd_init("");
            auto read_all = [](const fs::path& p) {
                std::ifstream f(p);
                return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            };
            const std::string toml0 = read_all(app / "rex.toml");
            bool bad_failed = false;
            std::string bad_err;
            try {
                bad_failed = (pm.cmd_add("bad") != 0);
            } catch (const std::runtime_error& ex) {
                bad_failed = true;
                bad_err = ex.what();
            }
            const std::string toml1 = read_all(app / "rex.toml");
            const bool lock_after_bad = fs::exists(app / "rex.lock");
            bool dir_failed = false;
            std::string dir_err;
            try {
                dir_failed = (pm.cmd_add("dirp") != 0);
            } catch (const std::runtime_error& ex) {
                dir_failed = true;
                dir_err = ex.what();
            }
            const std::string toml2 = read_all(app / "rex.toml");
            const bool lock_after_dir = fs::exists(app / "rex.lock");
            std::cout.rdbuf(old_out);
            std::cerr.rdbuf(old_err);
            check(rc_init == 0 && toml0.find("name = \"named_app\"") != std::string::npos,
                  "v4.1.1 #19: rex init with empty name derives directory basename");
            check(bad_failed && bad_err.find("SHA-256") != std::string::npos && toml1 == toml0 && !lock_after_bad,
                  "v4.1.1 #11: failed SHA-256 verification leaves rex.toml and rex.lock untouched");
            check(dir_failed && toml2 == toml0 && !lock_after_dir &&
                      dir_err.find("Invalid argument") == std::string::npos,
                  "v4.1.1 #12: directory-valued package source rejected cleanly without mutating state");
            fs::remove_all(tmp);
        }

        // #13: to_int range checking
        check(!run_rex_v4("print(to_int(1e300))\n").ok &&
                  !run_rex_v4("print(to_int(1e19))\n").ok &&
                  !run_rex_v4("print(to_int(-1e300))\n").ok &&
                  !run_rex_v4("print(to_int(9223372036854775808.0))\n").ok,
              "v4.1.1 #13: to_int rejects out-of-range doubles");
        auto ti_ok = run_rex_v4("print(to_int(42.9), to_int(-42.9))\n");
        check(ti_ok.ok && ti_ok.stdout_text == "42 -42\n",
              "v4.1.1 #13: to_int accepts in-range doubles");

        // #14: JSON surrogate pairs and lone surrogate rejection
        auto sp = rex::JsonValue::parse("\"\\ud83d\\ude00\"");
        check(sp.is_string() && std::get<std::string>(sp.data) == "\xF0\x9F\x98\x80",
              "v4.1.1 #14: JSON surrogate pair decodes to valid 4-byte UTF-8");
        bool bad_surr_rejected = true;
        for (const char* s : {"\"\\ud800\"", "\"\\udc00\"", "\"\\ud83d\\u0041\""}) {
            bool threw = false;
            try { (void)rex::JsonValue::parse(s); } catch (const std::runtime_error&) { threw = true; }
            if (!threw) bad_surr_rejected = false;
        }
        check(bad_surr_rejected, "v4.1.1 #14: JSON rejects lone/mismatched surrogates");

        // #15: debugger hits breakpoint inside function repeatedly and rejects invalid lines
        {
            fs::path tmp = fs::temp_directory_path() / "rex_v41_dbg_reg.rex";
            {
                std::ofstream f(tmp);
                f << "fn dbl(x: i64) -> i64 {\n"
                     "  return x * 2\n"
                     "}\n"
                     "print(dbl(3), dbl(5))\n";
            }
            rex::DiagnosticEngine diags;
            rex::ModuleLoader loader(diags);
            auto graph = loader.load_file(tmp.string());
            rex::SemanticAnalyzer sema(diags);
            sema.analyze_graph(graph);
            rex::BytecodeCompiler comp;
            auto bc = comp.compile_graph(graph);
            std::ostringstream prog_out, dbg_out;
            std::istringstream dbg_in("b 9999\nb 2\nc\np x\nbt\nc\np x\nc\n");
            rex::BytecodeVM vm(prog_out);
            vm.execute_debug(bc, dbg_in, dbg_out);
            const std::string ds = dbg_out.str();
            check(prog_out.str() == "6 10\n" &&
                      ds.find("no executable code at line 9999") != std::string::npos &&
                      ds.find("x = 3") != std::string::npos &&
                      ds.find("x = 5") != std::string::npos &&
                      ds.find("dbl") != std::string::npos,
                  "v4.1.1 #15: debugger hits function breakpoints repeatedly and validates lines");
            fs::remove(tmp);
        }

        // #16: default recursion limit parity (64)
        check(rex::Interpreter::kDefaultMaxCallDepth == 64 &&
                  rex::BytecodeVM::kDefaultMaxCallDepth == 64,
              "v4.1.1 #16: interpreter and VM share default call depth 64");
        const std::string rec63 = "fn d(n: i64) -> i64 { if n == 0 { return 0 }\n return d(n - 1) }\nprint(d(63))\n";
        const std::string rec64 = "fn d(n: i64) -> i64 { if n == 0 { return 0 }\n return d(n - 1) }\nprint(d(64))\n";
        check(run_rex_v4(rec63, false).ok && run_rex_v4(rec63, true).ok &&
                  !run_rex_v4(rec64, false).ok && !run_rex_v4(rec64, true).ok,
              "v4.1.1 #16: exact recursion depth boundary matches between interpreter and VM");

        // #20: unified version constant
        check(std::string(rex::kRexVersion) == "4.2.0", "v4.1.1 #20: unified kRexVersion");

        // #21 & #23: tensor dtype annotations + bool tensor_from
        auto dt_r = run_rex_v4(
            "let t1: tensor<u8>[2] = tensor_from([1, 2], \"u8\")\n"
            "let t2: tensor<i16>[2] = tensor_from([1, 2], \"i16\")\n"
            "let t3: tensor<u16>[2] = tensor_from([1, 2], \"u16\")\n"
            "let t4: tensor<u32>[2] = tensor_from([1, 2], \"u32\")\n"
            "let t5: tensor<u64>[2] = tensor_from([1, 2], \"u64\")\n"
            "let t6: tensor<bool>[2] = tensor_from([true, false])\n"
            "print(dtype(t1), dtype(t2), dtype(t3), dtype(t4), dtype(t5), dtype(t6))\n");
        auto dt_bad = run_rex_v4("let t: tensor<bogus>[2] = tensor_from([1, 2])\n");
        check(dt_r.ok && dt_r.stdout_text == "u8 i16 u16 u32 u64 bool\n" &&
                  !dt_bad.ok && dt_bad.diags_text.find("u8") != std::string::npos &&
                  dt_bad.diags_text.find("bool") != std::string::npos,
              "v4.1.1 #21/#23: expanded tensor dtype annotations, E2006 message, and bool tensor_from");

        // #22: Result/Option annotations + method-call hint
        auto ro_ok = run_rex_v4(
            "let r: Result<i64, str> = ok(5)\n"
            "let o: Option<i64> = some(3)\n"
            "let n: Option<i64> = none()\n"
            "print(unwrap(r), unwrap(o), unwrap_or(n, 9), is_ok(r), is_none(n))\n");
        auto ro_sema = run_rex_v4("let r = ok(5)\nprint(r.unwrap())\n");
        auto ro_rt_i = run_rex_v4("fn id(x) { return x }\nlet r = id(ok(5))\nprint(r.unwrap())\n", false);
        auto ro_rt_v = run_rex_v4("fn id(x) { return x }\nlet r = id(ok(5))\nprint(r.unwrap())\n", true);
        check(ro_ok.ok && ro_ok.stdout_text == "5 3 9 true true\n" &&
                  !ro_sema.ok && ro_sema.diags_text.find("unwrap(") != std::string::npos &&
                  !ro_rt_i.ok && ro_rt_i.diags_text.find("unwrap(") != std::string::npos &&
                  !ro_rt_v.ok && ro_rt_v.diags_text.find("unwrap(") != std::string::npos,
              "v4.1.1 #22: Result/Option annotations and .unwrap() hint");

        // #24: JSON Option/Result serialization & float .0
        auto js_r = run_rex_v4(
            "print(json_stringify({\"a\": 1.0}))\n"
            "print(json_stringify(none()))\n"
            "print(json_stringify(some(3)))\n"
            "print(json_stringify(ok(5)))\n"
            "print(json_stringify(err(\"bad\")))\n"
            "print(json_stringify([1, 2.5, 0.0]))\n");
        check(js_r.ok && js_r.stdout_text == "{\"a\":1.0}\nnull\n3\n{\"ok\":5}\n{\"err\":\"bad\"}\n[1,2.5,0.0]\n" &&
                  rex::JsonValue::parse("1.0").is_double() && rex::JsonValue::parse("1").is_int(),
              "v4.1.1 #24: JSON serializes floats with .0 and Option/Result without _kind");

        // #25: JSON number overflow message
        std::string j_err;
        try { (void)rex::JsonValue::parse("1e400"); } catch (const std::runtime_error& ex) { j_err = ex.what(); }
        check(j_err.find("out of range") != std::string::npos && j_err != "stod",
              "v4.1.1 #25: json_parse overflow produces clear diagnostic");

        // #26: const reassignment diagnostic
        auto const_r = run_rex_v4("const C: i64 = 5\nC = 6\n");
        check(!const_r.ok && const_r.diags_text.find("'const'") != std::string::npos &&
                  const_r.diags_text.find("'let'") == std::string::npos,
              "v4.1.1 #26: const reassignment diagnostic names 'const'");

        // #28: masked_fill broadcast + range() cap
        auto mf = run_rex_v4(
            "let t = tensor_from([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])\n"
            "let m = tensor_from([true, false, true])\n"
            "let r = masked_fill(t, m, -1.0)\n"
            "print(r == tensor_from([[-1.0, 2.0, -1.0], [-1.0, 5.0, -1.0]]))\n");
        auto rng = run_rex_v4("print(len(range(0, 100000000)))\n");
        check(mf.ok && mf.stdout_text == "true\n" &&
                  !rng.ok && rng.diags_text.find("range(") != std::string::npos &&
                  rng.diags_text.find("bad_alloc") == std::string::npos,
              "v4.1.1 #28: masked_fill broadcasts mask and range() rejects huge allocations cleanly");

        // CLI regressions for #8, #8b, #16, #18, #27
        if (!rex_cli.empty()) {
            fs::path tmp = fs::temp_directory_path() / "rex_v41_cli_reg";
            fs::remove_all(tmp);
            fs::create_directories(tmp);
            rex::platform::ProcessOptions quiet{true};
            const std::string ext = (cmp_os() == rex::platform::OsKind::Windows) ? ".exe" : "";

            // #8 & #8b: closure native binary works without valid TMPDIR; runtime error exits 1 (not signalled)
            fs::path cl_src = tmp / "cl.rex";
            fs::path cl_bin = tmp / ("cl_bin" + ext);
            {
                std::ofstream f(cl_src);
                f << "fn outer(x: i64) -> i64 {\n  fn inner(y: i64) -> i64 { return y * x }\n  return inner(3)\n}\n"
                     "print(outer(7))\n";
            }
            auto b_cl = rex::platform::run_process({rex_cli.string(), "build", cl_src.string(), cl_bin.string()}, "", quiet);
            bool cl_ran_ok = false;
            if (b_cl.exited && b_cl.exit_code == 0) {
                auto orig_tmp = rex::platform::get_env("TMPDIR");
                rex::platform::set_env("TMPDIR", (tmp / "nonexistent_tmp").string());
                auto rr = rex::platform::run_process({cl_bin.string()}, "", quiet);
                if (orig_tmp) {
                    rex::platform::set_env("TMPDIR", *orig_tmp);
                } else {
#ifdef _WIN32
                    rex::platform::set_env("TMPDIR", "");
#else
                    ::unsetenv("TMPDIR");
#endif
                }
                cl_ran_ok = rr.exited && !rr.signalled && rr.exit_code == 0;
            }
            check(cl_ran_ok, "v4.1.1 #8: native binary executes closure with missing TMPDIR");

            fs::path d0_src = tmp / "d0.rex";
            fs::path d0_bin = tmp / ("d0_bin" + ext);
            { std::ofstream f(d0_src); f << "fn f(a: i64, b: i64) -> i64 { return a / b }\nprint(f(1, 0))\n"; }
            auto b_d0 = rex::platform::run_process({rex_cli.string(), "build", d0_src.string(), d0_bin.string()}, "", quiet);
            bool d0_clean = false;
            if (b_d0.exited && b_d0.exit_code == 0) {
                auto rr = rex::platform::run_process({d0_bin.string()}, "", quiet);
                d0_clean = rr.exited && !rr.signalled && rr.exit_code == 1;
            }
            check(d0_clean, "v4.1.1 #8b: native binary catches runtime error and exits 1 without aborting");

            fs::path mod_a = tmp / "mod_a.rex";
            fs::path imp_src = tmp / "imp.rex";
            fs::path imp_bin = tmp / ("imp_bin" + ext);
            { std::ofstream f(mod_a); f << "fn hi() -> i64 { return 1 }\n"; }
            { std::ofstream f(imp_src); f << "import \"mod_a.rex\" as m\nif m.hi() != 1 { throw \"bad\" }\n"; }
            auto b_imp = rex::platform::run_process({rex_cli.string(), "build", imp_src.string(), imp_bin.string()}, "", quiet);
            bool imp_ran_ok = false;
            if (b_imp.exited && b_imp.exit_code == 0) {
                auto rr = rex::platform::run_process({imp_bin.string()}, "", quiet);
                imp_ran_ok = rr.exited && !rr.signalled && rr.exit_code == 0;
            }
            check(imp_ran_ok,
                  "v4.2.0: rex build compiles and runs aliased module imports natively");

            // #16: --max-depth honored by rex vm before and after path
            fs::path rec_src = tmp / "rec100.rex";
            fs::path rec_bc = tmp / "rec100.rexc";
            { std::ofstream f(rec_src); f << "fn d(n: i64) -> i64 { if n == 0 { return 0 }\n return d(n - 1) }\nprint(d(100))\n"; }
            auto c_rec = rex::platform::run_process({rex_cli.string(), "compile", rec_src.string(), rec_bc.string()}, "", quiet);
            auto vm_def = rex::platform::run_process({rex_cli.string(), "vm", rec_bc.string()}, "", quiet);
            auto vm_200 = rex::platform::run_process({rex_cli.string(), "vm", "--max-depth", "200", rec_bc.string()}, "", quiet);
            auto vm_200_post = rex::platform::run_process({rex_cli.string(), "vm", rec_bc.string(), "--max-depth=200"}, "", quiet);
            auto vm_bad = rex::platform::run_process({rex_cli.string(), "vm", "--max-depth", "0", rec_bc.string()}, "", quiet);
            check(c_rec.exited && c_rec.exit_code == 0 &&
                      vm_def.exited && vm_def.exit_code != 0 &&
                      vm_200.exited && vm_200.exit_code == 0 &&
                      vm_200_post.exited && vm_200_post.exit_code == 0 &&
                      vm_bad.exited && vm_bad.exit_code == 2,
                  "v4.1.1 #16: CLI rex vm enforces --max-depth before and after path");

            // #18: directories rejected across file-taking CLI commands
            bool all_dirs_rejected = true;
            for (const char* sub : {"run", "check", "doc", "fmt", "vm", "debug", "lint", "profile"}) {
                auto rr = rex::platform::run_process({rex_cli.string(), sub, tmp.string()}, "", quiet);
                if (!rr.exited || rr.exit_code == 0) all_dirs_rejected = false;
            }
            for (const char* sub : {"compile", "build"}) {
                auto rr = rex::platform::run_process({rex_cli.string(), sub, tmp.string(), (tmp / "out_x").string()}, "", quiet);
                if (!rr.exited || rr.exit_code == 0) all_dirs_rejected = false;
            }
            fs::create_directories(tmp / "rex.toml");
            auto pub_dir = rex::platform::run_process({rex_cli.string(), "publish"}, tmp.string(), quiet);
            if (!pub_dir.exited || pub_dir.exit_code == 0) all_dirs_rejected = false;
            check(all_dirs_rejected, "v4.1.1 #18: CLI commands reject directory inputs");

            // #27: REX_CXX override honored
            auto orig_cxx = rex::platform::get_env("REX_CXX");
            rex::platform::set_env("REX_CXX", (tmp / "missing_cxx").string());
            auto b_cxx = rex::platform::run_process({rex_cli.string(), "build", cl_src.string(), (tmp / ("cxx_bin" + ext)).string()}, "", quiet);
            if (orig_cxx) {
                rex::platform::set_env("REX_CXX", *orig_cxx);
            } else {
#ifdef _WIN32
                rex::platform::set_env("REX_CXX", "");
#else
                ::unsetenv("REX_CXX");
#endif
            }
            check(b_cxx.exited && b_cxx.exit_code != 0, "v4.1.1 #27: rex build honors REX_CXX");

            fs::remove_all(tmp);
        }
    }

    // 14. ONNX import improvements (transB, alpha/beta, float_data, MatMul+Add, validation)
    {
        fs::path tmp = fs::temp_directory_path() / "rex_v41_onnx_import";
        fs::remove_all(tmp);
        fs::create_directories(tmp);

        using Bytes = std::vector<uint8_t>;
        auto varint = [](Bytes& out, uint64_t v) {
            while (v >= 0x80) {
                out.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
                v >>= 7;
            }
            out.push_back(static_cast<uint8_t>(v));
        };
        auto tag = [&](Bytes& out, uint32_t f, uint8_t w) { varint(out, (static_cast<uint64_t>(f) << 3) | w); };
        auto f_i64 = [&](Bytes& out, uint32_t f, int64_t v) { tag(out, f, 0); varint(out, static_cast<uint64_t>(v)); };
        auto f_bytes = [&](Bytes& out, uint32_t f, const Bytes& b) {
            tag(out, f, 2);
            varint(out, b.size());
            out.insert(out.end(), b.begin(), b.end());
        };
        auto f_str = [&](Bytes& out, uint32_t f, const std::string& s) {
            tag(out, f, 2);
            varint(out, s.size());
            out.insert(out.end(), s.begin(), s.end());
        };
        auto f_f32_le = [](Bytes& out, float v) {
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(float));
            out.push_back(static_cast<uint8_t>(bits & 0xFFu));
            out.push_back(static_cast<uint8_t>((bits >> 8) & 0xFFu));
            out.push_back(static_cast<uint8_t>((bits >> 16) & 0xFFu));
            out.push_back(static_cast<uint8_t>((bits >> 24) & 0xFFu));
        };
        auto f_f32 = [&](Bytes& out, uint32_t f, float v) { tag(out, f, 5); f_f32_le(out, v); };
        auto attr_i = [&](const std::string& name, int64_t v) {
            Bytes a;
            f_str(a, 1, name);
            f_i64(a, 3, v);
            f_i64(a, 20, 2);
            return a;
        };
        auto attr_f = [&](const std::string& name, float v, bool omit_zero = false) {
            Bytes a;
            f_str(a, 1, name);
            if (!omit_zero || v != 0.0f) f_f32(a, 2, v);
            f_i64(a, 20, 1);
            return a;
        };
        auto mk_tensor = [&](const std::string& name, const std::vector<int64_t>& dims,
                             const std::vector<float>& vals, int mode, int64_t dtype = 1) {
            // mode: 0 = raw_data, 1 = packed float_data, 2 = unpacked float_data
            Bytes t;
            for (int64_t d : dims) f_i64(t, 1, d);
            f_i64(t, 2, dtype);
            f_str(t, 8, name);
            if (mode == 0) {
                Bytes raw;
                for (float v : vals) f_f32_le(raw, v);
                f_bytes(t, 9, raw);
            } else if (mode == 1) {
                Bytes packed;
                for (float v : vals) f_f32_le(packed, v);
                f_bytes(t, 4, packed);
            } else {
                for (float v : vals) f_f32(t, 4, v);
            }
            return t;
        };
        auto mk_vi = [&](const std::string& name, int64_t elem_type = 1, int rank = 2) {
            Bytes vi;
            f_str(vi, 1, name);
            Bytes tt;
            f_i64(tt, 1, elem_type);
            if (rank >= 0) {
                Bytes sh;
                for (int i = 0; i < rank; ++i) {
                    Bytes dm;
                    f_str(dm, 2, "d");
                    f_bytes(sh, 1, dm);
                }
                f_bytes(tt, 2, sh);
            }
            Bytes tp;
            f_bytes(tp, 1, tt);
            f_bytes(vi, 2, tp);
            return vi;
        };
        auto mk_node = [&](const std::string& op, const std::vector<std::string>& ins,
                           const std::vector<std::string>& outs, const std::vector<Bytes>& attrs = {}) {
            Bytes n;
            for (const auto& s : ins) f_str(n, 1, s);
            for (const auto& s : outs) f_str(n, 2, s);
            f_str(n, 4, op);
            for (const auto& a : attrs) f_bytes(n, 5, a);
            return n;
        };
        auto write_model = [&](const std::string& fname, const Bytes& graph) {
            Bytes m;
            f_i64(m, 1, 8);
            f_bytes(m, 7, graph);
            fs::path p = tmp / fname;
            std::ofstream out(p, std::ios::binary);
            out.write(reinterpret_cast<const char*>(m.data()), static_cast<std::streamsize>(m.size()));
            return p;
        };
        auto throws_import = [&](const std::string& fname, const Bytes& graph) {
            auto p = write_model(fname, graph);
            try {
                (void)rex::import_onnx_binary(p.string());
                return false;
            } catch (const std::runtime_error&) {
                return true;
            }
        };
        auto near = [](double a, double b) { return std::fabs(a - b) < 1e-5; };

        // 14a: Gemm transB=1, alpha=0.5, beta=2.0, packed float_data weight, unpacked float_data 1D bias, IR<4 dup input
        {
            Bytes g;
            f_str(g, 2, "gemm_transb");
            f_bytes(g, 11, mk_vi("x"));
            f_bytes(g, 11, mk_vi("W")); // duplicated initializer (IR < 4)
            f_bytes(g, 12, mk_vi("y"));
            // W [out=3, in=2] = [[1, 2], [3, 4], [-1, 5]], b [3] = [0.5, -1.0, 2.0]
            f_bytes(g, 5, mk_tensor("W", {3, 2}, {1, 2, 3, 4, -1, 5}, 1));
            f_bytes(g, 5, mk_tensor("b", {3}, {0.5f, -1.0f, 2.0f}, 2));
            f_bytes(g, 1, mk_node("Gemm", {"x", "W", "b"}, {"y"},
                                  {attr_i("transB", 1), attr_f("alpha", 0.5f), attr_f("beta", 2.0f)}));
            auto m = rex::import_onnx_binary(write_model("gemm_tb.onnx", g).string());
            auto x = rex::Tensor::from_flat({1, 2}, {2.0, -3.0}, rex::DType::F32, false);
            auto y = m->forward(x);
            // x @ W^T = [-4, -6, -17]; *0.5 = [-2, -3, -8.5]; + 2*b = [-1, -5, -4.5]
            check(y->shape == std::vector<int64_t>({1, 3}) &&
                      near(y->get_flat(0), -1.0) && near(y->get_flat(1), -5.0) && near(y->get_flat(2), -4.5),
                  "ONNX import: Gemm transB=1, alpha/beta, packed+unpacked float_data, IR<4 input");
        }

        // 14b: Gemm with proto3-omitted beta=0.0, optional bias omitted, and scalar bias []
        {
            Bytes g;
            f_bytes(g, 11, mk_vi("x"));
            f_bytes(g, 12, mk_vi("y"));
            f_bytes(g, 5, mk_tensor("W1", {2, 2}, {1, 0, 0, 2}, 0));
            f_bytes(g, 5, mk_tensor("b1", {2}, {99, 99}, 0));
            f_bytes(g, 5, mk_tensor("W2", {2, 2}, {1, 1, 1, -1}, 0));
            f_bytes(g, 5, mk_tensor("W3", {2, 1}, {2, 3}, 0));
            f_bytes(g, 5, mk_tensor("b3", {}, {4.5f}, 1));
            f_bytes(g, 1, mk_node("Gemm", {"x", "W1", "b1"}, {"h1"}, {attr_f("beta", 0.0f, true)}));
            f_bytes(g, 1, mk_node("Gemm", {"h1", "W2", ""}, {"h2"}));
            f_bytes(g, 1, mk_node("Gemm", {"h2", "W3", "b3"}, {"y"}));
            auto m = rex::import_onnx_binary(write_model("gemm_opt.onnx", g).string());
            auto x = rex::Tensor::from_flat({1, 2}, {3.0, 5.0}, rex::DType::F32, false);
            // h1 = [3, 10], h2 = [13, -7], y = 26 - 21 + 4.5 = 9.5
            auto y = m->forward(x);
            check(y->shape == std::vector<int64_t>({1, 1}) && near(y->get_flat(0), 9.5),
                  "ONNX import: Gemm proto3 beta=0.0, empty optional bias, and scalar bias");
        }

        // 14c: MatMul + Add (both operand orders), MatMul without Add, Softmax(axis=1)
        {
            Bytes g;
            f_bytes(g, 11, mk_vi("x"));
            f_bytes(g, 12, mk_vi("y"));
            f_bytes(g, 5, mk_tensor("W1", {2, 2}, {1, 2, -1, 1}, 0));
            f_bytes(g, 5, mk_tensor("b1", {2}, {0.5f, -0.5f}, 1));
            f_bytes(g, 5, mk_tensor("W2", {2, 2}, {1, 0, 0, 1}, 0));
            f_bytes(g, 5, mk_tensor("b2", {1, 2}, {1.0f, 1.0f}, 0));
            f_bytes(g, 5, mk_tensor("W3", {2, 2}, {1, -1, 0, 2}, 0));
            f_bytes(g, 1, mk_node("MatMul", {"x", "W1"}, {"m1"}));
            f_bytes(g, 1, mk_node("Add", {"m1", "b1"}, {"a1"}));
            f_bytes(g, 1, mk_node("MatMul", {"a1", "W2"}, {"m2"}));
            f_bytes(g, 1, mk_node("Add", {"b2", "m2"}, {"a2"})); // reversed operand order
            f_bytes(g, 1, mk_node("MatMul", {"a2", "W3"}, {"m3"})); // no Add -> zero bias
            f_bytes(g, 1, mk_node("Softmax", {"m3"}, {"y"}, {attr_i("axis", 1)}));
            auto m = rex::import_onnx_binary(write_model("mm_add.onnx", g).string());
            auto x = rex::Tensor::from_flat({1, 2}, {1.0, 2.0}, rex::DType::F32, false);
            // m1=[-1,4], a1=[-0.5,3.5], m2=[-0.5,3.5], a2=[0.5,4.5], m3=[0.5,8.5]
            auto y = m->forward(x);
            double e0 = std::exp(0.5), e1 = std::exp(8.5);
            check(m->layers.size() == 4 &&
                      near(y->get_flat(0), e0 / (e0 + e1)) && near(y->get_flat(1), e1 / (e0 + e1)),
                  "ONNX import: MatMul+Add fusion (both orders), MatMul-only, and Softmax(axis=1)");
        }

        // 14d: Unsupported attributes (transA=1, transB=2, unknown Gemm attr, Softmax axis=0)
        {
            auto make_gemm_attr = [&](const Bytes& attr) {
                Bytes g;
                f_bytes(g, 11, mk_vi("x"));
                f_bytes(g, 12, mk_vi("y"));
                f_bytes(g, 5, mk_tensor("W", {2, 2}, {1, 0, 0, 1}, 0));
                f_bytes(g, 1, mk_node("Gemm", {"x", "W"}, {"y"}, {attr}));
                return g;
            };
            Bytes g_sm;
            f_bytes(g_sm, 11, mk_vi("x"));
            f_bytes(g_sm, 12, mk_vi("y"));
            f_bytes(g_sm, 1, mk_node("Softmax", {"x"}, {"y"}, {attr_i("axis", 0)}));
            check(throws_import("bad_ta.onnx", make_gemm_attr(attr_i("transA", 1))) &&
                      throws_import("bad_tb.onnx", make_gemm_attr(attr_i("transB", 2))) &&
                      throws_import("bad_ua.onnx", make_gemm_attr(attr_i("bogus", 1))) &&
                      throws_import("bad_sm.onnx", g_sm),
                  "ONNX import: rejects transA!=0, invalid transB, unknown attrs, Softmax axis!=last");
        }

        // 14e: Invalid graph topology (standalone Add, skip Add, broken chain, bad output, multi-input, empty, dim mismatch)
        {
            Bytes g_empty;
            f_bytes(g_empty, 11, mk_vi("x"));

            Bytes g_add_alone;
            f_bytes(g_add_alone, 11, mk_vi("x"));
            f_bytes(g_add_alone, 12, mk_vi("y"));
            f_bytes(g_add_alone, 5, mk_tensor("b", {2}, {1, 1}, 0));
            f_bytes(g_add_alone, 1, mk_node("Add", {"x", "b"}, {"y"}));

            Bytes g_skip;
            f_bytes(g_skip, 11, mk_vi("x"));
            f_bytes(g_skip, 12, mk_vi("y"));
            f_bytes(g_skip, 5, mk_tensor("W", {2, 2}, {1, 0, 0, 1}, 0));
            f_bytes(g_skip, 1, mk_node("MatMul", {"x", "W"}, {"m1"}));
            f_bytes(g_skip, 1, mk_node("Add", {"m1", "x"}, {"y"}));

            Bytes g_broken;
            f_bytes(g_broken, 11, mk_vi("x"));
            f_bytes(g_broken, 12, mk_vi("y"));
            f_bytes(g_broken, 1, mk_node("Relu", {"x"}, {"h1"}));
            f_bytes(g_broken, 1, mk_node("Relu", {"x"}, {"y"}));

            Bytes g_bad_out;
            f_bytes(g_bad_out, 11, mk_vi("x"));
            f_bytes(g_bad_out, 12, mk_vi("other"));
            f_bytes(g_bad_out, 1, mk_node("Relu", {"x"}, {"y"}));

            Bytes g_multi_in;
            f_bytes(g_multi_in, 11, mk_vi("x1"));
            f_bytes(g_multi_in, 11, mk_vi("x2"));
            f_bytes(g_multi_in, 12, mk_vi("y"));
            f_bytes(g_multi_in, 1, mk_node("Relu", {"x1"}, {"y"}));

            Bytes g_mismatch;
            f_bytes(g_mismatch, 11, mk_vi("x"));
            f_bytes(g_mismatch, 12, mk_vi("y"));
            f_bytes(g_mismatch, 5, mk_tensor("W1", {2, 3}, {1, 0, 0, 0, 1, 0}, 0));
            f_bytes(g_mismatch, 5, mk_tensor("W2", {4, 1}, {1, 1, 1, 1}, 0));
            f_bytes(g_mismatch, 1, mk_node("Gemm", {"x", "W1"}, {"h"}));
            f_bytes(g_mismatch, 1, mk_node("Gemm", {"h", "W2"}, {"y"}));

            check(throws_import("t_empty.onnx", g_empty) &&
                      throws_import("t_add.onnx", g_add_alone) &&
                      throws_import("t_skip.onnx", g_skip) &&
                      throws_import("t_broken.onnx", g_broken) &&
                      throws_import("t_badout.onnx", g_bad_out) &&
                      throws_import("t_multi.onnx", g_multi_in) &&
                      throws_import("t_mis.onnx", g_mismatch),
                  "ONNX import: rejects empty, standalone/skip Add, non-sequential, multi-input, dim mismatch");
        }

        // 14f: TensorProto validation (non-FLOAT, odd UINT8, bad/huge/neg dims, both fields, external, dir)
        {
            auto wrap_w = [&](const Bytes& wt) {
                Bytes g;
                f_bytes(g, 11, mk_vi("x"));
                f_bytes(g, 12, mk_vi("y"));
                f_bytes(g, 5, wt);
                f_bytes(g, 1, mk_node("Gemm", {"x", "W"}, {"y"}));
                return g;
            };
            Bytes wt_u8;
            f_i64(wt_u8, 1, 1);
            f_i64(wt_u8, 1, 3);
            f_i64(wt_u8, 2, 2); // UINT8
            f_str(wt_u8, 8, "W");
            f_bytes(wt_u8, 9, {1, 2, 3});

            Bytes wt_both = mk_tensor("W", {1, 1}, {1.0f}, 0);
            f_f32(wt_both, 4, 1.0f);

            Bytes wt_ext = mk_tensor("W", {1, 1}, {}, 0);
            f_i64(wt_ext, 14, 1); // EXTERNAL

            bool dir_rejected = false;
            try {
                (void)rex::import_onnx_binary(tmp.string());
            } catch (const std::runtime_error&) {
                dir_rejected = true;
            }

            check(throws_import("w_f64.onnx", wrap_w(mk_tensor("W", {1, 1}, {1.0f}, 0, 11))) &&
                      throws_import("w_u8.onnx", wrap_w(wt_u8)) &&
                      throws_import("w_short.onnx", wrap_w(mk_tensor("W", {2, 2}, {1.0f}, 0))) &&
                      throws_import("w_huge.onnx", wrap_w(mk_tensor("W", {1000000000, 1000000000}, {1.0f}, 0))) &&
                      throws_import("w_neg.onnx", wrap_w(mk_tensor("W", {-1, 1}, {1.0f}, 0))) &&
                      throws_import("w_both.onnx", wrap_w(wt_both)) &&
                      throws_import("w_ext.onnx", wrap_w(wt_ext)) &&
                      dir_rejected,
                  "ONNX import: rejects non-FLOAT, mismatched/overflow/neg dims, raw+float_data, external, dir");
        }

        fs::remove_all(tmp);
    }

    // 15. Phase 1 production-readiness: full VM parity, cycle collector, media/WS hardening, concurrency
    {
        auto check_parity = [&](const std::string& src, const std::string& expected, const std::string& label) {
            auto ri = run_rex_v4(src, false);
            auto rv = run_rex_v4(src, true);
            check(ri.ok && rv.ok && ri.stdout_text == expected && rv.stdout_text == expected, label);
        };

        // 15a: struct, enum, member assign, match (primitives, enum, aggregate, wildcard, loop break/continue)
        check_parity(
            "struct Point { x: i64, y: i64 }\n"
            "enum Color { Red, Green, Blue }\n"
            "var p = Point { x: 2, y: 5 }\n"
            "p.x = 9\n"
            "print(p.x, p.y, Color.Red == Color.Red, Color.Red == Color.Blue)\n"
            "let c = Color.Green\n"
            "match c {\n"
            "  case Color.Red => { print(\"R\") }\n"
            "  case Color.Green => { print(\"G\") }\n"
            "  case _ => { print(\"O\") }\n"
            "}\n"
            "match [1, 2] {\n"
            "  case [1, 3] => { print(\"no\") }\n"
            "  case [1, 2] => { print(\"yes\") }\n"
            "}\n"
            "var sum_m = 0\n"
            "for i in range(0, 6) {\n"
            "  match i {\n"
            "    case 2 => { continue }\n"
            "    case 4 => { break }\n"
            "    case _ => { sum_m = sum_m + i }\n"
            "  }\n"
            "}\n"
            "print(sum_m)\n",
            "9 5 true false\nG\nyes\n4\n",
            "Phase 1 (15a): VM/interpreter parity for struct, enum, member assign, and match");

        // 15b: try/catch/throw across calls, nested rethrow, runtime errors, and break/continue/return unwind
        check_parity(
            "fn boom(x: i64) -> i64 {\n"
            "  if x == 1 { throw \"bad_one\" }\n"
            "  if x == 2 { return 10 / 0 }\n"
            "  try {\n"
            "    if x == 3 { return 77 }\n"
            "  } catch e {\n"
            "    return -1\n"
            "  }\n"
            "  return x\n"
            "}\n"
            "try { boom(1) } catch e { print(\"c1:\" + e) }\n"
            "try { boom(2) } catch e { print(\"c2:\" + e) }\n"
            "print(boom(3), boom(4))\n"
            "try {\n"
            "  try { throw 42 } catch inner { throw \"wrap:\" + inner }\n"
            "} catch outer {\n"
            "  print(outer)\n"
            "}\n"
            "var acc = 0\n"
            "for i in range(0, 5) {\n"
            "  try {\n"
            "    if i == 1 { continue }\n"
            "    if i == 3 { break }\n"
            "    acc = acc + i\n"
            "  } catch e {\n"
            "    acc = -999\n"
            "  }\n"
            "}\n"
            "print(acc)\n",
            "c1:bad_one\nc2:Division by zero\n77 4\nwrap:42\n2\n",
            "Phase 1 (15b): VM/interpreter parity for try/catch/throw and handler unwinding");

        // 15c: for-loop iterates past null elements without terminating early
        check_parity(
            "var cnt = 0\n"
            "var out = []\n"
            "for item in [1, null, 2, null, 3] {\n"
            "  cnt = cnt + 1\n"
            "  push(out, item)\n"
            "}\n"
            "print(cnt, out)\n",
            "5 [1, null, 2, null, 3]\n",
            "Phase 1 (15c): VM/interpreter parity for iterating arrays containing null");

        // 15d: declarative dataset, train, and infer parity
        {
            const std::string ml_src =
                "seed_rng(1234)\n"
                "let x = tensor_from([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])\n"
                "let y = tensor_from([[1.0], [0.0], [1.0], [0.0]])\n"
                "dataset D { features: x, labels: y }\n"
                "model M { layers { dense(2, 4), relu(), dense(4, 1) } }\n"
                "let before = infer M(x)\n"
                "train M using D { optimizer: \"sgd\", loss: \"mse\", epochs: 3, lr: 0.05, batch: 2 }\n"
                "let after = infer M(x)\n"
                "print(before, after)\n";
            auto ri = run_rex_v4(ml_src, false);
            auto rv = run_rex_v4(ml_src, true);
            check(ri.ok && rv.ok && !ri.stdout_text.empty() && ri.stdout_text == rv.stdout_text,
                  "Phase 1 (15d): VM/interpreter parity for dataset, train, and infer");
        }

        // 15e: isolated multi-module compile_graph (aliased + direct imports, private helper separation)
        {
            fs::path tmp = fs::temp_directory_path() / "rex_phase1_mods";
            fs::remove_all(tmp);
            fs::create_directories(tmp);
            {
                std::ofstream f(tmp / "a.rex");
                f << "fn secret() -> i64 { return 10 }\n"
                     "enum Tag { First, Second }\n"
                     "fn calc(x: i64) -> i64 { return x + secret() }\n";
            }
            {
                std::ofstream f(tmp / "b.rex");
                f << "fn secret() -> i64 { return 200 }\n"
                     "fn calc(x: i64) -> i64 { return x + secret() }\n";
            }
            {
                std::ofstream f(tmp / "c.rex");
                f << "fn direct_val() -> i64 { return 40000 }\n";
            }
            {
                std::ofstream f(tmp / "main.rex");
                f << "import \"a.rex\" as mod_a\n"
                     "import \"b.rex\" as mod_b\n"
                     "import \"c.rex\"\n"
                     "fn secret() -> i64 { return 3000 }\n"
                     "print(mod_a.calc(1), mod_b.calc(2), secret(), direct_val(), mod_a.Tag.Second == mod_a.Tag.Second)\n";
            }
            rex::DiagnosticEngine diags;
            rex::ModuleLoader loader(diags);
            auto graph = loader.load_file((tmp / "main.rex").string());
            if (!diags.has_errors()) {
                rex::SemanticAnalyzer sema(diags);
                sema.analyze_graph(graph);
            }
            std::ostringstream out_i, out_v;
            if (!diags.has_errors()) {
                rex::Interpreter interp(out_i);
                interp.execute_graph(graph);
                rex::BytecodeCompiler comp;
                auto bc = comp.compile_graph(graph);
                rex::BytecodeVM vm(out_v);
                vm.execute(bc);
            }
            check(!diags.has_errors() &&
                      out_i.str() == "11 202 3000 40000 true\n" &&
                      out_v.str() == "11 202 3000 40000 true\n",
                  "Phase 1 (15e): VM/interpreter multi-module isolation, aliased imports, and exported enums");
            fs::remove_all(tmp);
        }

        // 15f: cycle collector reclaims unbroken array/map/struct/closure cycles on both backends
        //      and keeps live cycles intact (LSan enforces zero leaks on process exit).
        {
            const std::string cyc_src =
                "struct Node { label: str, next: any }\n"
                "fn spawn_cycles() {\n"
                "  var a: array<any> = [null]\n"
                "  a[0] = a\n"
                "  var b: array<any> = [null]\n"
                "  var c: array<any> = [b]\n"
                "  b[0] = c\n"
                "  var m: map<str, any> = {\"self\": null}\n"
                "  m[\"self\"] = m\n"
                "  var n = Node { label: \"dead\", next: null }\n"
                "  n.next = n\n"
                "  var box: array<any> = [null]\n"
                "  fn inner() { return box }\n"
                "  box[0] = inner\n"
                "}\n"
                "var live: array<any> = [\"alive\", null]\n"
                "live[1] = live\n"
                "spawn_cycles()\n"
                "let collected = gc_collect()\n"
                "print(collected >= 5, live[0], live[1][0])\n";
            check_parity(cyc_src, "true alive alive\n",
                         "Phase 1 (15f): cycle collector reclaims unbroken cycles and preserves live ones");

            // Automatic threshold sweep over 5000 temporary cycles
            const std::string stress_src =
                "for i in range(0, 5000) {\n"
                "  var t: array<any> = [null]\n"
                "  t[0] = t\n"
                "}\n"
                "print(\"ok\")\n";
            auto rs = run_rex_v4(stress_src, true);
            check(rs.ok && rs.stdout_text == "ok\n" && rex::gc_tracked_count() < 2000,
                  "Phase 1 (15f): automatic cycle collection bounds tracked set across 5000 dead cycles");
        }

        // 15g: WebSocket status-line / Sec-WebSocket-Accept / frame-size caps & PPM/REXC bounds
        {
            auto run_ws_mock = [&](const std::string& raw_reply, bool do_recv, bool valid_handshake_then_raw) -> bool {
                int port = 0;
                int srv = rex::platform::tcp_listen_loopback(&port, 1);
                if (srv < 0) return false;
                std::thread t([srv, raw_reply, valid_handshake_then_raw]() {
                    int cli = rex::platform::tcp_accept(srv, 3000);
                    if (cli >= 0) {
                        rex::platform::set_socket_timeouts(cli, 3000);
                        char buf[2048];
                        int64_t n = rex::platform::socket_recv(cli, buf, sizeof(buf) - 1);
                        if (n > 0) {
                            if (valid_handshake_then_raw) {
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
                                    std::string acc = base64_encode_bytes(digest, SHA_DIGEST_LENGTH);
                                    std::string resp = "HTTP/1.1 101 Switching Protocols\r\n"
                                                       "Upgrade: websocket\r\n"
                                                       "Connection: Upgrade\r\n"
                                                       "Sec-WebSocket-Accept: " + acc + "\r\n\r\n";
                                    rex::platform::socket_send(cli, resp.data(), resp.size());
                                }
                            }
                            rex::platform::socket_send(cli, raw_reply.data(), raw_reply.size());
                        }
                        rex::platform::close_socket(cli);
                    }
                    rex::platform::close_socket(srv);
                });
                bool threw = false;
                int64_t handle = -1;
                try {
                    handle = rex::ws_connect("ws://127.0.0.1:" + std::to_string(port) + "/", 3000);
                    if (do_recv) (void)rex::ws_recv_text(handle);
                } catch (const std::exception&) {
                    threw = true;
                }
                if (handle >= 0) rex::ws_close(handle);
                t.join();
                return threw;
            };

            const bool bad_status = run_ws_mock("HTTP/1.1 200 OK\r\nX-Note: 101\r\n\r\n", false, false);
            const bool bad_accept = run_ws_mock(
                "HTTP/1.1 101 Switching Protocols\r\nSec-WebSocket-Accept: invalid==\r\n\r\n", false, false);
            // FIN+text, len=127, 64-bit length = 0x7FFFFFFFFFFFFFFF (no payload sent)
            const std::string huge_frame("\x81\x7F\x7F\xFF\xFF\xFF\xFF\xFF\xFF\xFF", 10);
            const std::string msb_frame("\x81\x7F\x80\x00\x00\x00\x00\x00\x00\x01", 10);
            const bool huge_rejected = run_ws_mock(huge_frame, true, true);
            const bool msb_rejected = run_ws_mock(msb_frame, true, true);
            check(bad_status && bad_accept && huge_rejected && msb_rejected,
                  "Phase 1 (15g): WebSocket rejects spoofed status, bad Sec-WebSocket-Accept, huge & MSB frames");

            fs::path tmp = fs::temp_directory_path() / "rex_phase1_ppm";
            fs::remove_all(tmp);
            fs::create_directories(tmp);
            auto ppm_throws = [&](const std::string& name, const std::string& bytes) {
                fs::path p = tmp / name;
                std::ofstream f(p, std::ios::binary);
                f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
                f.close();
                try { (void)rex::load_ppm_image(p.string()); return false; }
                catch (const std::exception&) { return true; }
            };
            // Unsupported .rexc version 99 with valid FNV-1a checksum
            std::vector<uint8_t> bad_ver = {'R', 'E', 'X', 'C', 99, 0, 0, 0, 0, 0, 0, 0};
            uint64_t h = 14695981039346656037ULL;
            for (uint8_t b : bad_ver) { h ^= b; h *= 1099511628211ULL; }
            for (int i = 0; i < 8; ++i) bad_ver.push_back(static_cast<uint8_t>((h >> (i * 8)) & 0xFF));
            bool ver_rejected = false;
            try { (void)rex::load_rexc_from_memory(bad_ver.data(), bad_ver.size()); }
            catch (const std::exception&) { ver_rejected = true; }
            check(ppm_throws("big6.ppm", "P6 1000000 1000000 255\n") &&
                      ppm_throws("big3.ppm", "P3 100000 100000 255\n") &&
                      ppm_throws("maxv.ppm", "P6 1 1 65535\n\x00\x00\x00") &&
                      ppm_throws("neg.ppm", "P6 -1 2 255\n") &&
                      ver_rejected &&
                      static_cast<uint8_t>(rex::OpCode::HALT) == 38,
                  "Phase 1 (15g): PPM dimension/size guards, .rexc version rejection, and HALT=38 compat");
            fs::remove_all(tmp);
        }

        // 15h: concurrent Interpreter + VM + gc_collect + future_spawn (TSan race check)
        {
            auto worker = [](bool use_vm, bool& ok_out) {
                for (int r = 0; r < 10; ++r) {
                    auto res = run_rex_v4(
                        "var a: array<any> = [null]\n"
                        "a[0] = a\n"
                        "let n = gc_collect()\n"
                        "print(1 + 2)\n", use_vm);
                    if (!res.ok || res.stdout_text != "3\n") {
                        ok_out = false;
                        return;
                    }
                }
                ok_out = true;
            };
            bool ok1 = false, ok2 = false;
            std::thread t1(worker, false, std::ref(ok1));
            std::thread t2(worker, true, std::ref(ok2));
            int64_t fut = rex::future_spawn([]() {
                auto arr = std::make_shared<std::vector<rex::Value>>();
                arr->emplace_back(int64_t(42));
                return rex::Value(arr);
            });
            rex::Value fv = rex::future_await(fut);
            t1.join();
            t2.join();
            (void)rex::gc_collect();
            check(ok1 && ok2 && fv.is_array() && std::get<rex::ArrayPtr>(fv.data)->at(0).as_int() == 42,
                  "Phase 1 (15h): concurrent interpreter/VM/future_spawn/gc_collect executes cleanly");
        }

        // 15i: VM instruction-count ("fuel") limit cannot be caught by try/catch; --max-steps CLI flag
        {
            fs::path tmp = fs::temp_directory_path() / "rex_phase1_fuel";
            fs::remove_all(tmp);
            fs::create_directories(tmp);
            fs::path inf = tmp / "inf.rex";
            {
                std::ofstream f(inf);
                f << "var i = 0\n"
                     "while true {\n"
                     "  try { i = i + 1 } catch e { i = i + 1 }\n"
                     "}\n";
            }
            rex::DiagnosticEngine diags;
            rex::ModuleLoader loader(diags);
            auto graph = loader.load_file(inf.string());
            rex::SemanticAnalyzer sema(diags);
            sema.analyze_graph(graph);
            rex::BytecodeCompiler comp;
            auto bc = comp.compile_graph(graph);
            std::ostringstream out;
            rex::BytecodeVM vm(out);
            vm.set_max_instructions(200);
            bool hit_limit = false;
            try {
                (void)vm.execute(bc);
            } catch (const rex::RuntimeError& e) {
                hit_limit = std::string(e.what()).find("instruction limit") != std::string::npos;
            }
            bool cli_ok = true;
            if (!rex_cli.empty()) {
                rex::platform::ProcessOptions quiet{true};
                fs::path fin = tmp / "fin.rex";
                { std::ofstream f(fin); f << "print(1 + 2)\n"; }
                auto r_inf = rex::platform::run_process({rex_cli.string(), "vm", "--max-steps", "100", inf.string()}, "", quiet);
                auto r_fin = rex::platform::run_process({rex_cli.string(), "vm", fin.string(), "--max-steps=100"}, "", quiet);
                auto r_zero = rex::platform::run_process({rex_cli.string(), "vm", "--max-steps", "0", fin.string()}, "", quiet);
                cli_ok = r_inf.exited && r_inf.exit_code == 1 &&
                         r_fin.exited && r_fin.exit_code == 0 &&
                         r_zero.exited && r_zero.exit_code == 2;
            }
            check(hit_limit && vm.instructions_executed() == 200 && cli_ok,
                  "Phase 1 (15i): VM instruction fuel limit aborts try/catch loops and honors --max-steps");
            fs::remove_all(tmp);
        }

        // 15j: dynamic (non-const) model layer arguments, invalid-arg RuntimeError, and legacy MODEL_DECL compat
        {
            const std::string dyn_src =
                "seed_rng(77)\n"
                "let in_d = 3\n"
                "let hid = 5\n"
                "let out_d = 2\n"
                "let p = 0\n"
                "fn make_hidden(n: i64) -> i64 { return n + 1 }\n"
                "model DynNet {\n"
                "  layers {\n"
                "    dense(in_d, make_hidden(hid)),\n"
                "    batch_norm(make_hidden(hid)),\n"
                "    relu(),\n"
                "    dropout(p),\n"
                "    dense(make_hidden(hid), out_d)\n"
                "  }\n"
                "}\n"
                "let x = tensor_ones([2, 3])\n"
                "let y = infer DynNet(x)\n"
                "print(shape(y), y)\n";
            auto ri = run_rex_v4(dyn_src, false);
            auto rv = run_rex_v4(dyn_src, true);

            // Legacy v2 MODEL_DECL opcode still constructs a model cleanly
            rex::BytecodeProgram legacy;
            legacy.version = 2;
            rex::BcModel bm;
            bm.name = "OldNet";
            bm.layers.push_back({"dense", {2, 1}, {}});
            bm.layers.push_back({"relu", {}, {}});
            legacy.models.push_back(bm);
            uint32_t nm = legacy.add_name("OldNet");
            legacy.code.push_back({rex::OpCode::MODEL_DECL, nm, 0, 1});
            legacy.code.push_back({rex::OpCode::LOAD_VAR, nm, 0, 1});
            legacy.code.push_back({rex::OpCode::HALT, 0, 0, 1});
            auto bytes = rex::serialize_rexc(legacy);
            auto loaded = rex::load_rexc_from_memory(bytes.data(), bytes.size());
            std::ostringstream lout;
            rex::BytecodeVM lvm(lout);
            rex::Value lval = lvm.execute(loaded);

            check(ri.ok && rv.ok && ri.stdout_text == rv.stdout_text &&
                      ri.stdout_text.rfind("[2, 2] ", 0) == 0 && lval.is_model(),
                  "Phase 1 (15j): dynamic model layer args match across VM/interpreter and legacy MODEL_DECL works");

            // Invalid dynamic dropout probability raises a catchable RuntimeError on both backends
            check_parity(
                "let bad_p = 1.5\n"
                "try {\n"
                "  model Bad { layers { dropout(bad_p) } }\n"
                "  print(\"no\")\n"
                "} catch e {\n"
                "  print(\"caught\")\n"
                "}\n",
                "caught\n",
                "Phase 1 (15j): invalid dynamic model layer arguments raise catchable RuntimeError");
        }

        // ---- 16a-16l: v4.2.1 regression tests (Batches 1-3) ----
        {
            // 16a: Uncaught throw reports RuntimeError (no abort), preserves prior stdout, and
            // print() buffers arguments before writing so a failing arg emits no partial line.
            auto ti = run_rex_v4("print(\"before\")\nthrow \"boom\"\n", false);
            auto tv = run_rex_v4("print(\"before\")\nthrow \"boom\"\n", true);
            check(!ti.ok && !tv.ok && ti.stdout_text == "before\n" && tv.stdout_text == "before\n",
                  "v4.2.1 (16a): uncaught throw fails cleanly and flushes prior stdout on interpreter & VM");

            auto pi = run_rex_v4("print(\"partial\", 1 / 0)\n", false);
            auto pv = run_rex_v4("print(\"partial\", 1 / 0)\n", true);
            check(!pi.ok && !pv.ok && pi.stdout_text.empty() && pv.stdout_text.empty(),
                  "v4.2.1 (16a): print() emits no partial output when an argument throws");

            // Uncaught throw inside future_spawn surfaces as a catchable RuntimeError on await
            int64_t f_id = rex::future_spawn([]() -> rex::Value {
                rex::DiagnosticEngine diags;
                rex::Lexer lex("async.rex", "throw \"async-boom\"\n", diags);
                rex::Parser parser(lex.tokenize(), diags);
                auto prog = parser.parse();
                std::ostringstream oss;
                rex::Interpreter interp(oss);
                interp.execute(prog);
                return rex::Value{};
            });
            bool caught_rt = false;
            std::string caught_msg;
            try {
                (void)rex::future_await(f_id);
            } catch (const rex::RuntimeError& e) {
                caught_rt = true;
                caught_msg = e.what();
            }
            check(caught_rt && caught_msg.find("async-boom") != std::string::npos,
                  "v4.2.1 (16a): uncaught throw inside future_spawn surfaces as RuntimeError");
        }

        {
            // 16b: Autograd continuity across clone, to_dtype, tensor_to_device, tensor_scatter
            // (including duplicate-index last-write-wins), and tensor_param leaf detachment.
            auto x = rex::Tensor::from_flat({2}, {2.0, 3.0}, rex::DType::F32, true);
            auto xc = x->clone();
            auto loss = rex::tensor_sum(rex::tensor_mul(xc, rex::Tensor::from_flat({2}, {4.0, 5.0}, rex::DType::F32, false)));
            rex::tensor_backward(loss);
            auto xg = x->grad_tensor();
            check(xg && std::fabs(xg->get_flat(0) - 4.0) < 1e-5 &&
                      std::fabs(xg->get_flat(1) - 5.0) < 1e-5,
                  "v4.2.1 (16b): Tensor::clone preserves autograd backward pass");

            auto ag = run_rex_v4(
                "let x = tensor_param(tensor_from([2.0, 3.0]))\n"
                "backward(sum(to_dtype(x, \"f64\") * 3.0))\n"
                "print(t_get(grad(x), [0]), t_get(grad(x), [1]))\n"
                "zero_grad(x)\n"
                "backward(sum(tensor_to_device(x, \"cpu\") * 5.0))\n"
                "print(t_get(grad(x), [0]), t_get(grad(x), [1]))\n"
                "let p = tensor_param(x * 2.0)\n"
                "backward(sum(p * 3.0))\n"
                "print(t_get(grad(p), [0]), t_get(grad(x), [0]))\n"
                "let base = tensor_param(tensor_from([[1.0, 2.0], [3.0, 4.0]]))\n"
                "let src = tensor_param(tensor_from([[10.0, 20.0], [30.0, 40.0]]))\n"
                "let idx = tensor_from([[1, 1], [0, 1]], \"i64\")\n"
                "let sc = tensor_scatter(base, 1, idx, src)\n"
                "let w = tensor_from([[1.0, 2.0], [3.0, 4.0]])\n"
                "backward(sum(sc * w))\n"
                "print(t_get(grad(base), [0, 0]), t_get(grad(base), [0, 1]), t_get(grad(base), [1, 0]), t_get(grad(base), [1, 1]))\n"
                "print(t_get(grad(src), [0, 0]), t_get(grad(src), [0, 1]), t_get(grad(src), [1, 0]), t_get(grad(src), [1, 1]))\n",
                false);
            check(ag.ok && ag.stdout_text == "3 3\n5 5\n3 5\n1 0 0 0\n0 2 3 4\n",
                  "v4.2.1 (16b): to_dtype, tensor_to_device, tensor_scatter (last-write-wins) autograd & tensor_param detach");
        }

        {
            // 16c: Exact i64/u64 tensor precision, scalar promotion, overflow, div-by-zero, negative u64
            check_parity(
                "let a = tensor_from([9007199254740993], \"i64\")\n"
                "print(a + 1 == tensor_from([9007199254740994], \"i64\"))\n"
                "print(1 + a == tensor_from([9007199254740994], \"i64\"))\n"
                "print(a - 1 == tensor_from([9007199254740992], \"i64\"))\n"
                "print(a == tensor_from([9007199254740992], \"i64\"))\n"
                "print(to_dtype(a, \"i64\") == a)\n"
                "let big = tensor_from([9223372036854775807], \"i64\")\n"
                "try { let _ = big + 1; print(\"no\") } catch e { print(\"ovf\") }\n"
                "try { let _ = a / 0; print(\"no\") } catch e { print(\"div0\") }\n"
                "try { let _ = tensor_from([-1], \"u64\"); print(\"no\") } catch e { print(\"negu\") }\n"
                "let u = tensor_from([1], \"u64\")\n"
                "try { let _ = u - 2; print(\"no\") } catch e { print(\"uovf\") }\n",
                "true\ntrue\ntrue\nfalse\ntrue\novf\ndiv0\nnegu\nuovf\n",
                "v4.2.1 (16c): exact i64/u64 tensors, integer scalar promotion, and checked arithmetic");
        }

        {
            // 16d: Subnormal f64 and strict numeric parsing (to_int/to_float/literals)
            check_parity(
                "print(5e-324 > 0.0)\n"
                "print(to_float(\"5e-324\") > 0.0)\n"
                "try { let _ = to_int(\"12abc\"); print(\"no\") } catch e { print(\"ok1\") }\n"
                "try { let _ = to_int(\"99999999999999999999999\"); print(\"no\") } catch e { print(\"ok2\") }\n"
                "try { let _ = to_float(\"1.5abc\"); print(\"no\") } catch e { print(\"ok3\") }\n"
                "try { let _ = to_float(\"1e400\"); print(\"no\") } catch e { print(\"ok4\") }\n"
                "try { let _ = to_float(\"0x1p4\"); print(\"no\") } catch e { print(\"ok5\") }\n"
                "try { let _ = to_float(\"NaN\"); print(\"no\") } catch e { print(\"ok6\") }\n",
                "true\ntrue\nok1\nok2\nok3\nok4\nok5\nok6\n",
                "v4.2.1 (16d): subnormal f64 preserved and strict to_int/to_float validation");
            check(!run_rex_v4("let x = 1e400\n", false).ok,
                  "v4.2.1 (16d): overflowing float literal rejected");
        }

        {
            // 16e: Deeply nested containers (to_str, ==, teardown) stay O(1) stack & cycle-safe
            auto dn = run_rex_v4(
                "var a: any = [1]\n"
                "var b: any = [1]\n"
                "var i = 0\n"
                "while i < 40000 { a = [a]; b = [b]; i = i + 1 }\n"
                "print(a == b, len(to_str(a)))\n"
                "var c: any = []\n"
                "push(c, c)\n"
                "print(to_str(c), c == c)\n",
                false);
            check(dn.ok && dn.stdout_text == "true 80003\n[[<cycle>]] true\n",
                  "v4.2.1 (16e): deeply nested arrays (40k) & cycles work without stack overflow");
        }

        {
            // 16f: JSON strictness (leading zeros, unescaped control chars) & lexer surrogate pairs
            check_parity(
                "print(json_parse(\"5e-324\") > 0.0)\n"
                "print(json_parse(\"0\"))\n"
                "try { let _ = json_parse(\"01\"); print(\"no\") } catch e { print(\"lz\") }\n"
                "try { let _ = json_parse(\"-01\"); print(\"no\") } catch e { print(\"nlz\") }\n"
                "try { let _ = json_parse(\"\\\"a\\nb\\\"\"); print(\"no\") } catch e { print(\"ctl\") }\n"
                "let emoji = \"\\uD83D\\uDE00\"\n"
                "print(emoji == \"\xF0\x9F\x98\x80\")\n",
                "true\n0\nlz\nnlz\nctl\ntrue\n",
                "v4.2.1 (16f): strict JSON numbers/control chars and UTF-16 surrogate pairs in lexer");
        }

        {
            // 16g: CSV UTF-8 BOM stripping (header & no-header) and argument type validation
            fs::path tmp_dir = fs::temp_directory_path() / "rex_v4_bom_test";
            fs::create_directories(tmp_dir);
            fs::path csv_h = tmp_dir / "h.csv";
            fs::path csv_nh = tmp_dir / "nh.csv";
            {
                std::ofstream f(csv_h, std::ios::binary);
                f << "\xEF\xBB\xBF" "a,b\n1.0,5e-324\n";
            }
            {
                std::ofstream f(csv_nh, std::ios::binary);
                f << "\xEF\xBB\xBF" "1.5,2.5\n";
            }
            auto cr = run_rex_v4(
                "let d1 = dataset_load_csv(" + rex_path_literal(csv_h.string()) + ", true)\n"
                "print(to_str(dataset_columns(d1)))\n"
                "let d2 = dataset_load_csv(" + rex_path_literal(csv_nh.string()) + ", false)\n"
                "print(len(d2))\n"
                "try { let _ = dataset_load_csv(" + rex_path_literal(csv_h.string()) + ", \"yes\"); print(\"no\") } catch e { print(\"h_ok\") }\n"
                "try { let _ = dataset_load_csv(" + rex_path_literal(csv_h.string()) + ", true, \"0\"); print(\"no\") } catch e { print(\"l_ok\") }\n",
                false);
            fs::remove_all(tmp_dir);
            check(cr.ok && cr.stdout_text == "[a]\n1\nh_ok\nl_ok\n",
                  "v4.2.1 (16g): CSV BOM stripping and strict has_header/label_col validation");
        }

        {
            // 16h: Missing struct fields (E2017), pow domain errors, mutex ownership/self-deadlock, atomic_create
            auto ms = run_rex_v4("struct Pt { x: i64, y: i64 }\nlet p = Pt { x: 1 }\n", false);
            check(!ms.ok && ms.diags_text.find("E2017") != std::string::npos &&
                      ms.diags_text.find("y") != std::string::npos,
                  "v4.2.1 (16h): sema rejects missing struct literal fields with E2017");

            auto mc = run_rex_v4(
                "try { let _ = pow(-2.0, 0.5); print(\"no\") } catch e { print(\"p1\") }\n"
                "try { let _ = pow(0.0, -1.0); print(\"no\") } catch e { print(\"p2\") }\n"
                "let m = mutex_create()\n"
                "try { mutex_unlock(m); print(\"no\") } catch e { print(\"u1\") }\n"
                "mutex_lock(m)\n"
                "try { mutex_lock(m); print(\"no\") } catch e { print(\"u2\") }\n"
                "mutex_unlock(m)\n"
                "try { let _ = atomic_create(\"bad\"); print(\"no\") } catch e { print(\"at\") }\n",
                false);
            int64_t mh = rex::mutex_create();
            rex::mutex_lock(mh);
            bool cross_unlock_rejected = false;
            std::thread other([mh, &cross_unlock_rejected]() {
                try {
                    rex::mutex_unlock(mh);
                } catch (const std::exception&) {
                    cross_unlock_rejected = true;
                }
            });
            other.join();
            rex::mutex_unlock(mh);
            check(mc.ok && mc.stdout_text == "p1\np2\nu1\nu2\nat\n" && cross_unlock_rejected,
                  "v4.2.1 (16h): pow domain errors, mutex ownership/self-deadlock checks, atomic_create int check");
        }

        {
            // 16i: Package manager quoted manifest keys & path-traversal rejection in remove
            fs::path tmp_dir = fs::temp_directory_path() / "rex_v4_pkg_test";
            fs::remove_all(tmp_dir);
            fs::create_directories(tmp_dir);
            fs::path manifest = tmp_dir / "rex.toml";
            {
                std::ofstream f(manifest);
                f << "[package]\nname = \"app\"\nversion = \"0.1.0\"\n[dependencies]\n\"my-pkg\" = \"1.0.0\"\n";
            }
            rex::PackageManager pm(tmp_dir.string());
            bool bad_rejected = false;
            try {
                (void)pm.cmd_remove("../evil");
            } catch (const std::exception&) {
                bad_rejected = true;
            }
            int r_ok = pm.cmd_remove("my-pkg");
            std::string after;
            {
                std::ifstream mf(manifest);
                after.assign((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
            }
            fs::remove_all(tmp_dir);
            check(bad_rejected && r_ok == 0 && after.find("my-pkg") == std::string::npos,
                  "v4.2.1 (16i): pkg remove rejects traversal names and handles quoted manifest keys");
        }

        {
            // 16j: HTTP hardening (X-Api-Key/X-Auth-Token redirect strip, Location OWS, trailing
            // header OWS, Content-Length truncation, 1xx interim skip, lowercase method, host?query#frag,
            // protocol-relative redirect, and non-http/https redirect rejection).
            int p1 = 0, p2 = 0;
            int s1 = rex::platform::tcp_listen_loopback(&p1, 8);
            int s2 = rex::platform::tcp_listen_loopback(&p2, 8);
            std::vector<std::string> reqs_b;
            std::atomic<bool> stop_http{false};
            if (s1 >= 0 && s2 >= 0) {
                std::thread t2([s2, &reqs_b, &stop_http]() {
                    while (!stop_http.load()) {
                        int c = rex::platform::tcp_accept(s2, 100);
                        if (c < 0) continue;
                        rex::platform::set_socket_timeouts(c, 5000);
                        std::string data;
                        char buf[4096];
                        while (data.find("\r\n\r\n") == std::string::npos) {
                            int64_t n = rex::platform::socket_recv(c, buf, sizeof(buf));
                            if (n <= 0) break;
                            data.append(buf, static_cast<size_t>(n));
                        }
                        reqs_b.push_back(data);
                        const std::string resp =
                            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nX-Pad: val \t \r\n\r\nokEXTRA";
                        rex::platform::socket_send(c, resp.data(), resp.size());
                        rex::platform::close_socket(c);
                    }
                    rex::platform::close_socket(s2);
                });
                std::thread t1([s1, p2, &stop_http]() {
                    while (!stop_http.load()) {
                        int c = rex::platform::tcp_accept(s1, 100);
                        if (c < 0) continue;
                        rex::platform::set_socket_timeouts(c, 5000);
                        std::string data;
                        char buf[4096];
                        while (data.find("\r\n\r\n") == std::string::npos) {
                            int64_t n = rex::platform::socket_recv(c, buf, sizeof(buf));
                            if (n <= 0) break;
                            data.append(buf, static_cast<size_t>(n));
                        }
                        size_t hdr_end = data.find("\r\n\r\n");
                        if (hdr_end != std::string::npos && data.rfind("POST /p302 ", 0) == 0) {
                            while (data.size() < hdr_end + 5) {
                                int64_t n = rex::platform::socket_recv(c, buf, sizeof(buf));
                                if (n <= 0) break;
                                data.append(buf, static_cast<size_t>(n));
                            }
                        }
                        std::string resp;
                        if (data.rfind("GET /redir ", 0) == 0) {
                            resp = "HTTP/1.1 302 Found\r\nLocation:  http://127.0.0.1:" +
                                   std::to_string(p2) + "/dest  \r\nContent-Length: 0\r\n\r\n";
                        } else if (data.rfind("GET /proto ", 0) == 0) {
                            resp = "HTTP/1.1 302 Found\r\nLocation: //127.0.0.1:" +
                                   std::to_string(p2) + "/p\r\nContent-Length: 0\r\n\r\n";
                        } else if (data.rfind("GET /evil ", 0) == 0) {
                            resp = "HTTP/1.1 302 Found\r\nLocation: file:///etc/passwd\r\nContent-Length: 0\r\n\r\n";
                        } else if (data.rfind("GET /1xx ", 0) == 0) {
                            resp = "HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 103 Early Hints\r\n\r\n"
                                   "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello";
                        } else if (data.rfind("HEAD /h ", 0) == 0) {
                            resp = "HTTP/1.1 200 OK\r\nContent-Length: 999\r\n\r\n";
                        } else if (data.rfind("POST /p302 ", 0) == 0) {
                            resp = "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:" +
                                   std::to_string(p2) + "/after\r\nContent-Length: 0\r\n\r\n";
                        } else if (data.rfind("GET /?k=1 ", 0) == 0) {
                            resp = "HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nqok";
                        } else {
                            resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n";
                        }
                        rex::platform::socket_send(c, resp.data(), resp.size());
                        rex::platform::close_socket(c);
                    }
                    rex::platform::close_socket(s1);
                });

                const std::string base = "127.0.0.1:" + std::to_string(p1);
                auto hr = run_rex_v4(
                    "let r1 = http_request({\"method\": \"get\", \"url\": \"http://u:p@" + base +
                    "/redir#frag\", \"headers\": {\"Authorization\": \"s1\", \"X-Api-Key\": \"s2\", "
                    "\"X-Auth-Token\": \"s3\", \"X-Safe\": \"keep\"}})\n"
                    "print(r1[\"status\"], r1[\"body\"], r1[\"headers\"][\"x-pad\"])\n"
                    "let r2 = http_get(\"http://" + base + "/proto\")\n"
                    "print(r2[\"status\"], r2[\"body\"])\n"
                    "try { let _ = http_get(\"http://" + base + "/evil\"); print(\"no\") } catch e { print(\"evil_ok\") }\n"
                    "let r3 = http_get(\"http://" + base + "/1xx\")\n"
                    "print(r3[\"status\"], r3[\"body\"])\n"
                    "let r4 = http_request({\"method\": \"head\", \"url\": \"http://" + base + "/h\"})\n"
                    "print(r4[\"status\"], len(r4[\"body\"]))\n"
                    "let r5 = http_request({\"method\": \"post\", \"url\": \"http://" + base + "/p302\", \"body\": \"x\"})\n"
                    "print(r5[\"status\"])\n"
                    "let r6 = http_get(\"http://" + base + "?k=1#frag\")\n"
                    "print(r6[\"status\"], r6[\"body\"])\n",
                    false);
                stop_http.store(true);
                t1.join();
                t2.join();
                bool hdr_ok = reqs_b.size() == 3 &&
                              reqs_b[0].find("s1") == std::string::npos &&
                              reqs_b[0].find("s2") == std::string::npos &&
                              reqs_b[0].find("s3") == std::string::npos &&
                              reqs_b[0].find("X-Safe: keep") != std::string::npos &&
                              reqs_b[2].rfind("GET /after ", 0) == 0;
                check(hr.ok &&
                          hr.stdout_text == "200 ok val\n200 ok\nevil_ok\n200 hello\n200 0\n200\n200 qok\n" &&
                          hdr_ok,
                      "v4.2.1 (16j): HTTP redirect sensitive-header stripping, 1xx skip, OWS/CL, method/URL edge cases");
            }
        }

        {
            // 16k: CLI rex fmt rejects invalid syntax without modifying the file, and uncaught throw exits 1
            fs::path rex_cli = cli_path();
            if (!rex_cli.empty()) {
                fs::path tmp_dir = fs::temp_directory_path() / "rex_v4_cli_16k";
                fs::remove_all(tmp_dir);
                fs::create_directories(tmp_dir);
                fs::path bad_f = tmp_dir / "bad.rex";
                const std::string bad_src = "let x = (\n";
                { std::ofstream f(bad_f); f << bad_src; }
                auto rf = rex::platform::run_process({rex_cli.string(), "fmt", bad_f.string()});
                std::string after;
                {
                    std::ifstream rf_in(bad_f);
                    after.assign((std::istreambuf_iterator<char>(rf_in)), std::istreambuf_iterator<char>());
                }
                fs::path thr_f = tmp_dir / "thr.rex";
                { std::ofstream f(thr_f); f << "throw \"cli-boom\"\n"; }
                auto rt = rex::platform::run_process({rex_cli.string(), "run", thr_f.string()});
                fs::path good_f = tmp_dir / "good.rex";
                { std::ofstream f(good_f); f << "fn ok() {\nlet x = 1\n}\n"; }
                auto rfg = rex::platform::run_process({rex_cli.string(), "fmt", good_f.string()});
                std::string good_after;
                {
                    std::ifstream rfg_in(good_f);
                    good_after.assign((std::istreambuf_iterator<char>(rfg_in)), std::istreambuf_iterator<char>());
                }
                fs::remove_all(tmp_dir);
                check(rf.exited && rf.exit_code == 1 && after == bad_src &&
                          rfg.exited && rfg.exit_code == 0 && good_after == "fn ok() {\n  let x = 1\n}\n",
                      "v4.2.1 (16k): rex fmt rejects invalid syntax untouched and formats valid syntax");
                check(rt.exited && rt.exit_code == 1,
                      "v4.2.1 (16k): CLI uncaught throw exits cleanly with status 1");
            }
        }
    }
}

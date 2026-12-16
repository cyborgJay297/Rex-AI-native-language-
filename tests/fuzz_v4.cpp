#include "frontend/diagnostics.hpp"
#include "frontend/lexer.hpp"
#include "frontend/parser.hpp"
#include "pkg/pkg_manager.hpp"
#include "runtime/json.hpp"
#include "runtime/persist.hpp"
#include "vm/bytecode.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::string mutate_bytes(std::mt19937_64& rng, const std::vector<std::string>& seeds, size_t max_len) {
    std::uniform_int_distribution<size_t> seed_dist(0, seeds.size() - 1);
    std::string s = seeds[seed_dist(rng)];
    std::uniform_int_distribution<int> ops(1, 8);
    int n_ops = ops(rng);
    for (int i = 0; i < n_ops; ++i) {
        int kind = static_cast<int>(rng() % 4);
        if (kind == 0 && s.size() < max_len) {
            size_t pos = s.empty() ? 0 : (rng() % s.size());
            char ch = static_cast<char>(rng() & 0xFF);
            s.insert(s.begin() + static_cast<ptrdiff_t>(pos), ch);
        } else if (kind == 1 && !s.empty()) {
            size_t pos = rng() % s.size();
            s.erase(s.begin() + static_cast<ptrdiff_t>(pos));
        } else if (kind == 2 && !s.empty()) {
            size_t pos = rng() % s.size();
            s[pos] = static_cast<char>(rng() & 0xFF);
        } else if (kind == 3 && s.size() < max_len) {
            static const char tok[] = "{}[](),:;\"'\\0\n\t+-*/=<>!&|";
            s.push_back(tok[rng() % (sizeof(tok) - 1)]);
        }
    }
    return s;
}

} // namespace

int main() {
    std::mt19937_64 rng(0x524558343030ULL); // Deterministic seed "REX400"
    const int iters = 2000;

    // 1. Fuzz Lexer + Parser
    std::vector<std::string> rex_seeds = {
        "fn f(x: i64) -> i64 { return x + 1 }",
        "const PI: f64 = 3.14\nlet a = [1, 2, 3]",
        "model M { layer: Linear(4, 2) }",
        "let t: tensor<f32>[2, 3] = tensor_zeros([2, 3])",
        "if (true && false) { print(\"hi\") } else { print(0) }"
    };
    for (int i = 0; i < iters; ++i) {
        std::string src = mutate_bytes(rng, rex_seeds, 256);
        try {
            rex::DiagnosticEngine diags;
            rex::Lexer lex(src, "<fuzz>", diags);
            auto toks = lex.tokenize();
            rex::Parser parser(toks, diags);
            auto prog = parser.parse();
            (void)prog;
        } catch (...) {}
    }

    // 2. Fuzz JSON parser
    std::vector<std::string> json_seeds = {
        "{\"a\":1,\"b\":[true,false,null,\"str\"]}",
        "[1.5e-3, -42, {\"nested\": {}}]",
        "\"\\u0041\\n\\t\\\"\""
    };
    for (int i = 0; i < iters; ++i) {
        std::string j = mutate_bytes(rng, json_seeds, 256);
        try {
            auto v = rex::JsonValue::parse(j);
            (void)v;
        } catch (...) {}
    }

    // 3. Fuzz Bytecode validator (random opcodes, operands, jumps, strings)
    for (int i = 0; i < iters; ++i) {
        rex::BytecodeProgram bc;
        size_t n_ops = rng() % 32;
        for (size_t k = 0; k < n_ops; ++k) {
            rex::BcInstruction ins;
            ins.op = static_cast<rex::OpCode>(rng() % 40);
            ins.a = static_cast<uint32_t>(rng() % 16);
            ins.b = static_cast<uint32_t>(rng() % 16);
            ins.line = static_cast<int32_t>(rng() % 100);
            bc.code.push_back(ins);
        }
        std::string err;
        bool ok = rex::validate_bytecode(bc, err);
        (void)ok;
    }

    // 4. Fuzz REXC & REXM binary loaders
    fs::path tmp = fs::temp_directory_path() / "rex_fuzz_tmp";
    fs::create_directories(tmp);
    fs::path rexc_f = tmp / "fuzz.rexc";
    fs::path rexm_f = tmp / "fuzz.rexm";
    std::vector<std::string> bin_seeds = {
        std::string("REXC\x04\x00\x00\x00", 8) + std::string(32, '\x00'),
        std::string("REXM\x02\x00\x00\x00", 8) + std::string(32, '\x01')
    };
    for (int i = 0; i < iters; ++i) {
        std::string b1 = mutate_bytes(rng, bin_seeds, 128);
        {
            std::ofstream f(rexc_f, std::ios::binary);
            f.write(b1.data(), static_cast<std::streamsize>(b1.size()));
        }
        try {
            auto p = rex::load_rexc(rexc_f.string());
            (void)p;
        } catch (...) {}

        std::string b2 = mutate_bytes(rng, bin_seeds, 128);
        {
            std::ofstream f(rexm_f, std::ios::binary);
            f.write(b2.data(), static_cast<std::streamsize>(b2.size()));
        }
        try {
            auto m = rex::load_model_binary(rexm_f.string());
            (void)m;
        } catch (...) {}
    }

    // 5. Fuzz rex.toml manifest parser
    std::vector<std::string> toml_seeds = {
        "[package]\nname = \"app\"\nversion = \"1.0.0\"\n\n[dependencies]\nnn = \"^1.0\"\n",
        "name = \"x\"\n[dependencies]\nfoo = \"0.1.0\"\n"
    };
    fs::path toml_f = tmp / "rex.toml";
    for (int i = 0; i < iters; ++i) {
        std::string ts = mutate_bytes(rng, toml_seeds, 256);
        {
            std::ofstream f(toml_f);
            f << ts;
        }
        try {
            std::cout.setstate(std::ios_base::failbit); rex::PackageManager pm(tmp.string()); (void)pm.cmd_list(); std::cout.clear();

        } catch (...) {}
    }

    fs::remove_all(tmp);
    std::cout << "REX v4.0.0 fuzzing: " << (iters * 5) << " inputs across 5 targets, 0 crashes.\n";
    return 0;
}

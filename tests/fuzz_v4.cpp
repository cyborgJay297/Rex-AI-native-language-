#include "frontend/diagnostics.hpp"
#include "frontend/lexer.hpp"
#include "frontend/parser.hpp"
#include "pkg/pkg_manager.hpp"
#include "runtime/data_net_v4.hpp"
#include "runtime/ffi_onnx.hpp"
#include "runtime/json.hpp"
#include "runtime/persist.hpp"
#include "vm/bytecode.hpp"
#include "vm/vm.hpp"

#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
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

int main(int argc, char** argv) {
    constexpr std::uint64_t iters = 2000;
    std::optional<std::chrono::seconds> duration;
    std::uint64_t seed = 0x524558343030ULL; // Default deterministic seed "REX400"
    auto usage = []() {
        std::cerr << "Usage: rex_fuzz [--duration-seconds N] [--seed U64], where N is between 5 and 3600.\n";
        return 2;
    };
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--duration-seconds" && i + 1 < argc) {
            const std::string_view value(argv[++i]);
            int seconds = 0;
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), seconds);
            if (error != std::errc{} || end != value.data() + value.size() ||
                seconds < 5 || seconds > 3600) {
                return usage();
            }
            duration = std::chrono::seconds(seconds);
        } else if (arg == "--seed" && i + 1 < argc) {
            const std::string_view value(argv[++i]);
            std::uint64_t parsed = 0;
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
            if (value.empty() || error != std::errc{} || end != value.data() + value.size()) {
                return usage();
            }
            seed = parsed;
        } else {
            return usage();
        }
    }

    std::mt19937_64 rng(seed);
    using Clock = std::chrono::steady_clock;
    const auto phase_deadline = [&]() -> std::optional<Clock::time_point> {
        if (!duration) return std::nullopt;
        return Clock::now() + std::chrono::duration_cast<std::chrono::milliseconds>(*duration) / 6;
    };
    const auto before_deadline = [](const std::optional<Clock::time_point>& deadline) {
        return !deadline || Clock::now() < *deadline;
    };
    const auto should_continue = [&](std::uint64_t iteration, const std::optional<Clock::time_point>& deadline) {
        return duration ? before_deadline(deadline) : iteration < iters;
    };
    std::array<std::uint64_t, 6> completed{};

    // 1. Fuzz Lexer + Parser
    std::vector<std::string> rex_seeds = {
        "fn f(x: i64) -> i64 { return x + 1 }",
        "const PI: f64 = 3.14\nlet a = [1, 2, 3]",
        "model M { layer: Linear(4, 2) }",
        "let t: tensor<f32>[2, 3] = tensor_zeros([2, 3])",
        "if (true && false) { print(\"hi\") } else { print(0) }"
    };
    const auto lexer_deadline = phase_deadline();
    for (std::uint64_t i = 0; should_continue(i, lexer_deadline); ++i) {
        std::string src = mutate_bytes(rng, rex_seeds, 256);
        try {
            rex::DiagnosticEngine diags;
            rex::Lexer lex(src, "<fuzz>", diags);
            auto toks = lex.tokenize();
            rex::Parser parser(toks, diags);
            auto prog = parser.parse();
            (void)prog;
        } catch (...) {}
        ++completed[0];
    }

    // 2. Fuzz JSON parser
    std::vector<std::string> json_seeds = {
        "{\"a\":1,\"b\":[true,false,null,\"str\"]}",
        "[1.5e-3, -42, {\"nested\": {}}]",
        "\"\\u0041\\n\\t\\\"\""
    };
    const auto json_deadline = phase_deadline();
    for (std::uint64_t i = 0; should_continue(i, json_deadline); ++i) {
        std::string j = mutate_bytes(rng, json_seeds, 256);
        try {
            auto v = rex::JsonValue::parse(j);
            (void)v;
        } catch (...) {}
        ++completed[1];
    }

    // 3. Fuzz Bytecode validator + bounded-fuel VM execution
    const auto bytecode_deadline = phase_deadline();
    for (std::uint64_t i = 0; should_continue(i, bytecode_deadline); ++i) {
        rex::BytecodeProgram bc;
        bc.version = 3;
        const bool with_pool = (i & 1u) != 0;
        if (with_pool) {
            bc.add_const_int(0);
            bc.add_const_int(1);
            bc.add_name("x");
        }
        size_t n_ops = with_pool ? (1 + (rng() % 16)) : (rng() % 32);
        bool has_back_edge = false;
        bool has_container_make = false;
        for (size_t k = 0; k < n_ops; ++k) {
            rex::BcInstruction ins;
            ins.op = static_cast<rex::OpCode>(rng() % 64);
            if (with_pool && n_ops > 0 &&
                (ins.op == rex::OpCode::JUMP || ins.op == rex::OpCode::JUMP_IF_FALSE || ins.op == rex::OpCode::TRY_BEGIN)) {
                ins.a = static_cast<uint32_t>(rng() % n_ops);
            } else {
                ins.a = static_cast<uint32_t>(rng() % (with_pool ? 4 : 16));
            }
            ins.b = static_cast<uint32_t>(rng() % (with_pool ? 4 : 16));
            ins.line = static_cast<int32_t>(rng() % 100);
            if ((ins.op == rex::OpCode::JUMP || ins.op == rex::OpCode::JUMP_IF_FALSE || ins.op == rex::OpCode::TRY_BEGIN) &&
                ins.a <= k) {
                has_back_edge = true;
            }
            if (ins.op == rex::OpCode::MAKE_ARRAY || ins.op == rex::OpCode::MAKE_MAP ||
                ins.op == rex::OpCode::MAKE_STRUCT || ins.op == rex::OpCode::MAKE_MODULE) {
                has_container_make = true;
            }
            bc.code.push_back(ins);
        }
        std::string err;
        if (rex::validate_bytecode(bc, err)) {
            std::ostringstream sink;
            rex::BytecodeVM vm(sink);
            // Keep fuel tight when loops and container constructors co-occur so
            // repeated doubling cannot create an exponential DAG during to_string().
            vm.set_max_instructions((has_back_edge && has_container_make) ? 16 : 256);
            try {
                (void)vm.execute(bc);
            } catch (const std::exception&) {}
        }
        ++completed[2];
    }

    // 4. Fuzz REXC & REXM binary loaders (using checksum-valid v3/v2 seeds + patched checksums)
    fs::path tmp = fs::temp_directory_path() / "rex_fuzz_tmp";
    fs::create_directories(tmp);
    fs::path rexc_f = tmp / "fuzz.rexc";
    fs::path rexm_f = tmp / "fuzz.rexm";
    auto fnv1a_64 = [](const char* data, size_t len) -> std::uint64_t {
        std::uint64_t h = 14695981039346656037ULL;
        for (size_t k = 0; k < len; ++k) {
            h ^= static_cast<unsigned char>(data[k]);
            h *= 1099511628211ULL;
        }
        return h;
    };
    rex::BytecodeProgram seed_prog;
    seed_prog.version = 3;
    const uint32_t c0 = seed_prog.add_const_int(42);
    const uint32_t c1 = seed_prog.add_const_str("hi");
    const uint32_t n0 = seed_prog.add_name("x");
    seed_prog.code.push_back({rex::OpCode::LOAD_CONST, c0, 0, 1});
    seed_prog.code.push_back({rex::OpCode::DEFINE_VAR, n0, 0, 1});
    seed_prog.code.push_back({rex::OpCode::LOAD_CONST, c1, 0, 2});
    seed_prog.code.push_back({rex::OpCode::HALT, 0, 0, 2});
    const auto seed_rexc_bytes = rex::serialize_rexc(seed_prog);
    const std::string seed_rexc(reinterpret_cast<const char*>(seed_rexc_bytes.data()), seed_rexc_bytes.size());
    std::string seed_rexm = std::string("REXM\x02\x00\x00\x00", 8) + std::string(32, '\x01');
    try {
        auto m = rex::ModelValue::create("s", {rex::Layer::make_linear(2, 1), rex::Layer::make_activation(rex::LayerKind::ReLU)});
        rex::save_model_binary(m, rexm_f.string());
        std::ifstream mf(rexm_f, std::ios::binary);
        std::string loaded_m((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
        if (!loaded_m.empty()) seed_rexm = std::move(loaded_m);
    } catch (...) {}
    std::vector<std::string> bin_seeds = {seed_rexc, seed_rexm};
    const auto binary_deadline = phase_deadline();
    for (std::uint64_t i = 0; should_continue(i, binary_deadline); ++i) {
        std::string b1 = ((i & 1u) != 0) ? mutate_bytes(rng, {seed_rexc}, 256) : mutate_bytes(rng, bin_seeds, 256);
        // On half of rounds with valid REXC magic and length >= 16, refresh the FNV-1a
        // trailer so mutations reach deeper bytecode deserialization paths.
        if ((i & 1u) != 0 && b1.size() >= 16 && b1.compare(0, 4, "REXC") == 0) {
            const size_t payload_len = b1.size() - 8;
            const std::uint64_t cs = fnv1a_64(b1.data(), payload_len);
            for (size_t k = 0; k < 8; ++k) {
                b1[payload_len + k] = static_cast<char>((cs >> (k * 8)) & 0xFFu);
            }
        }
        {
            std::ofstream f(rexc_f, std::ios::binary);
            f.write(b1.data(), static_cast<std::streamsize>(b1.size()));
        }
        try {
            auto p = rex::load_rexc(rexc_f.string());
            (void)p;
        } catch (...) {}

        std::string b2 = mutate_bytes(rng, bin_seeds, 512);
        {
            std::ofstream f(rexm_f, std::ios::binary);
            f.write(b2.data(), static_cast<std::streamsize>(b2.size()));
        }
        try {
            auto m = rex::load_model_binary(rexm_f.string());
            (void)m;
        } catch (...) {}
        ++completed[3];
    }

    // 5. Fuzz rex.toml manifest parser
    std::vector<std::string> toml_seeds = {
        "[package]\nname = \"app\"\nversion = \"1.0.0\"\n\n[dependencies]\nnn = \"^1.0\"\n",
        "name = \"x\"\n[dependencies]\nfoo = \"0.1.0\"\n"
    };
    fs::path toml_f = tmp / "rex.toml";
    const auto manifest_deadline = phase_deadline();
    for (std::uint64_t i = 0; should_continue(i, manifest_deadline); ++i) {
        std::string ts = mutate_bytes(rng, toml_seeds, 256);
        {
            std::ofstream f(toml_f);
            f << ts;
        }
        try {
            std::cout.setstate(std::ios_base::failbit); rex::PackageManager pm(tmp.string()); (void)pm.cmd_list(); std::cout.clear();

        } catch (...) {}
        ++completed[4];
    }

    // 6. Fuzz ONNX protobuf, REXD, PPM, WAV, and JSONL loaders
    fs::path onnx_f = tmp / "fuzz.onnx";
    fs::path rexd_f = tmp / "fuzz.rexd";
    fs::path ppm_f = tmp / "fuzz.ppm";
    fs::path wav_f = tmp / "fuzz.wav";
    fs::path jsonl_f = tmp / "fuzz.jsonl";
    auto minimal_onnx = rex::ModelValue::create("m", {rex::Layer::make_linear(2, 1), rex::Layer::make_activation(rex::LayerKind::ReLU)});
    rex::export_onnx_binary(minimal_onnx, onnx_f.string());
    std::string onnx_seed;
    {
        std::ifstream f(onnx_f, std::ios::binary);
        onnx_seed.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }
    auto minimal_ds = rex::DatasetValue::from_tensors(
        rex::Tensor::zeros({2, 2}, rex::DType::F32, false),
        rex::Tensor::zeros({2}, rex::DType::F32, false));
    rex::dataset_save_rexd(minimal_ds, rexd_f.string());
    std::string rexd_seed;
    {
        std::ifstream f(rexd_f, std::ios::binary);
        rexd_seed.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }
    const std::vector<std::string> onnx_seeds = {onnx_seed, std::string("\x08\x07\x3a\x00", 4)};
    const std::vector<std::string> rexd_seeds = {rexd_seed, std::string("REXD\x01\x00\x00\x00", 8) + std::string(32, '\x00')};
    const std::vector<std::string> ppm_seeds = {
        std::string("P6\n1 1\n255\n\x00\x80\xff", 14),
        "P3\n1 1\n255\n10 20 30\n",
        "P6 99999999 99999999 255\n"
    };
    std::string wav_seed(48, '\x00');
    wav_seed.replace(0, 4, "RIFF");
    wav_seed[4] = 40;
    wav_seed.replace(8, 4, "WAVE");
    wav_seed.replace(12, 4, "fmt ");
    wav_seed[16] = 16; wav_seed[20] = 1; wav_seed[22] = 1;
    wav_seed[24] = 0x40; wav_seed[25] = 0x1F; wav_seed[32] = 2; wav_seed[34] = 16;
    wav_seed.replace(36, 4, "data");
    wav_seed[40] = 4;
    const std::vector<std::string> wav_seeds = {wav_seed};
    const std::vector<std::string> jsonl_seeds = {"{\"x\": 1.0, \"y\": 0}\n{\"x\": 2.5, \"y\": 1}\n", "{}\n"};

    auto write_file_bytes = [](const fs::path& p, const std::string& data) {
        std::ofstream f(p, std::ios::binary);
        f.write(data.data(), static_cast<std::streamsize>(data.size()));
    };
    const auto data_deadline = phase_deadline();
    for (std::uint64_t i = 0; should_continue(i, data_deadline); ++i) {
        write_file_bytes(onnx_f, mutate_bytes(rng, onnx_seeds, 512));
        try { (void)rex::import_onnx_binary(onnx_f.string()); } catch (...) {}

        write_file_bytes(rexd_f, mutate_bytes(rng, rexd_seeds, 256));
        try { (void)rex::dataset_load_rexd(rexd_f.string()); } catch (...) {}

        write_file_bytes(ppm_f, mutate_bytes(rng, ppm_seeds, 128));
        try { (void)rex::load_ppm_image(ppm_f.string()); } catch (...) {}

        write_file_bytes(wav_f, mutate_bytes(rng, wav_seeds, 128));
        try { (void)rex::load_wav_audio(wav_f.string()); } catch (...) {}

        write_file_bytes(jsonl_f, mutate_bytes(rng, jsonl_seeds, 128));
        try { (void)rex::dataset_load_jsonl(jsonl_f.string(), {"x"}, "y"); } catch (...) {}

        ++completed[5];
    }

    fs::remove_all(tmp);
    std::uint64_t total_rounds = 0;
    for (std::uint64_t count : completed) total_rounds += count;
    std::cout << "REX fuzzing completed " << total_rounds
              << " deterministic rounds across 6 targets "
              << "(lexer/parser " << completed[0]
              << ", JSON " << completed[1]
              << ", bytecode " << completed[2]
              << ", binary loaders " << completed[3]
              << ", manifest " << completed[4]
              << ", ONNX/data " << completed[5] << ", seed=" << seed << ")";
    if (duration) std::cout << " within a " << duration->count() << "-second budget";
    std::cout << ".\n";
    return 0;
}

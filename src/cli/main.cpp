#include "frontend/ast.hpp"
#include "frontend/diagnostics.hpp"
#include "frontend/lexer.hpp"
#include "frontend/module.hpp"
#include "frontend/parser.hpp"
#include "frontend/sema.hpp"
#include "pkg/pkg_manager.hpp"
#include "platform/platform.hpp"
#include "runtime/cpu_backend.hpp"
#include "runtime/gpu.hpp"
#include "runtime/interpreter.hpp"
#include "runtime/json.hpp"
#include "runtime/net.hpp"
#include "runtime/tensor.hpp"
#include "version.hpp"
#include "vm/bytecode.hpp"
#include "vm/compiler.hpp"
#include "vm/vm.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr const char* REX_VERSION = rex::kRexVersion;

void print_usage() {
    std::cout << "REX AI-Native Programming Language & Computing Ecosystem (v" << REX_VERSION << ")\n\n"
              << "Usage:\n"
              << "  rex run [--max-depth N] <file.rex>             Compile, type-check, and execute (default depth "
              << rex::Interpreter::kDefaultMaxCallDepth << ", max " << rex::Interpreter::kMaxCallDepth << ")\n"
              << "  rex vm [--max-depth N] [--max-steps N] <file>  Execute on the Bytecode Virtual Machine\n"
              << "  rex compile <file.rex> [out]                   Compile & validate optimized .rexc bytecode\n"
              << "  rex build <file.rex> [out]                     Build a standalone native executable (honours REX_CXX)\n"
              << "  rex debug [--max-depth N] [--max-steps N] <f>  Launch interactive step-debugger on Bytecode VM\n"
              << "  rex check <file.rex>                           Check syntax, imports, and types without running\n"
              << "  rex lint <file.rex>                            Run static lint & style diagnostics\n"
              << "  rex ast <file.rex>                             Print the parsed Abstract Syntax Tree\n"
              << "  rex profile [--max-depth N] <file.rex>         Run with function timing and tensor memory profiling\n"
              << "  rex fmt <file.rex>                             Format a REX source file in-place\n"
              << "  rex doc <file.rex>                             Generate Markdown API documentation from a .rex file\n"
              << "  rex lsp                                        Start JSON-RPC 2.0 Language Server over stdio\n"
              << "  rex new <project-name>                         Create a new REX project scaffold\n"
              << "  rex init [name]                                Initialize rex.toml in the current directory\n"
              << "  rex add <pkg> [constraint]                     Add and install a package dependency\n"
              << "  rex remove <pkg>                               Remove a package dependency\n"
              << "  rex install                                    Install dependencies from rex.toml / rex.lock\n"
              << "  rex update                                     Update dependencies to latest matching versions\n"
              << "  rex list                                       List installed packages from rex.lock\n"
              << "  rex search <query>                             Search configured package registry\n"
              << "  rex info <pkg>                                 Show package metadata from registry\n"
              << "  rex publish                                    Write a local SHA-256 digest for rex.toml\n"
              << "  rex version                                    Show version, CPU SIMD, and GPU backend status\n"
              << "  rex help                                       Show this help message\n";
}

int parse_exec_args(int argc,
                    char** argv,
                    const std::string& cmd,
                    std::string& out_path,
                    std::optional<uint32_t>& out_max_depth,
                    bool allow_max_depth,
                    std::optional<size_t>* out_max_steps = nullptr,
                    bool allow_max_steps = false) {
    for (int a = 2; a < argc; ++a) {
        std::string arg = argv[a];
        if (allow_max_depth && (arg == "--max-depth" || arg.rfind("--max-depth=", 0) == 0)) {
            std::string val;
            if (arg.rfind("--max-depth=", 0) == 0) {
                val = arg.substr(std::string("--max-depth=").size());
            } else {
                if (a + 1 >= argc) {
                    std::cerr << "error: --max-depth requires an integer argument from 1 to "
                              << rex::Interpreter::kMaxCallDepth << "\n";
                    return 2;
                }
                val = argv[++a];
            }
            uint32_t d = 0;
            const auto [end, ec] = std::from_chars(val.data(), val.data() + val.size(), d);
            if (val.empty() || ec != std::errc{} || end != val.data() + val.size() ||
                d < 1 || d > rex::Interpreter::kMaxCallDepth) {
                std::cerr << "error: --max-depth expects an integer from 1 to "
                          << rex::Interpreter::kMaxCallDepth << ", got '" << val << "'\n";
                return 2;
            }
            out_max_depth = d;
            continue;
        }
        if (allow_max_steps && out_max_steps &&
            (arg == "--max-steps" || arg.rfind("--max-steps=", 0) == 0)) {
            std::string val;
            if (arg.rfind("--max-steps=", 0) == 0) {
                val = arg.substr(std::string("--max-steps=").size());
            } else {
                if (a + 1 >= argc) {
                    std::cerr << "error: --max-steps requires a positive integer argument\n";
                    return 2;
                }
                val = argv[++a];
            }
            size_t s = 0;
            const auto [end, ec] = std::from_chars(val.data(), val.data() + val.size(), s);
            if (val.empty() || ec != std::errc{} || end != val.data() + val.size() || s == 0) {
                std::cerr << "error: --max-steps expects a positive integer, got '" << val << "'\n";
                return 2;
            }
            *out_max_steps = s;
            continue;
        }
        if (out_path.empty()) {
            out_path = std::move(arg);
        } else {
            std::cerr << "error: unexpected argument '" << arg << "' for 'rex " << cmd << "'\n";
            return 2;
        }
    }
    if (out_path.empty()) {
        std::cerr << "error: 'rex " << cmd << "' requires a file path\n";
        return 1;
    }
    return 0;
}

int cmd_version() {
    const auto& cpu = rex::detect_cpu_info();
    std::cout << "rex " << REX_VERSION << "\n"
              << "frontend: lexer, parser, module loader, static type & mutability checker\n"
              << "execution: tree-walk interpreter, optimizing bytecode compiler (.rexc), stack VM, interactive debugger, native build\n"
              << "cpu: " << cpu.arch << " (" << cpu.model_name << ", " << cpu.logical_cores
              << " cores, active_simd=" << rex::simd_kind_name(rex::get_active_simd()) << ")\n"
              << "backends:\n";
    for (const auto& d : rex::GpuRuntime::instance().discover_devices()) {
        std::cout << "  - " << rex::backend_name(d.backend) << ":" << d.device_id
                  << " (" << d.name << ") [" << (d.compute_ready ? "COMPUTE_READY" : "UNAVAILABLE")
                  << ": " << d.driver_or_status << "]\n";
    }
    return 0;
}

int cmd_new(const std::string& name) {
    if (name.empty() ||
        !std::all_of(name.begin(), name.end(), [](unsigned char c) {
            return std::isalnum(c) || c == '_' || c == '-';
        })) {
        std::cerr << "error: project name must contain only letters, digits, '_' or '-'\n";
        return 1;
    }
    fs::path root(name);
    if (fs::exists(root)) {
        std::cerr << "error: directory '" << name << "' already exists\n";
        return 1;
    }
    fs::create_directories(root / "src");
    {
        std::ofstream manifest(root / "rex.toml");
        manifest << "[package]\n"
                 << "name = \"" << name << "\"\n"
                 << "version = \"0.1.0\"\n\n"
                 << "[dependencies]\n";
    }
    {
        std::ofstream main_syn(root / "src" / "main.rex");
        main_syn << "-- " << name << " entry point\n\n"
                 << "fn greet(target: str) -> str {\n"
                 << "    return \"Hello from REX, \" + target + \"!\"\n"
                 << "}\n\n"
                 << "print(\"AI Engineer\" |> greet)\n";
    }
    std::cout << "Created REX project '" << name << "' at ./" << name << "\n";
    return 0;
}

int compile_frontend(const std::string& path,
                     rex::DiagnosticEngine& diags,
                     rex::ModuleGraph& out_graph,
                     bool run_sema) {
    std::error_code ec;
    if (!fs::exists(path, ec) || ec) {
        std::cerr << "error: could not open file '" << path << "'\n";
        return 1;
    }
    if (!fs::is_regular_file(path, ec) || ec) {
        std::cerr << "error: '" << path << "' is not a regular file\n";
        return 1;
    }
    rex::ModuleLoader loader(diags);
    out_graph = loader.load_file(path);

    if (diags.has_errors()) {
        std::cerr << diags.format_all();
        return 1;
    }

    if (run_sema) {
        rex::SemanticAnalyzer sema(diags);
        sema.analyze_graph(out_graph);
        if (diags.has_errors()) {
            std::cerr << diags.format_all();
            return 1;
        }
    }
    return 0;
}

int cmd_fmt(const std::string& path) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec) || ec) {
        std::cerr << "error: '" << path << "' is not a regular file\n";
        return 1;
    }
    std::ifstream in(path);
    if (!in) {
        std::cerr << "error: could not open file '" << path << "'\n";
        return 1;
    }
    std::string source((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    {
        rex::DiagnosticEngine diags;
        rex::Lexer lexer(path, source, diags);
        auto tokens = lexer.tokenize();
        rex::Parser parser(std::move(tokens), diags);
        (void)parser.parse();
        if (diags.has_errors()) {
            std::cerr << diags.format_all();
            return 1;
        }
    }
    std::istringstream sin(source);
    std::vector<std::string> lines;
    std::string line;
    int indent = 0;
    while (std::getline(sin, line)) {
        size_t a = line.find_first_not_of(" \t\r");
        if (a == std::string::npos) {
            if (lines.empty() || !lines.back().empty()) lines.push_back("");
            continue;
        }
        size_t b = line.find_last_not_of(" \t\r");
        std::string trimmed = line.substr(a, b - a + 1);
        if (!trimmed.empty() && trimmed.front() == '}') {
            indent = std::max(0, indent - 1);
        }
        lines.push_back(std::string(static_cast<size_t>(indent * 2), ' ') + trimmed);
        if (!trimmed.empty() && trimmed.back() == '{') {
            ++indent;
        }
    }
    std::ofstream out(path, std::ios::trunc);
    for (const auto& l : lines) out << l << "\n";
    std::cout << "Formatted " << path << "\n";
    return 0;
}

int cmd_doc(const std::string& path) {
    std::error_code ec;
    if (!fs::exists(path, ec) || ec) {
        std::cerr << "error: could not open file '" << path << "'\n";
        return 1;
    }
    if (!fs::is_regular_file(path, ec) || ec) {
        std::cerr << "error: '" << path << "' is not a regular file\n";
        return 1;
    }
    std::ifstream in(path);
    if (!in) {
        std::cerr << "error: could not open file '" << path << "'\n";
        return 1;
    }
    std::cout << "# API Documentation: `" << path << "`\n\n";
    std::vector<std::string> doc_comments;
    std::string line;
    while (std::getline(in, line)) {
        size_t a = line.find_first_not_of(" \t\r");
        if (a == std::string::npos) {
            doc_comments.clear();
            continue;
        }
        std::string tr = line.substr(a);
        if (tr.rfind("--", 0) == 0) {
            std::string c = tr.substr(2);
            size_t ca = c.find_first_not_of(" \t");
            doc_comments.push_back(ca == std::string::npos ? "" : c.substr(ca));
            continue;
        }
        if (tr.rfind("fn ", 0) == 0 || tr.rfind("struct ", 0) == 0 ||
            tr.rfind("enum ", 0) == 0 || tr.rfind("model ", 0) == 0 ||
            tr.rfind("dataset ", 0) == 0) {
            auto brace = tr.find('{');
            std::string sig = (brace == std::string::npos) ? tr : tr.substr(0, brace);
            while (!sig.empty() && sig.back() == ' ') sig.pop_back();
            std::cout << "## `" << sig << "`\n\n";
            if (!doc_comments.empty()) {
                for (const auto& dc : doc_comments) std::cout << dc << "\n";
                std::cout << "\n";
            }
        }
        doc_comments.clear();
    }
    return 0;
}

int cmd_lint(const std::string& path) {
    rex::DiagnosticEngine diags;
    rex::ModuleGraph graph;
    if (compile_frontend(path, diags, graph, true) != 0) return 1;

    std::ifstream in(path);
    std::string line;
    int line_no = 0;
    int warnings = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (line.size() > 120) {
            std::cout << "warning[L001]: line " << line_no << " exceeds 120 characters (" << line.size() << ")\n";
            ++warnings;
        }
        if (!line.empty() && (line.back() == ' ' || line.back() == '\t')) {
            std::cout << "warning[L002]: trailing whitespace at line " << line_no << "\n";
            ++warnings;
        }
    }
    std::cout << "Lint finished for " << path << ": 0 errors, " << warnings << " warning(s)\n";
    return 0;
}

int cmd_publish() {
    std::error_code ec;
    if (!fs::is_regular_file("rex.toml", ec) || ec) {
        std::cerr << "error: no rex.toml found in current directory\n";
        return 1;
    }
    std::ifstream mf("rex.toml");
    std::string content((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    std::string sha = rex::sha256_string(content);
    fs::create_directories("dist");
    std::string manifest_sig = "dist/package.sha256";
    std::ofstream out(manifest_sig);
    out << sha << "  rex.toml\n";
    std::cout << "Packaged manifest digest: " << sha << " (saved to " << manifest_sig << ")\n"
              << "Note: configure REX_REGISTRY_URL to upload to a live remote registry.\n";
    return 0;
}

int cmd_lsp() {
    // Minimal JSON-RPC 2.0 Language Server over stdin/stdout (Content-Length framing)
    auto send_lsp = [](const rex::JsonValue& msg) {
        std::string body = msg.stringify();
        std::cout << "Content-Length: " << body.size() << "\r\n\r\n" << body << std::flush;
    };
    auto send_error = [&send_lsp](const rex::JsonValue& id, int64_t code, const std::string& message) {
        rex::JsonObject err;
        err["code"] = rex::JsonValue(code);
        err["message"] = rex::JsonValue(message);
        rex::JsonObject response;
        response["jsonrpc"] = rex::JsonValue("2.0");
        response["id"] = id;
        response["error"] = rex::JsonValue(std::move(err));
        send_lsp(rex::JsonValue(std::move(response)));
    };

    constexpr size_t kMaxHeaderLines = 64;
    constexpr size_t kMaxHeaderBytes = 8192;
    constexpr size_t kMaxMessageBytes = 16u * 1024u * 1024u;
    while (std::cin) {
        size_t len = 0;
        size_t header_bytes = 0;
        size_t header_lines = 0;
        bool have_length = false;
        bool header_complete = false;
        bool malformed_header = false;
        std::string header;
        while (std::getline(std::cin, header)) {
            if (!header.empty() && header.back() == '\r') header.pop_back();
            header_bytes += header.size() + 2;
            if (header.empty()) {
                header_complete = true;
                break;
            }
            if (++header_lines > kMaxHeaderLines || header_bytes > kMaxHeaderBytes) {
                malformed_header = true;
                break;
            }
            if (header.rfind("Content-Length:", 0) != 0) continue;
            if (have_length) {
                malformed_header = true;
                break;
            }
            std::string value = header.substr(15);
            size_t first = value.find_first_not_of(" \t");
            if (first == std::string::npos) {
                malformed_header = true;
                break;
            }
            size_t parsed = 0;
            for (size_t i = first; i < value.size(); ++i) {
                const unsigned char c = static_cast<unsigned char>(value[i]);
                if (!std::isdigit(c) || parsed > (kMaxMessageBytes / 10)) {
                    malformed_header = true;
                    break;
                }
                parsed = parsed * 10 + static_cast<size_t>(c - '0');
                if (parsed > kMaxMessageBytes) {
                    malformed_header = true;
                    break;
                }
            }
            if (malformed_header) break;
            len = parsed;
            have_length = true;
        }
        if (malformed_header || !header_complete || !have_length) {
            send_error(rex::JsonValue(nullptr), -32700, "Invalid Content-Length framing");
            break;
        }

        std::string body(len, '\0');
        std::cin.read(body.data(), static_cast<std::streamsize>(len));
        if (!std::cin) break;

        rex::JsonValue req;
        try {
            req = rex::JsonValue::parse(body);
        } catch (const std::exception&) {
            send_error(rex::JsonValue(nullptr), -32700, "Parse error");
            continue;
        }
        if (!req.is_object()) {
            send_error(rex::JsonValue(nullptr), -32600, "Invalid request");
            continue;
        }
        const auto& obj = std::get<rex::JsonObject>(req.data);
        std::string method = (obj.count("method") && obj.at("method").is_string()) ? std::get<std::string>(obj.at("method").data) : "";

        if (method == "initialize") {
            if (!obj.count("id")) continue;
            rex::JsonObject caps;
            caps["textDocumentSync"] = rex::JsonValue(int64_t(1));
            rex::JsonObject res;
            res["capabilities"] = rex::JsonValue(caps);
            rex::JsonObject resp;
            resp["jsonrpc"] = rex::JsonValue(std::string("2.0"));
            if (obj.count("id")) resp["id"] = obj.at("id");
            resp["result"] = rex::JsonValue(res);
            send_lsp(rex::JsonValue(resp));
        } else if (method == "shutdown") {
            if (!obj.count("id")) continue;
            rex::JsonObject resp;
            resp["jsonrpc"] = rex::JsonValue(std::string("2.0"));
            if (obj.count("id")) resp["id"] = obj.at("id");
            resp["result"] = rex::JsonValue(nullptr);
            send_lsp(rex::JsonValue(resp));
        } else if (method == "exit") {
            break;
        } else if (obj.count("id")) {
            send_error(obj.at("id"), -32601, "Method not found");
        }
    }
    return 0;
}

int cmd_build_native(const std::string& path, const std::string& out_bin) {
    rex::DiagnosticEngine diags;
    rex::ModuleGraph graph;
    if (compile_frontend(path, diags, graph, true) != 0) return 1;

    rex::BytecodeCompiler bc_comp;
    rex::BytecodeProgram prog;
    try {
        prog = bc_comp.compile_graph(graph);
    } catch (const std::exception& ex) {
        std::cerr << "bytecode error: " << ex.what() << "\n";
        return 1;
    }
    std::string verr;
    if (!rex::validate_bytecode(prog, verr)) {
        std::cerr << "bytecode error: " << verr << "\n";
        return 1;
    }

    std::vector<uint8_t> bytes;
    try {
        bytes = rex::serialize_rexc(prog);
    } catch (const std::exception& ex) {
        std::cerr << "bytecode error: " << ex.what() << "\n";
        return 1;
    }

    std::error_code tmp_ec;
    fs::path tmp_base = fs::temp_directory_path(tmp_ec);
    if (tmp_ec) {
        std::cerr << "error: cannot locate temporary directory: " << tmp_ec.message() << "\n";
        return 1;
    }
    std::random_device rd;
    uint64_t nonce = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    std::string build_id = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                           "_" + std::to_string(nonce);
    fs::path tmp_dir = tmp_base / ("rex_build_" + build_id);
    if (!fs::create_directory(tmp_dir, tmp_ec) || tmp_ec) {
        std::cerr << "error: cannot create temporary build directory: " << tmp_ec.message() << "\n";
        return 1;
    }
    fs::path tmp_cpp = tmp_dir / "rex_build_stub.cpp";

    {
        std::ofstream stub(tmp_cpp);
        if (!stub) {
            std::cerr << "error: cannot write temporary stub source file\n";
            fs::remove_all(tmp_dir, tmp_ec);
            return 1;
        }
        stub << "#include \"vm/bytecode.hpp\"\n"
             << "#include \"vm/vm.hpp\"\n"
             << "#include <exception>\n"
             << "#include <iostream>\n"
             << "static const unsigned char REX_EMBED_BYTES[] = {";
        for (size_t i = 0; i < bytes.size(); ++i) {
            if (i > 0) stub << ",";
            stub << static_cast<unsigned int>(bytes[i]);
        }
        stub << "};\n"
             << "int main() {\n"
             << "  try {\n"
             << "    auto prog = rex::load_rexc_from_memory(REX_EMBED_BYTES, sizeof(REX_EMBED_BYTES));\n"
             << "    rex::BytecodeVM vm(std::cout);\n"
             << "    vm.execute(prog);\n"
             << "    return 0;\n"
             << "  } catch (const rex::RuntimeError& e) {\n"
             << "    std::cerr << \"runtime error\";\n"
             << "    if (!e.span.file.empty()) {\n"
             << "      std::cerr << \" (\" << e.span.file << \":\" << e.span.line << \":\" << e.span.column << \")\";\n"
             << "    }\n"
             << "    std::cerr << \": \" << e.what() << \"\\n\";\n"
             << "    return 1;\n"
             << "  } catch (const std::exception& e) {\n"
             << "    std::cerr << \"runtime error: \" << e.what() << \"\\n\";\n"
             << "    return 1;\n"
             << "  }\n"
             << "}\n";
    }

    std::string cxx;
    if (auto env_cxx = rex::platform::get_env("REX_CXX"); env_cxx && !env_cxx->empty()) {
        cxx = *env_cxx;
    } else {
        cxx = rex::platform::executable_candidates("g++").front();
    }
    std::vector<std::string> argv = {cxx};
#if defined(REX_NATIVE_SANITIZER_FLAGS)
    {
        std::istringstream san_flags(REX_NATIVE_SANITIZER_FLAGS);
        for (std::string arg; san_flags >> arg;) argv.push_back(std::move(arg));
    }
#endif
    fs::path source_include = fs::absolute("src");
    fs::path self_exe = rex::platform::executable_path();
    std::vector<fs::path> search_roots;
    auto add_ancestor_roots = [&search_roots](fs::path path) {
        std::error_code ec;
        path = fs::weakly_canonical(path, ec);
        if (ec) return;
        while (!path.empty()) {
            search_roots.push_back(path);
            fs::path parent = path.parent_path();
            if (parent == path) break;
            path = std::move(parent);
        }
    };
    add_ancestor_roots(fs::current_path());
    if (!self_exe.empty()) add_ancestor_roots(self_exe.parent_path());
    for (const auto& root : search_roots) {
        std::error_code ec;
        fs::path candidate = root / "src";
        if (fs::is_regular_file(candidate / "vm" / "bytecode.hpp", ec)) {
            source_include = std::move(candidate);
            break;
        }
    }
    argv.insert(argv.end(), {"-std=c++20", "-O2", "-I" + source_include.string(), tmp_cpp.string()});

    // Prefer the CMake static core; retain the legacy object layout as a
    // fallback for Makefile builds.
    size_t objs_added = 0;
    bool linked_core_library = false;
    std::vector<fs::path> core_candidates;
    if (!self_exe.empty()) {
        core_candidates.push_back(self_exe.parent_path() / "librex_core.a");
        core_candidates.push_back(self_exe.parent_path() / "rex_core.lib");
    }
    for (const auto& root : search_roots) {
        core_candidates.push_back(root / "build-cmake" / "librex_core.a");
        core_candidates.push_back(root / "build" / "librex_core.a");
        core_candidates.push_back(root / "build-cmake" / "rex_core.lib");
        core_candidates.push_back(root / "build" / "rex_core.lib");
    }
    for (const fs::path& candidate : core_candidates) {
        std::error_code ec;
        if (fs::is_regular_file(candidate, ec)) {
            argv.push_back(candidate.string());
            linked_core_library = true;
            break;
        }
    }
    if (!linked_core_library) {
        for (const char* group : {"frontend", "platform", "runtime", "vm", "pkg"}) {
            fs::path dir = fs::path("build") / group;
            std::error_code ec;
            if (!fs::is_directory(dir, ec)) continue;
            std::vector<std::string> found;
            for (const auto& entry : fs::directory_iterator(dir, ec)) {
                if (entry.is_regular_file() && entry.path().extension() == ".o") {
                    found.push_back(entry.path().string());
                }
            }
            std::sort(found.begin(), found.end());
            for (const auto& f : found) { argv.push_back(f); ++objs_added; }
        }
    }

    argv.insert(argv.end(), {"-o", out_bin});
#if defined(REX_OPENSSL_SSL_LINKER_FILE) && defined(REX_OPENSSL_CRYPTO_LINKER_FILE)
    argv.insert(argv.end(), {REX_OPENSSL_SSL_LINKER_FILE, REX_OPENSSL_CRYPTO_LINKER_FILE});
#else
    argv.insert(argv.end(), {"-lssl", "-lcrypto"});
#endif
#if defined(REX_OPENSSL_NATIVE_EXTRA_LINK_FLAGS)
    std::istringstream extra_link_flags(REX_OPENSSL_NATIVE_EXTRA_LINK_FLAGS);
    for (std::string arg; extra_link_flags >> arg;) argv.push_back(std::move(arg));
#endif
    if (rex::platform::os_info().kind == rex::platform::OsKind::Windows) {
        argv.insert(argv.end(), {"-lws2_32", "-lshell32", "-ladvapi32", "-static-libgcc", "-static-libstdc++"});
    } else {
        argv.insert(argv.end(), {"-lpthread", "-ldl"});
    }

    rex::platform::ProcessResult rc;
    if (!linked_core_library && objs_added == 0) {
        rc.error = "no object files found under build/{frontend,platform,runtime,vm,pkg}";
    } else {
        rc = rex::platform::run_process(argv);
    }

    fs::remove_all(tmp_dir);
    if (!rc.started || !rc.exited || rc.exit_code != 0) {
        std::cerr << "error: native build failed";
        if (!rc.error.empty()) std::cerr << ": " << rc.error;
        std::cerr << "\n";
        if (!linked_core_library && objs_added == 0) {
            std::cerr << "  hint: build the runtime objects first (cmake --build build-cmake), "
                         "or use 'rex compile' to produce a .rexc\n";
        }
        return 1;
    }
    std::cout << "Built standalone native executable: " << out_bin << "\n";
    return 0;
}

} // namespace

int rex_main_impl(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string cmd = argv[1];
    if (cmd == "help" || cmd == "--help" || cmd == "-h") {
        print_usage();
        return 0;
    }
    if (cmd == "version" || cmd == "--version" || cmd == "-v") {
        return cmd_version();
    }
    if (cmd == "lsp") {
        return cmd_lsp();
    }
    if (cmd == "publish") {
        return cmd_publish();
    }
    if (cmd == "new") {
        if (argc < 3) {
            std::cerr << "error: 'rex new' requires a project name\n";
            return 1;
        }
        return cmd_new(argv[2]);
    }
    if (cmd == "fmt") {
        if (argc < 3) { std::cerr << "error: 'rex fmt' requires a file path\n"; return 1; }
        return cmd_fmt(argv[2]);
    }
    if (cmd == "doc") {
        if (argc < 3) { std::cerr << "error: 'rex doc' requires a file path\n"; return 1; }
        return cmd_doc(argv[2]);
    }
    if (cmd == "lint") {
        if (argc < 3) { std::cerr << "error: 'rex lint' requires a file path\n"; return 1; }
        return cmd_lint(argv[2]);
    }

    // Package manager subcommands
    try {
        if (cmd == "init") {
            rex::PackageManager pm(".");
            return pm.cmd_init(argc >= 3 ? argv[2] : "");
        }
        if (cmd == "add") {
            if (argc < 3) { std::cerr << "error: 'rex add' requires a package name\n"; return 1; }
            rex::PackageManager pm(".");
            return pm.cmd_add(argv[2], argc >= 4 ? argv[3] : "");
        }
        if (cmd == "remove") {
            if (argc < 3) { std::cerr << "error: 'rex remove' requires a package name\n"; return 1; }
            rex::PackageManager pm(".");
            return pm.cmd_remove(argv[2]);
        }
        if (cmd == "install") {
            rex::PackageManager pm(".");
            return pm.cmd_install();
        }
        if (cmd == "update") {
            rex::PackageManager pm(".");
            return pm.cmd_update();
        }
        if (cmd == "list") {
            rex::PackageManager pm(".");
            return pm.cmd_list();
        }
        if (cmd == "search") {
            if (argc < 3) { std::cerr << "error: 'rex search' requires a query\n"; return 1; }
            rex::PackageManager pm(".");
            return pm.cmd_search(argv[2]);
        }
        if (cmd == "info") {
            if (argc < 3) { std::cerr << "error: 'rex info' requires a package name\n"; return 1; }
            rex::PackageManager pm(".");
            return pm.cmd_info(argv[2]);
        }
    } catch (const std::exception& ex) {
        std::cerr << "package error: " << ex.what() << "\n";
        return 1;
    }

    if (cmd == "compile") {
        if (argc < 3) { std::cerr << "error: 'rex compile' requires a <.rex> file path\n"; return 1; }
        std::string path = argv[2];
        std::string out_path = (argc >= 5 && std::string(argv[3]) == "-o") ? argv[4] : ((argc >= 4) ? argv[3] : (path + "c"));
        rex::DiagnosticEngine diags;
        rex::ModuleGraph graph;
        if (compile_frontend(path, diags, graph, true) != 0) return 1;
        try {
            rex::BytecodeCompiler bc_comp;
            rex::BytecodeProgram prog = bc_comp.compile_graph(graph);
            rex::save_rexc(prog, out_path);
            std::cout << "Compiled " << path << " -> " << out_path
                      << " (" << prog.code.size() << " ops, folded_constants=" << prog.folded_constants
                      << ", eliminated_dead_ops=" << prog.eliminated_dead_ops << ")\n";
            return 0;
        } catch (const std::exception& ex) {
            std::cerr << "bytecode error: " << ex.what() << "\n";
            return 1;
        }
    }

    if (cmd == "build") {
        if (argc < 3) { std::cerr << "error: 'rex build' requires a <.rex> file path\n"; return 1; }
        std::string path = argv[2];
        std::string out_bin = (argc >= 5 && std::string(argv[3]) == "-o") ? argv[4] : ((argc >= 4) ? argv[3] : fs::path(path).stem().string());
        return cmd_build_native(path, out_bin);
    }

    if (cmd == "vm" || cmd == "debug") {
        std::string path;
        std::optional<uint32_t> max_depth;
        std::optional<size_t> max_steps;
        if (int rc = parse_exec_args(argc, argv, cmd, path, max_depth, true, &max_steps, true); rc != 0) return rc;
        // REX-v4.1.0 P1.3: error boundary.
        try {
            rex::BytecodeProgram prog;
            if (fs::path(path).extension() == ".rexc") {
                prog = rex::load_rexc(path);
            } else {
                rex::DiagnosticEngine diags;
                rex::ModuleGraph graph;
                if (compile_frontend(path, diags, graph, true) != 0) return 1;
                rex::BytecodeCompiler bc_comp;
                prog = bc_comp.compile_graph(graph);
            }
            std::string verr;
            if (!rex::validate_bytecode(prog, verr)) {
                std::cerr << "error: invalid bytecode: " << verr << "\n";
                return 1;
            }
            rex::BytecodeVM vm(std::cout);
            if (max_depth) vm.set_max_call_depth(*max_depth);
            if (max_steps) vm.set_max_instructions(*max_steps);
            if (cmd == "debug") vm.execute_debug(prog, std::cin, std::cout);
            else vm.execute(prog);
            return 0;
        } catch (const rex::RuntimeError& e) {
            std::cout.flush();
            std::cerr << "runtime error";
            if (!e.span.file.empty()) {
                std::cerr << " (" << e.span.file << ":" << e.span.line << ":" << e.span.column << ")";
            }
            std::cerr << ": " << e.what() << "\n";
            return 1;
        } catch (const std::exception& e) {
            std::cerr << "error: " << e.what() << "\n";
            return 1;
        }
    }

    if (cmd == "check" || cmd == "ast" || cmd == "run" || cmd == "profile") {
        std::string path;
        std::optional<uint32_t> max_depth;
        const bool allow_depth = (cmd == "run" || cmd == "profile");
        if (int rc = parse_exec_args(argc, argv, cmd, path, max_depth, allow_depth); rc != 0) return rc;
        rex::DiagnosticEngine diags;
        rex::ModuleGraph graph;
        if (compile_frontend(path, diags, graph, cmd != "ast") != 0) {
            return 1;
        }
        if (cmd == "ast") {
            if (graph.entry) std::cout << rex::dump_ast(graph.entry->program);
            return 0;
        }
        if (cmd == "check") {
            std::cout << "OK: " << path << " (" << graph.topo_order.size() << " module(s), "
                      << (graph.entry ? graph.entry->program.statements.size() : 0)
                      << " top-level statements)\n";
            return 0;
        }
        try {
            rex::rex_reset_peak_tensor_bytes();
            rex::Interpreter interp(std::cout);
            if (max_depth) interp.set_max_call_depth(*max_depth);
            if (cmd == "profile") interp.set_profiling(true);
            auto t_start = std::chrono::steady_clock::now();
            interp.execute_graph(graph);
            auto t_end = std::chrono::steady_clock::now();
            if (cmd == "profile") {
                double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
                std::cout << "\n--- REX Profiler Summary ---\n";
                std::cout << "Total wall time: " << std::fixed << std::setprecision(3) << total_ms << " ms\n";
                std::cout << "Peak tensor memory: " << rex::rex_peak_tensor_bytes() << " bytes\n";
                std::cout << "Live tensor memory at exit: " << rex::rex_live_tensor_bytes() << " bytes\n";
                std::vector<std::pair<std::string, rex::Interpreter::ProfileEntry>> rows(
                    interp.profile_data().begin(), interp.profile_data().end());
                std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
                    return a.second.total_ms > b.second.total_ms;
                });
                for (const auto& [fn, pe] : rows) {
                    std::cout << "  " << std::left << std::setw(24) << fn
                              << " calls=" << std::setw(6) << pe.calls
                              << " total=" << std::fixed << std::setprecision(3) << pe.total_ms << " ms\n";
                }
            }
            return 0;
        } catch (const rex::RuntimeError& ex) {
            std::cout.flush();
            std::cerr << "runtime error";
            if (!ex.span.file.empty()) {
                std::cerr << " (" << ex.span.file << ":" << ex.span.line << ":" << ex.span.column << ")";
            }
            std::cerr << ": " << ex.what() << "\n";
            return 1;
        } catch (const std::exception& ex) {
            std::cerr << "runtime error: " << ex.what() << "\n";
            return 1;
        }
    }

    std::cerr << "error: unknown command '" << cmd << "'\n";
    print_usage();
    return 1;
}

int main(int argc, char** argv) {
    try {
        return rex_main_impl(argc, argv);
    } catch (const std::bad_alloc&) {
        std::cout.flush();
        std::cerr << "runtime error: out of memory\n";
        return 1;
    } catch (const std::exception& ex) {
        std::cout.flush();
        std::cerr << "fatal error: " << ex.what() << "\n";
        return 1;
    }
}

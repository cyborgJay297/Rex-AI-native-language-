#include "frontend/module.hpp"

#include "frontend/lexer.hpp"
#include "frontend/parser.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace rex {

namespace {

bool read_file_text(const fs::path& p, std::string& out) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec) || ec) return false;
    std::ifstream in(p);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

std::string resolve_import_path(const std::string& importer_canonical, const std::string& raw_import) {
    fs::path base = fs::path(importer_canonical).parent_path();
    fs::path candidate = base / raw_import;
    if (!fs::exists(candidate) && candidate.extension().empty()) {
        fs::path with_ext = candidate;
        with_ext += ".rex";
        if (fs::exists(with_ext)) {
            candidate = with_ext;
        }
    }
    std::error_code ec;
    fs::path canon = fs::weakly_canonical(candidate, ec);
    return ec ? candidate.lexically_normal().string() : canon.string();
}

} // namespace

ModuleLoader::ModuleLoader(DiagnosticEngine& diags) : diags_(diags) {}

ModuleGraph ModuleLoader::load_file(const std::string& entry_path) {
    ModuleGraph graph;
    std::vector<std::string> stack;
    std::error_code ec;
    fs::path canon = fs::weakly_canonical(fs::path(entry_path), ec);
    std::string canon_str = ec ? entry_path : canon.string();
    graph.entry = load_recursive(canon_str, entry_path, SourceSpan{entry_path, 1, 1, 1}, graph, stack);
    return graph;
}

ModuleGraph ModuleLoader::load_source(const std::string& virtual_path, const std::string& source) {
    ModuleGraph graph;
    std::vector<std::string> stack;
    std::error_code ec;
    fs::path canon = fs::weakly_canonical(fs::path(virtual_path), ec);
    std::string canon_str = ec ? virtual_path : canon.string();
    graph.entry = parse_and_register(canon_str, virtual_path, source, graph, stack);
    return graph;
}

ModuleUnit* ModuleLoader::load_recursive(const std::string& canonical_path,
                                         const std::string& display_path,
                                         const SourceSpan& import_span,
                                         ModuleGraph& graph,
                                         std::vector<std::string>& stack) {
    auto existing = graph.modules.find(canonical_path);
    if (existing != graph.modules.end()) {
        return existing->second.get();
    }

    if (std::find(stack.begin(), stack.end(), canonical_path) != stack.end()) {
        std::ostringstream cycle;
        for (const auto& s : stack) {
            cycle << fs::path(s).filename().string() << " -> ";
        }
        cycle << fs::path(canonical_path).filename().string();
        diags_.error("E2101", "Circular import detected: " + cycle.str(), import_span);
        return nullptr;
    }

    std::string source;
    if (!read_file_text(fs::path(canonical_path), source)) {
        diags_.error("E2102", "Cannot find imported module '" + display_path + "'", import_span);
        return nullptr;
    }

    return parse_and_register(canonical_path, display_path, source, graph, stack);
}

ModuleUnit* ModuleLoader::parse_and_register(const std::string& canonical,
                                             const std::string& display_path,
                                             const std::string& source,
                                             ModuleGraph& graph,
                                             std::vector<std::string>& stack) {
    stack.push_back(canonical);

    diags_.set_source(display_path, source);
    Lexer lexer(display_path, source, diags_);
    auto tokens = lexer.tokenize();
    Parser parser(std::move(tokens), diags_);
    Program prog = parser.parse();

    auto unit = std::make_unique<ModuleUnit>();
    unit->canonical_path = canonical;
    unit->display_path = display_path;
    unit->program = std::move(prog);
    ModuleUnit* raw_ptr = unit.get();

    // Resolve imports before pushing to topo_order
    for (const auto& stmt : raw_ptr->program.statements) {
        if (auto* imp = dynamic_cast<const ImportStmt*>(stmt.get())) {
            std::string target_canon = resolve_import_path(canonical, imp->path);
            ModuleUnit* dep = load_recursive(target_canon, imp->path, imp->span, graph, stack);
            if (dep) {
                graph.import_targets[imp] = dep;
            }
        }
    }

    stack.pop_back();
    graph.modules[canonical] = std::move(unit);
    graph.topo_order.push_back(raw_ptr);
    return raw_ptr;
}

} // namespace rex

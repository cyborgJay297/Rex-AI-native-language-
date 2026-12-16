#pragma once

#include "frontend/ast.hpp"
#include "frontend/diagnostics.hpp"
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rex {

struct ModuleUnit {
    std::string canonical_path;
    std::string display_path;
    Program program;
};

struct ModuleGraph {
    ModuleUnit* entry = nullptr;
    std::unordered_map<std::string, std::unique_ptr<ModuleUnit>> modules;
    std::unordered_map<const ImportStmt*, ModuleUnit*> import_targets;
    std::vector<ModuleUnit*> topo_order;
};

class ModuleLoader {
public:
    explicit ModuleLoader(DiagnosticEngine& diags);

    ModuleGraph load_file(const std::string& entry_path);
    ModuleGraph load_source(const std::string& virtual_path, const std::string& source);

private:
    ModuleUnit* load_recursive(const std::string& path,
                               const std::string& display_path,
                               const SourceSpan& import_span,
                               ModuleGraph& graph,
                               std::vector<std::string>& stack);

    ModuleUnit* parse_and_register(const std::string& canonical,
                                   const std::string& display_path,
                                   const std::string& source,
                                   ModuleGraph& graph,
                                   std::vector<std::string>& stack);

    DiagnosticEngine& diags_;
};

} // namespace rex

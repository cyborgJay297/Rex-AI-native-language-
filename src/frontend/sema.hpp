#pragma once

#include "frontend/ast.hpp"
#include "frontend/diagnostics.hpp"
#include "frontend/module.hpp"
#include "frontend/types.hpp"
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace rex {

struct Symbol {
    std::string name;
    TypePtr type;
    bool is_mutable = false;
    bool is_builtin = false;
    const FnDecl* fn_decl = nullptr;
    SourceSpan span;
    const ModuleUnit* origin_module = nullptr;
    bool is_const = false;
};

class SemaScope : public std::enable_shared_from_this<SemaScope> {
public:
    explicit SemaScope(std::shared_ptr<SemaScope> parent = nullptr)
        : parent_(std::move(parent)) {}

    bool define(const Symbol& sym);
    const Symbol* lookup(const std::string& name) const;
    const Symbol* lookup_local(const std::string& name) const;
    const std::unordered_map<std::string, Symbol>& symbols() const { return symbols_; }

private:
    std::shared_ptr<SemaScope> parent_;
    std::unordered_map<std::string, Symbol> symbols_;
};

class SemanticAnalyzer {
public:
    explicit SemanticAnalyzer(DiagnosticEngine& diags);

    void analyze(const Program& program);
    void analyze_graph(const ModuleGraph& graph);

private:
    void init_builtins(std::shared_ptr<SemaScope> scope);
    void analyze_module(const ModuleUnit* unit,
                        const ModuleGraph* graph,
                        std::unordered_map<const ModuleUnit*, std::vector<Symbol>>& exports);

    void predeclare_types_and_functions(const std::vector<StmtPtr>& stmts, std::shared_ptr<SemaScope> scope);
    void check_stmt(const Stmt* stmt,
                    std::shared_ptr<SemaScope> scope,
                    const ModuleGraph* graph,
                    const std::unordered_map<const ModuleUnit*, std::vector<Symbol>>* exports);
    void check_block(const BlockStmt* block, std::shared_ptr<SemaScope> scope);
    TypePtr check_expr(const Expr* expr, std::shared_ptr<SemaScope> scope);
    TypePtr check_call_args(const TypePtr& fn_type,
                            const FnDecl* fn_decl,
                            const std::string& fn_name,
                            const std::vector<TypePtr>& arg_types,
                            const std::vector<CallArg>& raw_args,
                            const SourceSpan& span);

    bool definitely_returns(const Stmt* stmt) const;

    DiagnosticEngine& diags_;
    TypePtr current_return_type_;
    std::string current_fn_name_;
    bool in_function_ = false;
    int loop_depth_ = 0;
    std::unordered_map<std::string, TypePtr> user_types_;
};

} // namespace rex

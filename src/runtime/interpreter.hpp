#pragma once

#include "frontend/ast.hpp"
#include "frontend/module.hpp"
#include "runtime/value.hpp"
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace rex {

struct RuntimeError : std::runtime_error {
    SourceSpan span;
    RuntimeError(const std::string& msg, SourceSpan sp = {})
        : std::runtime_error(msg), span(std::move(sp)) {}
};

class Environment : public std::enable_shared_from_this<Environment> {
public:
    explicit Environment(std::shared_ptr<Environment> parent = nullptr)
        : parent_(std::move(parent)) {}

    struct Binding {
        Value value;
        bool is_mutable;
        bool is_const = false;
    };

    void define(const std::string& name, Value val, bool is_mutable, bool is_const = false);
    Value get(const std::string& name, const SourceSpan& span) const;
    void assign(const std::string& name, Value val, const SourceSpan& span);
    std::shared_ptr<Environment> parent() const { return parent_; }
    const std::unordered_map<std::string, Binding>& bindings() const { return bindings_; }
    void clear() { bindings_.clear(); }
    void clear_all() { bindings_.clear(); parent_.reset(); }

private:
    std::shared_ptr<Environment> parent_;
    std::unordered_map<std::string, Binding> bindings_;
};

class Interpreter {
public:
    static constexpr uint32_t kDefaultMaxCallDepth = 64;
    static constexpr uint32_t kMaxCallDepth = 256;
    explicit Interpreter(std::ostream& out = std::cout);
    ~Interpreter();

    void execute(const Program& program);
    void execute_graph(const ModuleGraph& graph);
    const std::vector<std::string>& declared_models() const { return declared_models_; }
    const std::vector<std::string>& declared_datasets() const { return declared_datasets_; }

    struct ProfileEntry { size_t calls = 0; double total_ms = 0.0; };
    void set_profiling(bool enabled) { profiling_ = enabled; }
    const std::unordered_map<std::string, ProfileEntry>& profile_data() const { return profile_data_; }

private:
    void register_builtins();
    void exec_stmt(const Stmt* stmt, std::shared_ptr<Environment> env);
    void exec_block(const BlockStmt* block, std::shared_ptr<Environment> env);
    Value eval_expr(const Expr* expr, std::shared_ptr<Environment> env);
    Value call_function(const FunctionValue& fn, const std::vector<Value>& args, const SourceSpan& span);

    // REX-v4.1.0 P1.4: recursion guard. v4.0.0 recursed on the C++ call stack
    // without any limit, so both unbounded recursion and a merely deep (1000
    // frame) program died with STATUS_STACK_OVERFLOW (0xC00000FD) -- a process
    // abort the interpreter could not report. We now track logical depth and
    // raise a catchable RuntimeError instead.
    //
    // Keep an absolute cap because each interpreted call consumes native stack.
    uint32_t max_call_depth_ = kDefaultMaxCallDepth;
    uint32_t call_depth_ = 0;

public:
    // Callers can raise the default only within the stack-safe bound.
    void set_max_call_depth(uint32_t depth) {
        if (depth == 0 || depth > kMaxCallDepth) {
            throw std::invalid_argument("max call depth must be between 1 and " +
                                        std::to_string(kMaxCallDepth));
        }
        max_call_depth_ = depth;
    }
    uint32_t max_call_depth() const { return max_call_depth_; }

private:
    std::ostream& out_;
    std::shared_ptr<Environment> globals_;
    std::vector<std::string> declared_models_;
    std::vector<std::string> declared_datasets_;
    bool profiling_ = false;
    std::unordered_map<std::string, ProfileEntry> profile_data_;
};

// Shared declarative ML helpers used by both the tree-walk interpreter and the
// bytecode VM so `model`, `dataset`, and `train` behave identically across backends.
ModelPtr build_declarative_model(const std::string& name,
                                 const std::vector<std::pair<std::string, std::vector<Value>>>& layers,
                                 const SourceSpan& span = {});

DatasetPtr build_declarative_dataset(const std::string& name,
                                     const std::vector<std::pair<std::string, Value>>& props,
                                     const SourceSpan& span = {});

void run_declarative_train(const std::string& model_name,
                           const std::string& dataset_name,
                           const Value& model_val,
                           const Value& dataset_val,
                           const std::vector<std::pair<std::string, Value>>& config,
                           const SourceSpan& span = {});

} // namespace rex

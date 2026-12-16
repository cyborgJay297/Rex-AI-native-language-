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
    };

    void define(const std::string& name, Value val, bool is_mutable);
    Value get(const std::string& name, const SourceSpan& span) const;
    void assign(const std::string& name, Value val, const SourceSpan& span);
    const std::unordered_map<std::string, Binding>& bindings() const { return bindings_; }

private:
    std::shared_ptr<Environment> parent_;
    std::unordered_map<std::string, Binding> bindings_;
};

class Interpreter {
public:
    explicit Interpreter(std::ostream& out = std::cout);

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
    // The default is *measured*, not guessed: on Windows 11 x64 this interpreter
    // exhausts the real C++ stack between 600 (ok) and 700 (STATUS_STACK_OVERFLOW)
    // nested frames. 400 leaves ~40% headroom for recursive builtins while still
    // being far more depth than any shipped example uses. Raise it with
    // `rex run app.rex --max-depth=N`; values near the measured ceiling will
    // still fault, because the OS stack is finite.
    static constexpr uint32_t kDefaultMaxCallDepth = 400;
    uint32_t max_call_depth_ = kDefaultMaxCallDepth;
    uint32_t call_depth_ = 0;

public:
    // 0 disables the guard (not recommended). Explicit so callers can trade
    // safety for depth; the CLI exposes this as --max-depth.
    void set_max_call_depth(uint32_t depth) { max_call_depth_ = depth; }
    uint32_t max_call_depth() const { return max_call_depth_; }

private:
    std::ostream& out_;
    std::shared_ptr<Environment> globals_;
    std::vector<std::string> declared_models_;
    std::vector<std::string> declared_datasets_;
    bool profiling_ = false;
    std::unordered_map<std::string, ProfileEntry> profile_data_;
};

} // namespace rex

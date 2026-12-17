#include "vm/compiler.hpp"
#include "runtime/int_math.hpp"

#include <cmath>
#include <stdexcept>
#include <unordered_set>
#include <variant>

namespace rex {

namespace {

struct ConstVal {
    enum class Kind { None, Int, Float, Bool, Str };
    Kind kind = Kind::None;
    int64_t i = 0;
    double f = 0.0;
    bool b = false;
    std::string s;
};

ConstVal try_eval_const(const Expr* e) {
    if (!e) return {};
    if (auto* il = dynamic_cast<const IntLitExpr*>(e)) return {ConstVal::Kind::Int, il->value, 0.0, false, ""};
    if (auto* fl = dynamic_cast<const FloatLitExpr*>(e)) return {ConstVal::Kind::Float, 0, fl->value, false, ""};
    if (auto* bl = dynamic_cast<const BoolLitExpr*>(e)) return {ConstVal::Kind::Bool, 0, 0.0, bl->value, ""};
    if (auto* sl = dynamic_cast<const StringLitExpr*>(e)) return {ConstVal::Kind::Str, 0, 0.0, false, sl->value};
    if (auto* un = dynamic_cast<const UnaryExpr*>(e)) {
        auto v = try_eval_const(un->operand.get());
        if (un->op == "-" && v.kind == ConstVal::Kind::Int) {
            int64_t result = 0;
            if (checked_i64_neg(v.i, result)) return {ConstVal::Kind::Int, result, 0.0, false, ""};
            return {};
        }
        if (un->op == "-" && v.kind == ConstVal::Kind::Float) return {ConstVal::Kind::Float, 0, -v.f, false, ""};
        if (un->op == "!" && v.kind == ConstVal::Kind::Bool) return {ConstVal::Kind::Bool, 0, 0.0, !v.b, ""};
    }
    if (auto* bin = dynamic_cast<const BinaryExpr*>(e)) {
        auto l = try_eval_const(bin->left.get());
        auto r = try_eval_const(bin->right.get());
        if (l.kind == ConstVal::Kind::Int && r.kind == ConstVal::Kind::Int) {
            int64_t result = 0;
            if (bin->op == "+" && checked_i64_add(l.i, r.i, result))
                return {ConstVal::Kind::Int, result, 0.0, false, ""};
            if (bin->op == "-" && checked_i64_sub(l.i, r.i, result))
                return {ConstVal::Kind::Int, result, 0.0, false, ""};
            if (bin->op == "*" && checked_i64_mul(l.i, r.i, result))
                return {ConstVal::Kind::Int, result, 0.0, false, ""};
            if (bin->op == "/" && checked_i64_div(l.i, r.i, result))
                return {ConstVal::Kind::Int, result, 0.0, false, ""};
            if (bin->op == "%" && checked_i64_mod(l.i, r.i, result))
                return {ConstVal::Kind::Int, result, 0.0, false, ""};
            if (bin->op == "==") return {ConstVal::Kind::Bool, 0, 0.0, l.i == r.i, ""};
            if (bin->op == "!=") return {ConstVal::Kind::Bool, 0, 0.0, l.i != r.i, ""};
            if (bin->op == "<") return {ConstVal::Kind::Bool, 0, 0.0, l.i < r.i, ""};
            if (bin->op == "<=") return {ConstVal::Kind::Bool, 0, 0.0, l.i <= r.i, ""};
            if (bin->op == ">") return {ConstVal::Kind::Bool, 0, 0.0, l.i > r.i, ""};
            if (bin->op == ">=") return {ConstVal::Kind::Bool, 0, 0.0, l.i >= r.i, ""};
        }
        if ((l.kind == ConstVal::Kind::Float || l.kind == ConstVal::Kind::Int) &&
            (r.kind == ConstVal::Kind::Float || r.kind == ConstVal::Kind::Int) &&
            (l.kind == ConstVal::Kind::Float || r.kind == ConstVal::Kind::Float)) {
            double lv = (l.kind == ConstVal::Kind::Float) ? l.f : static_cast<double>(l.i);
            double rv = (r.kind == ConstVal::Kind::Float) ? r.f : static_cast<double>(r.i);
            if (bin->op == "+") return {ConstVal::Kind::Float, 0, lv + rv, false, ""};
            if (bin->op == "-") return {ConstVal::Kind::Float, 0, lv - rv, false, ""};
            if (bin->op == "*") return {ConstVal::Kind::Float, 0, lv * rv, false, ""};
            if (bin->op == "/" && rv != 0.0) return {ConstVal::Kind::Float, 0, lv / rv, false, ""};
        }
        if (l.kind == ConstVal::Kind::Str && r.kind == ConstVal::Kind::Str && bin->op == "+") {
            return {ConstVal::Kind::Str, 0, 0.0, false, l.s + r.s};
        }
        if (l.kind == ConstVal::Kind::Bool && r.kind == ConstVal::Kind::Bool) {
            if (bin->op == "&&") return {ConstVal::Kind::Bool, 0, 0.0, l.b && r.b, ""};
            if (bin->op == "||") return {ConstVal::Kind::Bool, 0, 0.0, l.b || r.b, ""};
        }
    }
    return {};
}

class CompilerImpl {
public:
    BytecodeProgram prog;
    using NameScope = std::unordered_map<std::string, std::string>;
    std::vector<NameScope> name_scopes_;
    uint64_t binding_seq_ = 0;

    // REX-v4.1.0 P2: loop patch lists. `break` jumps target the end of the
    // innermost enclosing loop; `continue` targets its back-edge. Both are
    // stacks so nested loops compose correctly.
    struct BreakList {
        uint32_t loop_id = 0;
        uint32_t target_scope_depth = 0;
        uint32_t target_handler_depth = 0;
        std::vector<uint32_t> patches;
    };
    struct ContinueTarget {
        uint32_t ip = 0;
        uint32_t target_scope_depth = 0;
        uint32_t target_handler_depth = 0;
    };
    std::vector<BreakList> active_breaks_;
    std::vector<ContinueTarget> active_continues_;
    uint32_t scope_depth_ = 0;
    uint32_t handler_depth_ = 0;
    uint32_t loop_seq_ = 0;
    size_t unmangled_depth_ = 1;

    void emit_pop_scopes_to(uint32_t target_depth, int32_t line) {
        for (uint32_t d = scope_depth_; d > target_depth; --d) {
            emit(OpCode::POP_SCOPE, 0, 0, line);
        }
    }

    void emit_pop_handlers_to(uint32_t target_depth, int32_t line) {
        for (uint32_t d = handler_depth_; d > target_depth; --d) {
            emit(OpCode::TRY_END, 0, 0, line);
        }
    }

    void predeclare_fn_names(const std::vector<StmtPtr>& stmts) {
        if (name_scopes_.empty()) name_scopes_.emplace_back();
        for (const auto& st : stmts) {
            if (auto* fn = dynamic_cast<const FnDecl*>(st.get())) {
                if (name_scopes_.back().find(fn->name) == name_scopes_.back().end()) {
                    declare_name(fn->name);
                }
            }
        }
    }

    std::string declare_name(const std::string& name) {
        if (name_scopes_.empty()) name_scopes_.emplace_back();
        std::string emitted = name_scopes_.size() <= unmangled_depth_
            ? name
            : name + "$" + std::to_string(binding_seq_++);
        name_scopes_.back()[name] = emitted;
        return emitted;
    }

    std::string resolve_name(const std::string& name) const {
        for (auto scope = name_scopes_.rbegin(); scope != name_scopes_.rend(); ++scope) {
            auto it = scope->find(name);
            if (it != scope->end()) return it->second;
        }
        return name;
    }

    uint32_t emit(OpCode op, uint32_t a = 0, uint32_t b = 0, int32_t line = 0) {
        prog.code.push_back({op, a, b, line});
        return static_cast<uint32_t>(prog.code.size() - 1);
    }

    void patch_jump(uint32_t idx, uint32_t target) {
        prog.code[idx].a = target;
    }

    bool emit_const(const ConstVal& c, int32_t line) {
        if (c.kind == ConstVal::Kind::None) return false;
        if (c.kind == ConstVal::Kind::Int) emit(OpCode::LOAD_CONST, prog.add_const_int(c.i), 0, line);
        else if (c.kind == ConstVal::Kind::Float) emit(OpCode::LOAD_CONST, prog.add_const_float(c.f), 0, line);
        else if (c.kind == ConstVal::Kind::Str) emit(OpCode::LOAD_CONST, prog.add_const_str(c.s), 0, line);
        else if (c.kind == ConstVal::Kind::Bool) emit(c.b ? OpCode::LOAD_TRUE : OpCode::LOAD_FALSE, 0, 0, line);
        return true;
    }

    void compile_expr(const Expr* e) {
        if (!e) {
            emit(OpCode::LOAD_NULL);
            return;
        }
        int32_t line = static_cast<int32_t>(e->span.line);

        // Constant folding pass for composite expressions
        if (dynamic_cast<const BinaryExpr*>(e) || dynamic_cast<const UnaryExpr*>(e)) {
            ConstVal folded = try_eval_const(e);
            if (folded.kind != ConstVal::Kind::None) {
                ++prog.folded_constants;
                emit_const(folded, line);
                return;
            }
        }

        if (auto* il = dynamic_cast<const IntLitExpr*>(e)) {
            emit(OpCode::LOAD_CONST, prog.add_const_int(il->value), 0, line);
        } else if (auto* fl = dynamic_cast<const FloatLitExpr*>(e)) {
            emit(OpCode::LOAD_CONST, prog.add_const_float(fl->value), 0, line);
        } else if (auto* sl = dynamic_cast<const StringLitExpr*>(e)) {
            emit(OpCode::LOAD_CONST, prog.add_const_str(sl->value), 0, line);
        } else if (auto* bl = dynamic_cast<const BoolLitExpr*>(e)) {
            emit(bl->value ? OpCode::LOAD_TRUE : OpCode::LOAD_FALSE, 0, 0, line);
        } else if (dynamic_cast<const NullLitExpr*>(e)) {
            emit(OpCode::LOAD_NULL, 0, 0, line);
        } else if (auto* id = dynamic_cast<const IdentExpr*>(e)) {
            emit(OpCode::LOAD_VAR, prog.add_name(resolve_name(id->name)), 0, line);
        } else if (auto* arr = dynamic_cast<const ArrayLitExpr*>(e)) {
            for (const auto& el : arr->elements) compile_expr(el.get());
            emit(OpCode::MAKE_ARRAY, static_cast<uint32_t>(arr->elements.size()), 0, line);
        } else if (auto* mp = dynamic_cast<const MapLitExpr*>(e)) {
            for (const auto& entry : mp->entries) {
                emit(OpCode::LOAD_CONST, prog.add_const_str(entry.key), 0, line);
                compile_expr(entry.value.get());
            }
            emit(OpCode::MAKE_MAP, static_cast<uint32_t>(mp->entries.size()), 0, line);
        } else if (auto* idx = dynamic_cast<const IndexExpr*>(e)) {
            compile_expr(idx->target.get());
            compile_expr(idx->index.get());
            emit(OpCode::INDEX_GET, 0, 0, line);
        } else if (auto* mem = dynamic_cast<const MemberExpr*>(e)) {
            compile_expr(mem->target.get());
            emit(OpCode::MEMBER_GET, prog.add_name(mem->member), 0, line);
        } else if (auto* un = dynamic_cast<const UnaryExpr*>(e)) {
            compile_expr(un->operand.get());
            if (un->op == "-") emit(OpCode::NEG, 0, 0, line);
            else if (un->op == "!") emit(OpCode::NOT, 0, 0, line);
        } else if (auto* bin = dynamic_cast<const BinaryExpr*>(e)) {
            if (bin->op == "&&") {
                compile_expr(bin->left.get());
                emit(OpCode::DUP, 0, 0, line);
                uint32_t jf = emit(OpCode::JUMP_IF_FALSE, 0, 0, line);
                emit(OpCode::POP, 0, 0, line);
                compile_expr(bin->right.get());
                patch_jump(jf, static_cast<uint32_t>(prog.code.size()));
                return;
            }
            if (bin->op == "||") {
                compile_expr(bin->left.get());
                emit(OpCode::DUP, 0, 0, line);
                uint32_t jf = emit(OpCode::JUMP_IF_FALSE, 0, 0, line);
                uint32_t jend = emit(OpCode::JUMP, 0, 0, line);
                patch_jump(jf, static_cast<uint32_t>(prog.code.size()));
                emit(OpCode::POP, 0, 0, line);
                compile_expr(bin->right.get());
                patch_jump(jend, static_cast<uint32_t>(prog.code.size()));
                return;
            }
            compile_expr(bin->left.get());
            compile_expr(bin->right.get());
            if (bin->op == "+") emit(OpCode::ADD, 0, 0, line);
            else if (bin->op == "-") emit(OpCode::SUB, 0, 0, line);
            else if (bin->op == "*") emit(OpCode::MUL, 0, 0, line);
            else if (bin->op == "/") emit(OpCode::DIV, 0, 0, line);
            else if (bin->op == "%") emit(OpCode::MOD, 0, 0, line);
            else if (bin->op == "==") emit(OpCode::EQ, 0, 0, line);
            else if (bin->op == "!=") emit(OpCode::NEQ, 0, 0, line);
            else if (bin->op == "<") emit(OpCode::LT, 0, 0, line);
            else if (bin->op == "<=") emit(OpCode::LE, 0, 0, line);
            else if (bin->op == ">") emit(OpCode::GT, 0, 0, line);
            else if (bin->op == ">=") emit(OpCode::GE, 0, 0, line);
        } else if (auto* call = dynamic_cast<const CallExpr*>(e)) {
            compile_expr(call->callee.get());
            for (const auto& arg : call->args) compile_expr(arg.value.get());
            emit(OpCode::CALL, static_cast<uint32_t>(call->args.size()), 0, line);
        } else if (auto* pipe = dynamic_cast<const PipelineExpr*>(e)) {
            if (auto* rcall = dynamic_cast<const CallExpr*>(pipe->right.get())) {
                compile_expr(rcall->callee.get());
                compile_expr(pipe->left.get());
                for (const auto& arg : rcall->args) compile_expr(arg.value.get());
                emit(OpCode::CALL, static_cast<uint32_t>(rcall->args.size() + 1), 0, line);
            } else {
                compile_expr(pipe->right.get());
                compile_expr(pipe->left.get());
                emit(OpCode::CALL, 1, 0, line);
            }
        } else if (auto* se = dynamic_cast<const StructInitExpr*>(e)) {
            for (const auto& f : se->fields) {
                emit(OpCode::LOAD_CONST, prog.add_const_str(f.name), 0, line);
                compile_expr(f.value.get());
            }
            emit(OpCode::MAKE_STRUCT, prog.add_name(se->struct_name),
                 static_cast<uint32_t>(se->fields.size()), line);
        } else if (auto* ie = dynamic_cast<const InferExpr*>(e)) {
            compile_expr(ie->model.get());
            compile_expr(ie->input.get());
            emit(OpCode::INFER, 0, 0, line);
        } else {
            throw std::runtime_error("BytecodeCompiler: unsupported expression at line " + std::to_string(line));
        }
    }

    // Returns true if block unconditionally returns
    bool compile_block(const BlockStmt* blk) {
        name_scopes_.emplace_back();
        bool terminated = false;
        try {
            predeclare_fn_names(blk->statements);
            for (const auto& st : blk->statements) {
                if (terminated) {
                    ++prog.eliminated_dead_ops;
                    continue;
                }
                if (compile_stmt(st.get())) terminated = true;
            }
        } catch (...) {
            name_scopes_.pop_back();
            throw;
        }
        name_scopes_.pop_back();
        return terminated;
    }

    // Returns true if statement unconditionally returns
    bool compile_stmt(const Stmt* s) {
        if (!s) return false;
        int32_t line = static_cast<int32_t>(s->span.line);

        if (auto* ls = dynamic_cast<const LetStmt*>(s)) {
            compile_expr(ls->initializer.get());
            emit(OpCode::DEFINE_VAR, prog.add_name(declare_name(ls->name)), ls->is_const ? 2u : 0u, line);
        } else if (auto* vs = dynamic_cast<const VarStmt*>(s)) {
            compile_expr(vs->initializer.get());
            emit(OpCode::DEFINE_VAR, prog.add_name(declare_name(vs->name)), 1, line);
        } else if (auto* as = dynamic_cast<const AssignStmt*>(s)) {
            compile_expr(as->value.get());
            emit(OpCode::STORE_VAR, prog.add_name(resolve_name(as->name)), 0, line);
        } else if (auto* ias = dynamic_cast<const IndexAssignStmt*>(s)) {
            compile_expr(ias->target.get());
            compile_expr(ias->index.get());
            compile_expr(ias->value.get());
            emit(OpCode::INDEX_SET, 0, 0, line);
            emit(OpCode::POP, 0, 0, line);
        } else if (auto* ma = dynamic_cast<const MemberAssignStmt*>(s)) {
            compile_expr(ma->target.get());
            compile_expr(ma->value.get());
            emit(OpCode::MEMBER_SET, prog.add_name(ma->member), 0, line);
            emit(OpCode::POP, 0, 0, line);
        } else if (auto* ps = dynamic_cast<const PrintStmt*>(s)) {
            for (const auto& arg : ps->args) compile_expr(arg.get());
            emit(OpCode::PRINT, static_cast<uint32_t>(ps->args.size()), 0, line);
        } else if (auto* es = dynamic_cast<const ExprStmt*>(s)) {
            compile_expr(es->expr.get());
            emit(OpCode::POP, 0, 0, line);
        } else if (auto* rs = dynamic_cast<const ReturnStmt*>(s)) {
            if (rs->value) compile_expr(rs->value.get());
            else emit(OpCode::LOAD_NULL, 0, 0, line);
            emit_pop_handlers_to(0, line);
            emit(OpCode::RETURN, 0, 0, line);
            return true;
        } else if (auto* bs = dynamic_cast<const BlockStmt*>(s)) {
            return compile_block(bs);
        } else if (auto* ifs = dynamic_cast<const IfStmt*>(s)) {
            ConstVal cond_c = try_eval_const(ifs->condition.get());
            if (cond_c.kind == ConstVal::Kind::Bool) {
                ++prog.eliminated_dead_ops;
                if (cond_c.b) {
                    return compile_block(ifs->then_branch.get());
                } else if (ifs->else_branch) {
                    return compile_stmt(ifs->else_branch.get());
                }
                return false;
            }
            compile_expr(ifs->condition.get());
            uint32_t jf = emit(OpCode::JUMP_IF_FALSE, 0, 0, line);
            compile_block(ifs->then_branch.get());
            if (ifs->else_branch) {
                uint32_t jend = emit(OpCode::JUMP, 0, 0, line);
                patch_jump(jf, static_cast<uint32_t>(prog.code.size()));
                compile_stmt(ifs->else_branch.get());
                patch_jump(jend, static_cast<uint32_t>(prog.code.size()));
            } else {
                patch_jump(jf, static_cast<uint32_t>(prog.code.size()));
            }
        } else if (auto* ws = dynamic_cast<const WhileStmt*>(s)) {
            uint32_t loop_start = static_cast<uint32_t>(prog.code.size());
            active_continues_.push_back({loop_start, scope_depth_, handler_depth_});
            active_breaks_.push_back({0, scope_depth_, handler_depth_, {}});
            compile_expr(ws->condition.get());
            uint32_t jf = emit(OpCode::JUMP_IF_FALSE, 0, 0, line);
            compile_block(ws->body.get());
            emit(OpCode::JUMP, loop_start, 0, line);
            const uint32_t while_end = static_cast<uint32_t>(prog.code.size());
            patch_jump(jf, while_end);
            auto breaks = std::move(active_breaks_.back().patches);
            active_breaks_.pop_back();
            active_continues_.pop_back();
            for (uint32_t b : breaks) patch_jump(b, while_end);
        } else if (auto* fs = dynamic_cast<const ForStmt*>(s)) {
            compile_expr(fs->iterable.get());
            name_scopes_.emplace_back();
            const uint32_t my_seq = loop_seq_++;
            const std::string it_name = "$__rex_iterable_" + std::to_string(my_seq);
            const std::string idx_name = "$__rex_index_" + std::to_string(my_seq);
            const std::string loop_var_name = declare_name(fs->var_name);

            emit(OpCode::DEFINE_VAR, prog.add_name(it_name), 1, line);
            emit(OpCode::LOAD_CONST, prog.add_const_int(0), 0, line);
            emit(OpCode::DEFINE_VAR, prog.add_name(idx_name), 1, line);

            const uint32_t loop_top = static_cast<uint32_t>(prog.code.size());
            emit(OpCode::LOAD_VAR, prog.add_name(it_name), 0, line);
            emit(OpCode::LOAD_VAR, prog.add_name(idx_name), 0, line);
            // Flag a=1 pushes an explicit bool `has_more` so `null` elements do not terminate the loop.
            emit(OpCode::ITER_NEXT, 1, 0, line);
            uint32_t jend = emit(OpCode::JUMP_IF_FALSE, 0, 0, line);

            // Each iteration gets its own child Environment so closures created
            // inside the loop capture the iteration's binding instead of sharing one.
            const uint32_t outer_scope_depth = scope_depth_;
            emit(OpCode::PUSH_SCOPE, 0, 0, line);
            ++scope_depth_;
            emit(OpCode::DEFINE_VAR, prog.add_name(loop_var_name), 0, line);
            emit(OpCode::STORE_VAR, prog.add_name(idx_name), 0, line);

            std::vector<uint32_t> breaks;
            active_breaks_.push_back({my_seq, outer_scope_depth, handler_depth_, {}});
            active_continues_.push_back({loop_top, outer_scope_depth, handler_depth_});
            try {
                compile_block(fs->body.get());
            } catch (...) {
                active_breaks_.pop_back();
                active_continues_.pop_back();
                scope_depth_ = outer_scope_depth;
                name_scopes_.pop_back();
                throw;
            }
            breaks = std::move(active_breaks_.back().patches);
            active_breaks_.pop_back();
            active_continues_.pop_back();

            emit(OpCode::POP_SCOPE, 0, 0, line);
            scope_depth_ = outer_scope_depth;
            emit(OpCode::JUMP, loop_top, 0, line);
            const uint32_t loop_end = static_cast<uint32_t>(prog.code.size());
            patch_jump(jend, loop_end);
            for (uint32_t b : breaks) patch_jump(b, loop_end);
            name_scopes_.pop_back();
        } else if (dynamic_cast<const BreakStmt*>(s)) {
            if (active_breaks_.empty()) {
                throw std::runtime_error("BytecodeCompiler: 'break' outside of a loop at line " +
                                         std::to_string(line));
            }
            emit_pop_handlers_to(active_breaks_.back().target_handler_depth, line);
            emit_pop_scopes_to(active_breaks_.back().target_scope_depth, line);
            active_breaks_.back().patches.push_back(emit(OpCode::JUMP, 0, 0, line));
        } else if (dynamic_cast<const ContinueStmt*>(s)) {
            if (active_continues_.empty()) {
                throw std::runtime_error("BytecodeCompiler: 'continue' outside of a loop at line " +
                                         std::to_string(line));
            }
            const auto target = active_continues_.back();
            emit_pop_handlers_to(target.target_handler_depth, line);
            emit_pop_scopes_to(target.target_scope_depth, line);
            emit(OpCode::JUMP, target.ip, 0, line);
        } else if (auto* ms = dynamic_cast<const MatchStmt*>(s)) {
            compile_expr(ms->subject.get());
            name_scopes_.emplace_back();
            emit(OpCode::PUSH_SCOPE, 0, 0, line);
            ++scope_depth_;
            const std::string subj_name = "$__rex_match_" + std::to_string(loop_seq_++);
            emit(OpCode::DEFINE_VAR, prog.add_name(subj_name), 0, line);
            std::vector<uint32_t> end_jumps;
            try {
                for (const auto& arm : ms->arms) {
                    if (arm.is_wildcard) {
                        compile_block(arm.body.get());
                        end_jumps.push_back(emit(OpCode::JUMP, 0, 0, line));
                        break;
                    }
                    emit(OpCode::LOAD_VAR, prog.add_name(subj_name), 0, line);
                    compile_expr(arm.pattern.get());
                    emit(OpCode::EQ, 0, 0, line);
                    uint32_t jnext = emit(OpCode::JUMP_IF_FALSE, 0, 0, line);
                    compile_block(arm.body.get());
                    end_jumps.push_back(emit(OpCode::JUMP, 0, 0, line));
                    patch_jump(jnext, static_cast<uint32_t>(prog.code.size()));
                }
            } catch (...) {
                --scope_depth_;
                name_scopes_.pop_back();
                throw;
            }
            const uint32_t match_end = static_cast<uint32_t>(prog.code.size());
            for (uint32_t j : end_jumps) patch_jump(j, match_end);
            emit(OpCode::POP_SCOPE, 0, 0, line);
            --scope_depth_;
            name_scopes_.pop_back();
        } else if (auto* tc = dynamic_cast<const TryCatchStmt*>(s)) {
            uint32_t try_begin = emit(OpCode::TRY_BEGIN, 0, 0, line);
            ++handler_depth_;
            emit(OpCode::PUSH_SCOPE, 0, 0, line);
            ++scope_depth_;
            bool try_term = false;
            try {
                try_term = compile_block(tc->try_block.get());
            } catch (...) {
                --scope_depth_;
                --handler_depth_;
                throw;
            }
            --scope_depth_;
            --handler_depth_;
            uint32_t jend = 0;
            if (!try_term) {
                emit(OpCode::POP_SCOPE, 0, 0, line);
                emit(OpCode::TRY_END, 0, 0, line);
                jend = emit(OpCode::JUMP, 0, 0, line);
            }
            patch_jump(try_begin, static_cast<uint32_t>(prog.code.size()));
            // On unwind the VM restores the pre-try scope/stack and pushes the error message string.
            emit(OpCode::PUSH_SCOPE, 0, 0, line);
            ++scope_depth_;
            name_scopes_.emplace_back();
            bool catch_term = false;
            try {
                std::string err_emitted = declare_name(tc->err_var);
                emit(OpCode::DEFINE_VAR, prog.add_name(err_emitted), 0, line);
                catch_term = compile_block(tc->catch_block.get());
            } catch (...) {
                name_scopes_.pop_back();
                --scope_depth_;
                throw;
            }
            name_scopes_.pop_back();
            --scope_depth_;
            if (!catch_term) {
                emit(OpCode::POP_SCOPE, 0, 0, line);
            }
            if (!try_term) {
                patch_jump(jend, static_cast<uint32_t>(prog.code.size()));
            }
        } else if (auto* ts = dynamic_cast<const ThrowStmt*>(s)) {
            compile_expr(ts->value.get());
            emit(OpCode::THROW, 0, 0, line);
            return true;
        } else if (auto* fn = dynamic_cast<const FnDecl*>(s)) {
            if (name_scopes_.empty()) name_scopes_.emplace_back();
            std::string emitted_fn_name;
            auto existing = name_scopes_.back().find(fn->name);
            if (existing != name_scopes_.back().end()) emitted_fn_name = existing->second;
            else emitted_fn_name = declare_name(fn->name);

            uint32_t skip_jmp = emit(OpCode::JUMP, 0, 0, 0);
            BcFunction bf;
            bf.name = fn->name;
            name_scopes_.emplace_back();
            for (const auto& p : fn->params) bf.params.push_back(declare_name(p.name));
            bf.entry_ip = static_cast<uint32_t>(prog.code.size());
            auto enclosing_breaks = std::move(active_breaks_);
            auto enclosing_continues = std::move(active_continues_);
            uint32_t enclosing_scope_depth = scope_depth_;
            uint32_t enclosing_handler_depth = handler_depth_;
            active_breaks_.clear();
            active_continues_.clear();
            scope_depth_ = 0;
            handler_depth_ = 0;
            bool ret = false;
            try {
                ret = compile_block(fn->body.get());
            } catch (...) {
                active_breaks_ = std::move(enclosing_breaks);
                active_continues_ = std::move(enclosing_continues);
                scope_depth_ = enclosing_scope_depth;
                handler_depth_ = enclosing_handler_depth;
                name_scopes_.pop_back();
                throw;
            }
            active_breaks_ = std::move(enclosing_breaks);
            active_continues_ = std::move(enclosing_continues);
            scope_depth_ = enclosing_scope_depth;
            handler_depth_ = enclosing_handler_depth;
            name_scopes_.pop_back();
            if (!ret) {
                emit(OpCode::LOAD_NULL, 0, 0, line);
                emit(OpCode::RETURN, 0, 0, line);
            }
            bf.end_ip = static_cast<uint32_t>(prog.code.size());
            uint32_t fn_idx = static_cast<uint32_t>(prog.functions.size());
            prog.functions.push_back(std::move(bf));
            patch_jump(skip_jmp, static_cast<uint32_t>(prog.code.size()));
            emit(OpCode::MAKE_CLOSURE, fn_idx, 0, line);
            emit(OpCode::DEFINE_VAR, prog.add_name(emitted_fn_name), 0, line);
        } else if (dynamic_cast<const StructDecl*>(s)) {
            // Struct layout verified during semantic analysis.
        } else if (auto* en = dynamic_cast<const EnumDecl*>(s)) {
            for (const auto& variant : en->variants) {
                emit(OpCode::LOAD_CONST, prog.add_const_str(variant), 0, line);
            }
            emit(OpCode::MAKE_ENUM, prog.add_name(en->name),
                 static_cast<uint32_t>(en->variants.size()), line);
            emit(OpCode::DEFINE_VAR, prog.add_name(declare_name(en->name)), 0, line);
        } else if (auto* model = dynamic_cast<const ModelDecl*>(s)) {
            BcModel bc_model;
            bc_model.name = model->name;
            for (const auto& layer : model->layers) {
                BcModelLayer bc_layer;
                bc_layer.name = layer.name;
                for (const auto& arg : layer.args) {
                    ConstVal cv = try_eval_const(arg.value.get());
                    if (cv.kind == ConstVal::Kind::Int) bc_layer.int_args.push_back(cv.i);
                    else if (cv.kind == ConstVal::Kind::Float) bc_layer.float_args.push_back(cv.f);
                    else throw std::runtime_error("BytecodeCompiler: model layer '" + layer.name +
                                                  "' arguments must be compile-time numeric values");
                }
                bc_model.layers.push_back(std::move(bc_layer));
            }
            uint32_t model_index = static_cast<uint32_t>(prog.models.size());
            prog.models.push_back(std::move(bc_model));
            emit(OpCode::MODEL_DECL, prog.add_name(declare_name(model->name)), model_index, line);
        } else if (auto* ds = dynamic_cast<const DatasetDecl*>(s)) {
            for (const auto& prop : ds->properties) {
                emit(OpCode::LOAD_CONST, prog.add_const_str(prop.key), 0, line);
                compile_expr(prop.value.get());
            }
            emit(OpCode::DATASET_DECL, prog.add_name(ds->name),
                 static_cast<uint32_t>(ds->properties.size()), line);
            emit(OpCode::DEFINE_VAR, prog.add_name(declare_name(ds->name)), 0, line);
        } else if (auto* tr = dynamic_cast<const TrainStmt*>(s)) {
            emit(OpCode::LOAD_VAR, prog.add_name(resolve_name(tr->model_name)), 0, line);
            emit(OpCode::LOAD_VAR, prog.add_name(resolve_name(tr->dataset_name)), 0, line);
            emit(OpCode::LOAD_CONST, prog.add_const_str(tr->model_name), 0, line);
            emit(OpCode::LOAD_CONST, prog.add_const_str(tr->dataset_name), 0, line);
            for (const auto& cfg : tr->config) {
                emit(OpCode::LOAD_CONST, prog.add_const_str(cfg.key), 0, line);
                compile_expr(cfg.value.get());
            }
            emit(OpCode::TRAIN, static_cast<uint32_t>(tr->config.size()), 0, line);
        } else if (auto* imp = dynamic_cast<const ImportStmt*>(s)) {
            if (imp->alias.has_value()) {
                throw std::runtime_error("BytecodeCompiler: aliased imports ('import ... as " +
                                         *imp->alias + "') require compile_graph at line " +
                                         std::to_string(line));
            }
        } else {
            throw std::runtime_error("BytecodeCompiler: unsupported statement at line " + std::to_string(line));
        }
        return false;
    }
};

} // namespace

BytecodeProgram BytecodeCompiler::compile_program(const Program& prog) {
    CompilerImpl impl;
    impl.prog.version = 3;
    impl.unmangled_depth_ = 1;
    impl.name_scopes_.emplace_back();
    impl.predeclare_fn_names(prog.statements);
    for (const auto& st : prog.statements) {
        impl.compile_stmt(st.get());
    }
    impl.emit(OpCode::HALT);
    return impl.prog;
}

BytecodeProgram BytecodeCompiler::compile_graph(const ModuleGraph& graph) {
    CompilerImpl impl;
    impl.prog.version = 3;
    impl.name_scopes_.emplace_back(); // shared root holding $__rex_mod_<idx> namespaces

    std::vector<const ModuleUnit*> order(graph.topo_order.begin(), graph.topo_order.end());
    if (order.empty()) {
        for (const auto& [mname, mod] : graph.modules) {
            (void)mname;
            order.push_back(mod.get());
        }
    }

    if (order.size() == 1 && graph.import_targets.empty()) {
        impl.unmangled_depth_ = 1;
        const ModuleUnit* mod = order[0];
        impl.predeclare_fn_names(mod->program.statements);
        for (const auto& st : mod->program.statements) {
            if (dynamic_cast<const ImportStmt*>(st.get())) continue;
            impl.compile_stmt(st.get());
        }
        impl.emit(OpCode::HALT);
        return impl.prog;
    }

    impl.unmangled_depth_ = 2;
    struct ExportInfo {
        std::string name;
        bool is_mutable = false;
    };
    std::unordered_map<const ModuleUnit*, size_t> mod_indices;
    std::unordered_map<const ModuleUnit*, std::vector<ExportInfo>> mod_exports;

    for (size_t mi = 0; mi < order.size(); ++mi) {
        const ModuleUnit* mod = order[mi];
        mod_indices[mod] = mi;

        impl.emit(OpCode::PUSH_SCOPE, 0, 0, 0);
        ++impl.scope_depth_;
        impl.name_scopes_.emplace_back();

        // Bind direct and aliased imports from their isolated module namespaces.
        for (const auto& st : mod->program.statements) {
            auto* imp = dynamic_cast<const ImportStmt*>(st.get());
            if (!imp) continue;
            auto tit = graph.import_targets.find(imp);
            if (tit == graph.import_targets.end()) continue;
            const ModuleUnit* dep = tit->second;
            auto mit = mod_indices.find(dep);
            if (mit == mod_indices.end()) continue;
            const std::string ns_var = "$__rex_mod_" + std::to_string(mit->second);
            if (imp->alias) {
                impl.emit(OpCode::LOAD_VAR, impl.prog.add_name(ns_var), 0, 0);
                impl.emit(OpCode::DEFINE_VAR, impl.prog.add_name(impl.declare_name(*imp->alias)), 0, 0);
            } else {
                for (const auto& exp : mod_exports[dep]) {
                    impl.emit(OpCode::LOAD_VAR, impl.prog.add_name(ns_var), 0, 0);
                    impl.emit(OpCode::MEMBER_GET, impl.prog.add_name(exp.name), 0, 0);
                    impl.emit(OpCode::DEFINE_VAR, impl.prog.add_name(impl.declare_name(exp.name)),
                              exp.is_mutable ? 1u : 0u, 0);
                }
            }
        }

        // Compile this module's statements in its isolated environment.
        std::vector<ExportInfo> own_exports;
        std::unordered_set<std::string> seen_exports;
        auto record_export = [&](const std::string& name, bool is_mut) {
            if (seen_exports.insert(name).second) {
                own_exports.push_back({name, is_mut});
            }
        };
        impl.predeclare_fn_names(mod->program.statements);
        for (const auto& st : mod->program.statements) {
            if (dynamic_cast<const ImportStmt*>(st.get())) continue;
            if (auto* s = dynamic_cast<const LetStmt*>(st.get())) record_export(s->name, false);
            else if (auto* s = dynamic_cast<const VarStmt*>(st.get())) record_export(s->name, true);
            else if (auto* s = dynamic_cast<const FnDecl*>(st.get())) record_export(s->name, false);
            else if (auto* s = dynamic_cast<const EnumDecl*>(st.get())) record_export(s->name, false);
            else if (auto* s = dynamic_cast<const ModelDecl*>(st.get())) record_export(s->name, false);
            else if (auto* s = dynamic_cast<const DatasetDecl*>(st.get())) record_export(s->name, false);
            impl.compile_stmt(st.get());
        }

        // Package exports before leaving the module scope so downstream modules
        // can bind them either via `as alias` or directly.
        if (mi + 1 < order.size()) {
            for (const auto& exp : own_exports) {
                impl.emit(OpCode::LOAD_CONST, impl.prog.add_const_str(exp.name), 0, 0);
                impl.emit(OpCode::LOAD_VAR, impl.prog.add_name(exp.name), 0, 0);
            }
            impl.emit(OpCode::MAKE_MODULE, impl.prog.add_name(mod->display_path),
                      static_cast<uint32_t>(own_exports.size()), 0);
        }

        impl.emit(OpCode::POP_SCOPE, 0, 0, 0);
        --impl.scope_depth_;
        impl.name_scopes_.pop_back();

        if (mi + 1 < order.size()) {
            const std::string ns_var = "$__rex_mod_" + std::to_string(mi);
            impl.emit(OpCode::DEFINE_VAR, impl.prog.add_name(ns_var), 0, 0);
            mod_exports[mod] = std::move(own_exports);
        }
    }

    impl.emit(OpCode::HALT);
    return impl.prog;
}

} // namespace rex

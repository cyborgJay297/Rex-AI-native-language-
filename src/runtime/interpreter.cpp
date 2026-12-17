#include <chrono>
#include "runtime/interpreter.hpp"
#include "runtime/gc.hpp"
#include "runtime/int_math.hpp"

#include "runtime/builtins.hpp"
#include "runtime/dataset.hpp"
#include "runtime/nn.hpp"
#include "runtime/tensor.hpp"
#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace rex {

namespace {

struct ReturnSignal {
    Value value;
};

struct BreakSignal {};
struct ContinueSignal {};

struct UserThrowSignal : public RuntimeError {
    UserThrowSignal(std::string msg, SourceSpan sp) : RuntimeError(std::move(msg), std::move(sp)) {}
};

void normalize_function_binding(Value& value, Environment* owner) {
    if (!value.is_function()) return;
    auto& function = std::get<FunctionValue>(value.data);
    if (function.closure.get() == owner) {
        function.weak_closure = function.closure;
        function.closure.reset();
    }
}

void materialize_function_closure(Value& value) {
    if (!value.is_function()) return;
    auto& function = std::get<FunctionValue>(value.data);
    if (!function.closure) function.closure = function.weak_closure.lock();
}

} // namespace

void Environment::define(const std::string& name, Value val, bool is_mutable, bool is_const) {
    normalize_function_binding(val, this);
    const bool may_cycle = value_may_cycle(val);
    bindings_[name] = Binding{std::move(val), is_mutable, is_const};
    if (may_cycle) {
        if (auto self = weak_from_this().lock()) gc_track(self);
    }
}

Value Environment::get(const std::string& name, const SourceSpan& span) const {
    auto it = bindings_.find(name);
    if (it != bindings_.end()) {
        Value value = it->second.value;
        materialize_function_closure(value);
        return value;
    }
    if (parent_) return parent_->get(name, span);
    throw RuntimeError("Undefined identifier '" + name + "'", span);
}

void Environment::assign(const std::string& name, Value val, const SourceSpan& span) {
    auto it = bindings_.find(name);
    if (it != bindings_.end()) {
        if (!it->second.is_mutable) {
            const char* kw = it->second.is_const ? "const" : "let";
            throw RuntimeError(std::string("Cannot reassign immutable binding '") + name + "' (declared with '" + kw + "'; use 'var' for mutable bindings)", span);
        }
        normalize_function_binding(val, this);
        const bool may_cycle = value_may_cycle(val);
        it->second.value = std::move(val);
        if (may_cycle) {
            if (auto self = weak_from_this().lock()) {
                gc_track(self);
                gc_maybe_collect();
            }
        }
        return;
    }
    if (parent_) {
        parent_->assign(name, std::move(val), span);
        return;
    }
    throw RuntimeError("Undefined variable '" + name + "'", span);
}

Interpreter::Interpreter(std::ostream& out)
    : out_(out), globals_(std::make_shared<Environment>()) {
    register_builtins();
}

Interpreter::~Interpreter() {
    if (globals_) {
        globals_->clear_all();
        globals_.reset();
    }
    gc_collect();
}

void Interpreter::register_builtins() {
    register_all_builtins(globals_);
}

void Interpreter::execute(const Program& program) {
    GcExecGuard gc_guard;
    try {
        for (const auto& stmt : program.statements) {
            exec_stmt(stmt.get(), globals_);
        }
    } catch (const UserThrowSignal& u) {
        out_.flush();
        throw RuntimeError(u.what(), u.span);
    }
}

void Interpreter::execute_graph(const ModuleGraph& graph) {
    GcExecGuard gc_guard;
    std::unordered_map<const ModuleUnit*, std::shared_ptr<Environment>> module_envs;
    std::unordered_map<const ModuleUnit*, std::vector<std::string>> module_own_names;
    struct ModuleEnvCleanup {
        std::unordered_map<const ModuleUnit*, std::shared_ptr<Environment>>& envs;
        ~ModuleEnvCleanup() {
            for (auto& [_, env] : envs) {
                if (env) env->clear_all();
            }
        }
    } cleanup{module_envs};

    try {
    for (const ModuleUnit* unit : graph.topo_order) {
        auto mod_env = std::make_shared<Environment>(globals_);
        module_envs[unit] = mod_env;

        // Bind direct imports from their respective isolated module environments
        for (const auto& stmt : unit->program.statements) {
            if (auto* imp = dynamic_cast<const ImportStmt*>(stmt.get())) {
                auto target_it = graph.import_targets.find(imp);
                if (target_it != graph.import_targets.end()) {
                    const ModuleUnit* dep = target_it->second;
                    auto dep_env_it = module_envs.find(dep);
                    if (dep_env_it != module_envs.end()) {
                        const auto& dep_bindings = dep_env_it->second->bindings();
                        if (imp->alias) {
                            auto ns = make_module();
                            ns->name = *imp->alias;
                            for (const auto& exp_name : module_own_names[dep]) {
                                auto b_it = dep_bindings.find(exp_name);
                                if (b_it != dep_bindings.end()) {
                                    Value exp_val = b_it->second.value;
                                    materialize_function_closure(exp_val);
                                    ns->exports[exp_name] = std::move(exp_val);
                                }
                            }
                            mod_env->define(*imp->alias, Value(ns), false);
                        } else {
                            for (const auto& exp_name : module_own_names[dep]) {
                                auto b_it = dep_bindings.find(exp_name);
                                if (b_it != dep_bindings.end()) {
                                    mod_env->define(exp_name, b_it->second.value, b_it->second.is_mutable);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Execute this module's statements in its own isolated environment
        auto& own_names = module_own_names[unit];
        for (const auto& stmt : unit->program.statements) {
            if (dynamic_cast<const ImportStmt*>(stmt.get())) continue;
            if (auto* s = dynamic_cast<const LetStmt*>(stmt.get())) own_names.push_back(s->name);
            else if (auto* s = dynamic_cast<const VarStmt*>(stmt.get())) own_names.push_back(s->name);
            else if (auto* s = dynamic_cast<const FnDecl*>(stmt.get())) own_names.push_back(s->name);
            else if (auto* s = dynamic_cast<const EnumDecl*>(stmt.get())) own_names.push_back(s->name);
            else if (auto* s = dynamic_cast<const ModelDecl*>(stmt.get())) own_names.push_back(s->name);
            else if (auto* s = dynamic_cast<const DatasetDecl*>(stmt.get())) own_names.push_back(s->name);
            exec_stmt(stmt.get(), mod_env);
        }
    }
    } catch (const UserThrowSignal& u) {
        out_.flush();
        throw RuntimeError(u.what(), u.span);
    }
}

void Interpreter::exec_block(const BlockStmt* block, std::shared_ptr<Environment> env) {
    auto local = std::make_shared<Environment>(env);
    for (const auto& stmt : block->statements) {
        exec_stmt(stmt.get(), local);
    }
}

void Interpreter::exec_stmt(const Stmt* stmt, std::shared_ptr<Environment> env) {
    if (auto* s = dynamic_cast<const LetStmt*>(stmt)) {
        Value v = eval_expr(s->initializer.get(), env);
        env->define(s->name, std::move(v), false, s->is_const);
    } else if (auto* s = dynamic_cast<const VarStmt*>(stmt)) {
        Value v = eval_expr(s->initializer.get(), env);
        env->define(s->name, std::move(v), true);
    } else if (auto* s = dynamic_cast<const AssignStmt*>(stmt)) {
        Value v = eval_expr(s->value.get(), env);
        env->assign(s->name, std::move(v), s->span);
    } else if (auto* s = dynamic_cast<const IndexAssignStmt*>(stmt)) {
        Value target = eval_expr(s->target.get(), env);
        Value idx = eval_expr(s->index.get(), env);
        Value val = eval_expr(s->value.get(), env);
        if (target.is_map() && idx.is_string()) {
            auto map_ptr = std::get<MapPtr>(target.data);
            const bool may_cycle = value_may_cycle(val);
            (*map_ptr)[std::get<std::string>(idx.data)] = std::move(val);
            if (may_cycle) {
                gc_track(map_ptr);
                gc_maybe_collect();
            }
        } else if (target.is_array() && idx.is_int()) {
            auto arr_ptr = std::get<ArrayPtr>(target.data);
            int64_t i = idx.as_int();
            if (i < 0 || static_cast<size_t>(i) >= arr_ptr->size()) {
                throw RuntimeError("Array index out of bounds", s->span);
            }
            const bool may_cycle = value_may_cycle(val);
            (*arr_ptr)[static_cast<size_t>(i)] = std::move(val);
            if (may_cycle) {
                gc_track(arr_ptr);
                gc_maybe_collect();
            }
        } else {
            throw RuntimeError("Index assignment requires an array with integer index or a map with string key", s->span);
        }
    } else if (auto* s = dynamic_cast<const MemberAssignStmt*>(stmt)) {
        Value target = eval_expr(s->target.get(), env);
        Value val = eval_expr(s->value.get(), env);
        if (!target.is_struct()) {
            throw RuntimeError("Field assignment requires a struct instance", s->span);
        }
        auto st = std::get<StructPtr>(target.data);
        auto it = st->fields.find(s->member);
        if (it == st->fields.end()) {
            throw RuntimeError("Struct '" + st->type_name + "' has no field '" + s->member + "'", s->span);
        }
        const bool may_cycle = value_may_cycle(val);
        it->second = std::move(val);
        if (may_cycle) {
            gc_track(st);
            gc_maybe_collect();
        }
    } else if (auto* s = dynamic_cast<const BlockStmt*>(stmt)) {
        exec_block(s, env);
    } else if (auto* s = dynamic_cast<const IfStmt*>(stmt)) {
        if (eval_expr(s->condition.get(), env).is_truthy()) {
            exec_block(s->then_branch.get(), env);
        } else if (s->else_branch) {
            exec_stmt(s->else_branch.get(), env);
        }
    } else if (auto* s = dynamic_cast<const WhileStmt*>(stmt)) {
        while (eval_expr(s->condition.get(), env).is_truthy()) {
            try {
                exec_block(s->body.get(), env);
            } catch (const ContinueSignal&) {
                continue;
            } catch (const BreakSignal&) {
                break;
            }
        }
    } else if (auto* s = dynamic_cast<const ForStmt*>(stmt)) {
        Value iterable = eval_expr(s->iterable.get(), env);
        if (!iterable.is_array()) {
            throw RuntimeError("'for ... in' requires an array iterable", s->span);
        }
        const auto& items = *std::get<ArrayPtr>(iterable.data);
        for (const auto& item : items) {
            auto loop_env = std::make_shared<Environment>(env);
            loop_env->define(s->var_name, item, false);
            try {
                for (const auto& body_stmt : s->body->statements) {
                    exec_stmt(body_stmt.get(), loop_env);
                }
            } catch (const ContinueSignal&) {
                continue;
            } catch (const BreakSignal&) {
                break;
            }
        }
    } else if (dynamic_cast<const BreakStmt*>(stmt)) {
        throw BreakSignal{};
    } else if (dynamic_cast<const ContinueStmt*>(stmt)) {
        throw ContinueSignal{};
    } else if (auto* s = dynamic_cast<const MatchStmt*>(stmt)) {
        Value subj = eval_expr(s->subject.get(), env);
        for (const auto& arm : s->arms) {
            if (arm.is_wildcard) {
                exec_block(arm.body.get(), env);
                break;
            }
            Value pat = eval_expr(arm.pattern.get(), env);
            if (values_equal(subj, pat)) {
                exec_block(arm.body.get(), env);
                break;
            }
        }
    } else if (auto* s = dynamic_cast<const TryCatchStmt*>(stmt)) {
        try {
            exec_block(s->try_block.get(), env);
        } catch (const UserThrowSignal& u) {
            auto catch_env = std::make_shared<Environment>(env);
            catch_env->define(s->err_var, Value(std::string(u.what())), false);
            for (const auto& cs : s->catch_block->statements) {
                exec_stmt(cs.get(), catch_env);
            }
        } catch (const RuntimeError& err) {
            auto catch_env = std::make_shared<Environment>(env);
            catch_env->define(s->err_var, Value(std::string(err.what())), false);
            for (const auto& cs : s->catch_block->statements) {
                exec_stmt(cs.get(), catch_env);
            }
        }
    } else if (auto* s = dynamic_cast<const ThrowStmt*>(stmt)) {
        Value v = eval_expr(s->value.get(), env);
        throw UserThrowSignal{v.to_string(), s->span};
    } else if (auto* s = dynamic_cast<const ReturnStmt*>(stmt)) {
        Value v;
        if (s->value) v = eval_expr(s->value.get(), env);
        throw ReturnSignal{std::move(v)};
    } else if (auto* s = dynamic_cast<const PrintStmt*>(stmt)) {
        std::vector<std::string> parts;
        parts.reserve(s->args.size());
        for (const auto& arg : s->args) {
            parts.push_back(eval_expr(arg.get(), env).to_string());
        }
        for (size_t i = 0; i < parts.size(); ++i) {
            if (i > 0) out_ << " ";
            out_ << parts[i];
        }
        out_ << "\n";
    } else if (auto* s = dynamic_cast<const ExprStmt*>(stmt)) {
        eval_expr(s->expr.get(), env);
    } else if (auto* s = dynamic_cast<const FnDecl*>(stmt)) {
        FunctionValue fv;
        fv.name = s->name;
        fv.decl = s;
        fv.closure = env;
        env->define(s->name, Value(fv), false);
    } else if (dynamic_cast<const StructDecl*>(stmt)) {
        // Struct layout verified during semantic analysis
    } else if (auto* en = dynamic_cast<const EnumDecl*>(stmt)) {
        auto ns = make_module();
        ns->name = en->name;
        for (size_t i = 0; i < en->variants.size(); ++i) {
            ns->exports[en->variants[i]] = Value(EnumValue{en->name, en->variants[i], static_cast<int64_t>(i)});
        }
        env->define(en->name, Value(ns), false);
    } else if (dynamic_cast<const ImportStmt*>(stmt)) {
        // Handled by ModuleLoader and execute_graph
    } else if (auto* m = dynamic_cast<const ModelDecl*>(stmt)) {
        declared_models_.push_back(m->name);
        std::vector<std::pair<std::string, std::vector<Value>>> layer_specs;
        layer_specs.reserve(m->layers.size());
        for (const auto& spec : m->layers) {
            std::vector<Value> args;
            args.reserve(spec.args.size());
            for (const auto& arg : spec.args) {
                args.push_back(eval_expr(arg.value.get(), env));
            }
            layer_specs.emplace_back(spec.name, std::move(args));
        }
        env->define(m->name, Value(build_declarative_model(m->name, layer_specs, m->span)), false);
    } else if (auto* ds = dynamic_cast<const DatasetDecl*>(stmt)) {
        declared_datasets_.push_back(ds->name);
        std::vector<std::pair<std::string, Value>> props;
        props.reserve(ds->properties.size());
        for (const auto& prop : ds->properties) {
            props.emplace_back(prop.key, eval_expr(prop.value.get(), env));
        }
        env->define(ds->name, Value(build_declarative_dataset(ds->name, props, ds->span)), false);
    } else if (auto* tr = dynamic_cast<const TrainStmt*>(stmt)) {
        Value mv = env->get(tr->model_name, tr->span);
        Value dv = env->get(tr->dataset_name, tr->span);
        std::vector<std::pair<std::string, Value>> config;
        config.reserve(tr->config.size());
        for (const auto& cfg : tr->config) {
            config.emplace_back(cfg.key, eval_expr(cfg.value.get(), env));
        }
        run_declarative_train(tr->model_name, tr->dataset_name, mv, dv, config, tr->span);
    } else {
        throw RuntimeError("Unsupported statement in runtime", stmt->span);
    }
}

Value Interpreter::call_function(const FunctionValue& fn, const std::vector<Value>& args, const SourceSpan& span) {
    auto t0 = profiling_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    struct ProfGuard {
        bool active;
        std::string name;
        std::chrono::steady_clock::time_point start;
        std::unordered_map<std::string, ProfileEntry>& data;
        ~ProfGuard() {
            if (active) {
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                auto& e = data[name];
                ++e.calls;
                e.total_ms += ms;
            }
        }
    } prof_guard{profiling_, fn.name.empty() ? "<anon>" : fn.name, t0, profile_data_};
    if (fn.native_fn) {
        try {
            return fn.native_fn(args);
        } catch (const RuntimeError&) {
            throw;
        } catch (const std::exception& e) {
            throw RuntimeError(e.what(), span);
        }
    }
    if (!fn.decl) {
        throw RuntimeError("Invalid function object '" + fn.name + "'", span);
    }
    if (args.size() != fn.decl->params.size()) {
        throw RuntimeError(
            "Function '" + fn.name + "' expected " + std::to_string(fn.decl->params.size()) +
            " argument(s), got " + std::to_string(args.size()),
            span
        );
    }
    auto closure = fn.closure ? fn.closure : fn.weak_closure.lock();
    if (!closure) throw RuntimeError("Function closure has expired", span);
    auto fn_env = std::make_shared<Environment>(std::move(closure));
    for (size_t i = 0; i < args.size(); ++i) {
        fn_env->define(fn.decl->params[i].name, args[i], false);
    }

    // REX-v4.1.0 P1.4: bounded recursion. v4.0.0 recursed until the OS killed the
    // process (0xC00000FD). Checking here keeps the guard on the REX call graph
    // only, so C++ helpers that recurse internally are unaffected.
    if (max_call_depth_ != 0 && call_depth_ >= max_call_depth_) {
        throw RuntimeError("Maximum recursion depth of " + std::to_string(max_call_depth_) +
                               " exceeded in '" + (fn.name.empty() ? std::string("<anonymous>") : fn.name) +
                               "' (see --max-depth)",
                           span);
    }
    ++call_depth_;
    struct DepthGuard {
        uint32_t& d;
        ~DepthGuard() { --d; }
    } depth_guard{call_depth_};

    try {
        for (const auto& st : fn.decl->body->statements) {
            exec_stmt(st.get(), fn_env);
        }
    } catch (ReturnSignal& ret) {
        return ret.value;
    }
    return Value{};
}

Value Interpreter::eval_expr(const Expr* expr, std::shared_ptr<Environment> env) {
    if (auto* e = dynamic_cast<const IntLitExpr*>(expr)) {
        return Value(e->value);
    }
    if (auto* e = dynamic_cast<const FloatLitExpr*>(expr)) {
        return Value(e->value);
    }
    if (auto* e = dynamic_cast<const StringLitExpr*>(expr)) {
        return Value(e->value);
    }
    if (auto* e = dynamic_cast<const BoolLitExpr*>(expr)) {
        return Value(e->value);
    }
    if (dynamic_cast<const NullLitExpr*>(expr)) {
        return Value{};
    }
    if (auto* e = dynamic_cast<const IdentExpr*>(expr)) {
        return env->get(e->name, e->span);
    }
    if (auto* e = dynamic_cast<const MapLitExpr*>(expr)) {
        auto mp = make_map();
        for (const auto& kv : e->entries) {
            (*mp)[kv.key] = eval_expr(kv.value.get(), env);
        }
        return Value(mp);
    }
    if (auto* e = dynamic_cast<const ArrayLitExpr*>(expr)) {
        auto vec = make_array();
        vec->reserve(e->elements.size());
        for (const auto& el : e->elements) {
            vec->push_back(eval_expr(el.get(), env));
        }
        return Value(vec);
    }
    if (auto* e = dynamic_cast<const StructInitExpr*>(expr)) {
        auto st = make_struct();
        st->type_name = e->struct_name;
        for (const auto& f : e->fields) {
            st->fields[f.name] = eval_expr(f.value.get(), env);
        }
        return Value(st);
    }
    if (auto* e = dynamic_cast<const MemberExpr*>(expr)) {
        Value target = eval_expr(e->target.get(), env);
        if (target.is_struct()) {
            const auto& st = *std::get<StructPtr>(target.data);
            auto it = st.fields.find(e->member);
            if (it == st.fields.end()) {
                throw RuntimeError("Struct '" + st.type_name + "' has no field '" + e->member + "'", e->span);
            }
            return it->second;
        }
        if (target.is_module()) {
            const auto& mod = *std::get<ModuleNamespacePtr>(target.data);
            auto it = mod.exports.find(e->member);
            if (it == mod.exports.end()) {
                throw RuntimeError("'" + mod.name + "' has no member '" + e->member + "'", e->span);
            }
            return it->second;
        }
        if (target.is_map()) {
            const auto& map_ptr = std::get<MapPtr>(target.data);
            const auto& mp = *map_ptr;
            auto it = mp.find(e->member);
            if (it == mp.end()) {
                std::string kind;
                if (is_result_or_option_map(map_ptr, &kind) &&
                    (e->member == "unwrap" || e->member == "unwrap_or" ||
                     e->member == "is_ok" || e->member == "is_err" ||
                     e->member == "is_some" || e->member == "is_none")) {
                    throw RuntimeError("Type '" + kind + "' has no method '." + e->member +
                                       "()'; call '" + e->member + "(value)' instead", e->span);
                }
                return Value{};
            }
            return it->second;
        }
        throw RuntimeError("Cannot access member '." + e->member + "' on value of type '" + target.type_name() + "'", e->span);
    }
    if (auto* e = dynamic_cast<const IndexExpr*>(expr)) {
        Value target = eval_expr(e->target.get(), env);
        Value idx = eval_expr(e->index.get(), env);
        if (target.is_map() && idx.is_string()) {
            const auto& mp = *std::get<MapPtr>(target.data);
            auto it = mp.find(std::get<std::string>(idx.data));
            if (it == mp.end()) return Value{};
            return it->second;
        }
        if (!target.is_array() || !idx.is_int()) {
            throw RuntimeError("Indexing requires an array with integer index or a map with string key", e->span);
        }
        const auto& vec = *std::get<ArrayPtr>(target.data);
        int64_t i = std::get<int64_t>(idx.data);
        if (i < 0 || static_cast<size_t>(i) >= vec.size()) {
            throw RuntimeError("Array index out of bounds", e->span);
        }
        return vec[static_cast<size_t>(i)];
    }
    if (auto* e = dynamic_cast<const InferExpr*>(expr)) {
        Value mv = eval_expr(e->model.get(), env);
        Value iv = eval_expr(e->input.get(), env);
        if (!mv.is_model() || !iv.is_tensor()) {
            throw RuntimeError("'infer' requires a model and a tensor input", e->span);
        }
        try {
            return Value(std::get<ModelPtr>(mv.data)->forward(std::get<TensorPtr>(iv.data)));
        } catch (const std::exception& err) {
            throw RuntimeError(err.what(), e->span);
        }
    }
    if (auto* e = dynamic_cast<const UnaryExpr*>(expr)) {
        Value v = eval_expr(e->operand.get(), env);
        if (e->op == "!") return Value(!v.is_truthy());
        if (e->op == "-") {
            if (v.is_int()) {
                int64_t result = 0;
                if (!checked_i64_neg(std::get<int64_t>(v.data), result)) {
                    throw RuntimeError("Integer overflow in unary '-'", e->span);
                }
                return Value(result);
            }
            if (v.is_float()) return Value(-std::get<double>(v.data));
            if (v.is_tensor()) return Value(tensor_neg(std::get<TensorPtr>(v.data)));
            throw RuntimeError("Unary '-' requires a numeric or tensor operand", e->span);
        }
    }
    if (auto* e = dynamic_cast<const BinaryExpr*>(expr)) {
        if (e->op == "&&") {
            Value l = eval_expr(e->left.get(), env);
            if (!l.is_truthy()) return Value(false);
            return Value(eval_expr(e->right.get(), env).is_truthy());
        }
        if (e->op == "||") {
            Value l = eval_expr(e->left.get(), env);
            if (l.is_truthy()) return Value(true);
            return Value(eval_expr(e->right.get(), env).is_truthy());
        }

        Value l = eval_expr(e->left.get(), env);
        Value r = eval_expr(e->right.get(), env);

        // Tensor arithmetic (+, -, *, /) including tensor-scalar broadcasting
        if (l.is_tensor() || r.is_tensor()) {
            auto scalar_for = [](const Value& v, DType peer_dt) -> TensorPtr {
                if (!v.is_number()) return nullptr;
                if (v.is_int() && !dtype_is_float(peer_dt)) {
                    DType target = (peer_dt == DType::Bool) ? DType::I64 : peer_dt;
                    return Tensor::full_i64({}, std::get<int64_t>(v.data), target);
                }
                return Tensor::full({}, v.as_double(), DType::F64, false);
            };
            try {
                TensorPtr lt = l.is_tensor() ? std::get<TensorPtr>(l.data)
                             : scalar_for(l, std::get<TensorPtr>(r.data)->dtype);
                TensorPtr rt = r.is_tensor() ? std::get<TensorPtr>(r.data)
                             : scalar_for(r, std::get<TensorPtr>(l.data)->dtype);
                if (lt && rt) {
                    if (e->op == "+") return Value(tensor_add(lt, rt));
                    if (e->op == "-") return Value(tensor_sub(lt, rt));
                    if (e->op == "*") return Value(tensor_mul(lt, rt));
                    if (e->op == "/") return Value(tensor_div(lt, rt));
                }
            } catch (const std::exception& err) {
                throw RuntimeError(err.what(), e->span);
            }
        }

        if (e->op == "+") {
            if (l.is_string() && r.is_string()) {
                return Value(std::get<std::string>(l.data) + std::get<std::string>(r.data));
            }
            if (l.is_int() && r.is_int()) {
                int64_t result = 0;
                if (!checked_i64_add(std::get<int64_t>(l.data), std::get<int64_t>(r.data), result)) {
                    throw RuntimeError("Integer overflow in '+'", e->span);
                }
                return Value(result);
            }
            if (l.is_number() && r.is_number()) {
                return Value(l.as_double() + r.as_double());
            }
            throw RuntimeError("Operator '+' requires two numbers, two strings, or tensors", e->span);
        }
        if (e->op == "-") {
            if (l.is_int() && r.is_int()) {
                int64_t result = 0;
                if (!checked_i64_sub(std::get<int64_t>(l.data), std::get<int64_t>(r.data), result)) {
                    throw RuntimeError("Integer overflow in '-'", e->span);
                }
                return Value(result);
            }
            if (l.is_number() && r.is_number()) return Value(l.as_double() - r.as_double());
            throw RuntimeError("Operator '-' requires numeric or tensor operands", e->span);
        }
        if (e->op == "*") {
            if (l.is_int() && r.is_int()) {
                int64_t result = 0;
                if (!checked_i64_mul(std::get<int64_t>(l.data), std::get<int64_t>(r.data), result)) {
                    throw RuntimeError("Integer overflow in '*'", e->span);
                }
                return Value(result);
            }
            if (l.is_number() && r.is_number()) return Value(l.as_double() * r.as_double());
            throw RuntimeError("Operator '*' requires numeric or tensor operands", e->span);
        }
        if (e->op == "/") {
            if (!l.is_number() || !r.is_number()) throw RuntimeError("Operator '/' requires numeric or tensor operands", e->span);
            if (r.as_double() == 0.0) throw RuntimeError("Division by zero", e->span);
            if (l.is_int() && r.is_int()) {
                int64_t result = 0;
                if (!checked_i64_div(std::get<int64_t>(l.data), std::get<int64_t>(r.data), result)) {
                    throw RuntimeError("Integer overflow in '/'", e->span);
                }
                return Value(result);
            }
            return Value(l.as_double() / r.as_double());
        }
        if (e->op == "%") {
            if (l.is_int() && r.is_int()) {
                int64_t rv = std::get<int64_t>(r.data);
                if (rv == 0) throw RuntimeError("Modulo by zero", e->span);
                int64_t result = 0;
                if (!checked_i64_mod(std::get<int64_t>(l.data), rv, result)) {
                    throw RuntimeError("Modulo by zero", e->span);
                }
                return Value(result);
            }
            throw RuntimeError("Operator '%' requires integer operands", e->span);
        }
        if (e->op == "==") return Value(values_equal(l, r));
        if (e->op == "!=") return Value(!values_equal(l, r));
        if (e->op == "<" || e->op == "<=" || e->op == ">" || e->op == ">=") {
            if (!l.is_number() || !r.is_number()) {
                throw RuntimeError("Comparison operator '" + e->op + "' requires numeric operands", e->span);
            }
            if (l.is_int() && r.is_int()) {
                int64_t li = std::get<int64_t>(l.data);
                int64_t ri = std::get<int64_t>(r.data);
                if (e->op == "<") return Value(li < ri);
                if (e->op == "<=") return Value(li <= ri);
                if (e->op == ">") return Value(li > ri);
                return Value(li >= ri);
            }
            double ld = l.as_double();
            double rd = r.as_double();
            if (e->op == "<") return Value(ld < rd);
            if (e->op == "<=") return Value(ld <= rd);
            if (e->op == ">") return Value(ld > rd);
            return Value(ld >= rd);
        }
    }
    if (auto* e = dynamic_cast<const CallExpr*>(expr)) {
        Value callee = eval_expr(e->callee.get(), env);
        if (!callee.is_function()) {
            throw RuntimeError("Attempted to call non-function value of type '" + callee.type_name() + "'", e->span);
        }
        std::vector<Value> args;
        args.reserve(e->args.size());
        for (const auto& a : e->args) {
            args.push_back(eval_expr(a.value.get(), env));
        }
        return call_function(std::get<FunctionValue>(callee.data), args, e->span);
    }
    if (auto* e = dynamic_cast<const PipelineExpr*>(expr)) {
        Value lhs = eval_expr(e->left.get(), env);
        if (auto* rhs_call = dynamic_cast<const CallExpr*>(e->right.get())) {
            Value callee = eval_expr(rhs_call->callee.get(), env);
            if (!callee.is_function()) {
                throw RuntimeError("Pipeline target is not a function", e->span);
            }
            std::vector<Value> args;
            args.push_back(std::move(lhs));
            for (const auto& a : rhs_call->args) {
                args.push_back(eval_expr(a.value.get(), env));
            }
            return call_function(std::get<FunctionValue>(callee.data), args, e->span);
        }
        Value rhs_fn = eval_expr(e->right.get(), env);
        if (!rhs_fn.is_function()) {
            throw RuntimeError("Pipeline right-hand side must be a function or call", e->span);
        }
        return call_function(std::get<FunctionValue>(rhs_fn.data), {std::move(lhs)}, e->span);
    }

    throw RuntimeError("Unsupported expression in runtime", expr->span);
}

ModelPtr build_declarative_model(const std::string& name,
                                 const std::vector<std::pair<std::string, std::vector<Value>>>& layer_specs,
                                 const SourceSpan& span) {
    std::vector<Layer> layers;
    layers.reserve(layer_specs.size());
    try {
        for (const auto& [lname, args] : layer_specs) {
            if (lname == "dense" || lname == "linear") {
                if (args.size() != 2) {
                    throw RuntimeError("Model layer '" + lname + "' requires (in_features, out_features)", span);
                }
                if (!args[0].is_int() || !args[1].is_int()) {
                    throw RuntimeError("Model layer '" + lname + "' requires integer dimensions", span);
                }
                layers.push_back(Layer::make_linear(std::get<int64_t>(args[0].data),
                                                    std::get<int64_t>(args[1].data)));
            } else if (lname == "relu") {
                layers.push_back(Layer::make_activation(LayerKind::ReLU));
            } else if (lname == "sigmoid") {
                layers.push_back(Layer::make_activation(LayerKind::Sigmoid));
            } else if (lname == "tanh") {
                layers.push_back(Layer::make_activation(LayerKind::Tanh));
            } else if (lname == "softmax") {
                layers.push_back(Layer::make_activation(LayerKind::Softmax));
            } else if (lname == "gelu") {
                layers.push_back(Layer::make_activation(LayerKind::GELU));
            } else if (lname == "silu") {
                layers.push_back(Layer::make_activation(LayerKind::SiLU));
            } else if (lname == "dropout") {
                double p = 0.5;
                if (args.size() > 1) {
                    throw RuntimeError("Model layer 'dropout' accepts at most 1 probability argument", span);
                }
                if (args.size() == 1) {
                    if (!args[0].is_number()) {
                        throw RuntimeError("Model layer 'dropout' probability must be a number", span);
                    }
                    p = args[0].as_double();
                }
                if (!std::isfinite(p) || p < 0.0 || p > 1.0) {
                    throw RuntimeError("dropout probability must be in [0, 1]", span);
                }
                layers.push_back(Layer::make_dropout(p));
            } else if (lname == "batch_norm") {
                if (args.size() != 1) {
                    throw RuntimeError("batch_norm requires num_features", span);
                }
                if (!args[0].is_int()) {
                    throw RuntimeError("batch_norm num_features must be an integer", span);
                }
                layers.push_back(Layer::make_batch_norm(std::get<int64_t>(args[0].data)));
            } else {
                throw RuntimeError("Unsupported layer '" + lname + "' in model '" + name + "'", span);
            }
        }
        return ModelValue::create(name, std::move(layers));
    } catch (const RuntimeError&) {
        throw;
    } catch (const std::exception& e) {
        throw RuntimeError(e.what(), span);
    }
}

DatasetPtr build_declarative_dataset(const std::string& name,
                                     const std::vector<std::pair<std::string, Value>>& props,
                                     const SourceSpan& span) {
    std::string source_path;
    bool has_header = true;
    int64_t label_col = -1;
    bool do_norm = false;
    TensorPtr feats, labels;
    for (const auto& [key, v] : props) {
        if (key == "source" && v.is_string()) source_path = std::get<std::string>(v.data);
        else if (key == "header" && v.is_bool()) has_header = std::get<bool>(v.data);
        else if (key == "label_col" && v.is_int()) label_col = v.as_int();
        else if (key == "normalize" && v.is_bool()) do_norm = std::get<bool>(v.data);
        else if (key == "features" && v.is_tensor()) feats = std::get<TensorPtr>(v.data);
        else if (key == "labels" && v.is_tensor()) labels = std::get<TensorPtr>(v.data);
    }
    try {
        DatasetPtr d_ptr;
        if (!source_path.empty()) {
            d_ptr = DatasetValue::load_csv(source_path, has_header, label_col);
        } else if (feats && labels) {
            d_ptr = DatasetValue::from_tensors(feats, labels);
        } else {
            throw RuntimeError("dataset '" + name + "' requires 'source' CSV path or 'features'+'labels' tensors", span);
        }
        if (do_norm) d_ptr = d_ptr->normalize();
        return d_ptr;
    } catch (const RuntimeError&) {
        throw;
    } catch (const std::exception& e) {
        throw RuntimeError(e.what(), span);
    }
}

void run_declarative_train(const std::string& model_name,
                           const std::string& dataset_name,
                           const Value& model_val,
                           const Value& dataset_val,
                           const std::vector<std::pair<std::string, Value>>& config,
                           const SourceSpan& span) {
    if (!model_val.is_model()) throw RuntimeError("'" + model_name + "' is not a model", span);
    if (!dataset_val.is_dataset()) throw RuntimeError("'" + dataset_name + "' is not a dataset", span);

    ModelPtr model = std::get<ModelPtr>(model_val.data);
    DatasetPtr dataset = std::get<DatasetPtr>(dataset_val.data);

    std::string opt_name = "adam";
    std::string loss_name = "mse";
    int64_t epochs = 10;
    double lr = 0.01;
    int64_t batch_size = dataset->size();

    for (const auto& [key, v] : config) {
        if (key == "optimizer") {
            if (!v.is_string()) throw RuntimeError("'train' config 'optimizer' must be a string", span);
            opt_name = std::get<std::string>(v.data);
        } else if (key == "loss") {
            if (!v.is_string()) throw RuntimeError("'train' config 'loss' must be a string", span);
            loss_name = std::get<std::string>(v.data);
        } else if (key == "epochs") {
            if (!v.is_int()) throw RuntimeError("'train' config 'epochs' must be an integer", span);
            epochs = v.as_int();
            if (epochs < 0) throw RuntimeError("'train' config 'epochs' must be non-negative", span);
        } else if (key == "lr") {
            if (!v.is_number()) throw RuntimeError("'train' config 'lr' must be a number", span);
            lr = v.as_double();
        } else if (key == "batch") {
            if (!v.is_int()) throw RuntimeError("'train' config 'batch' must be an integer", span);
            batch_size = v.as_int();
        } else {
            throw RuntimeError("Unknown 'train' configuration key '" + key +
                               "' (supported: optimizer, loss, epochs, lr, batch)", span);
        }
    }

    if (opt_name != "adam" && opt_name != "sgd") {
        throw RuntimeError("Unknown optimizer '" + opt_name + "' in 'train' (supported: adam, sgd)", span);
    }
    if (loss_name != "mse" && loss_name != "cross_entropy") {
        throw RuntimeError("Unknown loss '" + loss_name + "' in 'train' (supported: mse, cross_entropy)", span);
    }

    try {
        OptimizerPtr opt = (opt_name == "sgd")
            ? OptimizerValue::make_sgd(model->parameters(), lr)
            : OptimizerValue::make_adam(model->parameters(), lr);

        for (int64_t ep = 0; ep < epochs; ++ep) {
            auto batches = dataset->batches(batch_size, true, static_cast<uint64_t>(42 + ep));
            for (const auto& [bx, by] : batches) {
                opt->zero_grad();
                TensorPtr pred = model->forward(bx);
                TensorPtr loss = (loss_name == "cross_entropy")
                    ? tensor_cross_entropy_loss(pred, by)
                    : tensor_mse_loss(pred, by);
                tensor_backward(loss);
                opt->step();
            }
        }
    } catch (const std::exception& e) {
        throw RuntimeError(e.what(), span);
    }
}

} // namespace rex

#include "frontend/sema.hpp"

#include <algorithm>
#include <unordered_set>

namespace rex {

bool SemaScope::define(const Symbol& sym) {
    if (symbols_.find(sym.name) != symbols_.end()) {
        return false;
    }
    symbols_[sym.name] = sym;
    return true;
}

const Symbol* SemaScope::lookup(const std::string& name) const {
    auto it = symbols_.find(name);
    if (it != symbols_.end()) return &it->second;
    if (parent_) return parent_->lookup(name);
    return nullptr;
}

const Symbol* SemaScope::lookup_local(const std::string& name) const {
    auto it = symbols_.find(name);
    if (it != symbols_.end()) return &it->second;
    return nullptr;
}

SemanticAnalyzer::SemanticAnalyzer(DiagnosticEngine& diags) : diags_(diags) {}

void SemanticAnalyzer::init_builtins(std::shared_ptr<SemaScope> scope) {
    auto def_builtin = [&](const std::string& name, TypePtr ty) {
        Symbol sym;
        sym.name = name;
        sym.type = std::move(ty);
        sym.is_mutable = false;
        sym.is_builtin = true;
        scope->define(sym);
    };

    auto any = Type::make(TypeKind::Any);
    auto variadic_any = any;

    // Core & collections
    def_builtin("len", Type::make_function({any}, Type::make(TypeKind::I64)));
    def_builtin("type_of", Type::make_function({any}, Type::make(TypeKind::Str)));
    def_builtin("range", any);
    def_builtin("push", variadic_any);
    def_builtin("pop", variadic_any);
    def_builtin("slice", variadic_any);
    def_builtin("concat", variadic_any);
    def_builtin("to_int", Type::make_function({any}, Type::make(TypeKind::I64)));
    def_builtin("to_float", Type::make_function({any}, Type::make(TypeKind::F64)));
    def_builtin("to_str", Type::make_function({any}, Type::make(TypeKind::Str)));

    // Strings
    def_builtin("str_split", variadic_any);
    def_builtin("str_trim", Type::make_function({Type::make(TypeKind::Str)}, Type::make(TypeKind::Str)));
    def_builtin("str_contains", variadic_any);

    // Scalar math
    def_builtin("abs", Type::make_function({any}, any));
    def_builtin("sqrt", Type::make_function({Type::make(TypeKind::F64)}, Type::make(TypeKind::F64)));
    def_builtin("min", variadic_any);
    def_builtin("max", variadic_any);
    def_builtin("exp", Type::make_function({Type::make(TypeKind::F64)}, Type::make(TypeKind::F64)));
    def_builtin("log", Type::make_function({Type::make(TypeKind::F64)}, Type::make(TypeKind::F64)));
    def_builtin("pow", variadic_any);
    def_builtin("seed_rng", Type::make_function({Type::make(TypeKind::I64)}, Type::make(TypeKind::Null)));

    // Tensors & Autograd
    const char* tensor_fns[] = {
        "tensor_zeros", "tensor_ones", "tensor_full", "tensor_from", "tensor_arange",
        "tensor_rand", "tensor_randn", "tensor_param", "requires_grad",
        "shape", "dtype", "ndim", "numel", "t_get", "t_set", "to_dtype",
        "matmul", "sum", "mean", "sum_axis", "max_val", "min_val", "argmax",
        "reshape", "transpose", "t_slice",
        "t_exp", "t_log", "t_sqrt", "t_tanh", "t_relu", "t_sigmoid", "t_softmax",
        "backward", "grad", "zero_grad", "detach"
    };
    for (const char* fn : tensor_fns) def_builtin(fn, any);

    // Datasets
    const char* ds_fns[] = {
        "dataset_from", "dataset_load_csv", "dataset_columns", "dataset_column",
        "dataset_row", "dataset_normalize", "dataset_split", "dataset_batches"
    };
    for (const char* fn : ds_fns) def_builtin(fn, any);

    // Neural nets, Optimizers & Persistence
    const char* nn_fns[] = {
        "layer_linear", "layer_relu", "layer_sigmoid", "layer_tanh", "layer_softmax",
        "nn_sequential", "forward", "parameters",
        "mse_loss", "cross_entropy_loss", "sgd", "adam", "step", "opt_zero_grad",
        "accuracy", "save_model", "load_model"
    };
    for (const char* fn : nn_fns) def_builtin(fn, any);

    // v2.0.0: Memory, GPU, Phase 3 ML, Streaming, JSON, Networking, Downloads, API
    const char* v2_fns[] = {
        // Memory & Tensor v2
        "tensor_memory_bytes", "runtime_memory_stats", "tensor_kaiming", "tensor_xavier",
        "tensor_gelu", "tensor_silu", "tensor_leaky_relu",
        "conv2d", "max_pool2d", "avg_pool2d", "batch_norm", "dropout", "embedding", "attention",
        "bce_loss", "huber_loss", "clip_grad_norm",
        // GPU
        "gpu_devices", "gpu_is_available", "gpu_memory_info", "tensor_to_device", "tensor_device",
        // NN & Optimizers v2
        "layer_gelu", "layer_silu", "layer_leaky_relu", "layer_conv2d",
        "layer_max_pool2d", "layer_avg_pool2d", "layer_batch_norm", "layer_dropout", "layer_embedding",
        "model_eval", "model_train", "adamw", "rmsprop", "opt_set_lr", "lr_step", "lr_cosine",
        "save_checkpoint", "load_checkpoint", "export_onnx_json",
        // Streaming Datasets
        "dataset_split3", "dataset_stream", "dataset_stream_csv",
        "stream_has_next", "stream_next", "stream_reset", "stream_close",
        // JSON & Maps
        "json_parse", "json_stringify", "map_keys", "map_has",
        // Networking, Downloads, SHA-256, API
        "http_get", "http_post", "http_put", "http_patch", "http_delete", "http_head", "http_request",
        "download_file", "upload_file", "sha256_file", "sha256_str", "env_get", "api_request",
        // v4.0.0 CPU, GPU Matrix, Tensor v4, DL, Data, WebSocket, FFI/ONNX, Concurrency, Result/Option
        "cpu_info", "cpu_set_threads", "cpu_num_threads", "cpu_set_simd",
        "gpu_capability_matrix", "gpu_auto_select",
        "tensor_cat", "tensor_stack", "bmm", "layer_norm", "masked_fill",
        "tensor_is_finite", "tensor_gather", "tensor_scatter", "set_grad_enabled", "is_grad_enabled",
        "positional_encoding", "multi_head_attention",
        "dataset_load_jsonl", "dataset_save_rexd", "dataset_load_rexd", "load_ppm", "load_wav",
        "ws_connect", "ws_send", "ws_recv", "ws_close",
        "ffi_open", "ffi_close", "ffi_call_i64", "ffi_call_f64", "export_onnx", "import_onnx",
        "chan_create", "chan_send", "chan_recv", "chan_close",
        "mutex_create", "mutex_lock", "mutex_unlock",
        "atomic_create", "atomic_load", "atomic_add", "atomic_cas"
    };
    for (const char* fn : v2_fns) def_builtin(fn, any);
    def_builtin("ok", Type::make_function({any}, Type::make_result(any, any)));
    def_builtin("err", Type::make_function({any}, Type::make_result(any, any)));
    def_builtin("some", Type::make_function({any}, Type::make_option(any)));
    def_builtin("none", Type::make_function({}, Type::make_option(any)));
    def_builtin("is_ok", Type::make_function({any}, Type::make(TypeKind::Bool)));
    def_builtin("is_err", Type::make_function({any}, Type::make(TypeKind::Bool)));
    def_builtin("is_some", Type::make_function({any}, Type::make(TypeKind::Bool)));
    def_builtin("is_none", Type::make_function({any}, Type::make(TypeKind::Bool)));
    def_builtin("unwrap", Type::make_function({any}, any));
    def_builtin("unwrap_or", Type::make_function({any, any}, any));
    def_builtin("gc_collect", Type::make_function({}, Type::make(TypeKind::I64)));
}

void SemanticAnalyzer::analyze(const Program& program) {
    user_types_.clear();
    auto global = std::make_shared<SemaScope>();
    init_builtins(global);
    predeclare_types_and_functions(program.statements, global);
    for (const auto& stmt : program.statements) {
        check_stmt(stmt.get(), global, nullptr, nullptr);
    }
}

void SemanticAnalyzer::analyze_graph(const ModuleGraph& graph) {
    user_types_.clear();
    std::unordered_map<const ModuleUnit*, std::vector<Symbol>> exports;
    for (const ModuleUnit* unit : graph.topo_order) {
        analyze_module(unit, &graph, exports);
    }
}

void SemanticAnalyzer::analyze_module(const ModuleUnit* unit,
                                      const ModuleGraph* graph,
                                      std::unordered_map<const ModuleUnit*, std::vector<Symbol>>& exports) {
    auto mod_scope = std::make_shared<SemaScope>();
    init_builtins(mod_scope);

    std::unordered_set<std::string> imported_names;

    // Import symbols from direct dependencies first
    for (const auto& stmt : unit->program.statements) {
        if (auto* imp = dynamic_cast<const ImportStmt*>(stmt.get())) {
            if (graph) {
                auto it = graph->import_targets.find(imp);
                if (it != graph->import_targets.end()) {
                    const ModuleUnit* dep = it->second;
                    auto exp_it = exports.find(dep);
                    if (exp_it != exports.end()) {
                        if (imp->alias) {
                            std::unordered_map<std::string, TypePtr> ns_fields;
                            for (const auto& sym : exp_it->second) {
                                ns_fields[sym.name] = sym.type;
                            }
                            Symbol alias_sym;
                            alias_sym.name = *imp->alias;
                            alias_sym.type = Type::make_struct(*imp->alias, std::move(ns_fields));
                            alias_sym.is_mutable = false;
                            alias_sym.span = imp->span;
                            alias_sym.origin_module = dep;
                            if (!mod_scope->define(alias_sym)) {
                                diags_.error("E2002", "Duplicate declaration of module alias '" + *imp->alias + "'", imp->span);
                            }
                            imported_names.insert(*imp->alias);
                        } else {
                            for (const auto& sym : exp_it->second) {
                                const Symbol* existing = mod_scope->lookup_local(sym.name);
                                if (existing) {
                                    if (existing->origin_module != sym.origin_module) {
                                        std::string prev_src = existing->origin_module ? existing->origin_module->display_path : "<local>";
                                        diags_.error("E2004",
                                            "Conflicting imported symbol '" + sym.name + "' from '" + dep->display_path +
                                            "' (already imported from '" + prev_src + "')",
                                            imp->span);
                                    }
                                    continue;
                                }
                                mod_scope->define(sym);
                                imported_names.insert(sym.name);
                            }
                        }
                    }
                }
            }
        }
    }

    predeclare_types_and_functions(unit->program.statements, mod_scope);
    for (const auto& stmt : unit->program.statements) {
        if (dynamic_cast<const ImportStmt*>(stmt.get())) continue;
        check_stmt(stmt.get(), mod_scope, graph, &exports);
    }

    // Export only symbols declared in this module (not transitive re-exports)
    auto& mod_exports = exports[unit];
    for (const auto& [name, sym] : mod_scope->symbols()) {
        if (!sym.is_builtin && imported_names.find(name) == imported_names.end()) {
            Symbol exported = sym;
            exported.origin_module = unit;
            mod_exports.push_back(std::move(exported));
        }
    }
}

void SemanticAnalyzer::predeclare_types_and_functions(const std::vector<StmtPtr>& stmts, std::shared_ptr<SemaScope> scope) {
    // First register struct and enum types
    for (const auto& stmt : stmts) {
        if (auto* st = dynamic_cast<const StructDecl*>(stmt.get())) {
            std::unordered_map<std::string, TypePtr> field_map;
            for (const auto& f : st->fields) {
                field_map[f.name] = parse_type_string(f.type_annotation, diags_, st->span, &user_types_);
            }
            auto st_ty = Type::make_struct(st->name, std::move(field_map));
            user_types_[st->name] = st_ty;
        } else if (auto* en = dynamic_cast<const EnumDecl*>(stmt.get())) {
            auto en_ty = Type::make_enum(en->name, en->variants);
            user_types_[en->name] = en_ty;
            std::unordered_map<std::string, TypePtr> variant_fields;
            for (const auto& v : en->variants) {
                variant_fields[v] = en_ty;
            }
            Symbol sym;
            sym.name = en->name;
            sym.type = Type::make_struct(en->name, std::move(variant_fields));
            sym.span = en->span;
            if (!scope->define(sym)) {
                diags_.error("E2002", "Duplicate declaration of enum '" + en->name + "'", en->span);
            }
        }
    }

    // Then register function signatures
    for (const auto& stmt : stmts) {
        if (auto* fn = dynamic_cast<const FnDecl*>(stmt.get())) {
            std::vector<TypePtr> param_types;
            for (const auto& p : fn->params) {
                if (p.type_annotation) {
                    param_types.push_back(parse_type_string(*p.type_annotation, diags_, fn->span, &user_types_));
                } else {
                    param_types.push_back(Type::make(TypeKind::Any));
                }
            }
            TypePtr ret = fn->return_type
                ? parse_type_string(*fn->return_type, diags_, fn->span, &user_types_)
                : Type::make(TypeKind::Any);

            Symbol sym;
            sym.name = fn->name;
            sym.type = Type::make_function(std::move(param_types), std::move(ret));
            sym.is_mutable = false;
            sym.fn_decl = fn;
            sym.span = fn->span;
            if (!scope->define(sym)) {
                diags_.error("E2002", "Duplicate declaration of function '" + fn->name + "'", fn->span);
            }
        }
    }
}

bool SemanticAnalyzer::definitely_returns(const Stmt* stmt) const {
    if (!stmt) return false;
    if (dynamic_cast<const ReturnStmt*>(stmt)) return true;
    if (auto* b = dynamic_cast<const BlockStmt*>(stmt)) {
        for (const auto& s : b->statements) {
            if (definitely_returns(s.get())) return true;
        }
        return false;
    }
    if (auto* ifs = dynamic_cast<const IfStmt*>(stmt)) {
        if (!ifs->else_branch) return false;
        return definitely_returns(ifs->then_branch.get()) && definitely_returns(ifs->else_branch.get());
    }
    return false;
}

void SemanticAnalyzer::check_block(const BlockStmt* block, std::shared_ptr<SemaScope> scope) {
    auto local = std::make_shared<SemaScope>(scope);
    predeclare_types_and_functions(block->statements, local);
    for (const auto& stmt : block->statements) {
        check_stmt(stmt.get(), local, nullptr, nullptr);
    }
}

void SemanticAnalyzer::check_stmt(const Stmt* stmt,
                                  std::shared_ptr<SemaScope> scope,
                                  const ModuleGraph* /*graph*/,
                                  const std::unordered_map<const ModuleUnit*, std::vector<Symbol>>* /*exports*/) {
    if (auto* s = dynamic_cast<const LetStmt*>(stmt)) {
        TypePtr init_ty = check_expr(s->initializer.get(), scope);
        TypePtr final_ty = init_ty;
        if (s->type_annotation) {
            TypePtr ann = parse_type_string(*s->type_annotation, diags_, s->span, &user_types_);
            if (!is_assignable(ann, init_ty)) {
                const char* kw = s->is_const ? "const " : "let ";
                diags_.error("E2010",
                    std::string("Type mismatch in '") + kw + s->name + "': expected '" + ann->to_string() + "', got '" + init_ty->to_string() + "'",
                    s->span);
            }
            final_ty = ann;
        }
        Symbol sym{s->name, final_ty, false, false, nullptr, s->span, nullptr, s->is_const};
        if (!scope->define(sym)) {
            diags_.error("E2002", "Duplicate declaration of '" + s->name + "' in the same scope", s->span);
        }
    } else if (auto* s = dynamic_cast<const VarStmt*>(stmt)) {
        TypePtr init_ty = check_expr(s->initializer.get(), scope);
        TypePtr final_ty = init_ty;
        if (s->type_annotation) {
            TypePtr ann = parse_type_string(*s->type_annotation, diags_, s->span, &user_types_);
            if (!is_assignable(ann, init_ty)) {
                diags_.error("E2010",
                    "Type mismatch in 'var " + s->name + "': expected '" + ann->to_string() + "', got '" + init_ty->to_string() + "'",
                    s->span);
            }
            final_ty = ann;
        }
        if (!scope->define(Symbol{s->name, final_ty, true, false, nullptr, s->span})) {
            diags_.error("E2002", "Duplicate declaration of '" + s->name + "' in the same scope", s->span);
        }
    } else if (auto* s = dynamic_cast<const AssignStmt*>(stmt)) {
        const Symbol* sym = scope->lookup(s->name);
        TypePtr val_ty = check_expr(s->value.get(), scope);
        if (!sym) {
            diags_.error("E2001", "Undefined variable '" + s->name + "'", s->span);
            return;
        }
        if (!sym->is_mutable) {
            const char* kw = sym->is_const ? "const" : "let";
            diags_.error("E2003", std::string("Cannot reassign immutable binding '") + s->name + "' (declared with '" + kw + "'; use 'var' to allow mutation)", s->span);
        }
        if (!is_assignable(sym->type, val_ty)) {
            diags_.error("E2010",
                "Cannot assign value of type '" + val_ty->to_string() + "' to '" + s->name + "' of type '" + sym->type->to_string() + "'",
                s->span);
        }
    } else if (auto* s = dynamic_cast<const IndexAssignStmt*>(stmt)) {
        TypePtr target_ty = check_expr(s->target.get(), scope);
        TypePtr idx_ty = check_expr(s->index.get(), scope);
        TypePtr value_ty = check_expr(s->value.get(), scope);
        if (target_ty->kind == TypeKind::Array) {
            if (idx_ty->kind != TypeKind::I64 && idx_ty->kind != TypeKind::Any && idx_ty->kind != TypeKind::Unknown) {
                diags_.error("E2015", "Array index must be 'i64', got '" + idx_ty->to_string() + "'", s->span);
            }
            if (target_ty->elem_type && !is_assignable(target_ty->elem_type, value_ty)) {
                diags_.error("E2010", "Array element type mismatch", s->span);
            }
        } else if (target_ty->kind == TypeKind::Map) {
            if (idx_ty->kind != TypeKind::Str && idx_ty->kind != TypeKind::Any && idx_ty->kind != TypeKind::Unknown) {
                diags_.error("E2015", "Map key must be 'str', got '" + idx_ty->to_string() + "'", s->span);
            }
            if (target_ty->elem_type && !is_assignable(target_ty->elem_type, value_ty)) {
                diags_.error("E2010", "Map value type mismatch", s->span);
            }
        } else if (target_ty->kind != TypeKind::Any && target_ty->kind != TypeKind::Unknown) {
            diags_.error("E2014", "Cannot index-assign into value of type '" + target_ty->to_string() + "'", s->span);
        }
    } else if (auto* s = dynamic_cast<const MemberAssignStmt*>(stmt)) {
        TypePtr target_ty = check_expr(s->target.get(), scope);
        TypePtr val_ty = check_expr(s->value.get(), scope);
        if (target_ty->kind == TypeKind::Struct) {
            auto fit = target_ty->fields.find(s->member);
            if (fit == target_ty->fields.end()) {
                diags_.error("E2017", "Struct '" + target_ty->user_name + "' has no field '" + s->member + "'", s->span);
            } else if (!is_assignable(fit->second, val_ty)) {
                diags_.error("E2010", "Field '" + s->member + "' expected '" + fit->second->to_string() + "', got '" + val_ty->to_string() + "'", s->span);
            }
        }
    } else if (auto* s = dynamic_cast<const BlockStmt*>(stmt)) {
        check_block(s, scope);
    } else if (auto* s = dynamic_cast<const IfStmt*>(stmt)) {
        TypePtr cond_ty = check_expr(s->condition.get(), scope);
        if (cond_ty->kind != TypeKind::Bool && cond_ty->kind != TypeKind::Any && cond_ty->kind != TypeKind::Unknown) {
            diags_.error("E2016",
                "Condition in 'if' statement must be 'bool', got '" + cond_ty->to_string() + "'",
                s->condition->span);
        }
        check_block(s->then_branch.get(), scope);
        if (s->else_branch) {
            check_stmt(s->else_branch.get(), scope, nullptr, nullptr);
        }
    } else if (auto* s = dynamic_cast<const WhileStmt*>(stmt)) {
        TypePtr cond_ty = check_expr(s->condition.get(), scope);
        if (cond_ty->kind != TypeKind::Bool && cond_ty->kind != TypeKind::Any && cond_ty->kind != TypeKind::Unknown) {
            diags_.error("E2016",
                "Condition in 'while' statement must be 'bool', got '" + cond_ty->to_string() + "'",
                s->condition->span);
        }
        ++loop_depth_;
        check_block(s->body.get(), scope);
        --loop_depth_;
    } else if (auto* s = dynamic_cast<const ForStmt*>(stmt)) {
        TypePtr iter_ty = check_expr(s->iterable.get(), scope);
        TypePtr elem_ty = Type::make(TypeKind::Any);
        if (iter_ty->kind == TypeKind::Array) {
            elem_ty = iter_ty->elem_type ? iter_ty->elem_type : Type::make(TypeKind::Any);
        } else if (iter_ty->kind != TypeKind::Any && iter_ty->kind != TypeKind::Unknown) {
            diags_.error("E2013", "'for ... in' requires an array iterable, got '" + iter_ty->to_string() + "'", s->span);
        }
        auto loop_scope = std::make_shared<SemaScope>(scope);
        loop_scope->define(Symbol{s->var_name, elem_ty, false, false, nullptr, s->span});
        ++loop_depth_;
        predeclare_types_and_functions(s->body->statements, loop_scope);
        for (const auto& body_stmt : s->body->statements) {
            check_stmt(body_stmt.get(), loop_scope, nullptr, nullptr);
        }
        --loop_depth_;
    } else if (auto* s = dynamic_cast<const BreakStmt*>(stmt)) {
        if (loop_depth_ == 0) diags_.error("E2030", "'break' statement outside of loop", s->span);
    } else if (auto* s = dynamic_cast<const ContinueStmt*>(stmt)) {
        if (loop_depth_ == 0) diags_.error("E2030", "'continue' statement outside of loop", s->span);
    } else if (auto* s = dynamic_cast<const MatchStmt*>(stmt)) {
        check_expr(s->subject.get(), scope);
        for (const auto& arm : s->arms) {
            if (arm.pattern) check_expr(arm.pattern.get(), scope);
            check_block(arm.body.get(), scope);
        }
    } else if (auto* s = dynamic_cast<const TryCatchStmt*>(stmt)) {
        check_block(s->try_block.get(), scope);
        auto catch_scope = std::make_shared<SemaScope>(scope);
        catch_scope->define(Symbol{s->err_var, Type::make(TypeKind::Str), false, false, nullptr, s->span});
        predeclare_types_and_functions(s->catch_block->statements, catch_scope);
        for (const auto& cs : s->catch_block->statements) {
            check_stmt(cs.get(), catch_scope, nullptr, nullptr);
        }
    } else if (auto* s = dynamic_cast<const ThrowStmt*>(stmt)) {
        check_expr(s->value.get(), scope);
    } else if (auto* s = dynamic_cast<const ReturnStmt*>(stmt)) {
        if (!in_function_) {
            diags_.error("E2024", "'return' statement outside of function", s->span);
            if (s->value) check_expr(s->value.get(), scope);
            return;
        }
        TypePtr val_ty = s->value ? check_expr(s->value.get(), scope) : Type::make(TypeKind::Null);
        if (current_return_type_ && current_return_type_->kind != TypeKind::Any) {
            if (!is_assignable(current_return_type_, val_ty)) {
                diags_.error("E2022",
                    "Return type mismatch in function '" + current_fn_name_ + "': expected '" +
                    current_return_type_->to_string() + "', got '" + val_ty->to_string() + "'",
                    s->span);
            }
        }
    } else if (auto* s = dynamic_cast<const PrintStmt*>(stmt)) {
        for (const auto& arg : s->args) {
            check_expr(arg.get(), scope);
        }
    } else if (auto* s = dynamic_cast<const ExprStmt*>(stmt)) {
        check_expr(s->expr.get(), scope);
    } else if (auto* fn = dynamic_cast<const FnDecl*>(stmt)) {
        const Symbol* fn_sym = scope->lookup_local(fn->name);
        TypePtr fn_ty = fn_sym ? fn_sym->type : nullptr;

        auto fn_scope = std::make_shared<SemaScope>(scope);
        for (size_t i = 0; i < fn->params.size(); ++i) {
            TypePtr p_ty = (fn_ty && i < fn_ty->param_types.size())
                ? fn_ty->param_types[i]
                : Type::make(TypeKind::Any);
            if (!fn_scope->define(Symbol{fn->params[i].name, p_ty, false, false, nullptr, fn->span})) {
                diags_.error("E2002", "Duplicate parameter name '" + fn->params[i].name + "' in function '" + fn->name + "'", fn->span);
            }
        }

        bool prev_in_fn = in_function_;
        int prev_loop_depth = loop_depth_;
        TypePtr prev_ret = current_return_type_;
        std::string prev_name = current_fn_name_;

        in_function_ = true;
        loop_depth_ = 0;
        current_fn_name_ = fn->name;
        current_return_type_ = fn_ty ? fn_ty->return_type : Type::make(TypeKind::Any);

        predeclare_types_and_functions(fn->body->statements, fn_scope);
        for (const auto& body_stmt : fn->body->statements) {
            check_stmt(body_stmt.get(), fn_scope, nullptr, nullptr);
        }

        if (fn->return_type && current_return_type_->kind != TypeKind::Null && current_return_type_->kind != TypeKind::Any) {
            if (!definitely_returns(fn->body.get())) {
                diags_.error("E2023",
                    "Function '" + fn->name + "' declares return type '" + current_return_type_->to_string() +
                    "' but not all paths return a value",
                    fn->span);
            }
        }

        in_function_ = prev_in_fn;
        loop_depth_ = prev_loop_depth;
        current_return_type_ = prev_ret;
        current_fn_name_ = prev_name;
    } else if (dynamic_cast<const StructDecl*>(stmt) || dynamic_cast<const EnumDecl*>(stmt)) {
        // Already registered in predeclare_types_and_functions
    } else if (auto* m = dynamic_cast<const ModelDecl*>(stmt)) {
        if (!scope->define(Symbol{m->name, Type::make(TypeKind::Model), false, false, nullptr, m->span})) {
            diags_.error("E2002", "Duplicate declaration of model '" + m->name + "'", m->span);
        }
        for (const auto& prop : m->properties) {
            check_expr(prop.value.get(), scope);
        }
        for (const auto& layer : m->layers) {
            for (const auto& arg : layer.args) {
                check_expr(arg.value.get(), scope);
            }
        }
    } else if (auto* ds = dynamic_cast<const DatasetDecl*>(stmt)) {
        if (!scope->define(Symbol{ds->name, Type::make(TypeKind::Dataset), false, false, nullptr, ds->span})) {
            diags_.error("E2002", "Duplicate declaration of dataset '" + ds->name + "'", ds->span);
        }
        for (const auto& prop : ds->properties) {
            check_expr(prop.value.get(), scope);
        }
    } else if (auto* tr = dynamic_cast<const TrainStmt*>(stmt)) {
        const Symbol* ms = scope->lookup(tr->model_name);
        const Symbol* ds = scope->lookup(tr->dataset_name);
        if (!ms) diags_.error("E2001", "Undefined model '" + tr->model_name + "' in 'train'", tr->span);
        else if (ms->type->kind != TypeKind::Model && ms->type->kind != TypeKind::Any) {
            diags_.error("E2010", "'" + tr->model_name + "' is not a model", tr->span);
        }
        if (!ds) diags_.error("E2001", "Undefined dataset '" + tr->dataset_name + "' in 'train'", tr->span);
        else if (ds->type->kind != TypeKind::Dataset && ds->type->kind != TypeKind::Any) {
            diags_.error("E2010", "'" + tr->dataset_name + "' is not a dataset", tr->span);
        }
        for (const auto& cfg : tr->config) {
            TypePtr val_ty = check_expr(cfg.value.get(), scope);
            if (cfg.key == "optimizer") {
                if (val_ty->kind != TypeKind::Str && val_ty->kind != TypeKind::Any && val_ty->kind != TypeKind::Unknown) {
                    diags_.error("E2010", "'train' config 'optimizer' must be 'str', got '" + val_ty->to_string() + "'", cfg.value->span);
                } else if (auto* sl = dynamic_cast<const StringLitExpr*>(cfg.value.get())) {
                    if (sl->value != "adam" && sl->value != "sgd") {
                        diags_.error("E2017", "Unknown optimizer '" + sl->value + "' in 'train' (supported: adam, sgd)", cfg.value->span);
                    }
                }
            } else if (cfg.key == "loss") {
                if (val_ty->kind != TypeKind::Str && val_ty->kind != TypeKind::Any && val_ty->kind != TypeKind::Unknown) {
                    diags_.error("E2010", "'train' config 'loss' must be 'str', got '" + val_ty->to_string() + "'", cfg.value->span);
                } else if (auto* sl = dynamic_cast<const StringLitExpr*>(cfg.value.get())) {
                    if (sl->value != "mse" && sl->value != "cross_entropy") {
                        diags_.error("E2017", "Unknown loss '" + sl->value + "' in 'train' (supported: mse, cross_entropy)", cfg.value->span);
                    }
                }
            } else if (cfg.key == "epochs" || cfg.key == "batch") {
                if (val_ty->kind != TypeKind::I64 && val_ty->kind != TypeKind::Any && val_ty->kind != TypeKind::Unknown) {
                    diags_.error("E2010", "'train' config '" + cfg.key + "' must be 'i64', got '" + val_ty->to_string() + "'", cfg.value->span);
                }
            } else if (cfg.key == "lr") {
                if (!val_ty->is_numeric() && val_ty->kind != TypeKind::Any && val_ty->kind != TypeKind::Unknown) {
                    diags_.error("E2010", "'train' config 'lr' must be numeric, got '" + val_ty->to_string() + "'", cfg.value->span);
                }
            } else {
                diags_.error("E2017", "Unknown 'train' configuration key '" + cfg.key +
                             "' (supported: optimizer, loss, epochs, lr, batch)", cfg.value->span);
            }
        }
    }
}

TypePtr SemanticAnalyzer::check_call_args(const TypePtr& fn_type,
                                          const FnDecl* fn_decl,
                                          const std::string& fn_name,
                                          const std::vector<TypePtr>& arg_types,
                                          const std::vector<CallArg>& raw_args,
                                          const SourceSpan& span) {
    if (!fn_type || fn_type->kind == TypeKind::Any || fn_type->kind == TypeKind::Unknown) {
        return Type::make(TypeKind::Any);
    }
    if (fn_type->kind != TypeKind::Function) {
        diags_.error("E2025", "Attempted to call non-function value of type '" + fn_type->to_string() + "'", span);
        return Type::make(TypeKind::Unknown);
    }

    if (fn_name == "range") {
        if (arg_types.size() != 1 && arg_types.size() != 2) {
            diags_.error("E2020", "range() expects 1 or 2 arguments, got " + std::to_string(arg_types.size()), span);
        } else {
            for (size_t i = 0; i < arg_types.size(); ++i) {
                if (arg_types[i]->kind != TypeKind::I64 && arg_types[i]->kind != TypeKind::Any && arg_types[i]->kind != TypeKind::Unknown) {
                    diags_.error("E2021", "range() argument " + std::to_string(i + 1) + " expected 'i64', got '" + arg_types[i]->to_string() + "'", span);
                }
            }
        }
        return fn_type->return_type;
    }

    if (!fn_decl) {
        if (fn_name == "ok" && arg_types.size() == 1) {
            return Type::make_result(arg_types[0], Type::make(TypeKind::Any));
        }
        if (fn_name == "err" && arg_types.size() == 1) {
            return Type::make_result(Type::make(TypeKind::Any), arg_types[0]);
        }
        if (fn_name == "some" && arg_types.size() == 1) {
            return Type::make_option(arg_types[0]);
        }
        if (fn_name == "none" && arg_types.empty()) {
            return Type::make_option(Type::make(TypeKind::Any));
        }
        if (fn_name == "unwrap" && arg_types.size() == 1 && arg_types[0]) {
            if ((arg_types[0]->kind == TypeKind::Result || arg_types[0]->kind == TypeKind::Option) && arg_types[0]->elem_type) {
                return arg_types[0]->elem_type;
            }
            return Type::make(TypeKind::Any);
        }
        if (fn_name == "unwrap_or" && arg_types.size() == 2 && arg_types[0]) {
            if ((arg_types[0]->kind == TypeKind::Result || arg_types[0]->kind == TypeKind::Option) &&
                arg_types[0]->elem_type &&
                arg_types[0]->elem_type->kind != TypeKind::Any &&
                arg_types[0]->elem_type->kind != TypeKind::Unknown) {
                return arg_types[0]->elem_type;
            }
            return arg_types[1] ? arg_types[1] : Type::make(TypeKind::Any);
        }
    }

    if (fn_name == "abs" && arg_types.size() == 1) {
        if (!arg_types[0]->is_numeric() && arg_types[0]->kind != TypeKind::Any && arg_types[0]->kind != TypeKind::Unknown) {
            diags_.error("E2021", "abs() expects numeric argument, got '" + arg_types[0]->to_string() + "'", span);
        }
        return arg_types[0];
    }

    if (arg_types.size() != fn_type->param_types.size()) {
        diags_.error("E2020",
            "Function '" + fn_name + "' expected " + std::to_string(fn_type->param_types.size()) +
            " argument(s), got " + std::to_string(arg_types.size()),
            span);
        return fn_type->return_type ? fn_type->return_type : Type::make(TypeKind::Any);
    }

    if (fn_decl) {
        for (size_t i = 0; i < raw_args.size(); ++i) {
            if (raw_args[i].name && i < fn_decl->params.size()) {
                if (*raw_args[i].name != fn_decl->params[i].name) {
                    diags_.error("E2026",
                        "Named argument '" + *raw_args[i].name + "' does not match parameter '" +
                        fn_decl->params[i].name + "' of function '" + fn_name + "'",
                        span);
                }
            }
        }
    }

    for (size_t i = 0; i < arg_types.size(); ++i) {
        if (!is_assignable(fn_type->param_types[i], arg_types[i])) {
            diags_.error("E2021",
                "Argument " + std::to_string(i + 1) + " of '" + fn_name + "' expected '" +
                fn_type->param_types[i]->to_string() + "', got '" + arg_types[i]->to_string() + "'",
                span);
        }
    }

    return fn_type->return_type ? fn_type->return_type : Type::make(TypeKind::Any);
}

TypePtr SemanticAnalyzer::check_expr(const Expr* expr, std::shared_ptr<SemaScope> scope) {
    if (!expr) return Type::make(TypeKind::Unknown);

    if (dynamic_cast<const IntLitExpr*>(expr)) return Type::make(TypeKind::I64);
    if (dynamic_cast<const FloatLitExpr*>(expr)) return Type::make(TypeKind::F64);
    if (dynamic_cast<const StringLitExpr*>(expr)) return Type::make(TypeKind::Str);
    if (dynamic_cast<const BoolLitExpr*>(expr)) return Type::make(TypeKind::Bool);
    if (dynamic_cast<const NullLitExpr*>(expr)) return Type::make(TypeKind::Null);

    if (auto* e = dynamic_cast<const IdentExpr*>(expr)) {
        const Symbol* sym = scope->lookup(e->name);
        if (!sym) {
            diags_.error("E2001", "Undefined identifier '" + e->name + "'", e->span);
            return Type::make(TypeKind::Unknown);
        }
        return sym->type;
    }

    if (auto* e = dynamic_cast<const StructInitExpr*>(expr)) {
        auto it = user_types_.find(e->struct_name);
        if (it == user_types_.end() || it->second->kind != TypeKind::Struct) {
            diags_.error("E2001", "Undefined struct type '" + e->struct_name + "'", e->span);
            return Type::make(TypeKind::Unknown);
        }
        const auto& st_ty = it->second;
        std::unordered_set<std::string> provided;
        for (const auto& f : e->fields) {
            TypePtr val_ty = check_expr(f.value.get(), scope);
            provided.insert(f.name);
            auto fit = st_ty->fields.find(f.name);
            if (fit == st_ty->fields.end()) {
                diags_.error("E2017", "Struct '" + e->struct_name + "' has no field '" + f.name + "'", e->span);
            } else if (!is_assignable(fit->second, val_ty)) {
                diags_.error("E2010", "Field '" + f.name + "' expected '" + fit->second->to_string() + "', got '" + val_ty->to_string() + "'", e->span);
            }
        }
        std::vector<std::string> missing;
        for (const auto& [fname, _] : st_ty->fields) {
            if (!provided.count(fname)) missing.push_back(fname);
        }
        std::sort(missing.begin(), missing.end());
        for (const auto& fname : missing) {
            diags_.error("E2017", "Struct '" + e->struct_name + "' literal is missing field '" + fname + "'", e->span);
        }
        return st_ty;
    }

    if (auto* e = dynamic_cast<const MemberExpr*>(expr)) {
        TypePtr target_ty = check_expr(e->target.get(), scope);
        if (target_ty->kind == TypeKind::Struct) {
            auto fit = target_ty->fields.find(e->member);
            if (fit == target_ty->fields.end()) {
                diags_.error("E2017", "Type '" + target_ty->user_name + "' has no member '" + e->member + "'", e->span);
                return Type::make(TypeKind::Unknown);
            }
            return fit->second;
        }
        if (target_ty->kind == TypeKind::Result || target_ty->kind == TypeKind::Option) {
            if (e->member == "unwrap" || e->member == "unwrap_or" ||
                e->member == "is_ok" || e->member == "is_err" ||
                e->member == "is_some" || e->member == "is_none") {
                diags_.error("E2017", "Type '" + target_ty->to_string() + "' has no method '." + e->member +
                             "()'; call '" + e->member + "(value)' instead", e->span);
                return Type::make(TypeKind::Unknown);
            }
        }
        if (target_ty->kind == TypeKind::Any || target_ty->kind == TypeKind::Unknown) {
            return Type::make(TypeKind::Any);
        }
        diags_.error("E2017", "Cannot access member '." + e->member + "' on type '" + target_ty->to_string() + "'", e->span);
        return Type::make(TypeKind::Unknown);
    }

    if (auto* e = dynamic_cast<const InferExpr*>(expr)) {
        TypePtr mt = check_expr(e->model.get(), scope);
        check_expr(e->input.get(), scope);
        if (mt->kind != TypeKind::Model && mt->kind != TypeKind::Any && mt->kind != TypeKind::Unknown) {
            diags_.error("E2010", "'infer' requires a model, got '" + mt->to_string() + "'", e->span);
        }
        return Type::make(TypeKind::Any);
    }

    if (auto* e = dynamic_cast<const MapLitExpr*>(expr)) {
        TypePtr value_type = Type::make(TypeKind::Unknown);
        for (const auto& kv : e->entries) {
            TypePtr next = check_expr(kv.value.get(), scope);
            if (value_type->kind == TypeKind::Unknown) value_type = next;
            else if (!is_assignable(value_type, next)) value_type = Type::make(TypeKind::Any);
        }
        return Type::make_map(value_type);
    }

    if (auto* e = dynamic_cast<const ArrayLitExpr*>(expr)) {
        if (e->elements.empty()) {
            return Type::make_array(Type::make(TypeKind::Unknown));
        }
        TypePtr elem = check_expr(e->elements[0].get(), scope);
        for (size_t i = 1; i < e->elements.size(); ++i) {
            TypePtr next = check_expr(e->elements[i].get(), scope);
            if (elem->kind == TypeKind::I64 && next->kind == TypeKind::F64) {
                elem = Type::make(TypeKind::F64);
            } else if (!is_assignable(elem, next)) {
                elem = Type::make(TypeKind::Any);
            }
        }
        return Type::make_array(elem);
    }

    if (auto* e = dynamic_cast<const IndexExpr*>(expr)) {
        TypePtr target_ty = check_expr(e->target.get(), scope);
        TypePtr idx_ty = check_expr(e->index.get(), scope);
        if (target_ty->kind == TypeKind::Array) {
            if (idx_ty->kind != TypeKind::I64 && idx_ty->kind != TypeKind::Any && idx_ty->kind != TypeKind::Unknown) {
                diags_.error("E2015", "Array index must be 'i64', got '" + idx_ty->to_string() + "'", e->span);
            }
            return target_ty->elem_type ? target_ty->elem_type : Type::make(TypeKind::Any);
        }
        if (target_ty->kind == TypeKind::Map) {
            if (idx_ty->kind != TypeKind::Str && idx_ty->kind != TypeKind::Any && idx_ty->kind != TypeKind::Unknown) {
                diags_.error("E2015", "Map key must be 'str', got '" + idx_ty->to_string() + "'", e->span);
            }
            return target_ty->elem_type ? target_ty->elem_type : Type::make(TypeKind::Any);
        }
        if (target_ty->kind != TypeKind::Any && target_ty->kind != TypeKind::Unknown) {
            diags_.error("E2014", "Cannot index into value of type '" + target_ty->to_string() + "'", e->span);
        }
        return Type::make(TypeKind::Any);
    }

    if (auto* e = dynamic_cast<const UnaryExpr*>(expr)) {
        TypePtr op_ty = check_expr(e->operand.get(), scope);
        if (e->op == "!") {
            if (op_ty->kind != TypeKind::Bool && op_ty->kind != TypeKind::Any && op_ty->kind != TypeKind::Unknown) {
                diags_.error("E2011", "Unary '!' requires a 'bool' operand, got '" + op_ty->to_string() + "'", e->span);
                return Type::make(TypeKind::Unknown);
            }
            return Type::make(TypeKind::Bool);
        }
        if (e->op == "-") {
            if (!op_ty->is_numeric() && op_ty->kind != TypeKind::Tensor && op_ty->kind != TypeKind::Any && op_ty->kind != TypeKind::Unknown) {
                diags_.error("E2011", "Unary '-' requires a numeric or tensor operand, got '" + op_ty->to_string() + "'", e->span);
                return Type::make(TypeKind::Unknown);
            }
            return op_ty;
        }
    }

    if (auto* e = dynamic_cast<const BinaryExpr*>(expr)) {
        TypePtr lt = check_expr(e->left.get(), scope);
        TypePtr rt = check_expr(e->right.get(), scope);

        if (e->op == "&&" || e->op == "||") {
            if ((lt->kind != TypeKind::Bool && lt->kind != TypeKind::Any && lt->kind != TypeKind::Unknown) ||
                (rt->kind != TypeKind::Bool && rt->kind != TypeKind::Any && rt->kind != TypeKind::Unknown)) {
                diags_.error("E2012",
                    "Logical operator '" + e->op + "' requires 'bool' operands, got '" + lt->to_string() + "' and '" + rt->to_string() + "'",
                    e->span);
            }
            return Type::make(TypeKind::Bool);
        }
        if (e->op == "==" || e->op == "!=") {
            return Type::make(TypeKind::Bool);
        }
        if (e->op == "<" || e->op == "<=" || e->op == ">" || e->op == ">=") {
            if ((!lt->is_numeric() && lt->kind != TypeKind::Any && lt->kind != TypeKind::Unknown) ||
                (!rt->is_numeric() && rt->kind != TypeKind::Any && rt->kind != TypeKind::Unknown)) {
                diags_.error("E2012",
                    "Comparison '" + e->op + "' requires numeric operands, got '" + lt->to_string() + "' and '" + rt->to_string() + "'",
                    e->span);
            }
            return Type::make(TypeKind::Bool);
        }
        if (lt->kind == TypeKind::Tensor || rt->kind == TypeKind::Tensor) {
            if (e->op == "+" || e->op == "-" || e->op == "*" || e->op == "/") {
                if ((lt->kind == TypeKind::Tensor || lt->is_numeric() || lt->kind == TypeKind::Any) &&
                    (rt->kind == TypeKind::Tensor || rt->is_numeric() || rt->kind == TypeKind::Any)) {
                    return lt->kind == TypeKind::Tensor ? lt : rt;
                }
            }
        }
        if (e->op == "+") {
            if (lt->kind == TypeKind::Str && rt->kind == TypeKind::Str) return Type::make(TypeKind::Str);
            if (lt->is_numeric() && rt->is_numeric()) return common_numeric_type(lt, rt);
            if (lt->kind == TypeKind::Any || rt->kind == TypeKind::Any ||
                lt->kind == TypeKind::Unknown || rt->kind == TypeKind::Unknown) {
                return Type::make(TypeKind::Any);
            }
            diags_.error("E2012",
                "Operator '+' requires two numbers, two strings, or tensors, got '" + lt->to_string() + "' and '" + rt->to_string() + "'",
                e->span);
            return Type::make(TypeKind::Unknown);
        }
        if (e->op == "-" || e->op == "*" || e->op == "/") {
            if (lt->is_numeric() && rt->is_numeric()) return common_numeric_type(lt, rt);
            if (lt->kind == TypeKind::Any || rt->kind == TypeKind::Any ||
                lt->kind == TypeKind::Unknown || rt->kind == TypeKind::Unknown) {
                return Type::make(TypeKind::Any);
            }
            diags_.error("E2012",
                "Operator '" + e->op + "' requires numeric or tensor operands, got '" + lt->to_string() + "' and '" + rt->to_string() + "'",
                e->span);
            return Type::make(TypeKind::Unknown);
        }
        if (e->op == "%") {
            if (lt->kind == TypeKind::I64 && rt->kind == TypeKind::I64) return Type::make(TypeKind::I64);
            if (lt->kind == TypeKind::Any || rt->kind == TypeKind::Any ||
                lt->kind == TypeKind::Unknown || rt->kind == TypeKind::Unknown) {
                return Type::make(TypeKind::I64);
            }
            diags_.error("E2012",
                "Operator '%' requires 'i64' operands, got '" + lt->to_string() + "' and '" + rt->to_string() + "'",
                e->span);
            return Type::make(TypeKind::Unknown);
        }
    }

    if (auto* e = dynamic_cast<const CallExpr*>(expr)) {
        TypePtr callee_ty = check_expr(e->callee.get(), scope);
        std::string fn_name = "<expr>";
        const FnDecl* fn_decl = nullptr;
        if (auto* id = dynamic_cast<const IdentExpr*>(e->callee.get())) {
            fn_name = id->name;
            if (const Symbol* sym = scope->lookup(fn_name)) {
                fn_decl = sym->fn_decl;
            }
        }
        std::vector<TypePtr> arg_types;
        arg_types.reserve(e->args.size());
        for (const auto& a : e->args) {
            arg_types.push_back(check_expr(a.value.get(), scope));
        }
        return check_call_args(callee_ty, fn_decl, fn_name, arg_types, e->args, e->span);
    }

    if (auto* e = dynamic_cast<const PipelineExpr*>(expr)) {
        TypePtr lhs_ty = check_expr(e->left.get(), scope);
        if (auto* rhs_call = dynamic_cast<const CallExpr*>(e->right.get())) {
            TypePtr callee_ty = check_expr(rhs_call->callee.get(), scope);
            std::string fn_name = "<expr>";
            const FnDecl* fn_decl = nullptr;
            if (auto* id = dynamic_cast<const IdentExpr*>(rhs_call->callee.get())) {
                fn_name = id->name;
                if (const Symbol* sym = scope->lookup(fn_name)) {
                    fn_decl = sym->fn_decl;
                }
            }
            std::vector<TypePtr> arg_types;
            arg_types.push_back(lhs_ty);
            for (const auto& a : rhs_call->args) {
                arg_types.push_back(check_expr(a.value.get(), scope));
            }
            std::vector<CallArg> dummy_raw;
            dummy_raw.push_back(CallArg{std::nullopt, nullptr});
            for (const auto& a : rhs_call->args) {
                dummy_raw.push_back(CallArg{a.name, nullptr});
            }
            return check_call_args(callee_ty, fn_decl, fn_name, arg_types, dummy_raw, e->span);
        }

        TypePtr rhs_ty = check_expr(e->right.get(), scope);
        std::string fn_name = "<expr>";
        const FnDecl* fn_decl = nullptr;
        if (auto* id = dynamic_cast<const IdentExpr*>(e->right.get())) {
            fn_name = id->name;
            if (const Symbol* sym = scope->lookup(fn_name)) {
                fn_decl = sym->fn_decl;
            }
        }
        return check_call_args(rhs_ty, fn_decl, fn_name, {lhs_ty}, {}, e->span);
    }

    return Type::make(TypeKind::Unknown);
}

} // namespace rex

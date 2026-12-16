#include "frontend/ast.hpp"

#include <sstream>

namespace rex {

namespace {

void indent_pad(std::ostringstream& out, int indent) {
    for (int i = 0; i < indent; ++i) {
        out << "  ";
    }
}

void dump_stmt(const Stmt* stmt, std::ostringstream& out, int indent);

void dump_expr(const Expr* expr, std::ostringstream& out, int indent) {
    if (!expr) {
        indent_pad(out, indent);
        out << "<null-expr>\n";
        return;
    }
    indent_pad(out, indent);
    if (auto* e = dynamic_cast<const IntLitExpr*>(expr)) {
        out << "IntLit(" << e->value << ")\n";
        return;
    } else if (auto* e = dynamic_cast<const FloatLitExpr*>(expr)) {
        out << "FloatLit(" << e->value << ")\n";
        return;
    } else if (auto* e = dynamic_cast<const StringLitExpr*>(expr)) {
        out << "StringLit(\"" << e->value << "\")\n";
        return;
    } else if (auto* e = dynamic_cast<const BoolLitExpr*>(expr)) {
        out << "BoolLit(" << (e->value ? "true" : "false") << ")\n";
        return;
    } else if (dynamic_cast<const NullLitExpr*>(expr)) {
        out << "NullLit\n";
        return;
    } else if (auto* e = dynamic_cast<const IdentExpr*>(expr)) {
        out << "Ident(" << e->name << ")\n";
        return;
    } else if (auto* e = dynamic_cast<const MapLitExpr*>(expr)) {
        out << "MapLit(" << e->entries.size() << " entries)\n";
        for (const auto& kv : e->entries) {
            indent_pad(out, indent + 1);
            out << kv.key << ":\n";
            dump_expr(kv.value.get(), out, indent + 2);
        }
        return;
    }
    if (auto* e = dynamic_cast<const ArrayLitExpr*>(expr)) {
        out << "ArrayLit[\n";
        for (const auto& el : e->elements) {
            dump_expr(el.get(), out, indent + 1);
        }
        indent_pad(out, indent);
        out << "]\n";
    } else if (auto* e = dynamic_cast<const IndexExpr*>(expr)) {
        out << "IndexExpr\n";
        dump_expr(e->target.get(), out, indent + 1);
        dump_expr(e->index.get(), out, indent + 1);
    } else if (auto* e = dynamic_cast<const MemberExpr*>(expr)) {
        out << "Member(." << e->member << ")\n";
        dump_expr(e->target.get(), out, indent + 1);
    } else if (auto* e = dynamic_cast<const StructInitExpr*>(expr)) {
        out << "StructInit(" << e->struct_name << ")\n";
        for (const auto& f : e->fields) {
            indent_pad(out, indent + 1);
            out << f.name << ":\n";
            dump_expr(f.value.get(), out, indent + 2);
        }
    } else if (auto* e = dynamic_cast<const UnaryExpr*>(expr)) {
        out << "Unary(" << e->op << ")\n";
        dump_expr(e->operand.get(), out, indent + 1);
    } else if (auto* e = dynamic_cast<const BinaryExpr*>(expr)) {
        out << "Binary(" << e->op << ")\n";
        dump_expr(e->left.get(), out, indent + 1);
        dump_expr(e->right.get(), out, indent + 1);
    } else if (auto* e = dynamic_cast<const CallExpr*>(expr)) {
        out << "Call\n";
        dump_expr(e->callee.get(), out, indent + 1);
        for (const auto& arg : e->args) {
            if (arg.name) {
                indent_pad(out, indent + 1);
                out << "NamedArg(" << *arg.name << "):\n";
                dump_expr(arg.value.get(), out, indent + 2);
            } else {
                dump_expr(arg.value.get(), out, indent + 1);
            }
        }
    } else if (auto* e = dynamic_cast<const PipelineExpr*>(expr)) {
        out << "Pipeline(|>)\n";
        dump_expr(e->left.get(), out, indent + 1);
        dump_expr(e->right.get(), out, indent + 1);
    } else if (auto* e = dynamic_cast<const InferExpr*>(expr)) {
        out << "Infer\n";
        dump_expr(e->model.get(), out, indent + 1);
        dump_expr(e->input.get(), out, indent + 1);
    } else {
        out << "<unknown-expr>\n";
    }
}

void dump_stmt(const Stmt* stmt, std::ostringstream& out, int indent) {
    if (!stmt) return;
    indent_pad(out, indent);
    if (auto* s = dynamic_cast<const LetStmt*>(stmt)) {
        out << "Let(" << s->name;
        if (s->type_annotation) out << ": " << *s->type_annotation;
        out << ")\n";
        dump_expr(s->initializer.get(), out, indent + 1);
    } else if (auto* s = dynamic_cast<const VarStmt*>(stmt)) {
        out << "Var(" << s->name;
        if (s->type_annotation) out << ": " << *s->type_annotation;
        out << ")\n";
        dump_expr(s->initializer.get(), out, indent + 1);
    } else if (auto* s = dynamic_cast<const AssignStmt*>(stmt)) {
        out << "Assign(" << s->name << ")\n";
        dump_expr(s->value.get(), out, indent + 1);
    } else if (auto* s = dynamic_cast<const IndexAssignStmt*>(stmt)) {
        out << "IndexAssign\n";
        dump_expr(s->target.get(), out, indent + 1);
        dump_expr(s->index.get(), out, indent + 1);
        dump_expr(s->value.get(), out, indent + 1);
    } else if (auto* s = dynamic_cast<const MemberAssignStmt*>(stmt)) {
        out << "MemberAssign(." << s->member << ")\n";
        dump_expr(s->target.get(), out, indent + 1);
        dump_expr(s->value.get(), out, indent + 1);
    } else if (auto* s = dynamic_cast<const BlockStmt*>(stmt)) {
        out << "Block\n";
        for (const auto& st : s->statements) {
            dump_stmt(st.get(), out, indent + 1);
        }
    } else if (auto* s = dynamic_cast<const IfStmt*>(stmt)) {
        out << "If\n";
        dump_expr(s->condition.get(), out, indent + 1);
        dump_stmt(s->then_branch.get(), out, indent + 1);
        if (s->else_branch) {
            indent_pad(out, indent);
            out << "Else\n";
            dump_stmt(s->else_branch.get(), out, indent + 1);
        }
    } else if (auto* s = dynamic_cast<const WhileStmt*>(stmt)) {
        out << "While\n";
        dump_expr(s->condition.get(), out, indent + 1);
        dump_stmt(s->body.get(), out, indent + 1);
    } else if (auto* s = dynamic_cast<const ForStmt*>(stmt)) {
        out << "For(" << s->var_name << " in)\n";
        dump_expr(s->iterable.get(), out, indent + 1);
        dump_stmt(s->body.get(), out, indent + 1);
    } else if (dynamic_cast<const BreakStmt*>(stmt)) {
        out << "Break\n";
    } else if (dynamic_cast<const ContinueStmt*>(stmt)) {
        out << "Continue\n";
    } else if (auto* s = dynamic_cast<const ReturnStmt*>(stmt)) {
        out << "Return\n";
        if (s->value) dump_expr(s->value.get(), out, indent + 1);
    } else if (auto* s = dynamic_cast<const PrintStmt*>(stmt)) {
        out << "Print\n";
        for (const auto& a : s->args) {
            dump_expr(a.get(), out, indent + 1);
        }
    } else if (auto* s = dynamic_cast<const ExprStmt*>(stmt)) {
        out << "ExprStmt\n";
        dump_expr(s->expr.get(), out, indent + 1);
    } else if (auto* s = dynamic_cast<const MatchStmt*>(stmt)) {
        out << "Match\n";
        dump_expr(s->subject.get(), out, indent + 1);
        for (const auto& arm : s->arms) {
            indent_pad(out, indent + 1);
            out << (arm.is_wildcard ? "Case(_)\n" : "Case\n");
            if (arm.pattern) dump_expr(arm.pattern.get(), out, indent + 2);
            dump_stmt(arm.body.get(), out, indent + 2);
        }
    } else if (auto* s = dynamic_cast<const TryCatchStmt*>(stmt)) {
        out << "TryCatch(" << s->err_var << ")\n";
        dump_stmt(s->try_block.get(), out, indent + 1);
        dump_stmt(s->catch_block.get(), out, indent + 1);
    } else if (auto* s = dynamic_cast<const ThrowStmt*>(stmt)) {
        out << "Throw\n";
        dump_expr(s->value.get(), out, indent + 1);
    } else if (auto* s = dynamic_cast<const FnDecl*>(stmt)) {
        out << "FnDecl(" << s->name << "(";
        for (size_t i = 0; i < s->params.size(); ++i) {
            if (i > 0) out << ", ";
            out << s->params[i].name;
            if (s->params[i].type_annotation) out << ": " << *s->params[i].type_annotation;
        }
        out << ")";
        if (s->return_type) out << " -> " << *s->return_type;
        out << ")\n";
        dump_stmt(s->body.get(), out, indent + 1);
    } else if (auto* s = dynamic_cast<const StructDecl*>(stmt)) {
        out << "StructDecl(" << s->name << ")\n";
        for (const auto& f : s->fields) {
            indent_pad(out, indent + 1);
            out << f.name << ": " << f.type_annotation << "\n";
        }
    } else if (auto* s = dynamic_cast<const EnumDecl*>(stmt)) {
        out << "EnumDecl(" << s->name << ")\n";
        for (const auto& v : s->variants) {
            indent_pad(out, indent + 1);
            out << v << "\n";
        }
    } else if (auto* s = dynamic_cast<const ModelDecl*>(stmt)) {
        out << "ModelDecl(" << s->name << ")\n";
        for (const auto& prop : s->properties) {
            indent_pad(out, indent + 1);
            out << "Prop(" << prop.key << "):\n";
            dump_expr(prop.value.get(), out, indent + 2);
        }
        if (!s->layers.empty()) {
            indent_pad(out, indent + 1);
            out << "Layers:\n";
            for (const auto& l : s->layers) {
                indent_pad(out, indent + 2);
                out << l.name << "(" << l.args.size() << " args)\n";
            }
        }
    } else if (auto* s = dynamic_cast<const ImportStmt*>(stmt)) {
        out << "Import(\"" << s->path << "\"";
        if (s->alias) out << " as " << *s->alias;
        out << ")\n";
    } else if (auto* s = dynamic_cast<const DatasetDecl*>(stmt)) {
        out << "DatasetDecl(" << s->name << ")\n";
        for (const auto& prop : s->properties) {
            indent_pad(out, indent + 1);
            out << "Prop(" << prop.key << "):\n";
            dump_expr(prop.value.get(), out, indent + 2);
        }
    } else if (auto* s = dynamic_cast<const TrainStmt*>(stmt)) {
        out << "TrainStmt(" << s->model_name << " using " << s->dataset_name << ")\n";
        for (const auto& prop : s->config) {
            indent_pad(out, indent + 1);
            out << "Config(" << prop.key << "):\n";
            dump_expr(prop.value.get(), out, indent + 2);
        }
    } else {
        out << "<unknown-stmt>\n";
    }
}

} // namespace

std::string dump_ast(const Program& program) {
    std::ostringstream out;
    out << "Program\n";
    for (const auto& stmt : program.statements) {
        dump_stmt(stmt.get(), out, 1);
    }
    return out.str();
}

} // namespace rex

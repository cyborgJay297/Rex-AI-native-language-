#pragma once

#include "frontend/diagnostics.hpp"
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace rex {

struct Expr {
    SourceSpan span;
    virtual ~Expr() = default;
};

struct Stmt {
    SourceSpan span;
    virtual ~Stmt() = default;
};

using ExprPtr = std::unique_ptr<Expr>;
using StmtPtr = std::unique_ptr<Stmt>;

struct IntLitExpr : Expr {
    int64_t value = 0;
};

struct FloatLitExpr : Expr {
    double value = 0.0;
};

struct StringLitExpr : Expr {
    std::string value;
};

struct BoolLitExpr : Expr {
    bool value = false;
};

struct NullLitExpr : Expr {};

struct IdentExpr : Expr {
    std::string name;
};

struct ArrayLitExpr : Expr {
    std::vector<ExprPtr> elements;
};

struct MapLitEntry {
    std::string key;
    ExprPtr value;
};

struct MapLitExpr : Expr {
    std::vector<MapLitEntry> entries;
};

struct IndexExpr : Expr {
    ExprPtr target;
    ExprPtr index;
};

struct MemberExpr : Expr {
    ExprPtr target;
    std::string member;
};

struct FieldInit {
    std::string name;
    ExprPtr value;
};

struct StructInitExpr : Expr {
    std::string struct_name;
    std::vector<FieldInit> fields;
};

struct UnaryExpr : Expr {
    std::string op;
    ExprPtr operand;
};

struct BinaryExpr : Expr {
    std::string op;
    ExprPtr left;
    ExprPtr right;
};

struct CallArg {
    std::optional<std::string> name;
    ExprPtr value;
};

struct CallExpr : Expr {
    ExprPtr callee;
    std::vector<CallArg> args;
};

struct PipelineExpr : Expr {
    ExprPtr left;
    ExprPtr right;
};

struct InferExpr : Expr {
    ExprPtr model;
    ExprPtr input;
};

// Statements & Declarations

struct LetStmt : Stmt {
    std::string name;
    std::optional<std::string> type_annotation;
    ExprPtr initializer;
    bool is_const = false;
};

struct VarStmt : Stmt {
    std::string name;
    std::optional<std::string> type_annotation;
    ExprPtr initializer;
};

struct AssignStmt : Stmt {
    std::string name;
    ExprPtr value;
};

struct IndexAssignStmt : Stmt {
    ExprPtr target;
    ExprPtr index;
    ExprPtr value;
};

struct MemberAssignStmt : Stmt {
    ExprPtr target;
    std::string member;
    ExprPtr value;
};

struct BlockStmt : Stmt {
    std::vector<StmtPtr> statements;
};

struct IfStmt : Stmt {
    ExprPtr condition;
    std::unique_ptr<BlockStmt> then_branch;
    StmtPtr else_branch;
};

struct WhileStmt : Stmt {
    ExprPtr condition;
    std::unique_ptr<BlockStmt> body;
};

struct ForStmt : Stmt {
    std::string var_name;
    ExprPtr iterable;
    std::unique_ptr<BlockStmt> body;
};

struct BreakStmt : Stmt {};
struct ContinueStmt : Stmt {};

struct ReturnStmt : Stmt {
    ExprPtr value;
};

struct PrintStmt : Stmt {
    std::vector<ExprPtr> args;
};

struct ExprStmt : Stmt {
    ExprPtr expr;
};

struct MatchArm {
    bool is_wildcard = false;
    ExprPtr pattern; // nullptr if wildcard
    std::unique_ptr<BlockStmt> body;
};

struct MatchStmt : Stmt {
    ExprPtr subject;
    std::vector<MatchArm> arms;
};

struct TryCatchStmt : Stmt {
    std::unique_ptr<BlockStmt> try_block;
    std::string err_var;
    std::unique_ptr<BlockStmt> catch_block;
};

struct ThrowStmt : Stmt {
    ExprPtr value;
};

struct Param {
    std::string name;
    std::optional<std::string> type_annotation;
};

struct FnDecl : Stmt {
    std::string name;
    std::vector<Param> params;
    std::optional<std::string> return_type;
    std::unique_ptr<BlockStmt> body;
};

struct StructField {
    std::string name;
    std::string type_annotation;
};

struct StructDecl : Stmt {
    std::string name;
    std::vector<StructField> fields;
};

struct EnumDecl : Stmt {
    std::string name;
    std::vector<std::string> variants;
};

struct PropertyEntry {
    std::string key;
    ExprPtr value;
};

struct LayerSpec {
    std::string name;
    std::vector<CallArg> args;
};

struct ModelDecl : Stmt {
    std::string name;
    std::vector<PropertyEntry> properties;
    std::vector<LayerSpec> layers;
};

struct ImportStmt : Stmt {
    std::string path;
    std::optional<std::string> alias;
};

struct DatasetDecl : Stmt {
    std::string name;
    std::vector<PropertyEntry> properties;
};

struct TrainStmt : Stmt {
    std::string model_name;
    std::string dataset_name;
    std::vector<PropertyEntry> config;
};

struct Program {
    std::vector<StmtPtr> statements;
};

std::string dump_ast(const Program& program);

} // namespace rex

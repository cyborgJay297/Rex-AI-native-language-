#pragma once

#include "frontend/ast.hpp"
#include "frontend/diagnostics.hpp"
#include "frontend/token.hpp"
#include <vector>

namespace rex {

class Parser {
public:
    Parser(std::vector<Token> tokens, DiagnosticEngine& diags);
    Program parse();

private:
    const Token& peek(int offset = 0) const;
    const Token& previous() const;
    bool is_at_end() const;
    bool check(TokenKind kind) const;
    bool match(TokenKind kind);
    const Token& advance();
    const Token& consume(TokenKind kind, const std::string& code, const std::string& message);
    void synchronize();
    void consume_optional_semicolon();

    std::string parse_type_annotation();

    StmtPtr parse_declaration();
    StmtPtr parse_import_stmt();
    StmtPtr parse_fn_decl();
    StmtPtr parse_struct_decl();
    StmtPtr parse_enum_decl();
    StmtPtr parse_model_decl();
    StmtPtr parse_dataset_decl();
    StmtPtr parse_train_stmt();
    StmtPtr parse_let_or_var(bool is_mutable, bool is_const = false);
    StmtPtr parse_statement();
    std::unique_ptr<BlockStmt> parse_block();
    StmtPtr parse_if_stmt();
    StmtPtr parse_while_stmt();
    StmtPtr parse_for_stmt();
    StmtPtr parse_match_stmt();
    StmtPtr parse_try_catch_stmt();
    StmtPtr parse_throw_stmt();
    StmtPtr parse_return_stmt();
    StmtPtr parse_print_stmt();
    StmtPtr parse_expr_or_assign_stmt();

    ExprPtr parse_expression(bool allow_struct_init = true);
    ExprPtr parse_pipeline();
    ExprPtr parse_or();
    ExprPtr parse_and();
    ExprPtr parse_equality();
    ExprPtr parse_comparison();
    ExprPtr parse_term();
    ExprPtr parse_factor();
    ExprPtr parse_unary();
    ExprPtr parse_postfix();
    ExprPtr parse_primary();
    std::vector<CallArg> parse_arg_list();

    std::vector<Token> tokens_;
    DiagnosticEngine& diags_;
    size_t pos_ = 0;
    size_t declaration_depth_ = 0;
    size_t expression_depth_ = 0;
    bool allow_struct_init_ = true;
};

} // namespace rex

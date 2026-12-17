#include "frontend/parser.hpp"
#include "runtime/int_math.hpp"

#include <stdexcept>

namespace rex {

namespace {
struct ParseError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
constexpr size_t kMaxParseDepth = 256;

struct DepthGuard {
    size_t& depth;
    explicit DepthGuard(size_t& value) : depth(value) { ++depth; }
    ~DepthGuard() { --depth; }
};
} // namespace

Parser::Parser(std::vector<Token> tokens, DiagnosticEngine& diags)
    : tokens_(std::move(tokens)), diags_(diags) {}

const Token& Parser::peek(int offset) const {
    size_t idx = pos_ + static_cast<size_t>(offset);
    if (idx >= tokens_.size()) return tokens_.back();
    return tokens_[idx];
}

const Token& Parser::previous() const {
    if (pos_ == 0) return tokens_.front();
    return tokens_[pos_ - 1];
}

bool Parser::is_at_end() const {
    return peek().kind == TokenKind::Eof;
}

bool Parser::check(TokenKind kind) const {
    return peek().kind == kind;
}

bool Parser::match(TokenKind kind) {
    if (!check(kind)) return false;
    advance();
    return true;
}

const Token& Parser::advance() {
    if (!is_at_end()) ++pos_;
    return previous();
}

const Token& Parser::consume(TokenKind kind, const std::string& code, const std::string& message) {
    if (check(kind)) return advance();
    diags_.error(code, message + " (found '" + peek().lexeme + "')", peek().span);
    throw ParseError(message);
}

void Parser::synchronize() {
    advance();
    while (!is_at_end()) {
        if (previous().kind == TokenKind::Semicolon || previous().kind == TokenKind::RBrace) {
            return;
        }
        switch (peek().kind) {
            case TokenKind::KwFn:
            case TokenKind::KwLet:
            case TokenKind::KwConst:
            case TokenKind::KwVar:
            case TokenKind::KwIf:
            case TokenKind::KwWhile:
            case TokenKind::KwFor:
            case TokenKind::KwReturn:
            case TokenKind::KwPrint:
            case TokenKind::KwModel:
            case TokenKind::KwDataset:
            case TokenKind::KwImport:
            case TokenKind::KwStruct:
            case TokenKind::KwEnum:
            case TokenKind::KwTrain:
            case TokenKind::KwMatch:
            case TokenKind::KwTry:
                return;
            default:
                advance();
        }
    }
}

void Parser::consume_optional_semicolon() {
    match(TokenKind::Semicolon);
}

std::string Parser::parse_type_annotation() {
    // Supports: i32, f32, bool, str, f32[224, 224, 3], tensor<f32>[32, 32]
    std::string ty;
    if (check(TokenKind::KwTensor)) {
        ty += advance().lexeme;
        if (match(TokenKind::Less)) {
            std::string inner = parse_type_annotation();
            ty.push_back('<');
            ty += inner;
            consume(TokenKind::Greater, "E1001", "Expected '>' in tensor type");
            ty.push_back('>');
        }
    } else if (check(TokenKind::Ident)) {
        ty += advance().lexeme;
        if (match(TokenKind::Less)) {
            std::string first_arg = parse_type_annotation();
            ty.push_back('<');
            ty += first_arg;
            if (match(TokenKind::Comma)) {
                std::string second_arg = parse_type_annotation();
                ty += ", ";
                ty += second_arg;
            }
            consume(TokenKind::Greater, "E1001", "Expected '>' in generic type");
            ty.push_back('>');
        }
    } else {
        diags_.error("E1002", "Expected type name", peek().span);
        throw ParseError("Expected type name");
    }

    if (match(TokenKind::LBracket)) {
        if (match(TokenKind::RBracket)) {
            ty = "array<" + ty + ">";
            while (match(TokenKind::LBracket)) {
                consume(TokenKind::RBracket, "E1004", "Expected ']' after array type");
                ty = "array<" + ty + ">";
            }
            return ty;
        }
        ty += "[";
        bool first = true;
        do {
            if (!first) ty += ", ";
            first = false;
            if (check(TokenKind::IntLit) || check(TokenKind::Ident)) {
                ty += advance().lexeme;
            } else {
                diags_.error("E1003", "Expected dimension size or symbol in tensor shape", peek().span);
                throw ParseError("Expected dimension");
            }
        } while (match(TokenKind::Comma));
        consume(TokenKind::RBracket, "E1004", "Expected ']' after shape dimensions");
        ty += "]";
    }
    return ty;
}

Program Parser::parse() {
    Program program;
    while (!is_at_end()) {
        try {
            if (match(TokenKind::Semicolon)) continue;
            auto stmt = parse_declaration();
            if (stmt) program.statements.push_back(std::move(stmt));
        } catch (const ParseError&) {
            synchronize();
        }
    }
    return program;
}

StmtPtr Parser::parse_declaration() {
    if (declaration_depth_ >= kMaxParseDepth) {
        diags_.error("E1017", "Maximum declaration nesting depth exceeded", peek().span);
        throw ParseError("Maximum declaration nesting depth exceeded");
    }
    DepthGuard depth(declaration_depth_);
    if (match(TokenKind::KwImport)) return parse_import_stmt();
    if (match(TokenKind::KwFn)) return parse_fn_decl();
    if (match(TokenKind::KwStruct)) return parse_struct_decl();
    if (match(TokenKind::KwEnum)) return parse_enum_decl();
    if (match(TokenKind::KwModel)) return parse_model_decl();
    if (match(TokenKind::KwDataset)) return parse_dataset_decl();
    if (match(TokenKind::KwTrain)) return parse_train_stmt();
    if (match(TokenKind::KwLet)) return parse_let_or_var(false, false);
    if (match(TokenKind::KwConst)) return parse_let_or_var(false, true);
    if (match(TokenKind::KwVar)) return parse_let_or_var(true);
    return parse_statement();
}


StmtPtr Parser::parse_import_stmt() {
    Token kw = previous();
    Token path_tok = consume(TokenKind::StringLit, "E1005", "Expected module path string after 'import'");
    auto imp = std::make_unique<ImportStmt>();
    imp->span = kw.span;
    imp->path = path_tok.lexeme;
    if (check(TokenKind::Ident) && peek().lexeme == "as") {
        advance();
        Token alias_tok = consume(TokenKind::Ident, "E1006", "Expected alias name after 'as'");
        imp->alias = alias_tok.lexeme;
    }
    consume_optional_semicolon();
    return imp;
}


StmtPtr Parser::parse_struct_decl() {
    auto st = std::make_unique<StructDecl>();
    Token name_tok = consume(TokenKind::Ident, "E1100", "Expected struct name after 'struct'");
    st->span = name_tok.span;
    st->name = name_tok.lexeme;
    consume(TokenKind::LBrace, "E1101", "Expected '{' after struct name");
    while (!check(TokenKind::RBrace) && !is_at_end()) {
        Token fname = consume(TokenKind::Ident, "E1102", "Expected field name in struct");
        consume(TokenKind::Colon, "E1103", "Expected ':' after struct field name");
        std::string ftype = parse_type_annotation();
        st->fields.push_back(StructField{fname.lexeme, ftype});
        match(TokenKind::Comma);
    }
    consume(TokenKind::RBrace, "E1104", "Expected '}' to close struct");
    return st;
}

StmtPtr Parser::parse_enum_decl() {
    auto en = std::make_unique<EnumDecl>();
    Token name_tok = consume(TokenKind::Ident, "E1110", "Expected enum name after 'enum'");
    en->span = name_tok.span;
    en->name = name_tok.lexeme;
    consume(TokenKind::LBrace, "E1111", "Expected '{' after enum name");
    while (!check(TokenKind::RBrace) && !is_at_end()) {
        Token vname = consume(TokenKind::Ident, "E1112", "Expected variant name in enum");
        en->variants.push_back(vname.lexeme);
        if (!match(TokenKind::Comma)) break;
    }
    consume(TokenKind::RBrace, "E1113", "Expected '}' to close enum");
    return en;
}

StmtPtr Parser::parse_train_stmt() {
    auto tr = std::make_unique<TrainStmt>();
    tr->span = previous().span;
    Token model_tok = consume(TokenKind::Ident, "E1120", "Expected model name after 'train'");
    tr->model_name = model_tok.lexeme;
    consume(TokenKind::KwUsing, "E1121", "Expected 'using' after model name in 'train'");
    Token ds_tok = consume(TokenKind::Ident, "E1122", "Expected dataset name after 'using'");
    tr->dataset_name = ds_tok.lexeme;
    consume(TokenKind::LBrace, "E1123", "Expected '{' to open train configuration");
    while (!check(TokenKind::RBrace) && !is_at_end()) {
        Token key_tok = consume(TokenKind::Ident, "E1124", "Expected config key in train block");
        consume(TokenKind::Colon, "E1125", "Expected ':' after config key in train block");
        ExprPtr val = parse_expression();
        tr->config.push_back(PropertyEntry{key_tok.lexeme, std::move(val)});
        match(TokenKind::Comma);
    }
    consume(TokenKind::RBrace, "E1126", "Expected '}' to close train block");
    return tr;
}

StmtPtr Parser::parse_match_stmt() {
    auto m = std::make_unique<MatchStmt>();
    m->span = previous().span;
    m->subject = parse_expression(false);
    consume(TokenKind::LBrace, "E1130", "Expected '{' to open match body");
    while (!check(TokenKind::RBrace) && !is_at_end()) {
        consume(TokenKind::KwCase, "E1131", "Expected 'case' inside match block");
        MatchArm arm;
        if (check(TokenKind::Ident) && peek().lexeme == "_") {
            advance();
            arm.is_wildcard = true;
        } else {
            arm.pattern = parse_expression(false);
        }
        consume(TokenKind::FatArrow, "E1132", "Expected '=>' after case pattern");
        if (check(TokenKind::LBrace)) {
            arm.body = parse_block();
        } else {
            auto blk = std::make_unique<BlockStmt>();
            blk->span = peek().span;
            blk->statements.push_back(parse_statement());
            arm.body = std::move(blk);
        }
        m->arms.push_back(std::move(arm));
    }
    consume(TokenKind::RBrace, "E1133", "Expected '}' to close match block");
    return m;
}

StmtPtr Parser::parse_try_catch_stmt() {
    auto tc = std::make_unique<TryCatchStmt>();
    tc->span = previous().span;
    tc->try_block = parse_block();
    consume(TokenKind::KwCatch, "E1140", "Expected 'catch' after try block");
    Token err_tok = consume(TokenKind::Ident, "E1141", "Expected error variable name after 'catch'");
    tc->err_var = err_tok.lexeme;
    tc->catch_block = parse_block();
    return tc;
}

StmtPtr Parser::parse_throw_stmt() {
    auto th = std::make_unique<ThrowStmt>();
    th->span = previous().span;
    th->value = parse_expression();
    consume_optional_semicolon();
    return th;
}

StmtPtr Parser::parse_fn_decl() {
    auto fn = std::make_unique<FnDecl>();
    Token name_tok = consume(TokenKind::Ident, "E1010", "Expected function name after 'fn'");
    fn->span = name_tok.span;
    fn->name = name_tok.lexeme;

    consume(TokenKind::LParen, "E1011", "Expected '(' after function name");
    if (!check(TokenKind::RParen)) {
        do {
            Token p_tok = consume(TokenKind::Ident, "E1012", "Expected parameter name");
            Param p;
            p.name = p_tok.lexeme;
            if (match(TokenKind::Colon)) {
                p.type_annotation = parse_type_annotation();
            }
            fn->params.push_back(std::move(p));
        } while (match(TokenKind::Comma));
    }
    consume(TokenKind::RParen, "E1013", "Expected ')' after parameters");

    if (match(TokenKind::Arrow)) {
        fn->return_type = parse_type_annotation();
    }

    fn->body = parse_block();
    return fn;
}

StmtPtr Parser::parse_model_decl() {
    auto model = std::make_unique<ModelDecl>();
    Token name_tok = consume(TokenKind::Ident, "E1020", "Expected model name after 'model'");
    model->span = name_tok.span;
    model->name = name_tok.lexeme;

    consume(TokenKind::LBrace, "E1021", "Expected '{' to open model body");
    while (!check(TokenKind::RBrace) && !is_at_end()) {
        if (match(TokenKind::KwLayers)) {
            consume(TokenKind::LBrace, "E1022", "Expected '{' after 'layers'");
            while (!check(TokenKind::RBrace) && !is_at_end()) {
                Token layer_tok = consume(TokenKind::Ident, "E1023", "Expected layer name inside 'layers'");
                LayerSpec spec;
                spec.name = layer_tok.lexeme;
                if (match(TokenKind::LParen)) {
                    spec.args = parse_arg_list();
                    consume(TokenKind::RParen, "E1024", "Expected ')' after layer arguments");
                }
                model->layers.push_back(std::move(spec));
                match(TokenKind::Comma);
            }
            consume(TokenKind::RBrace, "E1025", "Expected '}' to close 'layers'");
        } else {
            Token key_tok = consume(TokenKind::Ident, "E1026", "Expected property name in model declaration");
            consume(TokenKind::Colon, "E1027", "Expected ':' after property name in model declaration");
            ExprPtr val = parse_expression();
            model->properties.push_back(PropertyEntry{key_tok.lexeme, std::move(val)});
            match(TokenKind::Comma);
        }
    }
    consume(TokenKind::RBrace, "E1028", "Expected '}' to close model declaration");
    return model;
}

StmtPtr Parser::parse_dataset_decl() {
    auto ds = std::make_unique<DatasetDecl>();
    Token name_tok = consume(TokenKind::Ident, "E1030", "Expected dataset name after 'dataset'");
    ds->span = name_tok.span;
    ds->name = name_tok.lexeme;

    consume(TokenKind::LBrace, "E1031", "Expected '{' to open dataset body");
    while (!check(TokenKind::RBrace) && !is_at_end()) {
        Token key_tok = consume(TokenKind::Ident, "E1032", "Expected property name in dataset declaration");
        consume(TokenKind::Colon, "E1033", "Expected ':' after property name in dataset declaration");
        ExprPtr val = parse_expression();
        ds->properties.push_back(PropertyEntry{key_tok.lexeme, std::move(val)});
        match(TokenKind::Comma);
    }
    consume(TokenKind::RBrace, "E1034", "Expected '}' to close dataset declaration");
    return ds;
}

StmtPtr Parser::parse_let_or_var(bool is_mutable, bool is_const) {
    Token name_tok = consume(TokenKind::Ident, "E1040", "Expected variable name");
    std::optional<std::string> ty;
    if (match(TokenKind::Colon)) {
        ty = parse_type_annotation();
    }
    consume(TokenKind::Equal, "E1041", "Expected '=' in variable declaration");
    ExprPtr init = parse_expression();
    consume_optional_semicolon();

    if (is_mutable) {
        auto s = std::make_unique<VarStmt>();
        s->span = name_tok.span;
        s->name = name_tok.lexeme;
        s->type_annotation = std::move(ty);
        s->initializer = std::move(init);
        return s;
    } else {
        auto s = std::make_unique<LetStmt>();
        s->span = name_tok.span;
        s->name = name_tok.lexeme;
        s->type_annotation = std::move(ty);
        s->initializer = std::move(init);
        s->is_const = is_const;
        return s;
    }
}

StmtPtr Parser::parse_statement() {
    if (check(TokenKind::LBrace)) return parse_block();
    if (match(TokenKind::KwIf)) return parse_if_stmt();
    if (match(TokenKind::KwWhile)) return parse_while_stmt();
    if (match(TokenKind::KwFor)) return parse_for_stmt();
    if (match(TokenKind::KwMatch)) return parse_match_stmt();
    if (match(TokenKind::KwTry)) return parse_try_catch_stmt();
    if (match(TokenKind::KwThrow)) return parse_throw_stmt();
    if (match(TokenKind::KwBreak)) { auto b = std::make_unique<BreakStmt>(); b->span = previous().span; consume_optional_semicolon(); return b; }
    if (match(TokenKind::KwContinue)) { auto c = std::make_unique<ContinueStmt>(); c->span = previous().span; consume_optional_semicolon(); return c; }
    if (match(TokenKind::KwReturn)) return parse_return_stmt();
    if (match(TokenKind::KwPrint)) return parse_print_stmt();
    return parse_expr_or_assign_stmt();
}

std::unique_ptr<BlockStmt> Parser::parse_block() {
    Token open = consume(TokenKind::LBrace, "E1050", "Expected '{' to start block");
    auto block = std::make_unique<BlockStmt>();
    block->span = open.span;
    while (!check(TokenKind::RBrace) && !is_at_end()) {
        if (match(TokenKind::Semicolon)) continue;
        block->statements.push_back(parse_declaration());
    }
    consume(TokenKind::RBrace, "E1051", "Expected '}' to close block");
    return block;
}

StmtPtr Parser::parse_if_stmt() {
    auto stmt = std::make_unique<IfStmt>();
    stmt->span = previous().span;
    stmt->condition = parse_expression(false);
    stmt->then_branch = parse_block();
    if (match(TokenKind::KwElse)) {
        if (match(TokenKind::KwIf)) {
            stmt->else_branch = parse_if_stmt();
        } else {
            stmt->else_branch = parse_block();
        }
    }
    return stmt;
}

StmtPtr Parser::parse_while_stmt() {
    auto stmt = std::make_unique<WhileStmt>();
    stmt->span = previous().span;
    stmt->condition = parse_expression(false);
    stmt->body = parse_block();
    return stmt;
}

StmtPtr Parser::parse_for_stmt() {
    auto stmt = std::make_unique<ForStmt>();
    stmt->span = previous().span;
    Token var_tok = consume(TokenKind::Ident, "E1060", "Expected loop variable name after 'for'");
    stmt->var_name = var_tok.lexeme;
    consume(TokenKind::KwIn, "E1061", "Expected 'in' after loop variable");
    stmt->iterable = parse_expression(false);
    stmt->body = parse_block();
    return stmt;
}

StmtPtr Parser::parse_return_stmt() {
    auto stmt = std::make_unique<ReturnStmt>();
    stmt->span = previous().span;
    if (!check(TokenKind::RBrace) && !check(TokenKind::Semicolon) && !is_at_end() &&
        peek().span.line == stmt->span.line) {
        stmt->value = parse_expression();
    }
    consume_optional_semicolon();
    return stmt;
}

StmtPtr Parser::parse_print_stmt() {
    auto stmt = std::make_unique<PrintStmt>();
    stmt->span = previous().span;
    if (match(TokenKind::LParen)) {
        if (!check(TokenKind::RParen)) {
            do {
                stmt->args.push_back(parse_expression());
            } while (match(TokenKind::Comma));
        }
        consume(TokenKind::RParen, "E1070", "Expected ')' after print arguments");
    } else {
        stmt->args.push_back(parse_expression());
    }
    consume_optional_semicolon();
    return stmt;
}

StmtPtr Parser::parse_expr_or_assign_stmt() {
    ExprPtr expr = parse_expression();
    if (match(TokenKind::Equal)) {
        if (auto* ident = dynamic_cast<IdentExpr*>(expr.get())) {
            auto assign = std::make_unique<AssignStmt>();
            assign->span = ident->span;
            assign->name = ident->name;
            assign->value = parse_expression();
            consume_optional_semicolon();
            return assign;
        }
        if (auto* idx = dynamic_cast<IndexExpr*>(expr.get())) {
            auto assign = std::make_unique<IndexAssignStmt>();
            assign->span = idx->span;
            assign->target = std::move(idx->target);
            assign->index = std::move(idx->index);
            assign->value = parse_expression();
            consume_optional_semicolon();
            return assign;
        }
        if (auto* mem = dynamic_cast<MemberExpr*>(expr.get())) {
            auto assign = std::make_unique<MemberAssignStmt>();
            assign->span = mem->span;
            assign->target = std::move(mem->target);
            assign->member = mem->member;
            assign->value = parse_expression();
            consume_optional_semicolon();
            return assign;
        }
        diags_.error("E1080", "Invalid assignment target", expr->span);
        throw ParseError("Invalid assignment target");
    }
    consume_optional_semicolon();
    auto s = std::make_unique<ExprStmt>();
    s->span = expr->span;
    s->expr = std::move(expr);
    return s;
}

ExprPtr Parser::parse_expression(bool allow_struct_init) {
    if (expression_depth_ >= kMaxParseDepth) {
        diags_.error("E1018", "Maximum expression nesting depth exceeded", peek().span);
        throw ParseError("Maximum expression nesting depth exceeded");
    }
    DepthGuard depth(expression_depth_);
    bool prev = allow_struct_init_;
    allow_struct_init_ = allow_struct_init;
    ExprPtr res = parse_pipeline();
    allow_struct_init_ = prev;
    return res;
}

ExprPtr Parser::parse_pipeline() {
    ExprPtr expr = parse_or();
    size_t chain_length = 0;
    while (match(TokenKind::PipeGt)) {
        if (++chain_length > kMaxParseDepth) {
            diags_.error("E1018", "Maximum expression complexity exceeded", previous().span);
            throw ParseError("Maximum expression complexity exceeded");
        }
        Token op = previous();
        ExprPtr right = parse_or();
        auto node = std::make_unique<PipelineExpr>();
        node->span = op.span;
        node->left = std::move(expr);
        node->right = std::move(right);
        expr = std::move(node);
    }
    return expr;
}

ExprPtr Parser::parse_or() {
    ExprPtr expr = parse_and();
    size_t chain_length = 0;
    while (match(TokenKind::OrOr)) {
        if (++chain_length > kMaxParseDepth) {
            diags_.error("E1018", "Maximum expression complexity exceeded", previous().span);
            throw ParseError("Maximum expression complexity exceeded");
        }
        Token op = previous();
        ExprPtr right = parse_and();
        auto node = std::make_unique<BinaryExpr>();
        node->span = op.span;
        node->op = op.lexeme;
        node->left = std::move(expr);
        node->right = std::move(right);
        expr = std::move(node);
    }
    return expr;
}

ExprPtr Parser::parse_and() {
    ExprPtr expr = parse_equality();
    size_t chain_length = 0;
    while (match(TokenKind::AndAnd)) {
        if (++chain_length > kMaxParseDepth) {
            diags_.error("E1018", "Maximum expression complexity exceeded", previous().span);
            throw ParseError("Maximum expression complexity exceeded");
        }
        Token op = previous();
        ExprPtr right = parse_equality();
        auto node = std::make_unique<BinaryExpr>();
        node->span = op.span;
        node->op = op.lexeme;
        node->left = std::move(expr);
        node->right = std::move(right);
        expr = std::move(node);
    }
    return expr;
}

ExprPtr Parser::parse_equality() {
    ExprPtr expr = parse_comparison();
    size_t chain_length = 0;
    while (match(TokenKind::EqEq) || match(TokenKind::BangEq)) {
        if (++chain_length > kMaxParseDepth) {
            diags_.error("E1018", "Maximum expression complexity exceeded", previous().span);
            throw ParseError("Maximum expression complexity exceeded");
        }
        Token op = previous();
        ExprPtr right = parse_comparison();
        auto node = std::make_unique<BinaryExpr>();
        node->span = op.span;
        node->op = op.lexeme;
        node->left = std::move(expr);
        node->right = std::move(right);
        expr = std::move(node);
    }
    return expr;
}

ExprPtr Parser::parse_comparison() {
    ExprPtr expr = parse_term();
    size_t chain_length = 0;
    while (match(TokenKind::Less) || match(TokenKind::LessEq) ||
           match(TokenKind::Greater) || match(TokenKind::GreaterEq)) {
        if (++chain_length > kMaxParseDepth) {
            diags_.error("E1018", "Maximum expression complexity exceeded", previous().span);
            throw ParseError("Maximum expression complexity exceeded");
        }
        Token op = previous();
        ExprPtr right = parse_term();
        auto node = std::make_unique<BinaryExpr>();
        node->span = op.span;
        node->op = op.lexeme;
        node->left = std::move(expr);
        node->right = std::move(right);
        expr = std::move(node);
    }
    return expr;
}

ExprPtr Parser::parse_term() {
    ExprPtr expr = parse_factor();
    size_t chain_length = 0;
    while (match(TokenKind::Plus) || match(TokenKind::Minus)) {
        if (++chain_length > kMaxParseDepth) {
            diags_.error("E1018", "Maximum expression complexity exceeded", previous().span);
            throw ParseError("Maximum expression complexity exceeded");
        }
        Token op = previous();
        ExprPtr right = parse_factor();
        auto node = std::make_unique<BinaryExpr>();
        node->span = op.span;
        node->op = op.lexeme;
        node->left = std::move(expr);
        node->right = std::move(right);
        expr = std::move(node);
    }
    return expr;
}

ExprPtr Parser::parse_factor() {
    ExprPtr expr = parse_unary();
    size_t chain_length = 0;
    while (match(TokenKind::Star) || match(TokenKind::Slash) || match(TokenKind::Percent)) {
        if (++chain_length > kMaxParseDepth) {
            diags_.error("E1018", "Maximum expression complexity exceeded", previous().span);
            throw ParseError("Maximum expression complexity exceeded");
        }
        Token op = previous();
        ExprPtr right = parse_unary();
        auto node = std::make_unique<BinaryExpr>();
        node->span = op.span;
        node->op = op.lexeme;
        node->left = std::move(expr);
        node->right = std::move(right);
        expr = std::move(node);
    }
    return expr;
}

ExprPtr Parser::parse_unary() {
    if (match(TokenKind::Bang) || match(TokenKind::Minus)) {
        if (expression_depth_ >= kMaxParseDepth) {
            diags_.error("E1018", "Maximum expression nesting depth exceeded", previous().span);
            throw ParseError("Maximum expression nesting depth exceeded");
        }
        DepthGuard depth(expression_depth_);
        Token op = previous();
        auto node = std::make_unique<UnaryExpr>();
        node->span = op.span;
        node->op = op.lexeme;
        node->operand = parse_unary();
        return node;
    }
    return parse_postfix();
}

std::vector<CallArg> Parser::parse_arg_list() {
    std::vector<CallArg> args;
    if (check(TokenKind::RParen)) return args;
    do {
        if (check(TokenKind::Ident) && peek(1).kind == TokenKind::Colon) {
            Token name = advance();
            advance(); // ':'
            args.push_back(CallArg{name.lexeme, parse_expression()});
        } else {
            args.push_back(CallArg{std::nullopt, parse_expression()});
        }
    } while (match(TokenKind::Comma));
    return args;
}

ExprPtr Parser::parse_postfix() {
    ExprPtr expr = parse_primary();
    while (true) {
        if (match(TokenKind::LParen)) {
            Token open = previous();
            auto call = std::make_unique<CallExpr>();
            call->span = open.span;
            call->callee = std::move(expr);
            call->args = parse_arg_list();
            consume(TokenKind::RParen, "E1090", "Expected ')' after call arguments");
            expr = std::move(call);
        } else if (match(TokenKind::Dot)) {
            Token dot = previous();
            Token mem_tok = consume(TokenKind::Ident, "E1094", "Expected member name after '.'");
            auto mem = std::make_unique<MemberExpr>();
            mem->span = dot.span;
            mem->target = std::move(expr);
            mem->member = mem_tok.lexeme;
            expr = std::move(mem);
        } else if (match(TokenKind::LBracket)) {
            Token open = previous();
            auto idx = std::make_unique<IndexExpr>();
            idx->span = open.span;
            idx->target = std::move(expr);
            idx->index = parse_expression();
            consume(TokenKind::RBracket, "E1091", "Expected ']' after index");
            expr = std::move(idx);
        } else {
            break;
        }
    }
    return expr;
}

ExprPtr Parser::parse_primary() {
    if (match(TokenKind::IntLit)) {
        auto node = std::make_unique<IntLitExpr>();
        node->span = previous().span;
        try {
            node->value = std::stoll(previous().lexeme);
        } catch (const std::exception&) {
            diags_.error("E1015", "Integer literal is out of range for i64", node->span);
        }
        return node;
    }
    if (match(TokenKind::FloatLit)) {
        auto node = std::make_unique<FloatLitExpr>();
        node->span = previous().span;
        double parsed = 0.0;
        if (parse_decimal_f64(previous().lexeme, parsed) != ParseNumStatus::Ok) {
            diags_.error("E1016", "Floating-point literal is out of range for f64", node->span);
        } else {
            node->value = parsed;
        }
        return node;
    }
    if (match(TokenKind::StringLit)) {
        auto node = std::make_unique<StringLitExpr>();
        node->span = previous().span;
        node->value = previous().lexeme;
        return node;
    }
    if (match(TokenKind::KwTrue)) {
        auto node = std::make_unique<BoolLitExpr>();
        node->span = previous().span;
        node->value = true;
        return node;
    }
    if (match(TokenKind::KwFalse)) {
        auto node = std::make_unique<BoolLitExpr>();
        node->span = previous().span;
        node->value = false;
        return node;
    }
    if (match(TokenKind::KwNull)) {
        auto node = std::make_unique<NullLitExpr>();
        node->span = previous().span;
        return node;
    }
    if (match(TokenKind::KwInfer)) {
        Token kw = previous();
        Token id_tok = consume(TokenKind::Ident, "E1094", "Expected model expression after 'infer'");
        auto base = std::make_unique<IdentExpr>();
        base->span = id_tok.span;
        base->name = id_tok.lexeme;
        ExprPtr model_expr = std::move(base);
        while (check(TokenKind::Dot) || check(TokenKind::LBracket)) {
            if (match(TokenKind::Dot)) {
                Token mem = consume(TokenKind::Ident, "E1080", "Expected member name after '.'");
                auto m = std::make_unique<MemberExpr>();
                m->span = mem.span;
                m->target = std::move(model_expr);
                m->member = mem.lexeme;
                model_expr = std::move(m);
            } else if (match(TokenKind::LBracket)) {
                Token lb = previous();
                ExprPtr idx = parse_expression();
                consume(TokenKind::RBracket, "E1025", "Expected ']' after index");
                auto ie = std::make_unique<IndexExpr>();
                ie->span = lb.span;
                ie->target = std::move(model_expr);
                ie->index = std::move(idx);
                model_expr = std::move(ie);
            }
        }
        consume(TokenKind::LParen, "E1095", "Expected '(' after model in 'infer'");
        ExprPtr input_expr = parse_expression();
        consume(TokenKind::RParen, "E1096", "Expected ')' after infer input");
        auto inf = std::make_unique<InferExpr>();
        inf->span = kw.span;
        inf->model = std::move(model_expr);
        inf->input = std::move(input_expr);
        return inf;
    }
    if (match(TokenKind::Ident)) {
        Token id_tok = previous();
        if (allow_struct_init_ && check(TokenKind::LBrace) &&
            (peek(1).kind == TokenKind::RBrace ||
             (peek(1).kind == TokenKind::Ident && peek(2).kind == TokenKind::Colon))) {
            advance(); // '{'
            auto si = std::make_unique<StructInitExpr>();
            si->span = id_tok.span;
            si->struct_name = id_tok.lexeme;
            while (!check(TokenKind::RBrace) && !is_at_end()) {
                Token fname = consume(TokenKind::Ident, "E1097", "Expected field name in struct literal");
                consume(TokenKind::Colon, "E1098", "Expected ':' after field name");
                ExprPtr fval = parse_expression();
                si->fields.push_back(FieldInit{fname.lexeme, std::move(fval)});
                if (!match(TokenKind::Comma)) break;
            }
            consume(TokenKind::RBrace, "E1098", "Expected '}' to close struct literal");
            return si;
        }
        auto node = std::make_unique<IdentExpr>();
        node->span = id_tok.span;
        node->name = id_tok.lexeme;
        return node;
    }
    if (match(TokenKind::LParen)) {
        ExprPtr inner = parse_expression();
        consume(TokenKind::RParen, "E1092", "Expected ')' after parenthesized expression");
        return inner;
    }
    if (match(TokenKind::LBracket)) {
        Token open = previous();
        auto arr = std::make_unique<ArrayLitExpr>();
        arr->span = open.span;
        if (!check(TokenKind::RBracket)) {
            do {
                arr->elements.push_back(parse_expression());
            } while (match(TokenKind::Comma));
        }
        consume(TokenKind::RBracket, "E1093", "Expected ']' after array literal");
        return arr;
    }
    if (match(TokenKind::LBrace)) {
        Token open = previous();
        auto mp = std::make_unique<MapLitExpr>();
        mp->span = open.span;
        if (!check(TokenKind::RBrace)) {
            do {
                Token k = consume(TokenKind::StringLit, "E1097", "Expected string key in map literal");
                consume(TokenKind::Colon, "E1098", "Expected ':' after map key");
                ExprPtr val = parse_expression();
                mp->entries.push_back(MapLitEntry{k.lexeme, std::move(val)});
            } while (match(TokenKind::Comma));
        }
        consume(TokenKind::RBrace, "E1099", "Expected '}' after map literal");
        return mp;
    }

    diags_.error("E1099", "Unexpected token '" + peek().lexeme + "' in expression", peek().span);
    throw ParseError("Unexpected token in expression");
}

} // namespace rex

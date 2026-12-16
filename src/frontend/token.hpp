#pragma once

#include "frontend/diagnostics.hpp"
#include <string>

namespace rex {

enum class TokenKind {
    Eof = 0,
    Invalid,

    // Literals & identifiers
    Ident,
    IntLit,
    FloatLit,
    StringLit,

    // Core keywords
    KwLet,
    KwConst,
    KwVar,
    KwFn,
    KwReturn,
    KwIf,
    KwElse,
    KwWhile,
    KwFor,
    KwIn,
    KwTrue,
    KwFalse,
    KwNull,
    KwPrint,
    KwImport,
    KwType,
    KwStruct,
    KwEnum,
    KwMatch,
    KwCase,
    KwTry,
    KwCatch,
    KwThrow,
    KwBreak,
    KwContinue,

    // AI-native keywords
    KwModel,
    KwDataset,
    KwTrain,
    KwInfer,
    KwAgent,
    KwSwarm,
    KwLayers,
    KwUsing,
    KwOn,
    KwFlow,
    KwTensor,

    // Operators
    Plus,       // +
    Minus,      // -
    Star,       // *
    Slash,      // /
    Percent,    // %
    Equal,      // =
    EqEq,       // ==
    Bang,       // !
    BangEq,     // !=
    Less,       // <
    LessEq,     // <=
    Greater,    // >
    GreaterEq,  // >=
    AndAnd,     // &&
    OrOr,       // ||
    PipeGt,     // |>
    Arrow,      // ->
    FatArrow,   // =>

    // Delimiters
    LParen,     // (
    RParen,     // )
    LBrace,     // {
    RBrace,     // }
    LBracket,   // [
    RBracket,   // ]
    Colon,      // :
    Comma,      // ,
    Dot,        // .
    Semicolon   // ;
};

struct Token {
    TokenKind kind = TokenKind::Invalid;
    std::string lexeme;
    SourceSpan span;
};

inline const char* token_kind_name(TokenKind k) {
    switch (k) {
        case TokenKind::Eof: return "EOF";
        case TokenKind::Invalid: return "INVALID";
        case TokenKind::Ident: return "IDENT";
        case TokenKind::IntLit: return "INT";
        case TokenKind::FloatLit: return "FLOAT";
        case TokenKind::StringLit: return "STRING";
        case TokenKind::KwLet: return "let";
        case TokenKind::KwConst: return "const";
        case TokenKind::KwVar: return "var";
        case TokenKind::KwFn: return "fn";
        case TokenKind::KwReturn: return "return";
        case TokenKind::KwIf: return "if";
        case TokenKind::KwElse: return "else";
        case TokenKind::KwWhile: return "while";
        case TokenKind::KwFor: return "for";
        case TokenKind::KwIn: return "in";
        case TokenKind::KwTrue: return "true";
        case TokenKind::KwFalse: return "false";
        case TokenKind::KwNull: return "null";
        case TokenKind::KwPrint: return "print";
        case TokenKind::KwImport: return "import";
        case TokenKind::KwType: return "type";
        case TokenKind::KwStruct: return "struct";
        case TokenKind::KwEnum: return "enum";
        case TokenKind::KwMatch: return "match";
        case TokenKind::KwCase: return "case";
        case TokenKind::KwTry: return "try";
        case TokenKind::KwCatch: return "catch";
        case TokenKind::KwThrow: return "throw";
        case TokenKind::KwBreak: return "break";
        case TokenKind::KwContinue: return "continue";
        case TokenKind::KwModel: return "model";
        case TokenKind::KwDataset: return "dataset";
        case TokenKind::KwTrain: return "train";
        case TokenKind::KwInfer: return "infer";
        case TokenKind::KwAgent: return "agent";
        case TokenKind::KwSwarm: return "swarm";
        case TokenKind::KwLayers: return "layers";
        case TokenKind::KwUsing: return "using";
        case TokenKind::KwOn: return "on";
        case TokenKind::KwFlow: return "flow";
        case TokenKind::KwTensor: return "tensor";
        case TokenKind::Plus: return "+";
        case TokenKind::Minus: return "-";
        case TokenKind::Star: return "*";
        case TokenKind::Slash: return "/";
        case TokenKind::Percent: return "%";
        case TokenKind::Equal: return "=";
        case TokenKind::EqEq: return "==";
        case TokenKind::Bang: return "!";
        case TokenKind::BangEq: return "!=";
        case TokenKind::Less: return "<";
        case TokenKind::LessEq: return "<=";
        case TokenKind::Greater: return ">";
        case TokenKind::GreaterEq: return ">=";
        case TokenKind::AndAnd: return "&&";
        case TokenKind::OrOr: return "||";
        case TokenKind::PipeGt: return "|>";
        case TokenKind::Arrow: return "->";
        case TokenKind::FatArrow: return "=>";
        case TokenKind::LParen: return "(";
        case TokenKind::RParen: return ")";
        case TokenKind::LBrace: return "{";
        case TokenKind::RBrace: return "}";
        case TokenKind::LBracket: return "[";
        case TokenKind::RBracket: return "]";
        case TokenKind::Colon: return ":";
        case TokenKind::Comma: return ",";
        case TokenKind::Dot: return ".";
        case TokenKind::Semicolon: return ";";
    }
    return "UNKNOWN";
}

} // namespace rex

#include "frontend/ast.hpp"
#include "frontend/diagnostics.hpp"
#include "frontend/lexer.hpp"
#include "frontend/module.hpp"
#include "frontend/parser.hpp"
#include "frontend/sema.hpp"
#include "frontend/types.hpp"
#include "runtime/interpreter.hpp"
#include "runtime/json.hpp"
#include "version.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

namespace {

int tests_passed = 0;
int tests_failed = 0;

// Renders a filesystem path as a REX *raw* string literal so it can be
// embedded in generated source. On Windows a plain "..." literal would treat
// every backslash as an escape ("C:\Users" -> E0004 on '\U'), which is exactly
// how the v4.0.0 suite failed. Raw literals keep the path byte-for-byte.
std::string rex_path_literal(const std::string& path) {
    // A raw literal is delimited by r" ... ". If the path itself contains the
    // delimiter we fall back to single quotes (also supported), and only if
    // both collide do we escape a normal literal.
    if (path.find("\"") == std::string::npos) return "r\"" + path + "\"";
    if (path.find('\'') == std::string::npos) return "r'" + path + "'";
    std::string escaped;
    for (char c : path) {
        if (c == '\\' || c == '"') escaped.push_back('\\');
        escaped.push_back(c);
    }
    return "\"" + escaped + "\"";
}

void check(bool cond, const std::string& name) {
    if (cond) {
        ++tests_passed;
    } else {
        ++tests_failed;
        std::cerr << "[FAIL] " << name << "\n";
    }
}

struct CompileResult {
    bool ok = false;
    std::string diags_text;
    std::string stdout_text;
};

CompileResult compile_and_run_source(const std::string& src) {
    CompileResult res;
    rex::DiagnosticEngine diags;
    rex::ModuleLoader loader(diags);
    auto graph = loader.load_source("test.rex", src);
    if (diags.has_errors()) {
        res.diags_text = diags.format_all();
        return res;
    }
    rex::SemanticAnalyzer sema(diags);
    sema.analyze_graph(graph);
    if (diags.has_errors()) {
        res.diags_text = diags.format_all();
        return res;
    }
    std::ostringstream out;
    try {
        rex::Interpreter interp(out);
        interp.execute_graph(graph);
    } catch (const rex::RuntimeError& err) {
        diags.error("R0001", err.what(), err.span);
        res.diags_text = diags.format_all();
        return res;
    }
    res.ok = true;
    res.stdout_text = out.str();
    return res;
}

CompileResult compile_and_run_file(const std::string& path) {
    CompileResult res;
    rex::DiagnosticEngine diags;
    rex::ModuleLoader loader(diags);
    auto graph = loader.load_file(path);
    if (diags.has_errors()) {
        res.diags_text = diags.format_all();
        return res;
    }
    rex::SemanticAnalyzer sema(diags);
    sema.analyze_graph(graph);
    if (diags.has_errors()) {
        res.diags_text = diags.format_all();
        return res;
    }
    std::ostringstream out;
    try {
        rex::Interpreter interp(out);
        interp.execute_graph(graph);
    } catch (const rex::RuntimeError& err) {
        diags.error("R0001", err.what(), err.span);
        res.diags_text = diags.format_all();
        return res;
    }
    res.ok = true;
    res.stdout_text = out.str();
    return res;
}

// --- v0.1 Regression Tests ---

void test_lexer_tokens_and_comments() {
    rex::DiagnosticEngine diags;
    std::string src =
        "-- line comment\n"
        "/* outer /* inner */ outer */\n"
        "let x = 42_000\n"
        "var lr = 1e-3\n"
        "x |> relu\n"
        "model Net { layers { conv2d(32) } }\n";
    diags.set_source("lex.rex", src);
    rex::Lexer lexer("lex.rex", src, diags);
    auto tokens = lexer.tokenize();

    check(!diags.has_errors(), "lexer: no errors on valid input");
    check(tokens[0].kind == rex::TokenKind::KwLet, "lexer: let keyword");
    check(tokens[1].kind == rex::TokenKind::Ident && tokens[1].lexeme == "x", "lexer: ident x");
    check(tokens[3].kind == rex::TokenKind::IntLit && tokens[3].lexeme == "42000", "lexer: underscore int literal");
    check(tokens[7].kind == rex::TokenKind::FloatLit && tokens[7].lexeme == "1e-3", "lexer: scientific float literal");
}

void test_parser_ai_declarations_and_ast() {
    rex::DiagnosticEngine diags;
    std::string src =
        "model Classifier {\n"
        "  input: \"image[224, 224, 3]\"\n"
        "  layers {\n"
        "    conv2d(32, kernel: 3)\n"
        "    relu()\n"
        "    dense(10)\n"
        "  }\n"
        "}\n"
        "dataset TrainData {\n"
        "  source: \"data/train\"\n"
        "  batch: 64\n"
        "}\n";
    diags.set_source("ai.rex", src);
    rex::Lexer lexer("ai.rex", src, diags);
    auto tokens = lexer.tokenize();
    rex::Parser parser(std::move(tokens), diags);
    auto prog = parser.parse();

    check(!diags.has_errors(), "parser: AI declarations parse cleanly");
    check(prog.statements.size() == 2, "parser: 2 top-level AI declarations");
    std::string ast = rex::dump_ast(prog);
    check(ast.find("ModelDecl(Classifier)") != std::string::npos, "ast: ModelDecl present");
    check(ast.find("DatasetDecl(TrainData)") != std::string::npos, "ast: DatasetDecl present");
}

void test_v01_execution_preserved() {
    auto r1 = compile_and_run_source(
        "fn fib(n: i64) -> i64 {\n"
        "  if n <= 1 { return n }\n"
        "  return fib(n - 1) + fib(n - 2)\n"
        "}\n"
        "print(fib(10))\n"
    );
    check(r1.ok && r1.stdout_text == "55\n", "v0.1 regression: recursive fibonacci");

    auto r2 = compile_and_run_source(
        "fn add(x: i64, y: i64) -> i64 { return x + y }\n"
        "fn square(x: i64) -> i64 { return x * x }\n"
        "let res = 3 |> add(4) |> square\n"
        "print(res)\n"
    );
    check(r2.ok && r2.stdout_text == "49\n", "v0.1 regression: pipeline operator");

    auto abs_overflow = compile_and_run_source("print(abs(-9223372036854775807 - 1))\n");
    check(!abs_overflow.ok && abs_overflow.diags_text.find("Integer overflow in abs()") != std::string::npos,
          "runtime: abs(INT64_MIN) reports overflow instead of invoking signed UB");

    auto add_overflow = compile_and_run_source("print(9223372036854775807 + 1)\n");
    check(!add_overflow.ok && add_overflow.diags_text.find("overflow") != std::string::npos,
          "runtime: signed integer addition overflow is reported");

    auto div_overflow = compile_and_run_source("print((-9223372036854775807 - 1) / -1)\n");
    check(!div_overflow.ok && div_overflow.diags_text.find("overflow") != std::string::npos,
          "runtime: INT64_MIN divided by -1 is reported instead of trapping");

    auto huge_integer = compile_and_run_source("print(999999999999999999999999)\n");
    auto huge_float = compile_and_run_source("print(1e999)\n");
    check(!huge_integer.ok && !huge_float.ok,
          "parser: out-of-range integer and floating-point literals return diagnostics");

    std::string nested_expression = "print(" + std::string(300, '(') + "1" + std::string(300, ')') + ")\n";
    auto excessive_expression = compile_and_run_source(nested_expression);
    check(!excessive_expression.ok &&
              excessive_expression.diags_text.find("nesting depth") != std::string::npos,
          "parser: deeply nested expressions stop at the parser depth limit");

    bool excessive_json_rejected = false;
    try {
        (void)rex::JsonValue::parse(std::string(300, '[') + "0" + std::string(300, ']'));
    } catch (const std::runtime_error& ex) {
        excessive_json_rejected = std::string(ex.what()).find("nesting depth") != std::string::npos;
    }
    check(excessive_json_rejected, "json: deeply nested input returns a bounded parse error");

    auto cyclic_json = compile_and_run_source(
        "var value: map<str, any> = {\"self\": null}\n"
        "value[\"self\"] = value\n"
        "try {\n"
        "  print(json_stringify(value))\n"
        "} catch err {\n"
        "  print(err)\n"
        "}\n"
        "value[\"self\"] = null\n");
    check(cyclic_json.ok && cyclic_json.stdout_text.find("cyclic") != std::string::npos,
          "runtime: json_stringify rejects cyclic maps without overflowing the stack");

    auto cyclic_display = compile_and_run_source(
        "var value: map<str, any> = {\"self\": null}\n"
        "value[\"self\"] = value\n"
        "print(value)\n"
        "value[\"self\"] = null\n");
    check(cyclic_display.ok && cyclic_display.stdout_text.find("<cycle>") != std::string::npos,
          "runtime: cyclic map formatting terminates with a cycle marker");
}

// --- v0.2 Semantic Analysis & Type System Tests ---

void test_sema_name_resolution_and_mutability() {
    auto undef = compile_and_run_source("print(unknown_var)\n");
    check(!undef.ok && undef.diags_text.find("E2001") != std::string::npos,
          "sema: undefined identifier caught at compile time (E2001)");

    auto dup = compile_and_run_source("let x = 1\nlet x = 2\n");
    check(!dup.ok && dup.diags_text.find("E2002") != std::string::npos,
          "sema: duplicate declaration caught (E2002)");

    auto immut = compile_and_run_source("let x = 1\nx = 2\n");
    check(!immut.ok && immut.diags_text.find("E2003") != std::string::npos,
          "sema: let immutability caught at compile time (E2003)");

    auto mut_ok = compile_and_run_source("var x = 1\nx = 2\nprint(x)\n");
    check(mut_ok.ok && mut_ok.stdout_text == "2\n",
          "sema: var mutability allowed");
}

void test_sema_type_checking() {
    auto mismatch = compile_and_run_source("let x: i64 = \"hello\"\n");
    check(!mismatch.ok && mismatch.diags_text.find("E2010") != std::string::npos,
          "sema: type mismatch i64 vs str (E2010)");

    auto widen = compile_and_run_source("let x: f64 = 42\nprint(x)\n");
    check(widen.ok && widen.stdout_text == "42\n",
          "sema: implicit widening i64 -> f64 allowed");

    auto arr_ok = compile_and_run_source("let xs: array<i64> = [10, 20, 30]\nprint(xs[1])\n");
    check(arr_ok.ok && arr_ok.stdout_text == "20\n",
          "sema: typed array<i64> and indexing");

    auto suffix_arr_ok = compile_and_run_source("let xs: i64[] = [10, 20]\nprint(xs[1])\n");
    check(suffix_arr_ok.ok && suffix_arr_ok.stdout_text == "20\n",
          "sema: suffix array type annotation and indexing");

    auto map_ok = compile_and_run_source(
        "let values: map<str, i64> = {\"answer\": 42}\nprint(values[\"answer\"])\n");
    check(map_ok.ok && map_ok.stdout_text == "42\n",
          "sema: typed map annotation and string-key indexing");

    auto bad_map_idx = compile_and_run_source(
        "let values: map<str, i64> = {\"answer\": 42}\nprint(values[0])\n");
    check(!bad_map_idx.ok && bad_map_idx.diags_text.find("E2015") != std::string::npos,
          "sema: non-string map key rejected (E2015)");

    auto bad_idx = compile_and_run_source("let xs = [1, 2]\nprint(xs[\"zero\"])\n");
    check(!bad_idx.ok && bad_idx.diags_text.find("E2015") != std::string::npos,
          "sema: non-integer array index rejected (E2015)");

    auto bad_op = compile_and_run_source("let x = \"a\" - \"b\"\n");
    check(!bad_op.ok && bad_op.diags_text.find("E2012") != std::string::npos,
          "sema: invalid binary operator on strings rejected (E2012)");

    rex::DiagnosticEngine diags;
    auto t1 = rex::parse_type_string("tensor<f32>[224, 224, 3]", diags, {});
    auto t2 = rex::parse_type_string("f32[224, 224, 3]", diags, {});
    check(!diags.has_errors() && rex::is_assignable(t1, t2),
          "types: tensor<f32>[224, 224, 3] parses and matches shorthand");
}

void test_sema_function_signatures_and_returns() {
    auto arg_cnt = compile_and_run_source(
        "fn add(a: i64, b: i64) -> i64 { return a + b }\n"
        "add(1)\n"
    );
    check(!arg_cnt.ok && arg_cnt.diags_text.find("E2020") != std::string::npos,
          "sema: function arity mismatch caught (E2020)");

    auto arg_ty = compile_and_run_source(
        "fn add(a: i64, b: i64) -> i64 { return a + b }\n"
        "add(1, \"two\")\n"
    );
    check(!arg_ty.ok && arg_ty.diags_text.find("E2021") != std::string::npos,
          "sema: function arg type mismatch caught (E2021)");

    auto ret_ty = compile_and_run_source(
        "fn f() -> i64 { return \"nope\" }\n"
    );
    check(!ret_ty.ok && ret_ty.diags_text.find("E2022") != std::string::npos,
          "sema: return type mismatch caught (E2022)");

    auto miss_ret = compile_and_run_source(
        "fn f(flag: bool) -> i64 {\n"
        "  if flag { return 1 }\n"
        "}\n"
    );
    check(!miss_ret.ok && miss_ret.diags_text.find("E2023") != std::string::npos,
          "sema: missing return path caught (E2023)");

    auto mutual = compile_and_run_source(
        "fn is_even(n: i64) -> bool {\n"
        "  if n == 0 { return true }\n"
        "  return is_odd(n - 1)\n"
        "}\n"
        "fn is_odd(n: i64) -> bool {\n"
        "  if n == 0 { return false }\n"
        "  return is_even(n - 1)\n"
        "}\n"
        "print(is_even(6))\n"
    );
    check(mutual.ok && mutual.stdout_text == "true\n",
          "sema: mutual recursion supported via function predeclaration");

    auto pipe_bad = compile_and_run_source(
        "fn inc(x: i64) -> i64 { return x + 1 }\n"
        "\"text\" |> inc\n"
    );
    check(!pipe_bad.ok && pipe_bad.diags_text.find("E2021") != std::string::npos,
          "sema: pipeline first-argument type mismatch caught (E2021)");
}

void test_modules_and_imports() {
    fs::path tmp = fs::temp_directory_path() / "rex_v02_mod_tests";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    {
        std::ofstream f(tmp / "common.rex");
        f << "let PI_APPROX = 3.14\n"
          << "fn double_val(x: f64) -> f64 { return x * 2.0 }\n";
    }
    {
        std::ofstream f(tmp / "helper.rex");
        f << "import \"common.rex\"\n"
          << "fn circle_factor(r: f64) -> f64 { return double_val(r) * PI_APPROX }\n";
    }
    {
        std::ofstream f(tmp / "main.rex");
        f << "import \"common.rex\"\n"
          << "import \"helper.rex\"\n"
          << "print(circle_factor(1.0))\n";
    }

    auto ok_res = compile_and_run_file((tmp / "main.rex").string());
    check(ok_res.ok && ok_res.stdout_text == "6.28\n",
          "modules: diamond import deduplication and execution");

    // Circular import test
    {
        std::ofstream f(tmp / "cyc_a.rex");
        f << "import \"cyc_b.rex\"\n";
    }
    {
        std::ofstream f(tmp / "cyc_b.rex");
        f << "import \"cyc_a.rex\"\n";
    }
    auto cyc_res = compile_and_run_file((tmp / "cyc_a.rex").string());
    check(!cyc_res.ok && cyc_res.diags_text.find("E2101") != std::string::npos,
          "modules: circular import detected (E2101)");

    // Missing module test
    {
        std::ofstream f(tmp / "missing.rex");
        f << "import \"does_not_exist.rex\"\n";
    }
    auto miss_res = compile_and_run_file((tmp / "missing.rex").string());
    check(!miss_res.ok && miss_res.diags_text.find("E2102") != std::string::npos,
          "modules: missing import detected (E2102)");

    fs::remove_all(tmp);
}


// --- v0.2.1 Regression Tests (Audit Fixes) ---

void test_v021_boolean_conditions_and_logical_ops() {
    auto int_if = compile_and_run_source("if 123 { print(\"hello\") }\n");
    check(!int_if.ok && int_if.diags_text.find("E2016") != std::string::npos,
          "v0.2.1: integer condition in 'if' rejected (E2016)");

    auto str_if = compile_and_run_source("if \"yes\" { print(\"hello\") }\n");
    check(!str_if.ok && str_if.diags_text.find("E2016") != std::string::npos,
          "v0.2.1: string condition in 'if' rejected (E2016)");

    auto int_while = compile_and_run_source("while 1 { print(\"loop\") }\n");
    check(!int_while.ok && int_while.diags_text.find("E2016") != std::string::npos,
          "v0.2.1: integer condition in 'while' rejected (E2016)");

    auto str_while = compile_and_run_source("while \"x\" { print(\"loop\") }\n");
    check(!str_while.ok && str_while.diags_text.find("E2016") != std::string::npos,
          "v0.2.1: string condition in 'while' rejected (E2016)");

    auto bad_and = compile_and_run_source("let x = 1 && true\n");
    check(!bad_and.ok && bad_and.diags_text.find("E2012") != std::string::npos,
          "v0.2.1: invalid '&&' operand rejected (E2012)");

    auto bad_or = compile_and_run_source("let x = \"a\" || false\n");
    check(!bad_or.ok && bad_or.diags_text.find("E2012") != std::string::npos,
          "v0.2.1: invalid '||' operand rejected (E2012)");

    auto bad_not = compile_and_run_source("let x = !42\n");
    check(!bad_not.ok && bad_not.diags_text.find("E2011") != std::string::npos,
          "v0.2.1: invalid '!' operand rejected (E2011)");

    auto ok_logic = compile_and_run_source(
        "var i = 0\n"
        "while i < 2 && !(i == 2) {\n"
        "  if i == 0 || i == 1 { print(i) }\n"
        "  i = i + 1\n"
        "}\n"
    );
    check(ok_logic.ok && ok_logic.stdout_text == "0\n1\n",
          "v0.2.1: valid boolean conditions and logical ops work");
}

void test_v021_strict_tensor_type_validation() {
    auto check_bad_ty = [](const std::string& ty_str, const std::string& expected_code) {
        rex::DiagnosticEngine diags;
        auto t = rex::parse_type_string(ty_str, diags, {});
        return diags.has_errors() &&
               t->kind == rex::TypeKind::Unknown &&
               diags.format_all().find(expected_code) != std::string::npos;
    };

    check(check_bad_ty("tensor<madeup>[3, 4]", "E2006"),
          "v0.2.1: unknown tensor dtype rejected (E2006)");
    check(check_bad_ty("madeup[3, 4]", "E2006"),
          "v0.2.1: unknown shorthand tensor dtype rejected (E2006)");
    check(check_bad_ty("tensorbanana", "E2005"),
          "v0.2.1: malformed identifier starting with 'tensor' rejected (E2005)");
    check(check_bad_ty("tensor<f32>", "E2007"),
          "v0.2.1: incomplete tensor without shape rejected (E2007)");
    check(check_bad_ty("tensor<f32>[]", "E2007"),
          "v0.2.1: empty tensor shape rejected (E2007)");
    check(check_bad_ty("tensor<f32>[0, 4]", "E2007"),
          "v0.2.1: zero tensor dimension rejected (E2007)");
    check(check_bad_ty("tensor<f32>[3, ]", "E2007"),
          "v0.2.1: trailing comma in tensor shape rejected (E2007)");

    // Also verify end-to-end in source program
    auto bad_prog = compile_and_run_source("fn f(x: tensor<madeup>[3, 4]) -> i64 { return 1 }\n");
    check(!bad_prog.ok && bad_prog.diags_text.find("E2006") != std::string::npos,
          "v0.2.1: invalid tensor dtype in function signature rejected");

    auto bad_banana = compile_and_run_source("fn f(x: tensorbanana) -> i64 { return 1 }\n");
    check(!bad_banana.ok && bad_banana.diags_text.find("E2005") != std::string::npos,
          "v0.2.1: tensorbanana in function signature rejected");

    // All supported dtypes
    const char* valid_types[] = {
        "tensor<f16>[B, 128]", "tensor<bf16>[4, 8]", "tensor<f32>[224, 224, 3]",
        "tensor<f64>[10]", "tensor<i8>[16]", "tensor<i32>[32]", "tensor<i64>[64]",
        "f32[224, 224, 3]", "bf16[B, 512]"
    };
    bool all_valid = true;
    for (const char* vt : valid_types) {
        rex::DiagnosticEngine diags;
        auto t = rex::parse_type_string(vt, diags, {});
        if (diags.has_errors() || t->kind != rex::TypeKind::Tensor) {
            all_valid = false;
            std::cerr << "Failed valid tensor type: " << vt << "\n" << diags.format_all();
        }
    }
    check(all_valid, "v0.2.1: all supported tensor dtypes and valid shapes accepted");
}

void test_v021_module_isolation_and_collisions() {
    fs::path tmp = fs::temp_directory_path() / "rex_v021_isolation_tests";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    // 1. Direct collision: main imports a.rex and b.rex, both declare 'shared'
    {
        std::ofstream f(tmp / "a.rex");
        f << "let shared = 1\n"
          << "fn get_a() -> i64 { return shared }\n";
    }
    {
        std::ofstream f(tmp / "b.rex");
        f << "let shared = 2\n"
          << "fn get_b() -> i64 { return shared }\n";
    }
    {
        std::ofstream f(tmp / "collide.rex");
        f << "import \"a.rex\"\n"
          << "import \"b.rex\"\n"
          << "print(shared)\n";
    }
    auto col_res = compile_and_run_file((tmp / "collide.rex").string());
    check(!col_res.ok && col_res.diags_text.find("E2004") != std::string::npos,
          "v0.2.1: conflicting imported declarations caught (E2004)");

    // 2. Module isolation: wrap_a imports a.rex, wrap_b imports b.rex, main imports wrap_a & wrap_b
    {
        std::ofstream f(tmp / "wrap_a.rex");
        f << "import \"a.rex\"\n"
          << "fn read_a() -> i64 { return get_a() }\n";
    }
    {
        std::ofstream f(tmp / "wrap_b.rex");
        f << "import \"b.rex\"\n"
          << "fn read_b() -> i64 { return get_b() }\n";
    }
    {
        std::ofstream f(tmp / "isolated_main.rex");
        f << "import \"wrap_a.rex\"\n"
          << "import \"wrap_b.rex\"\n"
          << "print(read_a())\n"
          << "print(read_b())\n";
    }
    auto iso_res = compile_and_run_file((tmp / "isolated_main.rex").string());
    check(iso_res.ok && iso_res.stdout_text == "1\n2\n",
          "v0.2.1: module namespace isolation prevents runtime overwriting");

    fs::remove_all(tmp);
}


// --- v0.2.2 Regression Tests (Parser BUG #4: Tensor Trailing Commas & Empty Dims) ---

void test_v022_tensor_shape_syntax_and_trailing_commas() {
    const char* invalid_shapes[] = {
        "tensor<f32>[3, 4,]",
        "f32[3, 4,]",
        "tensor<f32>[3,]",
        "tensor<f32>[,3]",
        "tensor<f32>[3,,4]"
    };

    // 1. Direct type parser tests
    for (const char* bad_ty : invalid_shapes) {
        rex::DiagnosticEngine diags;
        auto t = rex::parse_type_string(bad_ty, diags, {});
        check(diags.has_errors() && t->kind == rex::TypeKind::Unknown,
              std::string("v0.2.2 direct type parser rejects: ") + bad_ty);
    }

    // 2. Full end-to-end .rex compiler tests
    for (const char* bad_ty : invalid_shapes) {
        std::string prog = std::string("fn f(x: ") + bad_ty + ") -> i64 { return 1 }\n";
        auto res = compile_and_run_source(prog);
        check(!res.ok && res.diags_text.find("E1003") != std::string::npos,
              std::string("v0.2.2 full compiler rejects (E1003): ") + bad_ty);
    }

    // 3. Valid tensor shapes (both direct and full .rex compiler)
    const char* valid_shapes[] = {
        "tensor<f32>[3, 4]",
        "f32[3, 4]",
        "tensor<f32>[B, 128]",
        "tensor<bf16>[batch, seq_len]"
    };

    for (const char* ok_ty : valid_shapes) {
        rex::DiagnosticEngine diags;
        auto t = rex::parse_type_string(ok_ty, diags, {});
        check(!diags.has_errors() && t->kind == rex::TypeKind::Tensor,
              std::string("v0.2.2 direct type parser accepts: ") + ok_ty);

        std::string prog = std::string("fn f(x: ") + ok_ty + ") -> i64 { return 1 }\nprint(1)\n";
        auto res = compile_and_run_source(prog);
        check(res.ok && res.stdout_text == "1\n",
              std::string("v0.2.2 full compiler accepts: ") + ok_ty);
    }
}


// --- v1.0.0 Comprehensive Tests ---

void test_v100_phase_a_language_features() {
    // Structs, field access, field mutation
    auto st = compile_and_run_source(
        "struct Point { x: f64, y: f64 }\n"
        "var p: Point = Point { x: 1.5, y: 2.5 }\n"
        "p.x = p.x + 2.5\n"
        "print(p.x, p.y)\n"
    );
    check(st.ok && st.stdout_text == "4 2.5\n", "v1.0.0: structs, typed field access, and mutation");

    // Enums and pattern matching
    auto en = compile_and_run_source(
        "enum Mode { Train, Eval, Test }\n"
        "let m: Mode = Mode.Eval\n"
        "match m {\n"
        "  case Mode.Train => print(\"train\")\n"
        "  case Mode.Eval => print(\"eval\")\n"
        "  case _ => print(\"other\")\n"
        "}\n"
    );
    check(en.ok && en.stdout_text == "eval\n", "v1.0.0: enums and match statement");

    // try/catch/throw & catching runtime errors
    auto tc = compile_and_run_source(
        "try {\n"
        "  throw \"custom_err\"\n"
        "} catch e {\n"
        "  print(\"caught:\", e)\n"
        "}\n"
        "try {\n"
        "  let z = 10 / 0\n"
        "  print(z)\n"
        "} catch e2 {\n"
        "  print(\"div0_caught\")\n"
        "}\n"
    );
    check(tc.ok && tc.stdout_text == "caught: custom_err\ndiv0_caught\n",
          "v1.0.0: try/catch/throw and catching runtime errors");

    // break and continue
    auto bc = compile_and_run_source(
        "var total = 0\n"
        "for i in range(0, 10) {\n"
        "  if i == 2 { continue }\n"
        "  if i == 5 { break }\n"
        "  total = total + i\n"
        "}\n"
        "print(total)\n"
    );
    check(bc.ok && bc.stdout_text == "8\n", "v1.0.0: break and continue in loops");

    // break outside loop caught at compile time
    auto bad_brk = compile_and_run_source("break\n");
    check(!bad_brk.ok && bad_brk.diags_text.find("E2030") != std::string::npos,
          "v1.0.0: break outside loop rejected (E2030)");

    // Module alias import "..." as m
    fs::path tmp = fs::temp_directory_path() / "rex_v100_alias_test";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    {
        std::ofstream f(tmp / "vec_math.rex");
        f << "fn sq(x: i64) -> i64 { return x * x }\n";
    }
    {
        std::ofstream f(tmp / "app.rex");
        f << "import \"vec_math.rex\" as vm\n"
          << "print(vm.sq(7))\n";
    }
    auto al = compile_and_run_file((tmp / "app.rex").string());
    check(al.ok && al.stdout_text == "49\n", "v1.0.0: module alias import and member call");
    fs::remove_all(tmp);

    // Collections & string stdlib
    auto col = compile_and_run_source(
        "let arr = [1, 2]\n"
        "push(arr, 3)\n"
        "let s = str_split(str_trim(\" a,b,c \"), \",\")\n"
        "print(len(arr), len(s), s[1])\n"
    );
    check(col.ok && col.stdout_text == "3 3 b\n", "v1.0.0: collection and string stdlib");
}

void test_v100_phase_b_tensor_runtime() {
    auto t_ops = compile_and_run_source(
        "let a = tensor_from([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], \"f32\")\n"
        "let b = tensor_from([[10.0, 20.0, 30.0]])\n"
        "let c = a + b\n"
        "print(shape(c), dtype(c), t_get(c, [1, 2]))\n"
        "let m = matmul(a, transpose(a))\n"
        "print(shape(m), t_get(m, [0, 0]), t_get(m, [1, 1]))\n"
        "let r = reshape(a, [3, -1])\n"
        "print(shape(r))\n"
        "let sl = t_slice(a, 1, 1, 3)\n"
        "print(shape(sl), t_get(sl, [0, 0]))\n"
        "let i_t = to_dtype(tensor_from([1.9, 2.1]), \"i64\")\n"
        "print(dtype(i_t), t_get(i_t, [0]))\n"
    );
    check(t_ops.ok &&
          t_ops.stdout_text == "[2, 3] f64 36\n[2, 2] 14 77\n[3, 2]\n[2, 2] 2\ni64 1\n",
          "v1.0.0: tensor creation, broadcasting, matmul, reshape(-1), slice, and dtype conversion");

    // Shape error caught cleanly via try/catch
    auto t_err = compile_and_run_source(
        "try {\n"
        "  let x = tensor_zeros([2, 3])\n"
        "  let y = tensor_zeros([4, 2])\n"
        "  let z = matmul(x, y)\n"
        "  print(z)\n"
        "} catch e {\n"
        "  print(\"shape_err_caught\")\n"
        "}\n"
    );
    check(t_err.ok && t_err.stdout_text == "shape_err_caught\n",
          "v1.0.0: tensor matmul shape mismatch caught cleanly");
}

void test_v100_phase_c_datasets() {
    fs::path tmp = fs::temp_directory_path() / "rex_v100_ds_test";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    std::string csv_path = (tmp / "data.csv").string();
    {
        std::ofstream f(csv_path);
        f << "f1,f2,label\n"
          << "1.0,2.0,0\n"
          << "2.0,4.0,0\n"
          << "10.0,20.0,1\n"
          << "12.0,24.0,1\n";
    }

    auto ds_res = compile_and_run_source(
        "let ds = dataset_load_csv(" + rex_path_literal(csv_path) + ")\n"
        "print(len(ds), dataset_columns(ds))\n"
        "let norm = dataset_normalize(ds)\n"
        "let splits = dataset_split(norm, 0.5, 42)\n"
        "print(len(splits[0]), len(splits[1]))\n"
        "let batches = dataset_batches(norm, 2, false)\n"
        "print(len(batches), shape(batches[0][0]))\n"
    );
    check(ds_res.ok &&
          ds_res.stdout_text == "4 [f1, f2]\n2 2\n2 [2, 2]\n",
          "v1.0.0: CSV dataset load, normalize, split, and batching");

    // Malformed CSV test
    std::string bad_csv = (tmp / "bad.csv").string();
    {
        std::ofstream f(bad_csv);
        f << "a,b,c\n1,2\n";
    }
    auto bad_ds = compile_and_run_source(
        "try {\n"
        "  let ds = dataset_load_csv(" + rex_path_literal(bad_csv) + ")\n"
        "  print(ds)\n"
        "} catch e {\n"
        "  print(\"bad_csv_caught\")\n"
        "}\n"
    );
    check(bad_ds.ok && bad_ds.stdout_text == "bad_csv_caught\n",
          "v1.0.0: malformed CSV rejected cleanly");

    fs::remove_all(tmp);
}

void test_v100_phase_d_autograd_numerical_check() {
    // Numerical finite-difference gradient verification in C++
    auto x = rex::Tensor::from_flat({2, 2}, {0.5, -1.2, 0.8, 0.3}, rex::DType::F64, true);
    auto w = rex::Tensor::from_flat({2, 2}, {0.4, -0.5, 0.9, 0.2}, rex::DType::F64, true);
    auto b = rex::Tensor::from_flat({1, 2}, {0.1, -0.2}, rex::DType::F64, true);
    auto target = rex::Tensor::from_flat({2, 2}, {1.0, 0.0, 0.0, 1.0}, rex::DType::F64, false);

    auto forward_loss = [&]() -> double {
        auto h = rex::tensor_tanh(rex::tensor_add(rex::tensor_matmul(x, w), b));
        auto loss = rex::tensor_mse_loss(h, target);
        return loss->get_flat(0);
    };

    auto h = rex::tensor_tanh(rex::tensor_add(rex::tensor_matmul(x, w), b));
    auto loss = rex::tensor_mse_loss(h, target);
    rex::tensor_backward(loss);

    const double eps = 1e-6;
    bool grad_ok = true;
    for (size_t i = 0; i < w->numel(); ++i) {
        double orig = w->get_flat(i);
        w->set_flat(i, orig + eps);
        double lp = forward_loss();
        w->set_flat(i, orig - eps);
        double lm = forward_loss();
        w->set_flat(i, orig);
        double num_grad = (lp - lm) / (2.0 * eps);
        if (std::abs(num_grad - w->grad_get_flat(i)) > 1e-5) {
            grad_ok = false;
        }
    }
    for (size_t i = 0; i < b->numel(); ++i) {
        double orig = b->get_flat(i);
        b->set_flat(i, orig + eps);
        double lp = forward_loss();
        b->set_flat(i, orig - eps);
        double lm = forward_loss();
        b->set_flat(i, orig);
        double num_grad = (lp - lm) / (2.0 * eps);
        if (std::abs(num_grad - b->grad_get_flat(i)) > 1e-5) {
            grad_ok = false;
        }
    }
    check(grad_ok, "v1.0.0: autograd analytical gradients match finite-difference numerical gradients");

    // End-to-end REX autograd test
    auto rex_ag = compile_and_run_source(
        "let x = tensor_param(tensor_from([3.0]))\n"
        "let y = x * x + x * 2.0\n"
        "backward(y)\n"
        "print(t_get(grad(x), [0]))\n"
        "zero_grad(x)\n"
        "print(t_get(grad(x), [0]))\n"
    );
    check(rex_ag.ok && rex_ag.stdout_text == "8\n0\n",
          "v1.0.0: REX backward() and zero_grad() work end-to-end");
}

void test_v100_phase_e_f_nn_training_and_persistence() {
    fs::path tmp = fs::temp_directory_path() / "rex_v100_nn_test";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    std::string model_path = (tmp / "xor.rexm").string();

    // Train an MLP on XOR using Adam and save/reload it
    auto nn_res = compile_and_run_source(
        "seed_rng(123)\n"
        "let X = tensor_from([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])\n"
        "let Y = tensor_from([[0.0], [1.0], [1.0], [0.0]])\n"
        "model XorNet {\n"
        "  layers {\n"
        "    dense(2, 8)\n"
        "    tanh()\n"
        "    dense(8, 1)\n"
        "    sigmoid()\n"
        "  }\n"
        "}\n"
        "let opt = adam(parameters(XorNet), 0.05)\n"
        "let init_loss = t_get(mse_loss(forward(XorNet, X), Y), [])\n"
        "var ep = 0\n"
        "while ep < 150 {\n"
        "  opt_zero_grad(opt)\n"
        "  let pred = forward(XorNet, X)\n"
        "  let loss = mse_loss(pred, Y)\n"
        "  backward(loss)\n"
        "  step(opt)\n"
        "  ep = ep + 1\n"
        "}\n"
        "let final_loss = t_get(mse_loss(forward(XorNet, X), Y), [])\n"
        "print(final_loss < init_loss && final_loss < 0.05)\n"
        "save_model(XorNet, " + rex_path_literal(model_path) + ")\n"
        "let loaded = load_model(" + rex_path_literal(model_path) + ")\n"
        "let p1 = infer XorNet(X)\n"
        "let p2 = infer loaded(X)\n"
        "print(t_get(sum((p1 - p2) * (p1 - p2)), []) < 1e-12)\n"
    );
    check(nn_res.ok && nn_res.stdout_text == "true\ntrue\n",
          "v1.0.0: XOR MLP converges with Adam and save_model/load_model preserves exact inference");

    // Corrupted model file rejected cleanly
    std::string bad_model = (tmp / "corrupt.rexm").string();
    {
        std::ofstream f(bad_model, std::ios::binary);
        f << "REXM_CORRUPTED_DATA_1234567890";
    }
    auto corrupt_res = compile_and_run_source(
        "try {\n"
        "  let m = load_model(" + rex_path_literal(bad_model) + ")\n"
        "  print(m)\n"
        "} catch e {\n"
        "  print(\"corrupt_rejected\")\n"
        "}\n"
    );
    check(corrupt_res.ok && corrupt_res.stdout_text == "corrupt_rejected\n",
          "v1.0.0: corrupted model file rejected with checksum/format error");

    // Native train ... using ... statement end-to-end
    auto train_stmt_res = compile_and_run_source(
        "seed_rng(7)\n"
        "let X = tensor_from([[1.0], [2.0], [3.0], [4.0]])\n"
        "let Y = tensor_from([[2.0], [4.0], [6.0], [8.0]])\n"
        "dataset LineData { features: X, labels: Y }\n"
        "model LineNet { layers { dense(1, 1) } }\n"
        "let l0 = t_get(mse_loss(infer LineNet(X), Y), [])\n"
        "train LineNet using LineData { optimizer: \"adam\", loss: \"mse\", epochs: 80, lr: 0.1 }\n"
        "let l1 = t_get(mse_loss(infer LineNet(X), Y), [])\n"
        "print(l1 < l0)\n"
    );
    check(train_stmt_res.ok && train_stmt_res.stdout_text == "true\n",
          "v1.0.0: declarative dataset + model + train + infer workflow converges");

    fs::remove_all(tmp);
}

} // namespace

void run_v2_tests(int& tests_passed, int& tests_failed);
void run_v4_tests(int& passed, int& failed);

int main() {
    test_lexer_tokens_and_comments();
    test_parser_ai_declarations_and_ast();
    test_v01_execution_preserved();
    test_sema_name_resolution_and_mutability();
    test_sema_type_checking();
    test_sema_function_signatures_and_returns();
    test_modules_and_imports();
    test_v021_boolean_conditions_and_logical_ops();
    test_v021_strict_tensor_type_validation();
    test_v021_module_isolation_and_collisions();
    test_v022_tensor_shape_syntax_and_trailing_commas();
    test_v100_phase_a_language_features();
    test_v100_phase_b_tensor_runtime();
    test_v100_phase_c_datasets();
    test_v100_phase_d_autograd_numerical_check();
    test_v100_phase_e_f_nn_training_and_persistence();
    run_v2_tests(tests_passed, tests_failed);
    run_v4_tests(tests_passed, tests_failed);

    std::cout << "REX v" << rex::kRexVersion << " tests: " << tests_passed << " passed, " << tests_failed << " failed.\n";
    return tests_failed == 0 ? 0 : 1;
}

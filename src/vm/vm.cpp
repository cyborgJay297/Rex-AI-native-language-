#include "vm/vm.hpp"
#include "runtime/builtins.hpp"
#include "runtime/gc.hpp"
#include "runtime/int_math.hpp"
#include "runtime/nn.hpp"

#include <cctype>
#include <cmath>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace rex {

BytecodeVM::BytecodeVM(std::ostream& out) : out_(out) {}

namespace {

template <typename TensorOp>
Value vm_tensor_binary(const Value& a, const Value& b, TensorOp op, const char* op_name) {
    TensorPtr lt = a.is_tensor() ? std::get<TensorPtr>(a.data)
                 : (a.is_number() ? Tensor::full({}, a.as_double(), DType::F64, false) : nullptr);
    TensorPtr rt = b.is_tensor() ? std::get<TensorPtr>(b.data)
                 : (b.is_number() ? Tensor::full({}, b.as_double(), DType::F64, false) : nullptr);
    if (!lt || !rt) {
        throw RuntimeError(std::string("VM: invalid operands for '") + op_name + "'");
    }
    try {
        return Value(op(lt, rt));
    } catch (const RuntimeError&) {
        throw;
    } catch (const std::exception& e) {
        throw RuntimeError(e.what());
    }
}

Value vm_add(const Value& a, const Value& b) {
    if (a.is_tensor() || b.is_tensor()) return vm_tensor_binary(a, b, tensor_add, "+");
    if (a.is_int() && b.is_int()) {
        int64_t result = 0;
        if (!checked_i64_add(std::get<int64_t>(a.data), std::get<int64_t>(b.data), result)) {
            throw RuntimeError("VM: integer overflow in '+'");
        }
        return Value(result);
    }
    if (a.is_number() && b.is_number()) return Value(a.as_double() + b.as_double());
    if (a.is_string() && b.is_string()) return Value(std::get<std::string>(a.data) + std::get<std::string>(b.data));
    throw RuntimeError("VM: invalid operands for '+'");
}

Value vm_sub(const Value& a, const Value& b) {
    if (a.is_tensor() || b.is_tensor()) return vm_tensor_binary(a, b, tensor_sub, "-");
    if (a.is_int() && b.is_int()) {
        int64_t result = 0;
        if (!checked_i64_sub(std::get<int64_t>(a.data), std::get<int64_t>(b.data), result)) {
            throw RuntimeError("VM: integer overflow in '-'");
        }
        return Value(result);
    }
    if (a.is_number() && b.is_number()) return Value(a.as_double() - b.as_double());
    throw RuntimeError("VM: invalid operands for '-'");
}

Value vm_mul(const Value& a, const Value& b) {
    if (a.is_tensor() || b.is_tensor()) return vm_tensor_binary(a, b, tensor_mul, "*");
    if (a.is_int() && b.is_int()) {
        int64_t result = 0;
        if (!checked_i64_mul(std::get<int64_t>(a.data), std::get<int64_t>(b.data), result)) {
            throw RuntimeError("VM: integer overflow in '*'");
        }
        return Value(result);
    }
    if (a.is_number() && b.is_number()) return Value(a.as_double() * b.as_double());
    throw RuntimeError("VM: invalid operands for '*'");
}

Value vm_div(const Value& a, const Value& b) {
    if (a.is_tensor() || b.is_tensor()) return vm_tensor_binary(a, b, tensor_div, "/");
    if (a.is_int() && b.is_int()) {
        int64_t d = std::get<int64_t>(b.data);
        if (d == 0) throw RuntimeError("Division by zero");
        int64_t result = 0;
        if (!checked_i64_div(std::get<int64_t>(a.data), d, result)) {
            throw RuntimeError("VM: integer overflow in '/'");
        }
        return Value(result);
    }
    if (a.is_number() && b.is_number()) {
        double d = b.as_double();
        if (d == 0.0) throw RuntimeError("Division by zero");
        return Value(a.as_double() / d);
    }
    throw RuntimeError("VM: invalid operands for '/'");
}

Value vm_mod(const Value& a, const Value& b) {
    if (a.is_int() && b.is_int()) {
        int64_t d = std::get<int64_t>(b.data);
        if (d == 0) throw RuntimeError("Modulo by zero");
        int64_t result = 0;
        if (!checked_i64_mod(std::get<int64_t>(a.data), d, result)) {
            throw RuntimeError("VM: modulo by zero");
        }
        return Value(result);
    }
    throw RuntimeError("VM: '%' requires integers");
}

std::optional<Value> lookup_debug_var(std::shared_ptr<Environment> env, const std::string& vname) {
    const std::string prefix = vname + "$";
    for (; env; env = env->parent()) {
        const auto& b = env->bindings();
        if (b.find(vname) != b.end()) {
            return env->get(vname, SourceSpan{});
        }
        std::string best_key;
        uint64_t best_seq = 0;
        bool found = false;
        for (const auto& [k, _] : b) {
            if (k.size() > prefix.size() && k.compare(0, prefix.size(), prefix) == 0) {
                bool all_digits = true;
                uint64_t seq = 0;
                for (size_t idx = prefix.size(); idx < k.size(); ++idx) {
                    unsigned char ch = static_cast<unsigned char>(k[idx]);
                    if (!std::isdigit(ch)) {
                        all_digits = false;
                        break;
                    }
                    seq = seq * 10 + static_cast<uint64_t>(ch - '0');
                }
                if (all_digits && (!found || seq > best_seq)) {
                    found = true;
                    best_seq = seq;
                    best_key = k;
                }
            }
        }
        if (found) return env->get(best_key, SourceSpan{});
    }
    return std::nullopt;
}

template <typename Predicate>
bool vm_relational(const Value& a, const Value& b, Predicate predicate) {
    if (!a.is_number() || !b.is_number()) {
        throw RuntimeError("VM: comparison operators require numeric operands");
    }
    if (a.is_int() && b.is_int()) {
        return predicate(std::get<int64_t>(a.data), std::get<int64_t>(b.data));
    }
    return predicate(a.as_double(), b.as_double());
}

} // namespace

Value BytecodeVM::execute(const BytecodeProgram& prog) {
    std::istringstream empty_in;
    std::ostringstream null_dbg;
    return execute_impl(prog, empty_in, null_dbg, false);
}

Value BytecodeVM::execute_debug(const BytecodeProgram& prog, std::istream& in, std::ostream& dbg_out) {
    return execute_impl(prog, in, dbg_out, true);
}

Value BytecodeVM::execute_impl(const BytecodeProgram& prog, std::istream& in, std::ostream& dbg_out, bool interactive) {
    std::string verr;
    if (!validate_bytecode(prog, verr)) {
        throw RuntimeError("Bytecode verification failed: " + verr);
    }

    // Destroyed last (after stack, frames, handlers, global_env, and exec guard)
    // so cyclic objects created during execution are reclaimed before returning.
    struct VmGcCleanup {
        ~VmGcCleanup() { (void)gc_collect(); }
    } gc_cleanup;
    GcExecGuard gc_exec_guard;

    auto global_env = std::make_shared<Environment>();
    struct EnvCleanup {
        std::shared_ptr<Environment> env;
        ~EnvCleanup() {
            if (env) env->clear_all();
        }
    } global_cleanup{global_env};
    register_all_builtins(global_env);

    // Backward compatibility with v1 .rexc files that omit MAKE_CLOSURE.
    if (prog.version < 2) {
        for (size_t i = 0; i < prog.functions.size(); ++i) {
            FunctionValue fv;
            fv.name = prog.functions[i].name;
            fv.closure = global_env;
            fv.bc_fn_index = static_cast<int32_t>(i);
            global_env->define(prog.functions[i].name, Value(std::move(fv)), true);
        }
    }

    std::vector<Value> stack;
    std::vector<CallFrame> frames;
    frames.push_back({"<main>", static_cast<uint32_t>(prog.code.size()), global_env, global_env});

    struct ExceptionHandler {
        uint32_t catch_ip = 0;
        size_t frame_depth = 0;
        size_t stack_depth = 0;
        std::shared_ptr<Environment> env;
    };
    std::vector<ExceptionHandler> handlers;

    bool dbg_active = interactive;
    bool step_mode = interactive;
    std::set<int32_t> breakpoints;
    std::set<int32_t> valid_lines;
    if (dbg_active) {
        for (const auto& ins : prog.code) {
            if (ins.line > 0) valid_lines.insert(ins.line);
        }
        dbg_out << "REX Debugger ready. Commands: b <line>, s (step), c (continue), p <var>, bt, q (quit)\n";
    }
    int32_t prev_exec_line = -1;
    size_t prev_exec_depth = 0;

    ins_count_ = 0;
    uint32_t ip = 0;
    auto pop = [&]() -> Value {
        if (stack.empty()) throw RuntimeError("VM stack underflow");
        Value v = std::move(stack.back());
        stack.pop_back();
        return v;
    };
    auto unwind_exception = [&](const std::string& message) -> bool {
        if (handlers.empty()) return false;
        ExceptionHandler h = std::move(handlers.back());
        handlers.pop_back();
        if (h.frame_depth == 0 || h.frame_depth > frames.size() || !h.env) return false;
        frames.resize(h.frame_depth);
        frames.back().env = std::move(h.env);
        if (h.stack_depth <= stack.size()) stack.resize(h.stack_depth);
        stack.emplace_back(message);
        ip = h.catch_ip;
        return true;
    };

    while (ip < prog.code.size()) {
        const auto& ins = prog.code[ip];

        // Interactive debugger hook
        if (dbg_active && ins.line > 0) {
            const bool at_new_location = (ins.line != prev_exec_line || frames.size() != prev_exec_depth);
            if (at_new_location && (step_mode || breakpoints.count(ins.line))) {
                dbg_out << "[line " << ins.line << " ip=" << ip << " " << opcode_name(ins.op) << "]\n";
                while (true) {
                    dbg_out << "(rex-dbg) " << std::flush;
                    std::string cmd_line;
                    if (!std::getline(in, cmd_line)) {
                        dbg_active = false;
                        step_mode = false;
                        break;
                    }
                    std::istringstream iss(cmd_line);
                    std::string cmd;
                    iss >> cmd;
                    if (cmd == "s" || cmd == "step") {
                        step_mode = true;
                        break;
                    } else if (cmd == "c" || cmd == "continue") {
                        step_mode = false;
                        break;
                    } else if (cmd == "b" || cmd == "break") {
                        int32_t bline = 0;
                        std::string extra;
                        if (!(iss >> bline) || (iss >> extra) || bline <= 0) {
                            dbg_out << "Usage: b <line>\n";
                        } else if (!valid_lines.count(bline)) {
                            dbg_out << "Error: no executable code at line " << bline;
                            if (!valid_lines.empty()) {
                                dbg_out << " (valid lines: " << *valid_lines.begin()
                                        << ".." << *valid_lines.rbegin() << ")";
                            }
                            dbg_out << "\n";
                        } else {
                            breakpoints.insert(bline);
                            dbg_out << "Breakpoint set at line " << bline << "\n";
                        }
                    } else if (cmd == "p" || cmd == "print") {
                        std::string vname;
                        if (iss >> vname) {
                            if (auto val = lookup_debug_var(frames.back().env, vname)) {
                                dbg_out << vname << " = " << val->to_string() << "\n";
                            } else {
                                dbg_out << "Undefined identifier '" << vname << "'\n";
                            }
                        } else {
                            dbg_out << "Usage: p <var>\n";
                        }
                    } else if (cmd == "bt") {
                        for (size_t fi = frames.size(); fi > 0; --fi) {
                            dbg_out << "  #" << (frames.size() - fi) << " " << frames[fi - 1].fn_name << "\n";
                        }
                    } else if (cmd == "q" || cmd == "quit") {
                        return Value{};
                    } else if (!cmd.empty()) {
                        dbg_out << "Unknown command '" << cmd << "'. Use: b <line>, s, c, p <var>, bt, q\n";
                    }
                }
            }
            prev_exec_line = ins.line;
            prev_exec_depth = frames.size();
        }

        ++ins_count_;
        try {
        switch (ins.op) {
            case OpCode::NOP:
                ++ip;
                break;
            case OpCode::LOAD_CONST: {
                const auto& c = prog.constants[ins.a];
                if (c.kind == BcConstant::Kind::Int) stack.emplace_back(c.i_val);
                else if (c.kind == BcConstant::Kind::Float) stack.emplace_back(c.f_val);
                else stack.emplace_back(c.s_val);
                ++ip;
                break;
            }
            case OpCode::LOAD_NULL:
                stack.emplace_back();
                ++ip;
                break;
            case OpCode::LOAD_TRUE:
                stack.emplace_back(true);
                ++ip;
                break;
            case OpCode::LOAD_FALSE:
                stack.emplace_back(false);
                ++ip;
                break;
            case OpCode::LOAD_VAR:
                stack.push_back(frames.back().env->get(prog.names[ins.a], SourceSpan{}));
                ++ip;
                break;
            case OpCode::DEFINE_VAR: {
                Value v = pop();
                frames.back().env->define(prog.names[ins.a], std::move(v), (ins.b & 1u) != 0, (ins.b & 2u) != 0);
                ++ip;
                break;
            }
            case OpCode::STORE_VAR: {
                Value v = pop();
                frames.back().env->assign(prog.names[ins.a], std::move(v), SourceSpan{});
                ++ip;
                break;
            }
            case OpCode::POP:
                pop();
                ++ip;
                break;
            case OpCode::DUP:
                if (stack.empty()) throw RuntimeError("VM stack underflow on DUP");
                stack.push_back(stack.back());
                ++ip;
                break;
            case OpCode::ADD: {
                Value b = pop();
                Value a = pop();
                stack.push_back(vm_add(a, b));
                ++ip;
                break;
            }
            case OpCode::SUB: {
                Value b = pop();
                Value a = pop();
                stack.push_back(vm_sub(a, b));
                ++ip;
                break;
            }
            case OpCode::MUL: {
                Value b = pop();
                Value a = pop();
                stack.push_back(vm_mul(a, b));
                ++ip;
                break;
            }
            case OpCode::DIV: {
                Value b = pop();
                Value a = pop();
                stack.push_back(vm_div(a, b));
                ++ip;
                break;
            }
            case OpCode::MOD: {
                Value b = pop();
                Value a = pop();
                stack.push_back(vm_mod(a, b));
                ++ip;
                break;
            }
            case OpCode::NEG: {
                Value a = pop();
                if (a.is_int()) {
                    int64_t result = 0;
                    if (!checked_i64_neg(std::get<int64_t>(a.data), result)) {
                        throw RuntimeError("VM: integer overflow in unary '-'");
                    }
                    stack.emplace_back(result);
                }
                else if (a.is_float()) stack.emplace_back(-std::get<double>(a.data));
                else if (a.is_tensor()) {
                    try {
                        stack.emplace_back(tensor_neg(std::get<TensorPtr>(a.data)));
                    } catch (const RuntimeError&) {
                        throw;
                    } catch (const std::exception& e) {
                        throw RuntimeError(e.what());
                    }
                }
                else throw RuntimeError("VM: invalid operand for unary '-'");
                ++ip;
                break;
            }
            case OpCode::NOT: {
                Value a = pop();
                if (!a.is_bool()) throw RuntimeError("VM: '!' requires bool");
                stack.emplace_back(!std::get<bool>(a.data));
                ++ip;
                break;
            }
            case OpCode::EQ: {
                Value b = pop();
                Value a = pop();
                stack.emplace_back(values_equal(a, b));
                ++ip;
                break;
            }
            case OpCode::NEQ: {
                Value b = pop();
                Value a = pop();
                stack.emplace_back(!values_equal(a, b));
                ++ip;
                break;
            }
            case OpCode::LT: {
                Value b = pop();
                Value a = pop();
                stack.emplace_back(vm_relational(a, b, [](auto lhs, auto rhs) { return lhs < rhs; }));
                ++ip;
                break;
            }
            case OpCode::LE: {
                Value b = pop();
                Value a = pop();
                stack.emplace_back(vm_relational(a, b, [](auto lhs, auto rhs) { return lhs <= rhs; }));
                ++ip;
                break;
            }
            case OpCode::GT: {
                Value b = pop();
                Value a = pop();
                stack.emplace_back(vm_relational(a, b, [](auto lhs, auto rhs) { return lhs > rhs; }));
                ++ip;
                break;
            }
            case OpCode::GE: {
                Value b = pop();
                Value a = pop();
                stack.emplace_back(vm_relational(a, b, [](auto lhs, auto rhs) { return lhs >= rhs; }));
                ++ip;
                break;
            }
            case OpCode::JUMP:
                ip = ins.a;
                break;
            case OpCode::JUMP_IF_FALSE: {
                Value cond = pop();
                if (!cond.is_bool()) throw RuntimeError("VM: condition must be bool");
                if (!std::get<bool>(cond.data)) ip = ins.a;
                else ++ip;
                break;
            }
            case OpCode::CALL: {
                uint32_t argc = ins.a;
                if (stack.size() < argc + 1) throw RuntimeError("VM stack underflow on CALL");
                std::vector<Value> args(argc);
                for (uint32_t i = argc; i > 0; --i) {
                    args[i - 1] = pop();
                }
                Value callee = pop();
                if (std::holds_alternative<FunctionValue>(callee.data)) {
                    const auto& f = std::get<FunctionValue>(callee.data);
                    if (f.native_fn) {
                        try {
                            stack.push_back(f.native_fn(args));
                        } catch (const RuntimeError&) {
                            throw;
                        } catch (const std::exception& e) {
                            throw RuntimeError(e.what());
                        }
                        ++ip;
                    } else {
                        if (f.bc_fn_index < 0 || static_cast<size_t>(f.bc_fn_index) >= prog.functions.size()) {
                            throw RuntimeError("VM: unknown function '" + f.name + "'");
                        }
                        const auto& bcf = prog.functions[static_cast<size_t>(f.bc_fn_index)];
                        if (args.size() != bcf.params.size()) {
                            throw RuntimeError("VM: function '" + bcf.name + "' expected " +
                                               std::to_string(bcf.params.size()) + " args, got " + std::to_string(args.size()));
                        }
                        if (frames.size() >= static_cast<size_t>(max_call_depth_) + 1) {
                            throw RuntimeError("VM: maximum call depth of " + std::to_string(max_call_depth_) +
                                               " exceeded in '" + bcf.name + "' (see --max-depth)");
                        }
                        auto parent_env = f.closure ? f.closure : f.weak_closure.lock();
                        if (!parent_env) {
                            throw RuntimeError("VM: function closure has expired");
                        }
                        auto fn_env = std::make_shared<Environment>(std::move(parent_env));
                        for (size_t i = 0; i < bcf.params.size(); ++i) {
                            fn_env->define(bcf.params[i], std::move(args[i]), false);
                        }
                        frames.push_back(CallFrame{bcf.name, static_cast<uint32_t>(ip + 1), fn_env, fn_env});
                        ip = bcf.entry_ip;
                    }
                } else {
                    throw RuntimeError("VM: attempted to call non-function value");
                }
                break;
            }
            case OpCode::RETURN: {
                Value ret = pop();
                while (!handlers.empty() && handlers.back().frame_depth >= frames.size()) {
                    handlers.pop_back();
                }
                if (frames.size() <= 1) return ret;
                uint32_t ret_ip = frames.back().return_ip;
                frames.pop_back();
                stack.push_back(std::move(ret));
                ip = ret_ip;
                break;
            }
            case OpCode::PRINT: {
                uint32_t argc = ins.a;
                if (stack.size() < argc) throw RuntimeError("VM stack underflow on PRINT");
                std::vector<Value> args(argc);
                for (uint32_t i = argc; i > 0; --i) args[i - 1] = pop();
                for (size_t i = 0; i < args.size(); ++i) {
                    if (i > 0) out_ << " ";
                    out_ << args[i].to_string();
                }
                out_ << "\n";
                ++ip;
                break;
            }
            case OpCode::MAKE_ARRAY: {
                uint32_t cnt = ins.a;
                if (stack.size() < cnt) throw RuntimeError("VM stack underflow on MAKE_ARRAY");
                auto arr = std::make_shared<std::vector<Value>>(cnt);
                for (uint32_t i = cnt; i > 0; --i) (*arr)[i - 1] = pop();
                stack.emplace_back(arr);
                ++ip;
                break;
            }
            case OpCode::MAKE_MAP: {
                uint32_t cnt = ins.a;
                if (static_cast<size_t>(cnt) > stack.size() / 2) throw RuntimeError("VM stack underflow on MAKE_MAP");
                auto mp = std::make_shared<std::map<std::string, Value>>();
                std::vector<std::pair<std::string, Value>> pairs(cnt);
                for (uint32_t i = cnt; i > 0; --i) {
                    Value v = pop();
                    Value k = pop();
                    pairs[i - 1] = {k.to_string(), std::move(v)};
                }
                for (auto& p : pairs) (*mp)[p.first] = std::move(p.second);
                stack.emplace_back(mp);
                ++ip;
                break;
            }
            case OpCode::INDEX_GET: {
                Value idx = pop();
                Value target = pop();
                if (target.is_array() && idx.is_int()) {
                    const auto& arr = *std::get<ArrayPtr>(target.data);
                    int64_t i = std::get<int64_t>(idx.data);
                    if (i < 0 || static_cast<size_t>(i) >= arr.size()) throw RuntimeError("VM: array index out of bounds");
                    stack.push_back(arr[static_cast<size_t>(i)]);
                } else if (target.is_map() && idx.is_string()) {
                    const auto& mp = *std::get<MapPtr>(target.data);
                    auto it = mp.find(std::get<std::string>(idx.data));
                    stack.push_back(it != mp.end() ? it->second : Value{});
                } else {
                    throw RuntimeError("VM: invalid index operation");
                }
                ++ip;
                break;
            }
            case OpCode::INDEX_SET: {
                Value val = pop();
                Value idx = pop();
                Value target = pop();
                if (target.is_array() && idx.is_int()) {
                    auto arr_ptr = std::get<ArrayPtr>(target.data);
                    int64_t i = std::get<int64_t>(idx.data);
                    if (i < 0 || static_cast<size_t>(i) >= arr_ptr->size()) throw RuntimeError("VM: array index out of bounds");
                    const bool may_cycle = value_may_cycle(val);
                    (*arr_ptr)[static_cast<size_t>(i)] = val;
                    if (may_cycle) {
                        gc_track(arr_ptr);
                        gc_maybe_collect();
                    }
                    stack.push_back(val);
                } else if (target.is_map() && idx.is_string()) {
                    auto mp_ptr = std::get<MapPtr>(target.data);
                    const bool may_cycle = value_may_cycle(val);
                    (*mp_ptr)[std::get<std::string>(idx.data)] = val;
                    if (may_cycle) {
                        gc_track(mp_ptr);
                        gc_maybe_collect();
                    }
                    stack.push_back(val);
                } else {
                    throw RuntimeError("VM: invalid index assignment");
                }
                ++ip;
                break;
            }
            case OpCode::MEMBER_GET: {
                Value target = pop();
                const std::string& mem = prog.names[ins.a];
                if (target.is_map()) {
                    const auto& map_ptr = std::get<MapPtr>(target.data);
                    const auto& mp = *map_ptr;
                    auto it = mp.find(mem);
                    if (it == mp.end()) {
                        std::string kind;
                        if (is_result_or_option_map(map_ptr, &kind) &&
                            (mem == "unwrap" || mem == "unwrap_or" ||
                             mem == "is_ok" || mem == "is_err" ||
                             mem == "is_some" || mem == "is_none")) {
                            throw RuntimeError("Type '" + kind + "' has no method '." + mem +
                                               "()'; call '" + mem + "(value)' instead");
                        }
                        stack.push_back(Value{});
                    } else {
                        stack.push_back(it->second);
                    }
                } else if (target.is_struct()) {
                    const auto& st = std::get<StructPtr>(target.data);
                    auto it = st->fields.find(mem);
                    if (it == st->fields.end()) throw RuntimeError("Struct '" + st->type_name + "' has no field '" + mem + "'");
                    stack.push_back(it->second);
                } else if (target.is_module()) {
                    const auto& mod = std::get<ModuleNamespacePtr>(target.data);
                    auto it = mod->exports.find(mem);
                    if (it == mod->exports.end()) throw RuntimeError("'" + mod->name + "' has no member '" + mem + "'");
                    Value v = it->second;
                    if (v.is_function()) {
                        auto& fv = std::get<FunctionValue>(v.data);
                        if (!fv.closure) fv.closure = fv.weak_closure.lock();
                    }
                    stack.push_back(std::move(v));
                } else {
                    throw RuntimeError("VM: invalid member access '." + mem + "'");
                }
                ++ip;
                break;
            }
            case OpCode::ITER_NEXT: {
                // Stack: [.., iterable, index].
                // Legacy (a == 0): yields [.., index', elem] or [.., index', null].
                // v3 (a == 1): yields [.., index', elem, true] or [.., false] so null elements do not stop the loop.
                if (stack.size() < 2) throw RuntimeError("VM: ITER_NEXT stack underflow");
                Value idx_v = pop();
                Value iter_v = pop();
                if (!iter_v.is_array()) {
                    throw RuntimeError("'for ... in' requires an array iterable");
                }
                if (!std::holds_alternative<int64_t>(idx_v.data)) {
                    throw RuntimeError("VM: ITER_NEXT expects an integer index");
                }
                const auto& items = *std::get<ArrayPtr>(iter_v.data);
                int64_t i = std::get<int64_t>(idx_v.data);
                const bool exhausted = (i < 0 || static_cast<size_t>(i) >= items.size());
                if (ins.a == 1) {
                    if (exhausted) {
                        stack.emplace_back(false);
                    } else {
                        stack.emplace_back(static_cast<int64_t>(i + 1));
                        stack.push_back(items[static_cast<size_t>(i)]);
                        stack.emplace_back(true);
                    }
                } else if (exhausted) {
                    stack.emplace_back(static_cast<int64_t>(i));
                    stack.emplace_back(); // legacy NULL sentinel -> loop ends
                } else {
                    stack.emplace_back(static_cast<int64_t>(i + 1));
                    stack.push_back(items[static_cast<size_t>(i)]);
                }
                ++ip;
                break;
            }
            case OpCode::MODEL_DECL: {
                if (ins.b >= prog.models.size()) {
                    throw RuntimeError("VM: invalid model declaration");
                }
                const BcModel& bc_model = prog.models[ins.b];
                std::vector<Layer> layers;
                layers.reserve(bc_model.layers.size());
                for (const auto& bc_layer : bc_model.layers) {
                    if (bc_layer.name == "dense" || bc_layer.name == "linear") {
                        if (bc_layer.int_args.size() != 2) {
                            throw RuntimeError("Model layer '" + bc_layer.name + "' requires (in_features, out_features)");
                        }
                        layers.push_back(Layer::make_linear(bc_layer.int_args[0], bc_layer.int_args[1]));
                    } else if (bc_layer.name == "relu") {
                        layers.push_back(Layer::make_activation(LayerKind::ReLU));
                    } else if (bc_layer.name == "sigmoid") {
                        layers.push_back(Layer::make_activation(LayerKind::Sigmoid));
                    } else if (bc_layer.name == "tanh") {
                        layers.push_back(Layer::make_activation(LayerKind::Tanh));
                    } else if (bc_layer.name == "softmax") {
                        layers.push_back(Layer::make_activation(LayerKind::Softmax));
                    } else if (bc_layer.name == "gelu") {
                        layers.push_back(Layer::make_activation(LayerKind::GELU));
                    } else if (bc_layer.name == "silu") {
                        layers.push_back(Layer::make_activation(LayerKind::SiLU));
                    } else if (bc_layer.name == "dropout") {
                        double p = bc_layer.float_args.empty() ? 0.5 : bc_layer.float_args[0];
                        if (p < 0.0 || p > 1.0) throw RuntimeError("dropout probability must be in [0, 1]");
                        layers.push_back(Layer::make_dropout(p));
                    } else if (bc_layer.name == "batch_norm") {
                        if (bc_layer.int_args.empty()) throw RuntimeError("batch_norm requires num_features");
                        layers.push_back(Layer::make_batch_norm(bc_layer.int_args[0]));
                    } else {
                        throw RuntimeError("VM: unsupported model layer '" + bc_layer.name + "'");
                    }
                }
                frames.back().env->define(prog.names[ins.a],
                                          Value(ModelValue::create(bc_model.name, std::move(layers))),
                                          false);
                ++ip;
                break;
            }
            case OpCode::MAKE_CLOSURE: {
                const auto& bcf = prog.functions[ins.a];
                FunctionValue fv;
                fv.name = bcf.name;
                fv.closure = frames.back().env;
                fv.bc_fn_index = static_cast<int32_t>(ins.a);
                stack.emplace_back(std::move(fv));
                ++ip;
                break;
            }
            case OpCode::PUSH_SCOPE: {
                frames.back().env = std::make_shared<Environment>(frames.back().env);
                ++ip;
                break;
            }
            case OpCode::POP_SCOPE: {
                if (frames.back().env == frames.back().base_env || !frames.back().env->parent()) {
                    throw RuntimeError("VM: scope underflow");
                }
                frames.back().env = frames.back().env->parent();
                ++ip;
                break;
            }
            case OpCode::MEMBER_SET: {
                Value val = pop();
                Value target = pop();
                const std::string& mem = prog.names[ins.a];
                if (!target.is_struct()) {
                    throw RuntimeError("Field assignment requires a struct instance");
                }
                auto st = std::get<StructPtr>(target.data);
                auto it = st->fields.find(mem);
                if (it == st->fields.end()) {
                    throw RuntimeError("Struct '" + st->type_name + "' has no field '" + mem + "'");
                }
                const bool may_cycle = value_may_cycle(val);
                it->second = val;
                if (may_cycle) {
                    gc_track(st);
                    gc_maybe_collect();
                }
                stack.push_back(std::move(val));
                ++ip;
                break;
            }
            case OpCode::MAKE_STRUCT: {
                uint32_t cnt = ins.b;
                if (static_cast<size_t>(cnt) > stack.size() / 2) {
                    throw RuntimeError("VM stack underflow on MAKE_STRUCT");
                }
                auto st = std::make_shared<StructInstance>();
                st->type_name = prog.names[ins.a];
                std::vector<std::pair<std::string, Value>> pairs(cnt);
                for (uint32_t i = cnt; i > 0; --i) {
                    Value v = pop();
                    Value k = pop();
                    pairs[i - 1] = {k.to_string(), std::move(v)};
                }
                for (auto& p : pairs) st->fields[p.first] = std::move(p.second);
                stack.emplace_back(std::move(st));
                ++ip;
                break;
            }
            case OpCode::MAKE_ENUM: {
                uint32_t cnt = ins.b;
                if (stack.size() < cnt) {
                    throw RuntimeError("VM stack underflow on MAKE_ENUM");
                }
                auto ns = std::make_shared<ModuleNamespace>();
                ns->name = prog.names[ins.a];
                std::vector<std::string> variants(cnt);
                for (uint32_t i = cnt; i > 0; --i) {
                    variants[i - 1] = pop().to_string();
                }
                for (size_t i = 0; i < variants.size(); ++i) {
                    ns->exports[variants[i]] = Value(EnumValue{ns->name, variants[i], static_cast<int64_t>(i)});
                }
                stack.emplace_back(std::move(ns));
                ++ip;
                break;
            }
            case OpCode::MAKE_MODULE: {
                uint32_t cnt = ins.b;
                if (static_cast<size_t>(cnt) > stack.size() / 2) {
                    throw RuntimeError("VM stack underflow on MAKE_MODULE");
                }
                auto ns = std::make_shared<ModuleNamespace>();
                ns->name = prog.names[ins.a];
                std::vector<std::pair<std::string, Value>> pairs(cnt);
                for (uint32_t i = cnt; i > 0; --i) {
                    Value v = pop();
                    Value k = pop();
                    pairs[i - 1] = {k.to_string(), std::move(v)};
                }
                for (auto& p : pairs) ns->exports[p.first] = std::move(p.second);
                stack.emplace_back(std::move(ns));
                ++ip;
                break;
            }
            case OpCode::INFER: {
                Value iv = pop();
                Value mv = pop();
                if (!mv.is_model() || !iv.is_tensor()) {
                    throw RuntimeError("'infer' requires a model and a tensor input");
                }
                try {
                    stack.emplace_back(std::get<ModelPtr>(mv.data)->forward(std::get<TensorPtr>(iv.data)));
                } catch (const RuntimeError&) {
                    throw;
                } catch (const std::exception& err) {
                    throw RuntimeError(err.what());
                }
                ++ip;
                break;
            }
            case OpCode::TRY_BEGIN: {
                handlers.push_back(ExceptionHandler{ins.a, frames.size(), stack.size(), frames.back().env});
                ++ip;
                break;
            }
            case OpCode::TRY_END: {
                if (handlers.empty()) {
                    throw RuntimeError("VM: TRY_END without matching TRY_BEGIN");
                }
                handlers.pop_back();
                ++ip;
                break;
            }
            case OpCode::THROW: {
                Value v = pop();
                throw RuntimeError(v.to_string());
            }
            case OpCode::DATASET_DECL: {
                uint32_t cnt = ins.b;
                if (static_cast<size_t>(cnt) > stack.size() / 2) {
                    throw RuntimeError("VM stack underflow on DATASET_DECL");
                }
                std::vector<std::pair<std::string, Value>> props(cnt);
                for (uint32_t i = cnt; i > 0; --i) {
                    Value v = pop();
                    Value k = pop();
                    props[i - 1] = {k.to_string(), std::move(v)};
                }
                stack.emplace_back(build_declarative_dataset(prog.names[ins.a], props));
                ++ip;
                break;
            }
            case OpCode::TRAIN: {
                uint32_t cnt = ins.a;
                if (stack.size() < 4 || static_cast<size_t>(cnt) > (stack.size() - 4) / 2) {
                    throw RuntimeError("VM stack underflow on TRAIN");
                }
                std::vector<std::pair<std::string, Value>> cfg(cnt);
                for (uint32_t i = cnt; i > 0; --i) {
                    Value v = pop();
                    Value k = pop();
                    cfg[i - 1] = {k.to_string(), std::move(v)};
                }
                std::string ds_name = pop().to_string();
                std::string model_name = pop().to_string();
                Value dv = pop();
                Value mv = pop();
                run_declarative_train(model_name, ds_name, mv, dv, cfg);
                ++ip;
                break;
            }
            case OpCode::HALT:
                return stack.empty() ? Value{} : stack.back();
        }
        } catch (const RuntimeError& err) {
            if (!unwind_exception(err.what())) throw;
        }
    }
    return stack.empty() ? Value{} : stack.back();
}

} // namespace rex

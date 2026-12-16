#include "vm/vm.hpp"
#include "runtime/builtins.hpp"
#include "runtime/int_math.hpp"
#include "runtime/nn.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>

namespace rex {

BytecodeVM::BytecodeVM(std::ostream& out) : out_(out) {}

namespace {

Value vm_add(const Value& a, const Value& b) {
    if (a.is_int() && b.is_int()) {
        int64_t result = 0;
        if (!checked_i64_add(std::get<int64_t>(a.data), std::get<int64_t>(b.data), result)) {
            throw RuntimeError("VM: integer overflow in '+'");
        }
        return Value(result);
    }
    if (a.is_number() && b.is_number()) return Value(a.as_double() + b.as_double());
    if (a.is_string() && b.is_string()) return Value(std::get<std::string>(a.data) + std::get<std::string>(b.data));
    if (a.is_tensor() && b.is_tensor()) return Value(tensor_add(std::get<TensorPtr>(a.data), std::get<TensorPtr>(b.data)));
    throw RuntimeError("VM: invalid operands for '+'");
}

Value vm_sub(const Value& a, const Value& b) {
    if (a.is_int() && b.is_int()) {
        int64_t result = 0;
        if (!checked_i64_sub(std::get<int64_t>(a.data), std::get<int64_t>(b.data), result)) {
            throw RuntimeError("VM: integer overflow in '-'");
        }
        return Value(result);
    }
    if (a.is_number() && b.is_number()) return Value(a.as_double() - b.as_double());
    if (a.is_tensor() && b.is_tensor()) return Value(tensor_sub(std::get<TensorPtr>(a.data), std::get<TensorPtr>(b.data)));
    throw RuntimeError("VM: invalid operands for '-'");
}

Value vm_mul(const Value& a, const Value& b) {
    if (a.is_int() && b.is_int()) {
        int64_t result = 0;
        if (!checked_i64_mul(std::get<int64_t>(a.data), std::get<int64_t>(b.data), result)) {
            throw RuntimeError("VM: integer overflow in '*'");
        }
        return Value(result);
    }
    if (a.is_number() && b.is_number()) return Value(a.as_double() * b.as_double());
    if (a.is_tensor() && b.is_tensor()) return Value(tensor_mul(std::get<TensorPtr>(a.data), std::get<TensorPtr>(b.data)));
    throw RuntimeError("VM: invalid operands for '*'");
}

Value vm_div(const Value& a, const Value& b) {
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
    if (a.is_tensor() && b.is_tensor()) return Value(tensor_div(std::get<TensorPtr>(a.data), std::get<TensorPtr>(b.data)));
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

bool vm_eq(const Value& a, const Value& b) {
    if (a.is_null() && b.is_null()) return true;
    if (a.is_int() && b.is_int()) return std::get<int64_t>(a.data) == std::get<int64_t>(b.data);
    if (a.is_number() && b.is_number()) return a.as_double() == b.as_double();
    if (a.is_bool() && b.is_bool()) return std::get<bool>(a.data) == std::get<bool>(b.data);
    if (a.is_string() && b.is_string()) return std::get<std::string>(a.data) == std::get<std::string>(b.data);
    return false;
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
    return execute_debug(prog, empty_in, null_dbg);
}

Value BytecodeVM::execute_debug(const BytecodeProgram& prog, std::istream& in, std::ostream& dbg_out) {
    constexpr size_t kMaxCallFrames = 1024;
    std::string verr;
    if (!validate_bytecode(prog, verr)) {
        throw RuntimeError("Bytecode verification failed: " + verr);
    }

    auto global_env = std::make_shared<Environment>();
    register_all_builtins(global_env);

    std::unordered_map<std::string, BcFunction> fn_map;
    for (const auto& f : prog.functions) {
        fn_map[f.name] = f;
        FunctionValue fv;
        fv.name = f.name;
        global_env->define(f.name, Value(std::move(fv)), true);
    }

    std::vector<Value> stack;
    std::vector<CallFrame> frames;
    frames.push_back({"<main>", static_cast<uint32_t>(prog.code.size()), global_env});

    bool step_mode = false;
    std::set<int32_t> breakpoints;
    int32_t last_dbg_line = -1;

    // We enable debugger loop whenever breakpoints exist or step_mode is toggled,
    // and if the caller passed a non-empty stream or std::cin, enter step_mode on start.
    if (in.rdbuf() == std::cin.rdbuf()) {
        step_mode = true;
        dbg_out << "REX Debugger ready. Commands: b <line>, s (step), c (continue), p <var>, bt, q (quit)\n";
    }

    ins_count_ = 0;
    uint32_t ip = 0;
    auto pop = [&]() -> Value {
        if (stack.empty()) throw RuntimeError("VM stack underflow");
        Value v = std::move(stack.back());
        stack.pop_back();
        return v;
    };

    while (ip < prog.code.size()) {
        const auto& ins = prog.code[ip];

        // Interactive debugger hook
        if (step_mode || (ins.line > 0 && ins.line != last_dbg_line && breakpoints.count(ins.line))) {
            if (ins.line > 0) {
                last_dbg_line = ins.line;
                dbg_out << "[line " << ins.line << " ip=" << ip << " " << opcode_name(ins.op) << "]\n";
                while (true) {
                    dbg_out << "(rex-dbg) " << std::flush;
                    std::string cmd_line;
                    if (!std::getline(in, cmd_line)) {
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
                        if (iss >> bline && bline > 0) {
                            breakpoints.insert(bline);
                            dbg_out << "Breakpoint set at line " << bline << "\n";
                        }
                    } else if (cmd == "p" || cmd == "print") {
                        std::string vname;
                        if (iss >> vname) {
                            try {
                                dbg_out << vname << " = " << frames.back().env->get(vname, SourceSpan{}).to_string() << "\n";
                            } catch (const std::exception& ex) {
                                dbg_out << ex.what() << "\n";
                            }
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
        }

        ++ins_count_;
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
                frames.back().env->define(prog.names[ins.a], std::move(v), ins.b != 0);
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
                stack.emplace_back(vm_eq(a, b));
                ++ip;
                break;
            }
            case OpCode::NEQ: {
                Value b = pop();
                Value a = pop();
                stack.emplace_back(!vm_eq(a, b));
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
                        stack.push_back(f.native_fn(args));
                        ++ip;
                    } else {
                        auto it = fn_map.find(f.name);
                        if (it == fn_map.end()) throw RuntimeError("VM: unknown function '" + f.name + "'");
                        const auto& bcf = it->second;
                        if (args.size() != bcf.params.size()) {
                            throw RuntimeError("VM: function '" + bcf.name + "' expected " +
                                               std::to_string(bcf.params.size()) + " args, got " + std::to_string(args.size()));
                        }
                        auto fn_env = std::make_shared<Environment>(global_env);
                        for (size_t i = 0; i < bcf.params.size(); ++i) {
                            fn_env->define(bcf.params[i], std::move(args[i]), true);
                        }
                        if (frames.size() >= kMaxCallFrames + 1) {
                            throw RuntimeError("VM: maximum call depth exceeded");
                        }
                        frames.push_back(CallFrame{bcf.name, static_cast<uint32_t>(ip + 1), fn_env});
                        ip = bcf.entry_ip;
                    }
                } else {
                    throw RuntimeError("VM: attempted to call non-function value");
                }
                break;
            }
            case OpCode::RETURN: {
                Value ret = pop();
                if (frames.size() <= 1) return ret;
                uint32_t ret_ip = frames.back().return_ip;
                frames.pop_back();
                stack.push_back(std::move(ret));
                ip = ret_ip;
                break;
            }
            case OpCode::PRINT: {
                uint32_t argc = ins.a;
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
                auto arr = std::make_shared<std::vector<Value>>(cnt);
                for (uint32_t i = cnt; i > 0; --i) (*arr)[i - 1] = pop();
                stack.emplace_back(arr);
                ++ip;
                break;
            }
            case OpCode::MAKE_MAP: {
                uint32_t cnt = ins.a;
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
                    auto& arr = *std::get<ArrayPtr>(target.data);
                    int64_t i = std::get<int64_t>(idx.data);
                    if (i < 0 || static_cast<size_t>(i) >= arr.size()) throw RuntimeError("VM: array index out of bounds");
                    arr[static_cast<size_t>(i)] = val;
                    stack.push_back(val);
                } else if (target.is_map() && idx.is_string()) {
                    auto& mp = *std::get<MapPtr>(target.data);
                    mp[std::get<std::string>(idx.data)] = val;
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
                    const auto& mp = *std::get<MapPtr>(target.data);
                    auto it = mp.find(mem);
                    stack.push_back(it != mp.end() ? it->second : Value{});
                } else if (target.is_struct()) {
                    const auto& st = std::get<StructPtr>(target.data);
                    auto it = st->fields.find(mem);
                    if (it == st->fields.end()) throw RuntimeError("VM: unknown struct field '" + mem + "'");
                    stack.push_back(it->second);
                } else {
                    throw RuntimeError("VM: invalid member access '." + mem + "'");
                }
                ++ip;
                break;
            }
            case OpCode::ITER_NEXT: {
                // REX-v4.1.0 P2. Stack: [.., iterable, index].
                // Yields [.., index', elem] while in range, else [.., index', null].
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
                if (i < 0 || static_cast<size_t>(i) >= items.size()) {
                    stack.push_back(Value(static_cast<int64_t>(i)));
                    stack.push_back(Value{}); // NULL sentinel -> loop ends
                } else {
                    stack.push_back(Value(static_cast<int64_t>(i + 1)));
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
                frames.back().env->define(bc_model.name,
                                          Value(ModelValue::create(bc_model.name, std::move(layers))),
                                          false);
                ++ip;
                break;
            }
            case OpCode::HALT:
                return stack.empty() ? Value{} : stack.back();
        }
    }
    return stack.empty() ? Value{} : stack.back();
}

} // namespace rex

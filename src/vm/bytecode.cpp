#include "vm/bytecode.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace rex {

const char* opcode_name(OpCode op) {
    switch (op) {
        case OpCode::NOP: return "NOP";
        case OpCode::LOAD_CONST: return "LOAD_CONST";
        case OpCode::LOAD_NULL: return "LOAD_NULL";
        case OpCode::LOAD_TRUE: return "LOAD_TRUE";
        case OpCode::LOAD_FALSE: return "LOAD_FALSE";
        case OpCode::LOAD_VAR: return "LOAD_VAR";
        case OpCode::DEFINE_VAR: return "DEFINE_VAR";
        case OpCode::STORE_VAR: return "STORE_VAR";
        case OpCode::POP: return "POP";
        case OpCode::DUP: return "DUP";
        case OpCode::ADD: return "ADD";
        case OpCode::SUB: return "SUB";
        case OpCode::MUL: return "MUL";
        case OpCode::DIV: return "DIV";
        case OpCode::MOD: return "MOD";
        case OpCode::NEG: return "NEG";
        case OpCode::NOT: return "NOT";
        case OpCode::EQ: return "EQ";
        case OpCode::NEQ: return "NEQ";
        case OpCode::LT: return "LT";
        case OpCode::LE: return "LE";
        case OpCode::GT: return "GT";
        case OpCode::GE: return "GE";
        case OpCode::JUMP: return "JUMP";
        case OpCode::JUMP_IF_FALSE: return "JUMP_IF_FALSE";
        case OpCode::CALL: return "CALL";
        case OpCode::RETURN: return "RETURN";
        case OpCode::PRINT: return "PRINT";
        case OpCode::MAKE_ARRAY: return "MAKE_ARRAY";
        case OpCode::MAKE_MAP: return "MAKE_MAP";
        case OpCode::INDEX_GET: return "INDEX_GET";
        case OpCode::INDEX_SET: return "INDEX_SET";
        case OpCode::MEMBER_GET: return "MEMBER_GET";
        case OpCode::ITER_NEXT: return "ITER_NEXT";
        case OpCode::MODEL_DECL: return "MODEL_DECL";
        case OpCode::MAKE_CLOSURE: return "MAKE_CLOSURE";
        case OpCode::PUSH_SCOPE: return "PUSH_SCOPE";
        case OpCode::POP_SCOPE: return "POP_SCOPE";
        case OpCode::MEMBER_SET: return "MEMBER_SET";
        case OpCode::MAKE_STRUCT: return "MAKE_STRUCT";
        case OpCode::MAKE_ENUM: return "MAKE_ENUM";
        case OpCode::MAKE_MODULE: return "MAKE_MODULE";
        case OpCode::INFER: return "INFER";
        case OpCode::TRY_BEGIN: return "TRY_BEGIN";
        case OpCode::TRY_END: return "TRY_END";
        case OpCode::THROW: return "THROW";
        case OpCode::DATASET_DECL: return "DATASET_DECL";
        case OpCode::TRAIN: return "TRAIN";
        case OpCode::BUILD_MODEL: return "BUILD_MODEL";
        case OpCode::HALT: return "HALT";
    }
    return "UNKNOWN";
}

uint32_t BytecodeProgram::add_const_int(int64_t v) {
    for (uint32_t i = 0; i < constants.size(); ++i) {
        if (constants[i].kind == BcConstant::Kind::Int && constants[i].i_val == v) return i;
    }
    constants.push_back({BcConstant::Kind::Int, v, 0.0, ""});
    return static_cast<uint32_t>(constants.size() - 1);
}

uint32_t BytecodeProgram::add_const_float(double v) {
    for (uint32_t i = 0; i < constants.size(); ++i) {
        if (constants[i].kind == BcConstant::Kind::Float && constants[i].f_val == v) return i;
    }
    constants.push_back({BcConstant::Kind::Float, 0, v, ""});
    return static_cast<uint32_t>(constants.size() - 1);
}

uint32_t BytecodeProgram::add_const_str(const std::string& s) {
    for (uint32_t i = 0; i < constants.size(); ++i) {
        if (constants[i].kind == BcConstant::Kind::String && constants[i].s_val == s) return i;
    }
    constants.push_back({BcConstant::Kind::String, 0, 0.0, s});
    return static_cast<uint32_t>(constants.size() - 1);
}

uint32_t BytecodeProgram::add_name(const std::string& n) {
    for (uint32_t i = 0; i < names.size(); ++i) {
        if (names[i] == n) return i;
    }
    names.push_back(n);
    return static_cast<uint32_t>(names.size() - 1);
}

bool validate_bytecode(const BytecodeProgram& prog, std::string& out_error) {
    if (prog.code.empty()) {
        out_error = "Bytecode program has no instructions";
        return false;
    }
    for (size_t ip = 0; ip < prog.code.size(); ++ip) {
        const auto& ins = prog.code[ip];
        switch (ins.op) {
            case OpCode::LOAD_CONST:
                if (ins.a >= prog.constants.size()) {
                    out_error = "Invalid constant index at ip=" + std::to_string(ip);
                    return false;
                }
                break;
            case OpCode::LOAD_VAR:
            case OpCode::DEFINE_VAR:
            case OpCode::STORE_VAR:
            case OpCode::MEMBER_GET:
            case OpCode::MEMBER_SET:
            case OpCode::MAKE_STRUCT:
            case OpCode::MAKE_ENUM:
            case OpCode::MAKE_MODULE:
            case OpCode::DATASET_DECL:
            case OpCode::BUILD_MODEL:
                if (ins.a >= prog.names.size()) {
                    out_error = "Invalid name index at ip=" + std::to_string(ip);
                    return false;
                }
                break;
            case OpCode::MODEL_DECL:
                if (ins.a >= prog.names.size()) {
                    out_error = "Invalid model name index at ip=" + std::to_string(ip);
                    return false;
                }
                if (ins.b >= prog.models.size()) {
                    out_error = "Invalid model index at ip=" + std::to_string(ip);
                    return false;
                }
                break;
            case OpCode::MAKE_CLOSURE:
                if (ins.a >= prog.functions.size()) {
                    out_error = "Invalid function index in MAKE_CLOSURE at ip=" + std::to_string(ip);
                    return false;
                }
                break;
            case OpCode::JUMP:
            case OpCode::JUMP_IF_FALSE:
            case OpCode::TRY_BEGIN:
                if (ins.a >= prog.code.size()) {
                    out_error = "Out-of-bounds jump target at ip=" + std::to_string(ip);
                    return false;
                }
                break;
            default:
                if (static_cast<uint8_t>(ins.op) > static_cast<uint8_t>(OpCode::BUILD_MODEL)) {
                    out_error = "Unknown opcode at ip=" + std::to_string(ip);
                    return false;
                }
                break;
        }
    }
    for (const auto& fn : prog.functions) {
        if (fn.entry_ip >= prog.code.size() || fn.end_ip > prog.code.size() || fn.entry_ip > fn.end_ip) {
            out_error = "Invalid function range for '" + fn.name + "'";
            return false;
        }
    }
    return true;
}

namespace {
uint64_t fnv1a_64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

void write_u8(std::vector<uint8_t>& buf, uint8_t v) { buf.push_back(v); }
void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}
void write_u64(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}
void write_str(std::vector<uint8_t>& buf, const std::string& s) {
    write_u32(buf, static_cast<uint32_t>(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
}

uint8_t read_u8(const std::vector<uint8_t>& buf, size_t& pos) {
    if (pos + 1 > buf.size()) throw std::runtime_error("Truncated .rexc file");
    return buf[pos++];
}
uint32_t read_u32(const std::vector<uint8_t>& buf, size_t& pos) {
    if (pos + 4 > buf.size()) throw std::runtime_error("Truncated .rexc file");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(buf[pos++]) << (i * 8);
    return v;
}
uint64_t read_u64(const std::vector<uint8_t>& buf, size_t& pos) {
    if (pos + 8 > buf.size()) throw std::runtime_error("Truncated .rexc file");
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(buf[pos++]) << (i * 8);
    return v;
}
std::string read_str(const std::vector<uint8_t>& buf, size_t& pos) {
    uint32_t len = read_u32(buf, pos);
    if (len > buf.size() - pos) throw std::runtime_error("Truncated string in .rexc file");
    std::string s(reinterpret_cast<const char*>(buf.data() + pos), len);
    pos += len;
    return s;
}
} // namespace

std::vector<uint8_t> serialize_rexc(const BytecodeProgram& prog) {
    std::string err;
    if (!validate_bytecode(prog, err)) throw std::runtime_error("Cannot save invalid bytecode: " + err);

    std::vector<uint8_t> buf;
    buf.reserve(64);
    buf.push_back('R');
    buf.push_back('E');
    buf.push_back('X');
    buf.push_back('C');
    write_u32(buf, prog.version);

    write_u32(buf, static_cast<uint32_t>(prog.constants.size()));
    for (const auto& c : prog.constants) {
        write_u8(buf, static_cast<uint8_t>(c.kind));
        if (c.kind == BcConstant::Kind::Int) {
            uint64_t bits = 0;
            std::memcpy(&bits, &c.i_val, 8);
            write_u64(buf, bits);
        } else if (c.kind == BcConstant::Kind::Float) {
            uint64_t bits = 0;
            std::memcpy(&bits, &c.f_val, 8);
            write_u64(buf, bits);
        } else {
            write_str(buf, c.s_val);
        }
    }

    write_u32(buf, static_cast<uint32_t>(prog.names.size()));
    for (const auto& n : prog.names) write_str(buf, n);

    write_u32(buf, static_cast<uint32_t>(prog.functions.size()));
    for (const auto& f : prog.functions) {
        write_str(buf, f.name);
        write_u32(buf, static_cast<uint32_t>(f.params.size()));
        for (const auto& p : f.params) write_str(buf, p);
        write_u32(buf, f.entry_ip);
        write_u32(buf, f.end_ip);
    }

    write_u32(buf, static_cast<uint32_t>(prog.models.size()));
    for (const auto& m : prog.models) {
        write_str(buf, m.name);
        write_u32(buf, static_cast<uint32_t>(m.layers.size()));
        for (const auto& l : m.layers) {
            write_str(buf, l.name);
            write_u32(buf, static_cast<uint32_t>(l.int_args.size()));
            for (int64_t v : l.int_args) write_u64(buf, static_cast<uint64_t>(v));
            write_u32(buf, static_cast<uint32_t>(l.float_args.size()));
            for (double v : l.float_args) {
                uint64_t bits = 0;
                std::memcpy(&bits, &v, 8);
                write_u64(buf, bits);
            }
        }
    }

    write_u32(buf, static_cast<uint32_t>(prog.code.size()));
    for (const auto& ins : prog.code) {
        write_u8(buf, static_cast<uint8_t>(ins.op));
        write_u32(buf, ins.a);
        write_u32(buf, ins.b);
        write_u32(buf, static_cast<uint32_t>(ins.line));
    }

    uint64_t csum = fnv1a_64(buf.data(), buf.size());
    write_u64(buf, csum);
    return buf;
}

void save_rexc(const BytecodeProgram& prog, const std::string& path) {
    auto buf = serialize_rexc(prog);
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open '" + path + "' for writing .rexc");
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    out.flush();
    if (!out) throw std::runtime_error("Failed writing .rexc file '" + path + "'");
}

BytecodeProgram load_rexc_from_memory(const uint8_t* data, size_t len) {
    if (!data || len < 16) throw std::runtime_error("Invalid .rexc file (too small)");
    if (data[0] != 'R' || data[1] != 'E' || data[2] != 'X' || data[3] != 'C') {
        throw std::runtime_error("Invalid .rexc magic header");
    }
    const size_t payload_len = len - 8;
    uint64_t expected_csum = 0;
    for (size_t i = 0; i < 8; ++i) {
        expected_csum |= static_cast<uint64_t>(data[payload_len + i]) << (i * 8);
    }
    uint64_t actual_csum = fnv1a_64(data, payload_len);
    if (expected_csum != actual_csum) {
        throw std::runtime_error(".rexc checksum mismatch (corrupted bytecode cache)");
    }

    std::vector<uint8_t> buf(data, data + payload_len);
    size_t pos = 4;
    BytecodeProgram prog;
    prog.version = read_u32(buf, pos);
    if (prog.version == 0 || prog.version > 3) {
        throw std::runtime_error("Unsupported .rexc bytecode version " + std::to_string(prog.version));
    }

    uint32_t n_consts = read_u32(buf, pos);
    for (uint32_t i = 0; i < n_consts; ++i) {
        BcConstant c;
        c.kind = static_cast<BcConstant::Kind>(read_u8(buf, pos));
        if (c.kind == BcConstant::Kind::Int) {
            uint64_t bits = read_u64(buf, pos);
            std::memcpy(&c.i_val, &bits, 8);
        } else if (c.kind == BcConstant::Kind::Float) {
            uint64_t bits = read_u64(buf, pos);
            std::memcpy(&c.f_val, &bits, 8);
        } else if (c.kind == BcConstant::Kind::String) {
            c.s_val = read_str(buf, pos);
        } else {
            throw std::runtime_error("Unknown constant kind in .rexc");
        }
        prog.constants.push_back(std::move(c));
    }

    uint32_t n_names = read_u32(buf, pos);
    for (uint32_t i = 0; i < n_names; ++i) prog.names.push_back(read_str(buf, pos));

    uint32_t n_fns = read_u32(buf, pos);
    for (uint32_t i = 0; i < n_fns; ++i) {
        BcFunction f;
        f.name = read_str(buf, pos);
        uint32_t np = read_u32(buf, pos);
        for (uint32_t j = 0; j < np; ++j) f.params.push_back(read_str(buf, pos));
        f.entry_ip = read_u32(buf, pos);
        f.end_ip = read_u32(buf, pos);
        prog.functions.push_back(std::move(f));
    }

    if (pos < buf.size()) {
        uint32_t n_models = read_u32(buf, pos);
        for (uint32_t i = 0; i < n_models; ++i) {
            BcModel m;
            m.name = read_str(buf, pos);
            uint32_t n_layers = read_u32(buf, pos);
            for (uint32_t j = 0; j < n_layers; ++j) {
                BcModelLayer l;
                l.name = read_str(buf, pos);
                uint32_t n_int = read_u32(buf, pos);
                for (uint32_t k = 0; k < n_int; ++k) {
                    l.int_args.push_back(static_cast<int64_t>(read_u64(buf, pos)));
                }
                uint32_t n_float = read_u32(buf, pos);
                for (uint32_t k = 0; k < n_float; ++k) {
                    uint64_t bits = read_u64(buf, pos);
                    double v = 0.0;
                    std::memcpy(&v, &bits, 8);
                    l.float_args.push_back(v);
                }
                m.layers.push_back(std::move(l));
            }
            prog.models.push_back(std::move(m));
        }
    }

    uint32_t n_code = read_u32(buf, pos);
    for (uint32_t i = 0; i < n_code; ++i) {
        BcInstruction ins;
        ins.op = static_cast<OpCode>(read_u8(buf, pos));
        ins.a = read_u32(buf, pos);
        ins.b = read_u32(buf, pos);
        ins.line = static_cast<int32_t>(read_u32(buf, pos));
        prog.code.push_back(ins);
    }

    std::string err;
    if (!validate_bytecode(prog, err)) {
        throw std::runtime_error("Invalid .rexc bytecode: " + err);
    }
    return prog;
}

BytecodeProgram load_rexc(const std::string& path) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        throw std::runtime_error("Cannot open .rexc file '" + path + "'");
    }
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        throw std::runtime_error("'" + path + "' is not a regular file");
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open .rexc file '" + path + "'");
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return load_rexc_from_memory(buf.data(), buf.size());
}

std::string disassemble_bytecode(const BytecodeProgram& prog) {
    std::ostringstream oss;
    oss << "=== REX Bytecode (v" << prog.version << ", folded_constants=" << prog.folded_constants
        << ", eliminated_dead_ops=" << prog.eliminated_dead_ops << ") ===\n";
    for (size_t i = 0; i < prog.code.size(); ++i) {
        const auto& ins = prog.code[i];
        oss << i << ": " << opcode_name(ins.op) << " " << ins.a << " " << ins.b << " (line " << ins.line << ")\n";
    }
    return oss.str();
}

} // namespace rex

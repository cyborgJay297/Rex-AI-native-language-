#pragma once

#include <cstdint>
#include <string>
#include <variant>
#include <vector>

namespace rex {

enum class OpCode : uint8_t {
    NOP = 0,
    LOAD_CONST,     // u32 const_idx
    LOAD_NULL,
    LOAD_TRUE,
    LOAD_FALSE,
    LOAD_VAR,       // u32 name_idx
    DEFINE_VAR,     // u32 name_idx, u8 is_const
    STORE_VAR,      // u32 name_idx
    POP,
    DUP,
    ADD,
    SUB,
    MUL,
    DIV,
    MOD,
    NEG,
    NOT,
    EQ,
    NEQ,
    LT,
    LE,
    GT,
    GE,
    JUMP,           // i32 target_ip
    JUMP_IF_FALSE,  // i32 target_ip (pops condition)
    CALL,           // u32 argc (callee below args on stack)
    RETURN,         // pops return value
    PRINT,          // u32 argc
    MAKE_ARRAY,     // u32 count
    MAKE_MAP,       // u32 pair_count
    INDEX_GET,      // pops index, target -> pushes elem
    INDEX_SET,      // pops val, index, target -> pushes val
    MEMBER_GET,     // u32 name_idx
    // REX-v4.1.0 P2: `for x in arr` support. Stack holds [iterable, index].
    // Pushes the element and the incremented index, or pushes NULL alone once
    // the iterable is exhausted (the caller jumps on that NULL).
    ITER_NEXT,
    // REX-v4.1.0 P2: `model Name { layers { ... } }`. v4.0.0's compiler threw on
    // this, so `rex vm` could not run 2 of 12 shipped examples. Operand a = name
    // index; the layer specs are encoded in prog.models and resolved at run time.
    MODEL_DECL,     // u32 name_idx, u32 model_idx
    MAKE_CLOSURE,   // u32 fn_idx (captures current lexical Environment)
    PUSH_SCOPE,     // push child lexical Environment
    POP_SCOPE,      // pop child lexical Environment
    HALT,
    // REX-v4.1.2 (bytecode v3): appended after HALT so existing v1/v2 opcode IDs stay unchanged.
    MEMBER_SET,     // u32 name_idx (pops val, target -> pushes val)
    MAKE_STRUCT,    // u32 type_name_idx, u32 field_count (pops key/val pairs)
    MAKE_ENUM,      // u32 enum_name_idx, u32 variant_count (pops variant names)
    MAKE_MODULE,    // u32 mod_name_idx, u32 export_count (pops name/val pairs)
    INFER,          // pops input tensor, model -> pushes output tensor
    TRY_BEGIN,      // u32 catch_ip
    TRY_END,        // pop top exception handler
    THROW,          // pops value, throws value.to_string()
    DATASET_DECL,   // u32 dataset_name_idx, u32 prop_count (pops key/val pairs)
    TRAIN,          // u32 config_count (pops cfg pairs, ds_name, model_name, ds, model)
    BUILD_MODEL     // u32 model_name_idx, u32 layer_count (pops layer_name/args_array pairs)
};

const char* opcode_name(OpCode op);

struct BcConstant {
    enum class Kind : uint8_t { Int = 1, Float = 2, String = 3 };
    Kind kind = Kind::Int;
    int64_t i_val = 0;
    double f_val = 0.0;
    std::string s_val;
};

struct BcInstruction {
    OpCode op = OpCode::NOP;
    uint32_t a = 0;
    uint32_t b = 0;
    int32_t line = 0;
};

struct BcFunction {
    std::string name;
    std::vector<std::string> params;
    uint32_t entry_ip = 0;
    uint32_t end_ip = 0;
};

struct BcModelLayer {
    std::string name;
    std::vector<int64_t> int_args;
    std::vector<double> float_args;
};

struct BcModel {
    std::string name;
    std::vector<BcModelLayer> layers;
};

struct BytecodeProgram {
    uint32_t version = 1;
    std::vector<BcConstant> constants;
    std::vector<std::string> names;
    std::vector<BcFunction> functions;
    std::vector<BcModel> models;
    std::vector<BcInstruction> code;

    // Optimization stats
    size_t folded_constants = 0;
    size_t eliminated_dead_ops = 0;

    uint32_t add_const_int(int64_t v);
    uint32_t add_const_float(double v);
    uint32_t add_const_str(const std::string& s);
    uint32_t add_name(const std::string& n);
};

// Validates bytecode integrity (opcodes, constant bounds, name bounds, jump targets)
bool validate_bytecode(const BytecodeProgram& prog, std::string& out_error);

// Compilation cache (.rexc) binary serialization with FNV-1a checksum
std::vector<uint8_t> serialize_rexc(const BytecodeProgram& prog);
void save_rexc(const BytecodeProgram& prog, const std::string& path);
BytecodeProgram load_rexc_from_memory(const uint8_t* data, size_t len);
BytecodeProgram load_rexc(const std::string& path);
std::string disassemble_bytecode(const BytecodeProgram& prog);

} // namespace rex

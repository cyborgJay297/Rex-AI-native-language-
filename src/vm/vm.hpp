#pragma once

#include "runtime/interpreter.hpp"
#include "vm/bytecode.hpp"

#include <iostream>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace rex {

class BytecodeVM {
public:
    static constexpr uint32_t kDefaultMaxCallDepth = Interpreter::kDefaultMaxCallDepth;
    static constexpr uint32_t kMaxCallDepth = Interpreter::kMaxCallDepth;

    explicit BytecodeVM(std::ostream& out = std::cout);

    Value execute(const BytecodeProgram& prog);
    Value execute_debug(const BytecodeProgram& prog, std::istream& in, std::ostream& dbg_out);

    void set_max_call_depth(uint32_t depth) {
        if (depth == 0 || depth > kMaxCallDepth) {
            throw std::invalid_argument("max call depth must be between 1 and " +
                                        std::to_string(kMaxCallDepth));
        }
        max_call_depth_ = depth;
    }
    uint32_t max_call_depth() const { return max_call_depth_; }

    // Instruction-count ("fuel") limit; 0 disables the limit.
    // Exhaustion raises an uncatchable RuntimeError so loops cannot swallow it.
    void set_max_instructions(size_t limit) { max_instructions_ = limit; }
    size_t max_instructions() const { return max_instructions_; }

    size_t instructions_executed() const { return ins_count_; }

private:
    Value execute_impl(const BytecodeProgram& prog, std::istream& in, std::ostream& dbg_out, bool interactive);

    std::ostream& out_;
    size_t ins_count_ = 0;
    size_t max_instructions_ = 0;
    uint32_t max_call_depth_ = kDefaultMaxCallDepth;

    struct CallFrame {
        std::string fn_name;
        uint32_t return_ip = 0;
        std::shared_ptr<Environment> env;
        std::shared_ptr<Environment> base_env;
    };
};

} // namespace rex

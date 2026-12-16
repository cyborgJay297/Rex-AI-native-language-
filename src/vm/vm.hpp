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
    explicit BytecodeVM(std::ostream& out = std::cout);

    Value execute(const BytecodeProgram& prog);
    Value execute_debug(const BytecodeProgram& prog, std::istream& in, std::ostream& dbg_out);

    size_t instructions_executed() const { return ins_count_; }

private:
    std::ostream& out_;
    size_t ins_count_ = 0;

    struct CallFrame {
        std::string fn_name;
        uint32_t return_ip = 0;
        std::shared_ptr<Environment> env;
    };
};

} // namespace rex

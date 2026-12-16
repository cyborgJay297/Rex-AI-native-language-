#pragma once

#include "frontend/module.hpp"
#include "vm/bytecode.hpp"

namespace rex {

class BytecodeCompiler {
public:
    BytecodeProgram compile_graph(const ModuleGraph& graph);
    BytecodeProgram compile_program(const Program& prog);
};

} // namespace rex

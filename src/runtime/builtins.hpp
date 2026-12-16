#pragma once

#include "runtime/interpreter.hpp"
#include <memory>

namespace rex {

void register_all_builtins(std::shared_ptr<Environment> globals);

} // namespace rex

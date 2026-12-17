#pragma once

#include "runtime/value.hpp"

#include <cstddef>
#include <memory>

namespace rex {

class Environment;

// Returns true if v holds a strong reference that can participate in an
// ownership cycle (containers, module namespaces, or closures with a strong
// captured environment). Primitives and native builtins without closures return
// false so they never incur tracking overhead.
inline bool value_may_cycle(const Value& v) {
    if (v.is_function()) {
        return std::get<FunctionValue>(v.data).closure != nullptr;
    }
    return v.is_array() || v.is_map() || v.is_struct() || v.is_module();
}

// Register a container or environment that just gained a potential cycle edge.
void gc_track(const ArrayPtr& a);
void gc_track(const MapPtr& m);
void gc_track(const StructPtr& s);
void gc_track(const ModuleNamespacePtr& mod);
void gc_track(const std::shared_ptr<Environment>& env);

// Trigger gc_collect() when the tracked set reaches the adaptive threshold.
void gc_maybe_collect();

// Collect unreachable reference cycles among tracked Array, Map, Struct,
// ModuleNamespace, and Environment objects via Bacon-Rajan trial deletion on
// std::shared_ptr reference counts. Skips safely (returning 0) if another
// thread is concurrently executing REX code or holding a GcPauseGuard.
size_t gc_collect();

// Current number of weak entries in the cycle-collector table (for diagnostics).
size_t gc_tracked_count();

// RAII guard marking a thread as actively running REX code (nested-safe).
// Prevents another thread from racing on std::shared_ptr::use_count() while
// running gc_collect().
class GcExecGuard {
public:
    GcExecGuard();
    ~GcExecGuard();
    GcExecGuard(const GcExecGuard&) = delete;
    GcExecGuard& operator=(const GcExecGuard&) = delete;
};

// RAII guard suspending cycle collection while an external worker thread (such
// as future_spawn) may inspect or drop Value references concurrently.
class GcPauseGuard {
public:
    GcPauseGuard();
    ~GcPauseGuard();
    GcPauseGuard(const GcPauseGuard&) = delete;
    GcPauseGuard& operator=(const GcPauseGuard&) = delete;
};

} // namespace rex

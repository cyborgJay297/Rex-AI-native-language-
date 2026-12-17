#include "runtime/gc.hpp"

#include "runtime/interpreter.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

namespace rex {

namespace {

using WeakNode = std::variant<
    std::weak_ptr<std::vector<Value>>,
    std::weak_ptr<std::map<std::string, Value>>,
    std::weak_ptr<StructInstance>,
    std::weak_ptr<ModuleNamespace>,
    std::weak_ptr<Environment>>;

struct LiveNode {
    enum class Kind : uint8_t { Array, Map, Struct, Module, Env };
    Kind kind;
    const void* ptr = nullptr;
    ArrayPtr arr;
    MapPtr map;
    StructPtr st;
    ModuleNamespacePtr mod;
    std::shared_ptr<Environment> env;
    int64_t gc_refs = 0;
    bool reachable = false;
};

struct GcState {
    std::mutex mu;
    std::condition_variable cv;
    bool collecting = false;
    int active_threads = 0;
    int pause_depth = 0;
    size_t threshold = 4096;
    std::unordered_map<const void*, WeakNode> tracked;
};

GcState& gc_state() {
    static GcState state;
    return state;
}

thread_local int tl_exec_depth = 0;

void track_weak(const void* ptr, WeakNode node) {
    if (!ptr) return;
    GcState& st = gc_state();
    std::unique_lock<std::mutex> lk(st.mu);
    if (st.collecting) return;
    st.tracked[ptr] = std::move(node);
}

void add_live_array(const ArrayPtr& p, std::vector<LiveNode>& nodes,
                    std::unordered_map<const void*, size_t>& index_of) {
    if (!p) return;
    if (index_of.emplace(p.get(), nodes.size()).second) {
        LiveNode n;
        n.kind = LiveNode::Kind::Array;
        n.ptr = p.get();
        n.arr = p;
        nodes.push_back(std::move(n));
    }
}

void add_live_map(const MapPtr& p, std::vector<LiveNode>& nodes,
                  std::unordered_map<const void*, size_t>& index_of) {
    if (!p) return;
    if (index_of.emplace(p.get(), nodes.size()).second) {
        LiveNode n;
        n.kind = LiveNode::Kind::Map;
        n.ptr = p.get();
        n.map = p;
        nodes.push_back(std::move(n));
    }
}

void add_live_struct(const StructPtr& p, std::vector<LiveNode>& nodes,
                     std::unordered_map<const void*, size_t>& index_of) {
    if (!p) return;
    if (index_of.emplace(p.get(), nodes.size()).second) {
        LiveNode n;
        n.kind = LiveNode::Kind::Struct;
        n.ptr = p.get();
        n.st = p;
        nodes.push_back(std::move(n));
    }
}

void add_live_module(const ModuleNamespacePtr& p, std::vector<LiveNode>& nodes,
                     std::unordered_map<const void*, size_t>& index_of) {
    if (!p) return;
    if (index_of.emplace(p.get(), nodes.size()).second) {
        LiveNode n;
        n.kind = LiveNode::Kind::Module;
        n.ptr = p.get();
        n.mod = p;
        nodes.push_back(std::move(n));
    }
}

void add_live_env(const std::shared_ptr<Environment>& p, std::vector<LiveNode>& nodes,
                  std::unordered_map<const void*, size_t>& index_of) {
    if (!p) return;
    if (index_of.emplace(p.get(), nodes.size()).second) {
        LiveNode n;
        n.kind = LiveNode::Kind::Env;
        n.ptr = p.get();
        n.env = p;
        nodes.push_back(std::move(n));
    }
}

void discover_value(const Value& v, std::vector<LiveNode>& nodes,
                    std::unordered_map<const void*, size_t>& index_of) {
    if (v.is_array()) {
        add_live_array(std::get<ArrayPtr>(v.data), nodes, index_of);
    } else if (v.is_map()) {
        add_live_map(std::get<MapPtr>(v.data), nodes, index_of);
    } else if (v.is_struct()) {
        add_live_struct(std::get<StructPtr>(v.data), nodes, index_of);
    } else if (v.is_module()) {
        add_live_module(std::get<ModuleNamespacePtr>(v.data), nodes, index_of);
    } else if (v.is_function()) {
        const auto& fn = std::get<FunctionValue>(v.data);
        if (fn.closure) add_live_env(fn.closure, nodes, index_of);
    }
}

template <typename Fn>
void visit_strong_children(const LiveNode& node, Fn&& fn) {
    auto visit_val = [&](const Value& v) {
        if (v.is_array()) {
            if (const auto& p = std::get<ArrayPtr>(v.data)) fn(p.get());
        } else if (v.is_map()) {
            if (const auto& p = std::get<MapPtr>(v.data)) fn(p.get());
        } else if (v.is_struct()) {
            if (const auto& p = std::get<StructPtr>(v.data)) fn(p.get());
        } else if (v.is_module()) {
            if (const auto& p = std::get<ModuleNamespacePtr>(v.data)) fn(p.get());
        } else if (v.is_function()) {
            const auto& fv = std::get<FunctionValue>(v.data);
            if (fv.closure) fn(fv.closure.get());
        }
    };
    switch (node.kind) {
        case LiveNode::Kind::Array:
            for (const auto& el : *node.arr) visit_val(el);
            break;
        case LiveNode::Kind::Map:
            for (const auto& [k, el] : *node.map) { (void)k; visit_val(el); }
            break;
        case LiveNode::Kind::Struct:
            for (const auto& [k, el] : node.st->fields) { (void)k; visit_val(el); }
            break;
        case LiveNode::Kind::Module:
            for (const auto& [k, el] : node.mod->exports) { (void)k; visit_val(el); }
            break;
        case LiveNode::Kind::Env:
            if (auto p = node.env->parent()) fn(p.get());
            for (const auto& [k, b] : node.env->bindings()) { (void)k; visit_val(b.value); }
            break;
    }
}

} // namespace

void gc_track(const ArrayPtr& a) { if (a) track_weak(a.get(), std::weak_ptr<std::vector<Value>>(a)); }
void gc_track(const MapPtr& m) { if (m) track_weak(m.get(), std::weak_ptr<std::map<std::string, Value>>(m)); }
void gc_track(const StructPtr& s) { if (s) track_weak(s.get(), std::weak_ptr<StructInstance>(s)); }
void gc_track(const ModuleNamespacePtr& mod) { if (mod) track_weak(mod.get(), std::weak_ptr<ModuleNamespace>(mod)); }
void gc_track(const std::shared_ptr<Environment>& env) { if (env) track_weak(env.get(), std::weak_ptr<Environment>(env)); }

size_t gc_tracked_count() {
    GcState& st = gc_state();
    std::lock_guard<std::mutex> lk(st.mu);
    return st.tracked.size();
}

void gc_maybe_collect() {
    bool should_run = false;
    {
        GcState& st = gc_state();
        std::lock_guard<std::mutex> lk(st.mu);
        if (!st.collecting && st.pause_depth == 0 && st.tracked.size() >= st.threshold &&
            st.active_threads <= (tl_exec_depth > 0 ? 1 : 0)) {
            should_run = true;
        }
    }
    if (should_run) (void)gc_collect();
}

size_t gc_collect() {
    std::vector<LiveNode> nodes;
    size_t reclaimed = 0;

    {
        GcState& st = gc_state();
        std::unique_lock<std::mutex> lk(st.mu);
        const int allowed_threads = (tl_exec_depth > 0) ? 1 : 0;
        if (st.collecting || st.pause_depth > 0 || st.active_threads > allowed_threads) {
            return 0;
        }
        if (st.tracked.empty()) return 0;

        st.collecting = true;
        struct ResetCollecting {
            GcState& s;
            ~ResetCollecting() {
                s.collecting = false;
                s.cv.notify_all();
            }
        } reset_guard{st};

        std::unordered_map<const void*, size_t> index_of;
        index_of.reserve(st.tracked.size());
        nodes.reserve(st.tracked.size());

        // Step 1: Lock tracked weak references, pruning expired entries.
        for (auto it = st.tracked.begin(); it != st.tracked.end(); ) {
            bool alive = false;
            std::visit([&](const auto& wp) {
                if (auto sp = wp.lock()) {
                    alive = true;
                    using T = std::decay_t<decltype(sp)>;
                    if constexpr (std::is_same_v<T, ArrayPtr>) add_live_array(sp, nodes, index_of);
                    else if constexpr (std::is_same_v<T, MapPtr>) add_live_map(sp, nodes, index_of);
                    else if constexpr (std::is_same_v<T, StructPtr>) add_live_struct(sp, nodes, index_of);
                    else if constexpr (std::is_same_v<T, ModuleNamespacePtr>) add_live_module(sp, nodes, index_of);
                    else if constexpr (std::is_same_v<T, std::shared_ptr<Environment>>) add_live_env(sp, nodes, index_of);
                }
            }, it->second);
            if (!alive) it = st.tracked.erase(it);
            else ++it;
        }

        if (nodes.empty()) {
            st.threshold = 4096;
            return 0;
        }

        // Expand BFS so any unmutated container lying along a cycle is included
        // in the candidate set. (At least one node in every cycle was mutated.)
        for (size_t i = 0; i < nodes.size(); ++i) {
            const LiveNode::Kind kind = nodes[i].kind;
            if (kind == LiveNode::Kind::Array) {
                ArrayPtr p = nodes[i].arr;
                for (const auto& el : *p) discover_value(el, nodes, index_of);
            } else if (kind == LiveNode::Kind::Map) {
                MapPtr p = nodes[i].map;
                for (const auto& [k, el] : *p) { (void)k; discover_value(el, nodes, index_of); }
            } else if (kind == LiveNode::Kind::Struct) {
                StructPtr p = nodes[i].st;
                for (const auto& [k, el] : p->fields) { (void)k; discover_value(el, nodes, index_of); }
            } else if (kind == LiveNode::Kind::Module) {
                ModuleNamespacePtr p = nodes[i].mod;
                for (const auto& [k, el] : p->exports) { (void)k; discover_value(el, nodes, index_of); }
            } else {
                std::shared_ptr<Environment> p = nodes[i].env;
                if (auto par = p->parent()) add_live_env(par, nodes, index_of);
                for (const auto& [k, b] : p->bindings()) { (void)k; discover_value(b.value, nodes, index_of); }
            }
        }

        // Step 2: Snapshot refcounts excluding our single temporary strong ref
        // in `nodes`, then subtract every internal strong edge.
        for (auto& n : nodes) {
            long rc = 0;
            switch (n.kind) {
                case LiveNode::Kind::Array: rc = n.arr.use_count(); break;
                case LiveNode::Kind::Map: rc = n.map.use_count(); break;
                case LiveNode::Kind::Struct: rc = n.st.use_count(); break;
                case LiveNode::Kind::Module: rc = n.mod.use_count(); break;
                case LiveNode::Kind::Env: rc = n.env.use_count(); break;
            }
            n.gc_refs = static_cast<int64_t>(rc) - 1;
        }
        for (const auto& n : nodes) {
            visit_strong_children(n, [&](const void* child) {
                auto it = index_of.find(child);
                if (it != index_of.end()) --nodes[it->second].gc_refs;
            });
        }

        // Step 3: Nodes with gc_refs > 0 are externally rooted; mark everything
        // transitively reachable from them as live.
        std::vector<size_t> work;
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (nodes[i].gc_refs > 0) {
                nodes[i].reachable = true;
                work.push_back(i);
            }
        }
        while (!work.empty()) {
            size_t cur = work.back();
            work.pop_back();
            visit_strong_children(nodes[cur], [&](const void* child) {
                auto it = index_of.find(child);
                if (it != index_of.end() && !nodes[it->second].reachable) {
                    nodes[it->second].reachable = true;
                    work.push_back(it->second);
                }
            });
        }

        // Step 4: Break every unreachable cyclic node in place. Because `nodes`
        // keeps every candidate alive until after the lock is released, clearing
        // here cannot recurse deeply into destructors.
        for (auto& n : nodes) {
            if (n.reachable) continue;
            st.tracked.erase(n.ptr);
            switch (n.kind) {
                case LiveNode::Kind::Array: n.arr->clear(); break;
                case LiveNode::Kind::Map: n.map->clear(); break;
                case LiveNode::Kind::Struct: n.st->fields.clear(); break;
                case LiveNode::Kind::Module: n.mod->exports.clear(); break;
                case LiveNode::Kind::Env: n.env->clear_all(); break;
            }
            ++reclaimed;
        }

        st.threshold = std::max<size_t>(4096, st.tracked.size() * 2);
    }

    // Drop strong references in `nodes` after releasing `mu` and `collecting`.
    nodes.clear();
    return reclaimed;
}

GcExecGuard::GcExecGuard() {
    if (tl_exec_depth == 0) {
        GcState& st = gc_state();
        std::unique_lock<std::mutex> lk(st.mu);
        st.cv.wait(lk, [&]() { return !st.collecting; });
        ++st.active_threads;
    }
    ++tl_exec_depth;
}

GcExecGuard::~GcExecGuard() {
    --tl_exec_depth;
    if (tl_exec_depth == 0) {
        GcState& st = gc_state();
        std::lock_guard<std::mutex> lk(st.mu);
        --st.active_threads;
    }
}

GcPauseGuard::GcPauseGuard() {
    GcState& st = gc_state();
    std::unique_lock<std::mutex> lk(st.mu);
    st.cv.wait(lk, [&]() { return !st.collecting; });
    ++st.pause_depth;
}

GcPauseGuard::~GcPauseGuard() {
    GcState& st = gc_state();
    std::lock_guard<std::mutex> lk(st.mu);
    --st.pause_depth;
}

} // namespace rex

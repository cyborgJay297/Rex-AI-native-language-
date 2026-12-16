#include "platform/platform.hpp"

#include <mutex>
#include <stdexcept>
#include <string>

namespace rex::platform {

// ---------------------------------------------------------------------------
// Compile-time target identification
// ---------------------------------------------------------------------------
const char* build_platform_name() {
#if defined(_WIN32)
    return "windows";
#elif defined(__linux__)
    return "linux";
#elif defined(__APPLE__)
    return "macos";
#else
    return "unknown";
#endif
}

const char* os_kind_name(OsKind kind) {
    switch (kind) {
        case OsKind::Windows: return "Windows";
        case OsKind::Linux: return "Linux";
        case OsKind::MacOS: return "macOS";
        case OsKind::Unknown: break;
    }
    return "Unknown";
}

// ---------------------------------------------------------------------------
// Socket subsystem: one-shot initialisation guarded by a mutex.
//
// The reference count is deliberate: shutdown only happens when the last
// holder releases, so a test that calls net_shutdown() cannot break later
// networking calls that lazily re-initialise.
// ---------------------------------------------------------------------------
namespace {
std::mutex g_net_mu;
bool g_net_started = false;
} // namespace

bool net_init() {
    std::lock_guard<std::mutex> lk(g_net_mu);
    if (g_net_started) return true;
#if defined(_WIN32)
    // Platform-specific implementation lives in platform_win.cpp and is
    // reached through this weakly-declared hook.
    extern bool win_net_startup();
    if (!win_net_startup()) return false;
#endif
    g_net_started = true;
    return true;
}

void net_shutdown() {
    std::lock_guard<std::mutex> lk(g_net_mu);
    if (!g_net_started) return;
#if defined(_WIN32)
    extern void win_net_cleanup();
    win_net_cleanup();
#endif
    g_net_started = false;
}

bool net_initialized() {
    std::lock_guard<std::mutex> lk(g_net_mu);
    return g_net_started;
}

// ---------------------------------------------------------------------------
// UTF-8 console. Windows overrides this from platform_win.cpp; POSIX is a no-op.
// ---------------------------------------------------------------------------
#if !defined(_WIN32)
bool enable_utf8_console() {
    return false;
}
#endif

// ---------------------------------------------------------------------------
// Library name candidates. This is pure string logic so it lives here.
// ---------------------------------------------------------------------------
std::vector<std::string> lib_name_candidates(const std::string& base) {
    std::vector<std::string> out;
    if (base.empty()) return out;

#if defined(_WIN32)
    // Windows: keep whatever the caller wrote, then add ".dll" forms. DLLs
    // found on Windows machines are rarely prefixed, but MinGW/MSYS builds of
    // the same libraries sometimes are, so include both.
    out.push_back(base);
    if (base.find('.') == std::string::npos) {
        out.push_back(base + ".dll");
        out.push_back("lib" + base + ".dll");
        out.push_back("lib" + base + "-0.dll");
        out.push_back("lib" + base + ".so");
        out.push_back("lib" + base + ".dylib");
    }
#elif defined(__APPLE__)
    out.push_back(base);
    if (base.find('/') == std::string::npos) {
        out.push_back(base + ".dylib");
        out.push_back("lib" + base + ".dylib");
        out.push_back("lib" + base + ".so");
        out.push_back(base + ".so");
    }
#else
    out.push_back(base);
    if (base.find('/') == std::string::npos) {
        out.push_back(base + ".so");
        out.push_back("lib" + base + ".so");
        auto dot = base.find('.');
        if (dot == std::string::npos) {
            // Versioned sonames commonly present on Linux distros.
            for (const char* suffix : {".so.1", ".so.2", ".so.3", ".so.0"}) {
                out.push_back("lib" + base + suffix);
            }
        }
    }
#endif
    return out;
}

} // namespace rex::platform

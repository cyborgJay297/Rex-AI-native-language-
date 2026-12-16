#pragma once

// ============================================================================
// REX v4.1.0 - Platform Abstraction Layer
// ============================================================================
// Single entry point for every OS-specific facility the runtime needs:
//
//   * socket lifecycle (Winsock2 WSAStartup/WSACleanup vs POSIX no-op)
//   * non-blocking connect + timeouts + last-error text
//   * dynamic library loading (LoadLibraryA/GetProcAddress vs dlopen/dlsym)
//   * process spawning with an explicit argv (never a shell string)
//   * environment variables, file-system helpers, CPU/OS identification
//
// Every backend lives in its own translation unit and is selected by
// platform.cpp, so the rest of REX contains no `#ifdef _WIN32` code at all.
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace rex::platform {

// ---------------------------------------------------------------------------
// 1. Identity of the build/host
// ---------------------------------------------------------------------------
enum class OsKind { Windows, Linux, MacOS, Unknown };

struct OsInfo {
    OsKind kind = OsKind::Unknown;
    std::string name;      // "Windows", "Linux", "macOS", "Unknown"
    std::string version;   // human readable, best-effort
    std::string arch;      // "x86_64", "aarch64", ...
    bool valid = false;
};

OsInfo os_info();

const char* os_kind_name(OsKind kind);
const char* build_platform_name(); // compile-time target triple-ish string

// ---------------------------------------------------------------------------
// 2. Socket subsystem lifecycle
// ---------------------------------------------------------------------------
// On Windows this performs WSAStartup()/WSACleanup() exactly once and is safe
// to call concurrently. On POSIX it is a no-op that always succeeds.
// `net_init()` is called lazily by the socket helpers, so callers rarely need
// to touch it, but exposing it lets tests assert the lifecycle explicitly.
bool net_init();
void net_shutdown();
bool net_initialized();

// ---------------------------------------------------------------------------
// 3. Sockets
// ---------------------------------------------------------------------------
// A socket handle is an int in both worlds (SOCKET is UINT_PTR but always
// fits in int for real descriptors); invalid_socket() is the sentinel.
int invalid_socket();
bool socket_valid(int fd);

// Resolve + connect with a bounded total timeout. Throws std::runtime_error
// with a platform-specific message on failure. Returns a connected socket.
int tcp_connect(const std::string& host, const std::string& port, int timeout_ms);

// Set both send and receive timeouts (milliseconds).
void set_socket_timeouts(int fd, int timeout_ms);

// Close a socket without touching the WSA subsystem.
void close_socket(int fd);

// Read/write that return the byte count, 0 on orderly shutdown, -1 on error.
// `ssize_t` does not exist on MSVC, so these normalise it to int64_t.
int64_t socket_send(int fd, const void* data, size_t len);
int64_t socket_recv(int fd, void* buf, size_t len);

// Best-effort textual description of the last socket error.
std::string last_socket_error();

// ---------------------------------------------------------------------------
// 3b. Loopback listening socket (used by the test suite and local examples)
// ---------------------------------------------------------------------------
// Binds to 127.0.0.1 on an OS-assigned port. Returns the socket, or -1 on
// failure. `out_port` receives the actual port. `backlog` defaults to 8.
int tcp_listen_loopback(int* out_port, int backlog = 8);

// Accepts one connection, blocking until either a peer arrives or `timeout_ms`
// elapses (returning -1 on timeout). The accepted socket inherits no timeouts;
// set them explicitly with set_socket_timeouts().
int tcp_accept(int listen_fd, int timeout_ms);

// Reads until `len` bytes arrive or the peer closes. Returns the number of
// bytes read (may be less than `len` on EOF/timeout).
int64_t socket_recv_exact(int fd, void* buf, size_t len);

// ---------------------------------------------------------------------------
// 4. Dynamic libraries
// ---------------------------------------------------------------------------
using LibHandle = void*;

// Opens a shared library. `path` may be a bare name ("libssl.so.3",
// "vcruntime140.dll") or a full path. Returns nullptr on failure and fills
// `out_error` (when non-null) with the platform's message.
LibHandle lib_open(const std::string& path, std::string* out_error = nullptr);
void* lib_symbol(LibHandle handle, const std::string& symbol, std::string* out_error = nullptr);
void lib_close(LibHandle handle);
std::string last_lib_error();

// Candidate file names for a logical library name (e.g. "cudart") on the
// current platform, so probes are not hard-coded to ".so".
std::vector<std::string> lib_name_candidates(const std::string& base);

// True when the named library can be opened. Never throws.
bool probe_library(const std::string& base_name);

// ---------------------------------------------------------------------------
// 5. Process spawning (argv-based, never through a shell)
// ---------------------------------------------------------------------------
struct ProcessResult {
    bool started = false;   // the process was created
    bool exited = false;    // we observed an exit status
    int exit_code = -1;     // valid only when exited && !signalled
    bool signalled = false; // terminated by a signal / fatal status
    std::string error;      // populated when !started or on wait failures
    std::string command;    // human-readable argv for diagnostics
};

struct ProcessOptions {
    // When true the child's stdout/stderr are discarded. Useful for toolchain
    // probes whose chatter would otherwise pollute REX's own output.
    bool quiet = false;
};

// Spawns `argv[0]` with the remaining arguments. No shell interpretation
// happens, so spaces/quotes/`&` in arguments are passed verbatim.
// `cwd` empty means "inherit". Waits for completion.
ProcessResult run_process(const std::vector<std::string>& argv, const std::string& cwd = "",
                          const ProcessOptions& opts = {});

// Test helper: the exact command line a spawn would execute, for assertions.
std::string describe_argv(const std::vector<std::string>& argv);

// Windows-only convenience: file names a toolchain may use ("g++.exe").
std::vector<std::string> executable_candidates(const std::string& base);

// ---------------------------------------------------------------------------
// 6. Environment & file system
// ---------------------------------------------------------------------------
std::optional<std::string> get_env(const std::string& name);
bool set_env(const std::string& name, const std::string& value);
std::map<std::string, std::string> environment_snapshot();

std::filesystem::path home_directory();
std::filesystem::path executable_path();
std::filesystem::path temp_directory();

// Atomic write: write to a sibling temp file then rename over the target.
// Throws std::runtime_error on failure. Preserves nothing by itself; the
// caller supplies the exact byte content.
void write_file_atomic(const std::filesystem::path& target, const std::string& bytes);

// stdin/stdout encoding: on Windows REX switches the console to UTF-8 so that
// `print` output round-trips; on POSIX this is a no-op returning false.
bool enable_utf8_console();

} // namespace rex::platform

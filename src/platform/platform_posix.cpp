// ============================================================================
// REX platform layer - POSIX backend (Linux, macOS, and MSYS2/MinGW fallback)
// ============================================================================
// This file preserves the exact behaviour the v4.0.0 code had on POSIX while
// presenting it through the rex::platform interface.
// ============================================================================

#include "platform/platform.hpp"

#if !defined(_WIN32)

#include <dlfcn.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <thread>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#include <sys/wait.h>
#else
#include <sys/wait.h>
#endif

#if defined(__linux__)
#include <sys/utsname.h>
#endif

extern "C" char** environ;

namespace rex::platform {

// ---------------------------------------------------------------------------
// OS identification
// ---------------------------------------------------------------------------
OsInfo os_info() {
    OsInfo info;
#if defined(__APPLE__)
    info.kind = OsKind::MacOS;
    info.name = "macOS";
#elif defined(__linux__)
    info.kind = OsKind::Linux;
    info.name = "Linux";
#else
    info.kind = OsKind::Unknown;
    info.name = "Unknown";
#endif

#if defined(__x86_64__) || defined(_M_X64)
    info.arch = "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    info.arch = "aarch64";
#elif defined(__i386__)
    info.arch = "x86";
#elif defined(__arm__) || defined(_M_ARM)
    info.arch = "arm";
#else
    info.arch = "unknown";
#endif

#if defined(__linux__)
    utsname un{};
    if (uname(&un) == 0) {
        info.version = std::string(un.sysname) + " " + un.release;
        info.valid = true;
    }
#endif
#if !defined(__linux__)
    info.valid = true;
#endif
    return info;
}

// ---------------------------------------------------------------------------
// Sockets
// ---------------------------------------------------------------------------
int invalid_socket() { return -1; }
bool socket_valid(int fd) { return fd >= 0; }

void set_socket_timeouts(int fd, int timeout_ms) {
    struct timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

void close_socket(int fd) {
    if (fd >= 0) ::close(fd);
}

int64_t socket_send(int fd, const void* data, size_t len) {
    ssize_t n = ::send(fd, data, len, 0);
    return static_cast<int64_t>(n);
}

int64_t socket_recv(int fd, void* buf, size_t len) {
    ssize_t n = ::recv(fd, buf, len, 0);
    return static_cast<int64_t>(n);
}

std::string last_socket_error() {
    return std::string(std::strerror(errno));
}

int tcp_listen_loopback(int* out_port, int backlog) {
    net_init();
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0; // let the OS choose
    if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    socklen_t alen = sizeof(addr);
    if (getsockname(fd, reinterpret_cast<struct sockaddr*>(&addr), &alen) != 0) {
        ::close(fd);
        return -1;
    }
    if (out_port) *out_port = ntohs(addr.sin_port);
    if (::listen(fd, backlog) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

int tcp_accept(int listen_fd, int timeout_ms) {
    if (listen_fd < 0) return -1;
    if (timeout_ms > 0) {
        // poll() with a timeout so a hung test cannot block forever.
        struct pollfd pfd{};
        pfd.fd = listen_fd;
        pfd.events = POLLIN;
        int pr = 0;
        do {
            pr = ::poll(&pfd, 1, timeout_ms);
        } while (pr < 0 && errno == EINTR);
        if (pr <= 0) return -1;
    }
    int cli = ::accept(listen_fd, nullptr, nullptr);
    return cli;
}

int64_t socket_recv_exact(int fd, void* buf, size_t len) {
    size_t got = 0;
    auto* p = static_cast<uint8_t*>(buf);
    while (got < len) {
        ssize_t n = ::recv(fd, p + got, len - got, 0);
        if (n <= 0) break;
        got += static_cast<size_t>(n);
    }
    return static_cast<int64_t>(got);
}

int tcp_connect(const std::string& host, const std::string& port, int timeout_ms) {
    net_init();

    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    int gai = getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
    if (gai != 0) {
        throw std::runtime_error(std::string("DNS resolution failed for '") + host +
                                 "': " + gai_strerror(gai));
    }

    int sock = -1;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        sock = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (sock < 0) continue;
        set_socket_timeouts(sock, timeout_ms);
        if (::connect(sock, p->ai_addr, p->ai_addrlen) == 0) break;
        ::close(sock);
        sock = -1;
    }
    freeaddrinfo(res);
    if (sock < 0) throw std::runtime_error("Failed to connect to " + host + ":" + port);
    return sock;
}

// ---------------------------------------------------------------------------
// Dynamic libraries
// ---------------------------------------------------------------------------
LibHandle lib_open(const std::string& path, std::string* out_error) {
    dlerror(); // clear stale error
    void* h = dlopen(path.c_str(), RTLD_LAZY);
    if (!h && out_error) {
        const char* err = dlerror();
        *out_error = err ? err : "unknown dlopen failure";
    }
    return h;
}

void* lib_symbol(LibHandle handle, const std::string& symbol, std::string* out_error) {
    if (!handle) {
        if (out_error) *out_error = "null library handle";
        return nullptr;
    }
    dlerror();
    void* sym = dlsym(handle, symbol.c_str());
    const char* err = dlerror();
    if ((err || !sym) && out_error) *out_error = err ? err : "symbol not found";
    return sym;
}

void lib_close(LibHandle handle) {
    if (handle) dlclose(handle);
}

std::string last_lib_error() {
    const char* err = dlerror();
    return err ? err : "";
}

bool probe_library(const std::string& base_name) {
    for (const auto& cand : lib_name_candidates(base_name)) {
        LibHandle h = lib_open(cand, nullptr);
        if (h) {
            lib_close(h);
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Process spawning
//
// POSIX has no "spawn with argv" in the C standard library, so we use
// fork()+execvp(). Crucially execvp takes the argv vector directly: no shell
// is involved and no string concatenation can inject a command.
// ---------------------------------------------------------------------------
std::string describe_argv(const std::vector<std::string>& argv) {
    std::string out;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i) out.push_back(' ');
        bool needs_quote = argv[i].find(' ') != std::string::npos ||
                           argv[i].find('\t') != std::string::npos ||
                           argv[i].empty();
        if (needs_quote) out.push_back('\'');
        out += argv[i];
        if (needs_quote) out.push_back('\'');
    }
    return out;
}

std::vector<std::string> executable_candidates(const std::string& base) {
    return {base};
}

ProcessResult run_process(const std::vector<std::string>& argv, const std::string& cwd,
                          const ProcessOptions& opts) {
    ProcessResult res;
    res.command = describe_argv(argv);
    if (argv.empty()) {
        res.error = "run_process: empty argv";
        return res;
    }

    if (!cwd.empty()) {
        std::error_code ec;
        if (!std::filesystem::is_directory(cwd, ec)) {
            res.error = "run_process: working directory does not exist: " + cwd;
            return res;
        }
    }

    // Build the argv array expected by execvp. execvp does not modify the
    // strings, so const_cast is safe here.
    std::vector<char*> cargv;
    cargv.reserve(argv.size() + 1);
    std::vector<std::string> storage = argv;
    for (auto& s : storage) cargv.push_back(const_cast<char*>(s.c_str()));
    cargv.push_back(nullptr);

    // Validate the program exists before forking, so we can report a clean
    // error instead of relying on the child's exit status.
    if (argv[0].find('/') == std::string::npos) {
        const char* path_env = std::getenv("PATH");
        bool found = false;
        if (path_env) {
            std::string paths(path_env);
            size_t start = 0;
            while (start <= paths.size()) {
                size_t sep = paths.find(':', start);
                std::string dir = paths.substr(start, sep == std::string::npos ? std::string::npos : sep - start);
                if (!dir.empty()) {
                    if (std::filesystem::is_regular_file(std::filesystem::path(dir) / argv[0])) {
                        found = true;
                        break;
                    }
                }
                if (sep == std::string::npos) break;
                start = sep + 1;
            }
        }
        if (!found) {
            res.error = "run_process: executable not found on PATH: " + argv[0];
            return res;
        }
    } else if (!std::filesystem::is_regular_file(argv[0])) {
        res.error = "run_process: executable not found: " + argv[0];
        return res;
    }

    pid_t pid = fork();
    if (pid < 0) {
        res.error = std::string("run_process: fork failed: ") + std::strerror(errno);
        return res;
    }
    if (pid == 0) {
        if (opts.quiet) {
            int devnull = ::open("/dev/null", O_WRONLY);
            if (devnull >= 0) {
                dup2(devnull, STDOUT_FILENO);
                dup2(devnull, STDERR_FILENO);
                if (devnull > STDERR_FILENO) ::close(devnull);
            }
        }
        if (!cwd.empty() && chdir(cwd.c_str()) != 0) { _exit(127); }
        execvp(cargv[0], cargv.data());
        _exit(127); // exec failed
    }

    res.started = true;
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            res.error = std::string("run_process: waitpid failed: ") + std::strerror(errno);
            return res;
        }
    }
    res.exited = true;
    if (WIFSIGNALED(status)) {
        res.signalled = true;
        res.exit_code = 128 + WTERMSIG(status);
        res.error = "run_process: terminated by signal " + std::to_string(WTERMSIG(status));
    } else if (WIFEXITED(status)) {
        res.exit_code = WEXITSTATUS(status);
        if (res.exit_code == 127) res.error = "run_process: exec failed for " + argv[0];
    } else {
        res.error = "run_process: process did not exit normally";
    }
    return res;
}

// ---------------------------------------------------------------------------
// Environment & file system
// ---------------------------------------------------------------------------
std::optional<std::string> get_env(const std::string& name) {
    const char* v = std::getenv(name.c_str());
    if (!v) return std::nullopt;
    return std::string(v);
}

bool set_env(const std::string& name, const std::string& value) {
    return ::setenv(name.c_str(), value.c_str(), 1) == 0;
}

std::map<std::string, std::string> environment_snapshot() {
    std::map<std::string, std::string> out;
    for (char** e = ::environ; e && *e; ++e) {
        std::string kv(*e);
        auto eq = kv.find('=');
        if (eq == std::string::npos) continue;
        out[kv.substr(0, eq)] = kv.substr(eq + 1);
    }
    return out;
}

std::filesystem::path home_directory() {
    if (auto h = get_env("HOME"); h && !h->empty()) return std::filesystem::path(*h);
    return std::filesystem::temp_directory_path();
}

std::filesystem::path executable_path() {
    std::error_code ec;
#if defined(__linux__)
    auto executable = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec && !executable.empty()) return executable;
#elif defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string buf(size, '\0');
    if (_NSGetExecutablePath(buf.data(), &size) == 0) return std::filesystem::path(buf.c_str());
#endif
    auto current = std::filesystem::current_path(ec);
    return ec ? std::filesystem::path{} : current;
}

std::filesystem::path temp_directory() {
    std::error_code ec;
    auto p = std::filesystem::temp_directory_path(ec);
    if (!ec) return p;
    return std::filesystem::path("/tmp");
}

void write_file_atomic(const std::filesystem::path& target, const std::string& bytes) {
    // Unique sibling temp name so concurrent writers cannot collide.
    static std::atomic<uint64_t> counter{0};
    std::random_device rd;
    auto tmp = target;
    tmp += ".tmp" + std::to_string(rd()) + "." + std::to_string(counter.fetch_add(1));

    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("write_file_atomic: cannot create " + tmp.string());
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        out.flush();
        if (!out) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            throw std::runtime_error("write_file_atomic: write failed for " + tmp.string());
        }
    }

    std::error_code ec;
    std::filesystem::rename(tmp, target, ec);
    if (ec) {
        std::error_code ec2;
        std::filesystem::remove(tmp, ec2);
        throw std::runtime_error("write_file_atomic: rename failed: " + ec.message());
    }
}

} // namespace rex::platform

#endif // !defined(_WIN32)

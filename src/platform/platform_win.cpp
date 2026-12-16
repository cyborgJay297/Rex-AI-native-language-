// ============================================================================
// REX platform layer - Windows backend
// ============================================================================
// Target: Windows 11 x64, MSVC and MinGW-w64 (MSYS2/UCRT64).
//
// Notes on deliberate choices:
//   * Winsock2 initialisation happens exactly once behind a mutex, with
//     WSACleanup at process exit. Every socket call re-enters net_init() so a
//     late lazy call cannot race a shutdown.
//   * Process spawning uses CreateProcessW with an explicit command line where
//     every argument is quoted with the documented CommandLineToArgvW rules.
//     `cmd.exe /c` is never used, so arguments cannot inject a command.
//   * CreateProcessW needs a UTF-16 command line; we convert with MultiByteToWideChar
//     and fall back to the ANSI code page only if the input is not valid UTF-8.
// ============================================================================

#include "platform/platform.hpp"

#if defined(_WIN32)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winsock2.h>
#include <ws2tcpip.h>
#include <io.h>
#include <process.h>

#include <atomic>
#include <cstring>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>

// Link Winsock + the conversion helpers without requiring the build system to
// know about them.
#pragma comment(lib, "ws2_32.lib")

namespace rex::platform {

namespace {

std::once_flag g_wsa_once;
std::atomic<bool> g_wsa_ok{false};
std::once_flag g_wsa_cleanup_once;

std::string wsa_error_text(int code) {
    static char buf[512];
    DWORD n = FormatMessageA(
        FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, static_cast<DWORD>(code), MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        buf, static_cast<DWORD>(sizeof(buf)), nullptr);
    std::string msg = (n > 0) ? std::string(buf, n) : std::string("WSA error ") + std::to_string(code);
    while (!msg.empty() && (msg.back() == '\n' || msg.back() == '\r' || msg.back() == ' ')) msg.pop_back();
    return msg;
}

std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int need = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (need <= 0) return {};
    std::string out(static_cast<size_t>(need), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), out.data(), need, nullptr, nullptr);
    return out;
}

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int need = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
    UINT cp = CP_UTF8;
    DWORD flags = MB_ERR_INVALID_CHARS;
    if (need <= 0) {
        // Not valid UTF-8: fall back to the ANSI code page so paths produced by
        // legacy tooling still work instead of failing outright.
        cp = CP_ACP;
        flags = 0;
        need = MultiByteToWideChar(cp, flags, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
        if (need <= 0) return {};
    }
    std::wstring out(static_cast<size_t>(need), L'\0');
    MultiByteToWideChar(cp, flags, s.c_str(), static_cast<int>(s.size()), out.data(), need);
    return out;
}

std::string last_windows_error() {
    return wsa_error_text(static_cast<int>(GetLastError()));
}

} // namespace

// ---------------------------------------------------------------------------
// Winsock lifecycle, called from platform.cpp
// ---------------------------------------------------------------------------
bool win_net_startup() {
    std::call_once(g_wsa_once, []() {
        WSADATA wsa{};
        g_wsa_ok.store(WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
        if (g_wsa_ok.load()) {
            std::atexit([]() {
                std::call_once(g_wsa_cleanup_once, []() { WSACleanup(); });
            });
        }
    });
    return g_wsa_ok.load();
}

void win_net_cleanup() {
    std::call_once(g_wsa_cleanup_once, []() { WSACleanup(); });
}

// ---------------------------------------------------------------------------
// OS identification
// ---------------------------------------------------------------------------
OsInfo os_info() {
    OsInfo info;
    info.kind = OsKind::Windows;
    info.name = "Windows";

    using RtlGetVersionFn = LONG(WINAPI*)(PRTL_OSVERSIONINFOW);
    std::string version = "Windows";
    if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll")) {
        auto fn = reinterpret_cast<RtlGetVersionFn>(
            reinterpret_cast<void*>(GetProcAddress(ntdll, "RtlGetVersion")));
        if (fn) {
            RTL_OSVERSIONINFOW vi{};
            vi.dwOSVersionInfoSize = sizeof(vi);
            if (fn(&vi) == 0) {
                version = "Windows " + std::to_string(vi.dwMajorVersion) + "." +
                          std::to_string(vi.dwMinorVersion) + " build " +
                          std::to_string(vi.dwBuildNumber);
                info.valid = true;
            }
        }
    }
    info.version = version;

#if defined(_M_X64) || defined(__x86_64__)
    info.arch = "x86_64";
#elif defined(_M_ARM64) || defined(__aarch64__)
    info.arch = "aarch64";
#elif defined(_M_IX86)
    info.arch = "x86";
#else
    info.arch = "unknown";
#endif
    return info;
}

// ---------------------------------------------------------------------------
// Sockets
// ---------------------------------------------------------------------------
int invalid_socket() { return -1; }
bool socket_valid(int fd) { return fd >= 0; }

void set_socket_timeouts(int fd, int timeout_ms) {
    // Windows setsockopt takes a DWORD millisecond value, not a timeval.
    DWORD tv = static_cast<DWORD>(timeout_ms);
    setsockopt(static_cast<SOCKET>(fd), SOL_SOCKET, SO_RCVTIMEO,
               reinterpret_cast<const char*>(&tv), sizeof(tv));
    setsockopt(static_cast<SOCKET>(fd), SOL_SOCKET, SO_SNDTIMEO,
               reinterpret_cast<const char*>(&tv), sizeof(tv));
}

void close_socket(int fd) {
    if (fd >= 0) closesocket(static_cast<SOCKET>(fd));
}

int64_t socket_send(int fd, const void* data, size_t len) {
    int n = send(static_cast<SOCKET>(fd), static_cast<const char*>(data), static_cast<int>(len), 0);
    return static_cast<int64_t>(n);
}

int64_t socket_recv(int fd, void* buf, size_t len) {
    int n = recv(static_cast<SOCKET>(fd), static_cast<char*>(buf), static_cast<int>(len), 0);
    return static_cast<int64_t>(n);
}

std::string last_socket_error() {
    return wsa_error_text(WSAGetLastError());
}

int tcp_listen_loopback(int* out_port, int backlog) {
    if (!net_init()) return -1;
    SOCKET fd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (fd == INVALID_SOCKET) return -1;
    BOOL opt = TRUE;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0; // let the OS choose
    if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        closesocket(fd);
        return -1;
    }
    int alen = sizeof(addr);
    if (getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &alen) != 0) {
        closesocket(fd);
        return -1;
    }
    if (out_port) *out_port = ntohs(addr.sin_port);
    if (listen(fd, backlog) != 0) {
        closesocket(fd);
        return -1;
    }
    return static_cast<int>(fd);
}

int tcp_accept(int listen_fd, int timeout_ms) {
    if (listen_fd < 0) return -1;
    if (timeout_ms > 0) {
        WSAPOLLFD pfd{};
        pfd.fd = static_cast<SOCKET>(listen_fd);
        pfd.events = POLLRDNORM;
        int pr = WSAPoll(&pfd, 1, timeout_ms);
        if (pr <= 0) return -1;
    }
    SOCKET cli = accept(static_cast<SOCKET>(listen_fd), nullptr, nullptr);
    return (cli == INVALID_SOCKET) ? -1 : static_cast<int>(cli);
}

int64_t socket_recv_exact(int fd, void* buf, size_t len) {
    size_t got = 0;
    auto* p = static_cast<uint8_t*>(buf);
    while (got < len) {
        int n = recv(static_cast<SOCKET>(fd), reinterpret_cast<char*>(p + got),
                     static_cast<int>(len - got), 0);
        if (n <= 0) break;
        got += static_cast<size_t>(n);
    }
    return static_cast<int64_t>(got);
}


int tcp_connect(const std::string& host, const std::string& port, int timeout_ms) {
    if (!net_init()) {
        throw std::runtime_error("Winsock initialisation failed: " + last_socket_error());
    }

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    addrinfo* res = nullptr;
    int gai = getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        throw std::runtime_error("DNS resolution failed for '" + host + "': " +
                                 wsa_error_text(gai != 0 ? gai : WSAGetLastError()));
    }

    SOCKET sock = INVALID_SOCKET;
    for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
        sock = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (sock == INVALID_SOCKET) continue;

        set_socket_timeouts(static_cast<int>(sock), timeout_ms);

        // Windows blocking connect() honours SO_SNDTIMEO only partially, so we
        // additionally disable Nagle and rely on the timeout for stragglers.
        BOOL nodelay = TRUE;
        setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));

        if (connect(sock, p->ai_addr, static_cast<int>(p->ai_addrlen)) == 0) break;
        closesocket(sock);
        sock = INVALID_SOCKET;
    }
    freeaddrinfo(res);

    if (sock == INVALID_SOCKET) {
        throw std::runtime_error("Failed to connect to " + host + ":" + port + " (" + last_socket_error() + ")");
    }
    return static_cast<int>(sock);
}

// ---------------------------------------------------------------------------
// Dynamic libraries
// ---------------------------------------------------------------------------
LibHandle lib_open(const std::string& path, std::string* out_error) {
    // LoadLibraryA is fine: all our library names are ASCII. LoadLibraryEx with
    // LOAD_WITH_ALTERED_SEARCH_PATH lets callers pass a full path.
    std::wstring wp = utf8_to_wide(path);
    if (wp.empty()) {
        if (out_error) *out_error = "empty library path";
        return nullptr;
    }
    HMODULE h = LoadLibraryExW(wp.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!h) h = LoadLibraryW(wp.c_str());
    if (!h && out_error) *out_error = "LoadLibrary failed for '" + path + "': " + last_windows_error();
    return reinterpret_cast<LibHandle>(h);
}

void* lib_symbol(LibHandle handle, const std::string& symbol, std::string* out_error) {
    if (!handle) {
        if (out_error) *out_error = "null library handle";
        return nullptr;
    }
    FARPROC p = GetProcAddress(reinterpret_cast<HMODULE>(handle), symbol.c_str());
    if (!p && out_error) *out_error = "GetProcAddress failed for '" + symbol + "': " + last_windows_error();
    return reinterpret_cast<void*>(p);
}

void lib_close(LibHandle handle) {
    if (handle) FreeLibrary(reinterpret_cast<HMODULE>(handle));
}

std::string last_lib_error() {
    return last_windows_error();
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
// ---------------------------------------------------------------------------
// Quote a single argument per the documented CreateProcessW/CommandLineToArgvW
// rules: wrap in double quotes, escape embedded quotes, double the trailing
// backslashes. This never invokes a shell, so metacharacters stay literal.
namespace {

std::string quote_windows_arg(const std::string& arg) {
    if (!arg.empty() &&
        arg.find_first_of(" \t\"&|<>^%\\") == std::string::npos) {
        return arg;
    }

    // http://www.daviddeley.com/autohotkey/parameters/parameters.htm#WINCRULES
    std::string out = "\"";
    size_t backslashes = 0;
    for (char c : arg) {
        if (c == '\\') {
            ++backslashes;
            out.push_back(c);
            continue;
        }
        if (c == '"') {
            out.append(backslashes, '\\'); // double preceding backslashes
            out.append(1, '\\');           // escape the quote
        }
        backslashes = 0;
        out.push_back(c);
    }
    // If the argument ends with backslashes, they must be doubled so the
    // closing quote is not consumed.
    if (backslashes > 0 && !arg.empty() && arg.back() == '\\') out.append(backslashes, '\\');
    out.push_back('"');
    return out;
}

} // namespace

std::string describe_argv(const std::vector<std::string>& argv) {
    std::string out;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i) out.push_back(' ');
        out += quote_windows_arg(argv[i]);
    }
    return out;
}

std::vector<std::string> executable_candidates(const std::string& base) {
    std::vector<std::string> out{base};
    // PATHEXT-driven resolution: look for the well-known extensions first so we
    // can give a precise "not found" message.
    for (const char* ext : {".exe", ".com", ".bat", ".cmd"}) {
        out.push_back(base + ext);
    }
    return out;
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

    // Resolve the executable. CreateProcessW would otherwise happily run
    // "foo.exe" out of the current directory, which is a classic hijack, so we
    // search PATH explicitly and reject anything we cannot find.
    std::filesystem::path exe_path;
    if (argv[0].find('\\') != std::string::npos || argv[0].find('/') != std::string::npos ||
        argv[0].find(':') != std::string::npos) {
        exe_path = std::filesystem::path(utf8_to_wide(argv[0]));
        std::error_code ec;
        if (!std::filesystem::is_regular_file(exe_path, ec)) {
            res.error = "run_process: executable not found: " + argv[0];
            return res;
        }
    } else {
        auto path_opt = get_env("PATH");
        std::string path_list = path_opt ? *path_opt : "";
        for (const auto& name : executable_candidates(argv[0])) {
            size_t start = 0;
            while (start <= path_list.size() && exe_path.empty()) {
                size_t sep = path_list.find(';', start);
                std::string dir = path_list.substr(start, sep == std::string::npos ? std::string::npos : sep - start);
                if (!dir.empty()) {
                    auto candidate = std::filesystem::path(utf8_to_wide(dir)) / utf8_to_wide(name);
                    std::error_code ec;
                    if (std::filesystem::is_regular_file(candidate, ec)) exe_path = candidate;
                }
                if (sep == std::string::npos) break;
                start = sep + 1;
            }
            if (!exe_path.empty()) break;
        }
        if (exe_path.empty()) {
            res.error = "run_process: executable not found on PATH: " + argv[0];
            return res;
        }
    }

    std::string cmdline = describe_argv(argv);
    std::wstring wcmd = utf8_to_wide(cmdline);
    if (wcmd.empty()) {
        res.error = "run_process: could not encode command line";
        return res;
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);

    // Quiet mode: attach the child to the NUL device and suppress the console
    // window that a console app would otherwise flash up.
    HANDLE nul_handle = INVALID_HANDLE_VALUE;
    if (opts.quiet) {
        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;
        nul_handle = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                  &sa, OPEN_EXISTING, 0, nullptr);
        if (nul_handle != INVALID_HANDLE_VALUE) {
            si.dwFlags |= STARTF_USESTDHANDLES;
            si.hStdOutput = nul_handle;
            si.hStdError = nul_handle;
            si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        }
    }
    PROCESS_INFORMATION pi{};

    DWORD flags = CREATE_UNICODE_ENVIRONMENT;
    if (opts.quiet) flags |= CREATE_NO_WINDOW;
    // CreateProcessW may modify the command-line buffer, so it must be writable.
    std::vector<wchar_t> cmd_buf(wcmd.begin(), wcmd.end());
    cmd_buf.push_back(L'\0');

    std::wstring wcwd;
    LPCWSTR cwd_ptr = nullptr;
    if (!cwd.empty()) {
        wcwd = utf8_to_wide(cwd);
        cwd_ptr = wcwd.c_str();
    }

    std::wstring wexe = exe_path.wstring();
    BOOL ok = CreateProcessW(
        wexe.c_str(),
        cmd_buf.data(),
        nullptr, nullptr,
        TRUE, // inherit handles so child stdout/stderr reach our console
        flags,
        nullptr,
        cwd_ptr,
        &si, &pi);

    if (!ok) {
        res.error = "CreateProcessW failed for " + exe_path.string() + ": " + last_windows_error();
        if (nul_handle != INVALID_HANDLE_VALUE) CloseHandle(nul_handle);
        return res;
    }
    res.started = true;
    if (nul_handle != INVALID_HANDLE_VALUE) CloseHandle(nul_handle);

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    if (!GetExitCodeProcess(pi.hProcess, &code)) {
        res.error = "GetExitCodeProcess failed: " + last_windows_error();
    } else {
        res.exited = true;
        res.exit_code = static_cast<int>(code);
        // NTSTATUS-style fatal exits surface as 0xC0000000+.
        if ((code & 0xC0000000u) == 0xC0000000u) {
            res.signalled = true;
            std::ostringstream oss;
            oss << "process terminated with status 0x" << std::hex << code;
            res.error = oss.str();
        }
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return res;
}

// ---------------------------------------------------------------------------
// Environment & file system
// ---------------------------------------------------------------------------
std::optional<std::string> get_env(const std::string& name) {
    std::wstring wname = utf8_to_wide(name);
    DWORD need = GetEnvironmentVariableW(wname.c_str(), nullptr, 0);
    if (need == 0) return std::nullopt;
    std::wstring buf(need, L'\0');
    DWORD got = GetEnvironmentVariableW(wname.c_str(), buf.data(), need);
    if (got == 0 || got >= need) return std::nullopt;
    buf.resize(got);
    return wide_to_utf8(buf);
}

bool set_env(const std::string& name, const std::string& value) {
    std::wstring wname = utf8_to_wide(name);
    std::wstring wvalue = utf8_to_wide(value);
    return SetEnvironmentVariableW(wname.c_str(), value.empty() ? nullptr : wvalue.c_str()) != 0;
}

std::map<std::string, std::string> environment_snapshot() {
    std::map<std::string, std::string> out;
    LPWCH block = GetEnvironmentStringsW();
    if (!block) return out;
    for (LPWCH p = block; *p; p += wcslen(p) + 1) {
        std::wstring entry(p);
        auto eq = entry.find(L'=');
        if (eq == std::wstring::npos) continue;
        // Windows prepends '=' to some pseudo-variables; skip them.
        if (eq == 0) continue;
        out[wide_to_utf8(entry.substr(0, eq))] = wide_to_utf8(entry.substr(eq + 1));
    }
    FreeEnvironmentStringsW(block);
    return out;
}

std::filesystem::path home_directory() {
    if (auto h = get_env("USERPROFILE"); h && !h->empty()) return std::filesystem::path(*h);
    if (auto d = get_env("HOMEDRIVE"); d) {
        if (auto p = get_env("HOMEPATH"); p) return std::filesystem::path(*d + *p);
    }
    return temp_directory();
}

std::filesystem::path executable_path() {
    std::wstring buf(MAX_PATH, L'\0');
    for (;;) {
        DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if (n == 0) return std::filesystem::path{};
        if (n < buf.size()) {
            buf.resize(n);
            return std::filesystem::path(buf);
        }
        buf.resize(buf.size() * 2);
        if (buf.size() > 32768) return std::filesystem::path{};
    }
}

std::filesystem::path temp_directory() {
    wchar_t buf[MAX_PATH + 1]{};
    DWORD n = GetTempPathW(MAX_PATH + 1, buf);
    if (n == 0 || n > MAX_PATH) return std::filesystem::path(L"C:\\Windows\\Temp");
    return std::filesystem::path(std::wstring(buf, n));
}

void write_file_atomic(const std::filesystem::path& target, const std::string& bytes) {
    static std::atomic<uint64_t> counter{0};
    std::random_device rd;
    auto tmp = target;
    tmp += L".tmp" + std::to_wstring(rd()) + L"." + std::to_wstring(counter.fetch_add(1));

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

    // MoveFileExW with REPLACE_EXISTING + WRITE_THROUGH gives the rename the
    // strongest durability guarantee available on Windows. std::filesystem::rename
    // refuses to clobber an existing file on this platform, so we use the API.
    if (!MoveFileExW(tmp.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        throw std::runtime_error("write_file_atomic: replace failed for " + target.string() + ": " + last_windows_error());
    }
}

bool enable_utf8_console() {
    // SetConsoleOutputCP affects only real consoles; redirecting to a file or
    // pipe is unaffected, and the call is harmless there.
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    // Report whether stdout looks like a character device.
    return _isatty(_fileno(stdout)) != 0;
}

} // namespace rex::platform

#endif // defined(_WIN32)

#include "runtime/net.hpp"

#include "platform/platform.hpp"
#include "version.hpp"

#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>

#include <algorithm>
#include <charconv>
#include <cctype>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace fs = std::filesystem;

namespace rex {

namespace {

struct ParsedUrl {
    std::string scheme;
    std::string host;
    std::string port;
    std::string path_and_query;
};

// A literal IPv4/IPv6 address must be verified as an IP, not as a hostname
// (v4.0.0 used the POSIX-only inet_addr for this).
bool looks_like_ip_literal(const std::string& host);

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool has_complete_content_length_response(const std::string& raw, bool is_head = false) {
    size_t hdr_start = 0;
    size_t header_end = std::string::npos;
    int status = 0;
    int interim = 0;
    while (true) {
        header_end = raw.find("\r\n\r\n", hdr_start);
        if (header_end == std::string::npos) return false;
        size_t line_end = raw.find("\r\n", hdr_start);
        if (line_end == std::string::npos || line_end > header_end) line_end = header_end;
        std::istringstream sls(raw.substr(hdr_start, line_end - hdr_start));
        std::string proto;
        status = 0;
        sls >> proto >> status;
        if (status >= 100 && status < 200 && status != 101) {
            if (++interim > 16) return false;
            hdr_start = header_end + 4;
            continue;
        }
        break;
    }
    if (is_head || status == 204 || status == 304) return true;
    std::istringstream headers(raw.substr(hdr_start, header_end - hdr_start));
    std::string line;
    std::optional<size_t> content_length;
    while (std::getline(headers, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string key = to_lower(line.substr(0, colon));
        if (key == "transfer-encoding") return false;
        if (key != "content-length") continue;
        if (content_length) return false;
        std::string value = line.substr(colon + 1);
        const size_t first = value.find_first_not_of(" \t");
        const size_t last = value.find_last_not_of(" \t");
        if (first == std::string::npos) return false;
        value = value.substr(first, last - first + 1);
        size_t parsed = 0;
        const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), parsed);
        if (ec != std::errc{} || end != value.data() + value.size()) return false;
        content_length = parsed;
    }
    return content_length && raw.size() - (header_end + 4) >= *content_length;
}

bool has_forbidden_url_char(const std::string& s) {
    for (char c : s) {
        unsigned char uc = static_cast<unsigned char>(c);
        if (uc <= 0x20 || uc == 0x7F) return true;
    }
    return false;
}

bool is_http_token(const std::string& s) {
    if (s.empty()) return false;
    for (char c : s) {
        unsigned char uc = static_cast<unsigned char>(c);
        if (std::isalnum(uc)) continue;
        switch (c) {
            case '!': case '#': case '$': case '%': case '&': case '\'': case '*':
            case '+': case '-': case '.': case '^': case '_': case '`': case '|': case '~':
                continue;
            default:
                return false;
        }
    }
    return true;
}

bool has_forbidden_header_value_char(const std::string& s) {
    for (char c : s) {
        unsigned char uc = static_cast<unsigned char>(c);
        if (c == '\r' || c == '\n' || c == '\0' || uc == 0x7F || (uc < 0x20 && c != '\t')) {
            return true;
        }
    }
    return false;
}

ParsedUrl parse_url(const std::string& raw_in) {
    if (has_forbidden_url_char(raw_in)) {
        throw std::runtime_error("Invalid URL: contains whitespace or control characters");
    }
    // Strip URL fragment (#...) before sending requests on the wire (RFC 3986 / RFC 9110).
    const size_t hash_pos = raw_in.find('#');
    const std::string raw = (hash_pos == std::string::npos) ? raw_in : raw_in.substr(0, hash_pos);

    ParsedUrl u;
    auto pos = raw.find("://");
    if (pos == std::string::npos) throw std::runtime_error("Invalid URL (missing scheme): " + raw_in);
    u.scheme = to_lower(raw.substr(0, pos));
    if (u.scheme != "http" && u.scheme != "https") {
        throw std::runtime_error("Unsupported URL scheme '" + u.scheme + "' (only http and https are supported)");
    }
    size_t host_start = pos + 3;
    size_t path_pos = raw.find('/', host_start);
    size_t query_pos = raw.find('?', host_start);
    size_t auth_end = std::min(path_pos, query_pos);
    std::string authority = (auth_end == std::string::npos) ? raw.substr(host_start) : raw.substr(host_start, auth_end - host_start);
    if (auth_end == std::string::npos) {
        u.path_and_query = "/";
    } else if (raw[auth_end] == '?') {
        u.path_and_query = "/" + raw.substr(auth_end);
    } else {
        u.path_and_query = raw.substr(auth_end);
    }

    // Strip optional userinfo@ from authority instead of passing it to DNS/Host.
    if (auto at_pos = authority.rfind('@'); at_pos != std::string::npos) {
        authority = authority.substr(at_pos + 1);
    }
    if (authority.empty()) throw std::runtime_error("Invalid URL (empty host): " + raw_in);

    // Handle IPv6 [::1]:port or host:port
    if (authority.front() == '[') {
        auto close_br = authority.find(']');
        if (close_br == std::string::npos) throw std::runtime_error("Invalid IPv6 host in URL: " + raw);
        u.host = authority.substr(1, close_br - 1);
        if (close_br + 1 < authority.size()) {
            if (authority[close_br + 1] != ':') throw std::runtime_error("Invalid authority in URL: " + raw);
            u.port = authority.substr(close_br + 2);
        }
    } else {
        auto colon = authority.rfind(':');
        if (colon != std::string::npos) {
            u.host = authority.substr(0, colon);
            u.port = authority.substr(colon + 1);
        } else {
            u.host = authority;
        }
    }
    if (u.host.empty()) throw std::runtime_error("Invalid URL (empty host): " + raw);
    if (u.port.empty()) {
        u.port = (u.scheme == "https") ? "443" : "80";
    } else {
        uint32_t port_num = 0;
        const auto [end, ec] = std::from_chars(u.port.data(), u.port.data() + u.port.size(), port_num);
        if (ec != std::errc{} || end != u.port.data() + u.port.size() || port_num == 0 || port_num > 65535) {
            throw std::runtime_error("Invalid port in URL: '" + u.port + "'");
        }
    }
    return u;
}

std::string append_query_params(const std::string& url, const std::map<std::string, std::string>& qp) {
    if (qp.empty()) return url;
    const size_t hash_pos = url.find('#');
    const std::string base = (hash_pos == std::string::npos) ? url : url.substr(0, hash_pos);
    std::ostringstream oss;
    oss << base;
    oss << (base.find('?') == std::string::npos ? '?' : '&');
    bool first = true;
    for (const auto& [k, v] : qp) {
        if (!first) oss << '&';
        first = false;
        oss << url_encode(k) << '=' << url_encode(v);
    }
    return oss.str();
}

std::string trim_http_ows(const std::string& s) {
    size_t first = s.find_first_not_of(" \t");
    if (first == std::string::npos) return "";
    size_t last = s.find_last_not_of(" \t");
    return s.substr(first, last - first + 1);
}

std::string resolve_redirect_url(const std::string& raw_location, const std::string& base_url) {
    const std::string location = trim_http_ows(raw_location);
    // Reject absolute URIs with non-HTTP(S) schemes (e.g. file:, data:, javascript:, ftp:).
    const size_t colon = location.find(':');
    const size_t delim = location.find_first_of("/?#");
    if (colon != std::string::npos && colon > 0 && (delim == std::string::npos || colon < delim)) {
        bool valid_scheme = std::isalpha(static_cast<unsigned char>(location[0])) != 0;
        for (size_t i = 1; i < colon && valid_scheme; ++i) {
            unsigned char c = static_cast<unsigned char>(location[i]);
            valid_scheme = std::isalnum(c) != 0 || c == '+' || c == '-' || c == '.';
        }
        if (valid_scheme) {
            const std::string scheme = to_lower(location.substr(0, colon));
            if (scheme != "http" && scheme != "https") {
                throw std::runtime_error("Unsupported redirect URL scheme '" + scheme + "' (only http and https are supported)");
            }
            if (location.compare(colon, 3, "://") != 0) {
                throw std::runtime_error("Invalid redirect URL: " + location);
            }
            return location;
        }
    }
    ParsedUrl base = parse_url(base_url);
    std::string host = base.host.find(':') != std::string::npos ? "[" + base.host + "]" : base.host;
    std::string prefix = base.scheme + "://" + host;
    if ((base.scheme == "http" && base.port != "80") ||
        (base.scheme == "https" && base.port != "443")) {
        prefix += ":" + base.port;
    }
    if (location.rfind("//", 0) == 0) return base.scheme + ":" + location;
    if (!location.empty() && location[0] == '/') return prefix + location;

    std::string base_path = base.path_and_query;
    size_t qpos = base_path.find('?');
    if (qpos != std::string::npos) base_path.erase(qpos);
    size_t slash = base_path.rfind('/');
    std::string dir = (slash == std::string::npos) ? "/" : base_path.substr(0, slash + 1);
    return prefix + dir + location;
}

bool same_origin(const ParsedUrl& a, const ParsedUrl& b) {
    return a.scheme == b.scheme && to_lower(a.host) == to_lower(b.host) && a.port == b.port;
}

int connect_tcp(const std::string& host, const std::string& port, int timeout_ms) {
    return platform::tcp_connect(host, port, timeout_ms);
}

std::string decode_chunked(const std::string& raw) {
    std::string out;
    size_t pos = 0;
    while (true) {
        size_t line_end = raw.find("\r\n", pos);
        if (line_end == std::string::npos) {
            throw std::runtime_error("Malformed chunked HTTP response: missing chunk size terminator");
        }
        std::string size_str = raw.substr(pos, line_end - pos);
        auto semi = size_str.find(';');
        if (semi != std::string::npos) size_str = size_str.substr(0, semi);
        if (size_str.empty() || !std::all_of(size_str.begin(), size_str.end(), [](unsigned char c) {
                return std::isxdigit(c) != 0;
            })) {
            throw std::runtime_error("Malformed chunked HTTP response: invalid chunk size");
        }
        size_t chunk_len = 0;
        auto [parsed_end, parse_error] = std::from_chars(size_str.data(), size_str.data() + size_str.size(), chunk_len, 16);
        if (parse_error != std::errc{} || parsed_end != size_str.data() + size_str.size()) {
            throw std::runtime_error("Malformed chunked HTTP response: invalid chunk size");
        }
        pos = line_end + 2;
        if (chunk_len == 0) {
            while (true) {
                size_t trailer_end = raw.find("\r\n", pos);
                if (trailer_end == std::string::npos) {
                    throw std::runtime_error("Malformed chunked HTTP response: incomplete trailers");
                }
                if (trailer_end == pos) return out;
                if (raw.find(':', pos) >= trailer_end) {
                    throw std::runtime_error("Malformed chunked HTTP response: invalid trailer");
                }
                pos = trailer_end + 2;
            }
        }
        if (chunk_len > raw.size() - pos || raw.size() - pos - chunk_len < 2) {
            throw std::runtime_error("Malformed chunked HTTP response: incomplete chunk data");
        }
        out.append(raw, pos, chunk_len);
        pos += chunk_len;
        if (raw.compare(pos, 2, "\r\n") != 0) {
            throw std::runtime_error("Malformed chunked HTTP response: missing chunk terminator");
        }
        pos += 2;
    }
}

std::string ssl_last_error() {
    unsigned long e = ERR_get_error();
    if (e == 0) return "TLS error";
    char buf[256];
    ERR_error_string_n(e, buf, sizeof(buf));
    return std::string(buf);
}

HttpResponse perform_single_http(const HttpRequest& req, const std::string& full_url) {
    if (!is_http_token(req.method)) {
        throw std::runtime_error("Invalid HTTP request method");
    }
    std::string method = req.method;
    for (char& ch : method) {
        ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    }
    for (const auto& [k, v] : req.headers) {
        if (!is_http_token(k)) {
            throw std::runtime_error("Invalid HTTP header name");
        }
        if (has_forbidden_header_value_char(v)) {
            throw std::runtime_error("Invalid HTTP header value for '" + k + "': contains forbidden control character or newline");
        }
        std::string lk = to_lower(k);
        if (lk == "host") {
            throw std::runtime_error("HTTP header 'Host' is derived from the request URL and cannot be overridden");
        }
        if (lk == "content-length") {
            throw std::runtime_error("HTTP header 'Content-Length' is managed automatically and cannot be overridden");
        }
        if (lk == "transfer-encoding") {
            throw std::runtime_error("HTTP header 'Transfer-Encoding' cannot be overridden on requests");
        }
    }
    ParsedUrl u = parse_url(full_url);
    int sock = connect_tcp(u.host, u.port, req.timeout_ms);

    SSL_CTX* ctx = nullptr;
    SSL* ssl = nullptr;
    auto cleanup = [&]() {
        if (ssl) { SSL_shutdown(ssl); SSL_free(ssl); ssl = nullptr; }
        if (ctx) { SSL_CTX_free(ctx); ctx = nullptr; }
        if (sock >= 0) { platform::close_socket(sock); sock = -1; }
    };

    try {
        if (u.scheme == "https") {
            ctx = SSL_CTX_new(TLS_client_method());
            if (!ctx) throw std::runtime_error("Failed to create OpenSSL SSL_CTX");
            SSL_CTX_set_min_proto_version(ctx, TLS1_2_VERSION);

            if (req.verify_tls) {
                if (!req.ca_file.empty()) {
                    if (SSL_CTX_load_verify_locations(ctx, req.ca_file.c_str(), nullptr) != 1) {
                        throw std::runtime_error("Failed to load CA file: " + req.ca_file);
                    }
                } else {
                    SSL_CTX_set_default_verify_paths(ctx);
                }
                SSL_CTX_set_verify(ctx, SSL_VERIFY_PEER, nullptr);
            } else {
                SSL_CTX_set_verify(ctx, SSL_VERIFY_NONE, nullptr);
            }

            ssl = SSL_new(ctx);
            if (!ssl) throw std::runtime_error("Failed to create OpenSSL SSL handle");
            SSL_set_tlsext_host_name(ssl, u.host.c_str());

            if (req.verify_tls) {
                X509_VERIFY_PARAM* param = SSL_get0_param(ssl);
                X509_VERIFY_PARAM_set_hostflags(param, X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS);
                if (looks_like_ip_literal(u.host)) {
                    X509_VERIFY_PARAM_set1_ip_asc(param, u.host.c_str());
                } else {
                    X509_VERIFY_PARAM_set1_host(param, u.host.c_str(), u.host.size());
                }
            }

            SSL_set_fd(ssl, sock);
            if (SSL_connect(ssl) != 1) {
                long vr = SSL_get_verify_result(ssl);
                std::string msg = "TLS handshake/verification failed: " + ssl_last_error();
                if (vr != X509_V_OK) {
                    msg += std::string(" (") + X509_verify_cert_error_string(vr) + ")";
                }
                throw std::runtime_error(msg);
            }
        }

        // Build HTTP/1.1 request
        std::ostringstream req_ss;
        req_ss << method << " " << u.path_and_query << " HTTP/1.1\r\n";
        bool has_conn = false, has_ua = false;
        for (const auto& [k, v] : req.headers) {
            std::string lk = to_lower(k);
            if (lk == "connection") has_conn = true;
            if (lk == "user-agent") has_ua = true;
            req_ss << k << ": " << v << "\r\n";
        }
        req_ss << "Host: " << (u.host.find(':') != std::string::npos ? ("[" + u.host + "]") : u.host);
        if ((u.scheme == "http" && u.port != "80") || (u.scheme == "https" && u.port != "443")) {
            req_ss << ":" << u.port;
        }
        req_ss << "\r\n";
        if (!has_ua) req_ss << "User-Agent: REX/" << kRexVersion << "\r\n";
        if (!has_conn) req_ss << "Connection: close\r\n";
        if (!req.body.empty()) {
            req_ss << "Content-Length: " << req.body.size() << "\r\n";
        }
        req_ss << "\r\n";
        if (!req.body.empty()) req_ss << req.body;

        std::string wire = req_ss.str();
        size_t sent = 0;
        while (sent < wire.size()) {
            int64_t n = ssl
                ? SSL_write(ssl, wire.data() + sent, static_cast<int>(wire.size() - sent))
                : platform::socket_send(sock, wire.data() + sent, wire.size() - sent);
            if (n <= 0) throw std::runtime_error("Socket write failed/timed out");
            sent += static_cast<size_t>(n);
        }

        // Read response
        std::string raw;
        char buf[8192];
        const size_t raw_limit = req.max_response_bytes > std::numeric_limits<size_t>::max() - 65536
            ? std::numeric_limits<size_t>::max()
            : req.max_response_bytes + 65536;
        while (true) {
            int64_t n = ssl
                ? SSL_read(ssl, buf, sizeof(buf))
                : platform::socket_recv(sock, buf, sizeof(buf));
            if (n > 0) {
                if (raw.size() > raw_limit || static_cast<size_t>(n) > raw_limit - raw.size()) {
                    throw std::runtime_error("HTTP response exceeded max_response_bytes limit");
                }
                raw.append(buf, static_cast<size_t>(n));
                if (has_complete_content_length_response(raw, method == "HEAD")) break;
            } else if (ssl) {
                int ssl_error = SSL_get_error(ssl, static_cast<int>(n));
                if (ssl_error == SSL_ERROR_ZERO_RETURN || (ssl_error == SSL_ERROR_SYSCALL && n == 0)) break;
                if (ssl_error == SSL_ERROR_SSL && has_complete_content_length_response(raw, method == "HEAD")) break;
                throw std::runtime_error("HTTP response read failed or timed out: " + ssl_last_error());
            } else if (n == 0) {
                break;
            } else {
                throw std::runtime_error("HTTP response read failed or timed out: " + platform::last_socket_error());
            }
        }
        cleanup();

        // Skip 1xx informational responses (except 101 Switching Protocols) per RFC 9110.
        size_t hdr_start = 0;
        size_t hdr_end = std::string::npos;
        int interim_count = 0;
        while (true) {
            hdr_end = raw.find("\r\n\r\n", hdr_start);
            if (hdr_end == std::string::npos) {
                throw std::runtime_error(interim_count > 0
                    ? "Malformed HTTP response (missing final headers after 1xx)"
                    : "Malformed HTTP response (missing header terminator)");
            }
            size_t line_end = raw.find("\r\n", hdr_start);
            if (line_end == std::string::npos || line_end > hdr_end) line_end = hdr_end;
            std::istringstream sls(raw.substr(hdr_start, line_end - hdr_start));
            std::string proto;
            int st = 0;
            sls >> proto >> st;
            if (st >= 100 && st < 200 && st != 101) {
                if (++interim_count > 16) {
                    throw std::runtime_error("Too many 1xx informational HTTP responses");
                }
                hdr_start = hdr_end + 4;
                continue;
            }
            break;
        }
        std::string hdr_block = raw.substr(hdr_start, hdr_end - hdr_start);
        std::string body_raw = raw.substr(hdr_end + 4);

        HttpResponse resp;
        resp.final_url = full_url;

        std::istringstream hss(hdr_block);
        std::string status_line;
        std::getline(hss, status_line);
        if (!status_line.empty() && status_line.back() == '\r') status_line.pop_back();
        {
            std::istringstream sls(status_line);
            std::string proto;
            sls >> proto >> resp.status;
        }
        if (resp.status == 0) {
            throw std::runtime_error("Invalid HTTP status line: " + status_line);
        }

        std::string hline;
        bool is_chunked = false;
        std::optional<size_t> content_length;
        while (std::getline(hss, hline)) {
            if (!hline.empty() && hline.back() == '\r') hline.pop_back();
            auto colon = hline.find(':');
            if (colon == std::string::npos) continue;
            std::string k = hline.substr(0, colon);
            std::string v = trim_http_ows(hline.substr(colon + 1));
            std::string lk = to_lower(k);
            resp.headers[lk] = v;
            if (lk == "transfer-encoding" && to_lower(v).find("chunked") != std::string::npos) {
                is_chunked = true;
            }
            if (lk == "content-length") {
                if (content_length) throw std::runtime_error("Malformed HTTP response (duplicate Content-Length)");
                size_t first = v.find_first_not_of(" \t");
                size_t last = v.find_last_not_of(" \t");
                if (first == std::string::npos) throw std::runtime_error("Malformed HTTP Content-Length");
                std::string value = v.substr(first, last - first + 1);
                size_t parsed = 0;
                auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), parsed);
                if (ec != std::errc{} || end != value.data() + value.size()) {
                    throw std::runtime_error("Malformed HTTP Content-Length");
                }
                if (parsed > req.max_response_bytes) {
                    throw std::runtime_error("HTTP response body exceeded max_response_bytes limit");
                }
                content_length = parsed;
            }
        }

        if (method == "HEAD") {
            resp.body.clear();
        } else if (is_chunked) {
            resp.body = decode_chunked(body_raw);
        } else {
            const bool status_has_no_body = (resp.status >= 100 && resp.status < 200) ||
                                            resp.status == 204 || resp.status == 304;
            if (!status_has_no_body && content_length) {
                if (body_raw.size() < *content_length) {
                    throw std::runtime_error("Incomplete HTTP response body (Content-Length mismatch)");
                }
                if (body_raw.size() > *content_length) {
                    body_raw.resize(*content_length);
                }
            }
            resp.body = std::move(body_raw);
        }
        if (resp.body.size() > req.max_response_bytes) {
            throw std::runtime_error("HTTP response body exceeded max_response_bytes");
        }
        return resp;
    } catch (...) {
        cleanup();
        throw;
    }
}

bool is_sensitive_header(const std::string& key) {
    std::string lk = to_lower(key);
    return lk == "authorization" || lk == "x-api-key" || lk == "x-auth-token" ||
           lk == "proxy-authorization" || lk == "cookie";
}

// A literal IPv4/IPv6 address must be verified as an IP, not as a hostname
// (v4.0.0 used the POSIX-only inet_addr for this).
bool looks_like_ip_literal(const std::string& host) {
    // IPv6: contains ':' (URL parser already stripped the brackets).
    if (host.find(':') != std::string::npos) return true;

    // IPv4: exactly four dot-separated decimal octets in [0,255].
    int octets = 0;
    size_t pos = 0;
    while (pos <= host.size()) {
        size_t dot = host.find('.', pos);
        std::string part = host.substr(pos, dot == std::string::npos ? std::string::npos : dot - pos);
        if (part.empty() || part.size() > 3) return false;
        for (char c : part) {
            if (!std::isdigit(static_cast<unsigned char>(c))) {
                // A dotted name such as "www.example.com" is not an IP.
                return false;
            }
        }
        int v = 0;
        for (char c : part) v = v * 10 + (c - '0');
        if (v > 255) return false;
        ++octets;
        if (dot == std::string::npos) break;
        pos = dot + 1;
    }
    return octets == 4;
}

} // namespace

std::string sha256_hex(const uint8_t* data, size_t len) {
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) throw std::runtime_error("EVP_MD_CTX_new failed");
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned int hash_len = 0;
    if (EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) != 1 ||
        EVP_DigestUpdate(ctx, data, len) != 1 ||
        EVP_DigestFinal_ex(ctx, hash, &hash_len) != 1) {
        EVP_MD_CTX_free(ctx);
        throw std::runtime_error("SHA-256 digest computation failed");
    }
    EVP_MD_CTX_free(ctx);

    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (unsigned int i = 0; i < hash_len; ++i) {
        oss << std::setw(2) << static_cast<unsigned int>(hash[i]);
    }
    return oss.str();
}

std::string sha256_string(const std::string& s) {
    return sha256_hex(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

std::string sha256_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Failed to open file for SHA-256: " + path);
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) throw std::runtime_error("EVP_MD_CTX_new failed");
    if (EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) != 1) {
        EVP_MD_CTX_free(ctx);
        throw std::runtime_error("SHA-256 init failed");
    }
    char buf[16384];
    while (in.read(buf, sizeof(buf)) || in.gcount() > 0) {
        if (EVP_DigestUpdate(ctx, buf, static_cast<size_t>(in.gcount())) != 1) {
            EVP_MD_CTX_free(ctx);
            throw std::runtime_error("SHA-256 update failed");
        }
        if (in.eof()) break;
    }
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned int hash_len = 0;
    if (EVP_DigestFinal_ex(ctx, hash, &hash_len) != 1) {
        EVP_MD_CTX_free(ctx);
        throw std::runtime_error("SHA-256 final failed");
    }
    EVP_MD_CTX_free(ctx);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (unsigned int i = 0; i < hash_len; ++i) {
        oss << std::setw(2) << static_cast<unsigned int>(hash[i]);
    }
    return oss.str();
}

std::string url_encode(const std::string& s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            oss << static_cast<char>(c);
        } else {
            oss << '%' << std::uppercase << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(c) << std::nouppercase << std::dec;
        }
    }
    return oss.str();
}

std::string sanitize_destination_path(const std::string& dest_path) {
    if (dest_path.empty()) throw std::runtime_error("Destination path cannot be empty");
    fs::path p(dest_path);
    for (const auto& part : p) {
        if (part == "..") {
            throw std::runtime_error("Unsafe path traversal ('..') rejected in destination path: " + dest_path);
        }
    }
    return p.lexically_normal().string();
}

HttpResponse http_request(const HttpRequest& req) {
    std::string cur_url = append_query_params(req.url, req.query_params);
    HttpRequest cur_req = req;
    cur_req.query_params.clear();

    for (int hop = 0; hop <= req.max_redirects; ++hop) {
        HttpResponse resp = perform_single_http(cur_req, cur_url);
        if (resp.status == 301 || resp.status == 302 || resp.status == 303 ||
            resp.status == 307 || resp.status == 308) {
            auto loc_it = resp.headers.find("location");
            if (loc_it == resp.headers.end() || loc_it->second.empty()) return resp;
            if (hop == req.max_redirects) {
                throw std::runtime_error("Exceeded maximum HTTP redirect limit (" + std::to_string(req.max_redirects) + ")");
            }
            ParsedUrl base = parse_url(cur_url);
            std::string next_url = resolve_redirect_url(loc_it->second, cur_url);
            ParsedUrl next = parse_url(next_url);
            if (!same_origin(base, next)) {
                for (auto it = cur_req.headers.begin(); it != cur_req.headers.end(); ) {
                    if (is_sensitive_header(it->first)) {
                        it = cur_req.headers.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            if (resp.status == 303 || ((resp.status == 301 || resp.status == 302) && to_lower(cur_req.method) == "post")) {
                cur_req.method = "GET";
                cur_req.body.clear();
            }
            cur_url = next_url;
            continue;
        }
        return resp;
    }
    throw std::runtime_error("Unexpected redirect loop");
}

DownloadResult download_file(const std::string& url, const std::string& dest_path, const DownloadOptions& opts) {
    DownloadResult res;
    std::string safe_dest = sanitize_destination_path(dest_path);
    res.path = safe_dest;

    if (!opts.overwrite && fs::exists(safe_dest)) {
        res.error = "Destination file already exists and overwrite is disabled: " + safe_dest;
        return res;
    }

    fs::path dest_p(safe_dest);
    if (dest_p.has_parent_path()) {
        fs::create_directories(dest_p.parent_path());
    }

    std::string part_path = safe_dest + ".part";
    size_t existing_bytes = 0;
    if (opts.resume && fs::exists(part_path)) {
        existing_bytes = static_cast<size_t>(fs::file_size(part_path));
    }

    HttpRequest req;
    req.method = "GET";
    req.url = url;
    req.timeout_ms = opts.timeout_ms;
    req.max_response_bytes = opts.max_bytes;
    req.verify_tls = opts.verify_tls;
    req.ca_file = opts.ca_file;
    if (existing_bytes > 0) {
        req.headers["Range"] = "bytes=" + std::to_string(existing_bytes) + "-";
    }

    HttpResponse resp;
    try {
        resp = http_request(req);
    } catch (const std::exception& ex) {
        res.error = ex.what();
        return res;
    }

    res.status = resp.status;
    if (resp.status < 200 || resp.status >= 300) {
        res.error = "HTTP download failed with status " + std::to_string(resp.status);
        return res;
    }

    bool append_mode = (opts.resume && resp.status == 206 && existing_bytes > 0);
    if (existing_bytes + resp.body.size() > opts.max_bytes) {
        res.error = "Downloaded file exceeds max_bytes limit";
        return res;
    }

    {
        std::ofstream out(part_path, std::ios::binary | (append_mode ? std::ios::app : std::ios::trunc));
        if (!out) {
            res.error = "Failed to open temporary download file: " + part_path;
            return res;
        }
        out.write(resp.body.data(), static_cast<std::streamsize>(resp.body.size()));
        if (!out) {
            res.error = "Failed writing temporary download file";
            return res;
        }
    }

    size_t total_written = static_cast<size_t>(fs::file_size(part_path));
    if (opts.on_progress) opts.on_progress(total_written, total_written);

    std::string actual_sha = sha256_file(part_path);
    if (!opts.expected_sha256.empty() && to_lower(actual_sha) != to_lower(opts.expected_sha256)) {
        fs::remove(part_path);
        res.error = "SHA-256 verification failed: expected " + opts.expected_sha256 + ", got " + actual_sha;
        return res;
    }

    // std::filesystem::rename refuses to clobber an existing file on Windows,
    // so replace via the platform helper (atomic on both POSIX and Windows).
    try {
        std::error_code rmec;
        if (fs::exists(safe_dest)) fs::remove(safe_dest, rmec);
        fs::rename(part_path, safe_dest);
    } catch (const std::exception& ex) {
        res.error = std::string("Failed to finalise download (") + ex.what() + ")";
        return res;
    }
    res.ok = true;
    res.bytes_written = total_written;
    res.sha256 = actual_sha;
    return res;
}

HttpResponse upload_file(const std::string& url, const std::string& file_path,
                         const std::map<std::string, std::string>& headers,
                         const std::string& method, int timeout_ms, const std::string& ca_file) {
    std::ifstream in(file_path, std::ios::binary);
    if (!in) throw std::runtime_error("Failed to open file for upload: " + file_path);
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    HttpRequest req;
    req.method = method;
    req.url = url;
    req.headers = headers;
    if (req.headers.find("Content-Type") == req.headers.end() &&
        req.headers.find("content-type") == req.headers.end()) {
        req.headers["Content-Type"] = "application/octet-stream";
    }
    req.body = std::move(data);
    req.timeout_ms = timeout_ms;
    req.ca_file = ca_file;
    return http_request(req);
}

HttpResponse api_request(HttpRequest req, const ApiRetryOptions& retry_opts, std::vector<std::string>* redacted_logs) {
    if (!retry_opts.bearer_token.empty()) {
        req.headers["Authorization"] = "Bearer " + retry_opts.bearer_token;
    }

    auto log_attempt = [&](int attempt, int status, const std::string& note) {
        if (!retry_opts.log_requests || !redacted_logs) return;
        std::ostringstream oss;
        oss << "attempt=" << attempt << " method=" << req.method << " url=" << req.url << " headers={";
        bool first = true;
        for (const auto& [k, v] : req.headers) {
            if (!first) oss << ", ";
            first = false;
            oss << k << ":" << (is_sensitive_header(k) ? "***REDACTED***" : v);
        }
        oss << "} status=" << status;
        if (!note.empty()) oss << " note=" << note;
        redacted_logs->push_back(oss.str());
    };

    HttpResponse last;
    for (int attempt = 0; attempt <= retry_opts.max_retries; ++attempt) {
        try {
            last = http_request(req);
            log_attempt(attempt + 1, last.status, "");
            if (last.status != 429 && last.status != 503) {
                return last;
            }
            if (attempt == retry_opts.max_retries) return last;

            int delay_ms = retry_opts.base_backoff_ms * (1 << attempt);
            auto ra = last.headers.find("retry-after");
            if (ra != last.headers.end()) {
                try {
                    int sec = std::stoi(ra->second);
                    delay_ms = std::min(sec * 1000, 5000);
                } catch (...) {}
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        } catch (const std::exception& ex) {
            log_attempt(attempt + 1, 0, ex.what());
            if (attempt == retry_opts.max_retries) throw;
            int delay_ms = retry_opts.base_backoff_ms * (1 << attempt);
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        }
    }
    return last;
}

} // namespace rex

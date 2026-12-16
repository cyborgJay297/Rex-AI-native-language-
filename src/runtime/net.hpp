#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace rex {

struct HttpRequest {
    std::string method = "GET";
    std::string url;
    std::map<std::string, std::string> headers;
    std::map<std::string, std::string> query_params;
    std::string body;
    int timeout_ms = 15000;
    int max_redirects = 5;
    size_t max_response_bytes = 64 * 1024 * 1024; // 64 MiB default limit
    bool verify_tls = true;
    std::string ca_file; // optional custom CA bundle (e.g., for local HTTPS test servers)
};

struct HttpResponse {
    int status = 0;
    std::map<std::string, std::string> headers;
    std::string body;
    std::string final_url;
    std::string error;
};

struct DownloadOptions {
    int timeout_ms = 30000;
    size_t max_bytes = 256 * 1024 * 1024; // 256 MiB default
    bool resume = false;
    bool overwrite = true;
    std::string expected_sha256; // empty = compute and return, non-empty = verify and fail on mismatch
    std::string ca_file;
    bool verify_tls = true;
    std::function<void(size_t downloaded, size_t total)> on_progress;
};

struct DownloadResult {
    bool ok = false;
    int status = 0;
    size_t bytes_written = 0;
    std::string path;
    std::string sha256;
    std::string error;
};

struct ApiRetryOptions {
    int max_retries = 3;
    int base_backoff_ms = 100;
    std::string bearer_token;
    bool log_requests = false;
};

// Cryptographic SHA-256 helpers (OpenSSL EVP)
std::string sha256_hex(const uint8_t* data, size_t len);
std::string sha256_string(const std::string& s);
std::string sha256_file(const std::string& path);

// URL & path safety helpers
std::string url_encode(const std::string& s);
std::string sanitize_destination_path(const std::string& dest_path);

// Core HTTP/HTTPS client
HttpResponse http_request(const HttpRequest& req);

// File transfer (Phase 6)
DownloadResult download_file(const std::string& url, const std::string& dest_path, const DownloadOptions& opts = {});
HttpResponse upload_file(const std::string& url, const std::string& file_path,
                         const std::map<std::string, std::string>& headers = {},
                         const std::string& method = "POST", int timeout_ms = 30000,
                         const std::string& ca_file = "");

// API helper with bounded retries, rate-limit handling, and secret redaction (Phase 7)
HttpResponse api_request(HttpRequest req, const ApiRetryOptions& retry_opts, std::vector<std::string>* redacted_logs = nullptr);

} // namespace rex

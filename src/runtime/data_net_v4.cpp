#include "runtime/data_net_v4.hpp"
#include "platform/platform.hpp"
#include "runtime/gc.hpp"
#include "runtime/json.hpp"
#include "runtime/net.hpp"

#include <atomic>
#include <cctype>
#include <charconv>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <thread>
#include <fstream>
#include <limits>
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <openssl/sha.h>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace rex {

// ==================== Phase I: JSONL, REXD, PPM, WAV ====================

DatasetPtr dataset_load_jsonl(const std::string& path,
                              const std::vector<std::string>& feature_keys,
                              const std::string& label_key) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open JSONL file '" + path + "'");
    std::vector<double> x_data;
    std::vector<double> y_data;
    int64_t rows = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        JsonValue j = JsonValue::parse(line);
        if (!j.is_object()) throw std::runtime_error("JSONL line is not a JSON object");
        const auto& obj = std::get<JsonObject>(j.data);
        for (const auto& fk : feature_keys) {
            auto it = obj.find(fk);
            if (it == obj.end()) throw std::runtime_error("JSONL missing feature key '" + fk + "'");
            if (!it->second.is_double() && !it->second.is_int()) {
                throw std::runtime_error("JSONL feature key '" + fk + "' must contain a number");
            }
            x_data.push_back(it->second.is_double() ? std::get<double>(it->second.data)
                                                    : static_cast<double>(std::get<int64_t>(it->second.data)));
        }
        if (!label_key.empty()) {
            auto it = obj.find(label_key);
            if (it == obj.end()) throw std::runtime_error("JSONL missing label key '" + label_key + "'");
            if (!it->second.is_double() && !it->second.is_int()) {
                throw std::runtime_error("JSONL label key '" + label_key + "' must contain a number");
            }
            y_data.push_back(it->second.is_double() ? std::get<double>(it->second.data)
                                                    : static_cast<double>(std::get<int64_t>(it->second.data)));
        }
        ++rows;
    }
    auto ds = std::make_shared<DatasetValue>();
    ds->columns = feature_keys;
    ds->features = Tensor::from_flat({rows, static_cast<int64_t>(feature_keys.size())}, x_data, DType::F32, false);
    if (!label_key.empty()) {
        ds->labels = Tensor::from_flat({rows}, y_data, DType::F32, false);
    }
    return ds;
}

namespace {
uint64_t fnv1a_ds(const uint8_t* d, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) { h ^= d[i]; h *= 1099511628211ULL; }
    return h;
}
void put_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}
void put_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
}
uint32_t get_u32(const std::vector<uint8_t>& b, size_t& p) {
    if (p + 4 > b.size()) throw std::runtime_error("Truncated REXD file");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(b[p++]) << (i * 8);
    return v;
}
uint64_t get_u64(const std::vector<uint8_t>& b, size_t& p) {
    if (p + 8 > b.size()) throw std::runtime_error("Truncated REXD file");
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(b[p++]) << (i * 8);
    return v;
}

// --- SECURITY (REX-v4.1.0 P1.2): hardened REXD reader helpers ---------------
//
// v4.0.0 validated bounds against `b.size()` (the *whole file*, including the
// 8-byte trailer) and computed `rows * cols` in signed 64-bit. A crafted file
// could therefore:
//   * claim rows/cols whose product overflows int64 (signed UB), then index the
//     buffer far past the end -> access violation 0xC0000005;
//   * use negative rows/cols, so `size()` wrapped to a huge value and the
//     allocator threw or the loop ran away;
//   * truncate the payload and read the checksum bytes as data.
// The helpers below take the payload limit explicitly, reject non-positive
// dimensions, and use a non-wrapping size computation.

// Largest element count we are willing to materialise. A 68-byte v4.0.0 file
// declares 2 elements; this bound only stops decompression-style abuse.
constexpr uint64_t kMaxRexdElements = 1ull << 31; // 2^31 doubles = 16 GiB

// Reads a dimension and rejects anything that cannot index the payload.
int64_t get_dimension(const std::vector<uint8_t>& b, size_t& p, size_t limit,
                      const char* what) {
    uint64_t raw = get_u64(b, p);
    if (p > limit) throw std::runtime_error("Truncated REXD file");
    if (raw == 0) throw std::runtime_error(std::string("Invalid REXD ") + what + " (zero)");
    // Values above INT64_MAX would turn negative under a plain cast.
    if (raw > static_cast<uint64_t>(INT64_MAX)) {
        throw std::runtime_error(std::string("Invalid REXD ") + what + " (out of range)");
    }
    return static_cast<int64_t>(raw);
}

// Computes rows*cols with overflow detection and a global element cap.
size_t checked_element_count(int64_t rows, int64_t cols, size_t available_bytes) {
    if (rows <= 0 || cols <= 0) throw std::runtime_error("Invalid REXD dimensions");
    uint64_t ur = static_cast<uint64_t>(rows);
    uint64_t uc = static_cast<uint64_t>(cols);
    if (ur != 0 && uc > kMaxRexdElements / ur) {
        throw std::runtime_error("REXD declares an implausibly large tensor");
    }
    size_t count = static_cast<size_t>(ur * uc);
    // Every element costs exactly 8 bytes; refuse before allocating so a
    // truncated file can never trigger a giant allocation.
    if (count > available_bytes / 8) {
        throw std::runtime_error("REXD payload truncated relative to declared shape");
    }
    return count;
}
} // namespace

void dataset_save_rexd(const DatasetPtr& ds, const std::string& path) {
    if (!ds || !ds->features) throw std::runtime_error("dataset_save_rexd: invalid dataset");
    std::vector<uint8_t> buf = {'R', 'E', 'X', 'D'};
    put_u32(buf, 1);
    auto xf = ds->features->contiguous();
    put_u64(buf, static_cast<uint64_t>(xf->shape[0]));
    put_u64(buf, static_cast<uint64_t>(xf->ndim() > 1 ? xf->shape[1] : 1));
    put_u32(buf, ds->labels ? 1u : 0u);
    for (size_t i = 0; i < xf->numel(); ++i) {
        double v = xf->get_flat(i);
        uint64_t bits = 0;
        std::memcpy(&bits, &v, 8);
        put_u64(buf, bits);
    }
    if (ds->labels) {
        auto yl = ds->labels->contiguous();
        for (size_t i = 0; i < yl->numel(); ++i) {
            double v = yl->get_flat(i);
            uint64_t bits = 0;
            std::memcpy(&bits, &v, 8);
            put_u64(buf, bits);
        }
    }
    put_u64(buf, fnv1a_ds(buf.data(), buf.size()));
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Cannot open '" + path + "' for REXD write");
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    // v4.0.0 never flushed or checked the stream, so a failed write (full disk,
    // unwritable directory) was reported as success and produced no file.
    out.flush();
    if (!out) throw std::runtime_error("Failed writing REXD file '" + path + "'");
    out.close();
    if (out.fail()) throw std::runtime_error("Failed closing REXD file '" + path + "'");
}

DatasetPtr dataset_load_rexd(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open REXD file '" + path + "'");
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (buf.size() < 32 || buf[0] != 'R' || buf[1] != 'E' || buf[2] != 'X' || buf[3] != 'D') {
        throw std::runtime_error("Invalid REXD header");
    }
    // The trailing 8 bytes are the FNV-1a checksum over everything before them.
    // All *payload* reads must stay below `payload_end`; using buf.size() as the
    // limit (as v4.0.0 did) let a truncated payload consume checksum bytes.
    const size_t payload_end = buf.size() - 8;
    size_t cpos = payload_end;
    uint64_t expected = get_u64(buf, cpos);
    if (expected != fnv1a_ds(buf.data(), payload_end)) {
        throw std::runtime_error("REXD checksum mismatch");
    }

    size_t pos = 4;
    uint32_t version = get_u32(buf, pos);
    if (version != 1) {
        throw std::runtime_error("Unsupported REXD version " + std::to_string(version));
    }
    int64_t rows = get_dimension(buf, pos, payload_end, "row count");
    int64_t cols = get_dimension(buf, pos, payload_end, "column count");
    if (pos + 4 > payload_end) throw std::runtime_error("Truncated REXD file");
    uint32_t has_y = get_u32(buf, pos);
    if (has_y > 1) throw std::runtime_error("Invalid REXD label flag");

    const size_t remaining = payload_end - pos;
    const size_t count = checked_element_count(rows, cols, remaining);

    std::vector<double> xd(count);
    for (size_t i = 0; i < count; ++i) {
        uint64_t bits = get_u64(buf, pos);
        std::memcpy(&xd[i], &bits, 8);
    }
    if (pos > payload_end) throw std::runtime_error("Truncated REXD file");

    auto ds = std::make_shared<DatasetValue>();
    ds->features = Tensor::from_flat({rows, cols}, xd, DType::F32, false);
    if (has_y) {
        const size_t ycount = static_cast<size_t>(rows);
        if (ycount > (payload_end - pos) / 8) {
            throw std::runtime_error("REXD label payload truncated relative to declared shape");
        }
        std::vector<double> yd(ycount);
        for (size_t i = 0; i < ycount; ++i) {
            uint64_t bits = get_u64(buf, pos);
            std::memcpy(&yd[i], &bits, 8);
        }
        ds->labels = Tensor::from_flat({rows}, yd, DType::F32, false);
    }
    // Reject trailing garbage rather than silently accepting a file that carries
    // data the checksum covered but the reader ignored.
    if (pos != payload_end) {
        throw std::runtime_error("REXD file has trailing data before the checksum");
    }
    return ds;
}

TensorPtr load_ppm_image(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_regular_file(path, ec) || ec) {
        throw std::runtime_error("Cannot open PPM image '" + path + "'");
    }
    const uint64_t file_size = fs::file_size(path, ec);
    constexpr uint64_t kMaxMediaBytes = 256ULL * 1024 * 1024;
    if (ec || file_size > kMaxMediaBytes) {
        throw std::runtime_error("PPM image '" + path + "' exceeds maximum allowed size");
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open PPM image '" + path + "'");
    std::string magic;
    int64_t w = 0, h = 0, maxv = 0;
    if (!(in >> magic >> w >> h >> maxv)) {
        throw std::runtime_error("Invalid PPM image header (expected P6 or P3)");
    }
    constexpr int64_t kMaxDim = 32768;
    constexpr int64_t kMaxPixels = 64LL * 1024 * 1024;
    if ((magic != "P6" && magic != "P3") || w <= 0 || h <= 0 || w > kMaxDim || h > kMaxDim ||
        w * h > kMaxPixels || maxv <= 0 || maxv > 65535) {
        throw std::runtime_error("Invalid PPM image header or dimensions");
    }
    const uint64_t pixels = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    if (magic == "P6") {
        if (maxv > 255) {
            throw std::runtime_error("P6 PPM images with maxval > 255 are not supported");
        }
        int ws = in.get(); // consume single whitespace byte
        if (ws == std::char_traits<char>::eof()) {
            throw std::runtime_error("Truncated P6 PPM header");
        }
        const std::streampos pos = in.tellg();
        const uint64_t consumed = (pos >= 0) ? static_cast<uint64_t>(pos) : file_size;
        const uint64_t remaining = (consumed <= file_size) ? (file_size - consumed) : 0;
        if (remaining < pixels * 3ULL) {
            throw std::runtime_error("Truncated P6 PPM pixel data");
        }
        std::vector<uint8_t> rgb(static_cast<size_t>(pixels * 3ULL));
        in.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
        if (!in) throw std::runtime_error("Truncated P6 PPM pixel data");
        auto t = Tensor::zeros({3, h, w}, DType::F32, false);
        for (int64_t y = 0; y < h; ++y) {
            for (int64_t x = 0; x < w; ++x) {
                size_t p = static_cast<size_t>((y * w + x) * 3);
                t->set({0, y, x}, static_cast<double>(rgb[p + 0]) / static_cast<double>(maxv));
                t->set({1, y, x}, static_cast<double>(rgb[p + 1]) / static_cast<double>(maxv));
                t->set({2, y, x}, static_cast<double>(rgb[p + 2]) / static_cast<double>(maxv));
            }
        }
        return t;
    }
    // P3 ASCII requires at least 3 single-digit samples + 2 separators per pixel ("0 0 0").
    const std::streampos pos = in.tellg();
    const uint64_t consumed = (pos >= 0) ? static_cast<uint64_t>(pos) : file_size;
    const uint64_t remaining = (consumed <= file_size) ? (file_size - consumed) : 0;
    if (remaining < pixels * 5ULL) {
        throw std::runtime_error("Truncated P3 PPM pixel data");
    }
    auto t = Tensor::zeros({3, h, w}, DType::F32, false);
    for (int64_t y = 0; y < h; ++y) {
        for (int64_t x = 0; x < w; ++x) {
            int r = 0, g = 0, b = 0;
            if (!(in >> r >> g >> b)) throw std::runtime_error("Truncated P3 PPM pixel data");
            t->set({0, y, x}, static_cast<double>(r) / static_cast<double>(maxv));
            t->set({1, y, x}, static_cast<double>(g) / static_cast<double>(maxv));
            t->set({2, y, x}, static_cast<double>(b) / static_cast<double>(maxv));
        }
    }
    return t;
}

TensorPtr load_wav_audio(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_regular_file(path, ec) || ec) {
        throw std::runtime_error("Cannot open WAV file '" + path + "'");
    }
    const uint64_t file_size = fs::file_size(path, ec);
    constexpr uint64_t kMaxMediaBytes = 256ULL * 1024 * 1024;
    if (ec || file_size > kMaxMediaBytes) {
        throw std::runtime_error("WAV file '" + path + "' exceeds maximum allowed size");
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open WAV file '" + path + "'");
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (buf.size() < 44 || std::memcmp(buf.data(), "RIFF", 4) != 0 || std::memcmp(buf.data() + 8, "WAVE", 4) != 0) {
        throw std::runtime_error("Invalid WAV header");
    }
    uint16_t channels = static_cast<uint16_t>(buf[22] | (buf[23] << 8));
    uint16_t bits_per_sample = static_cast<uint16_t>(buf[34] | (buf[35] << 8));
    if (channels == 0 || bits_per_sample != 16) {
        throw std::runtime_error("load_wav_audio supports 16-bit PCM WAV files");
    }
    size_t pos = 12;
    size_t data_off = 0, data_sz = 0;
    while (pos + 8 <= buf.size()) {
        uint32_t csz = static_cast<uint32_t>(buf[pos + 4]) |
                       (static_cast<uint32_t>(buf[pos + 5]) << 8) |
                       (static_cast<uint32_t>(buf[pos + 6]) << 16) |
                       (static_cast<uint32_t>(buf[pos + 7]) << 24);
        if (std::memcmp(buf.data() + pos, "data", 4) == 0) {
            data_off = pos + 8;
            if (csz > buf.size() - data_off) throw std::runtime_error("Truncated WAV data chunk");
            data_sz = csz;
            break;
        }
        const size_t remaining = buf.size() - pos;
        if (csz > remaining - 8) throw std::runtime_error("Truncated WAV chunk");
        const size_t padded_size = static_cast<size_t>(csz) + (csz & 1U);
        if (padded_size > remaining - 8) throw std::runtime_error("Truncated WAV chunk");
        pos += 8 + padded_size;
    }
    if (data_off == 0) throw std::runtime_error("WAV file missing data chunk");
    size_t total_samples = data_sz / (2 * channels);
    if (total_samples == 0) throw std::runtime_error("WAV file contains no audio samples");
    auto t = Tensor::zeros({static_cast<int64_t>(channels), static_cast<int64_t>(total_samples)}, DType::F32, false);
    for (size_t s = 0; s < total_samples; ++s) {
        for (uint16_t ch = 0; ch < channels; ++ch) {
            size_t off = data_off + (s * channels + ch) * 2;
            int16_t val = static_cast<int16_t>(buf[off] | (buf[off + 1] << 8));
            t->set({static_cast<int64_t>(ch), static_cast<int64_t>(s)}, static_cast<double>(val) / 32768.0);
        }
    }
    return t;
}

// ==================== Phase J: WebSocket Client ====================

namespace {
struct WsConn {
    int fd = -1;
    SSL_CTX* ctx = nullptr;
    SSL* ssl = nullptr;
    bool is_tls = false;
    bool open = false;
};

std::mutex g_ws_mu;
std::unordered_map<int64_t, std::shared_ptr<WsConn>> g_ws_conns;
int64_t g_next_ws_id = 1;

void ws_raw_write(const WsConn& c, const uint8_t* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int64_t n = c.is_tls ? SSL_write(c.ssl, data + sent, static_cast<int>(len - sent))
                             : platform::socket_send(c.fd, data + sent, len - sent);
        if (n <= 0) throw std::runtime_error("WebSocket write failed");
        sent += static_cast<size_t>(n);
    }
}

void ws_raw_read_exact(const WsConn& c, uint8_t* dst, size_t len) {
    size_t got = 0;
    while (got < len) {
        int64_t n = c.is_tls ? SSL_read(c.ssl, dst + got, static_cast<int>(len - got))
                             : platform::socket_recv(c.fd, dst + got, len - got);
        if (n <= 0) throw std::runtime_error("WebSocket connection closed or read failed");
        got += static_cast<size_t>(n);
    }
}

std::string base64_encode_bytes(const uint8_t* data, size_t len) {
    int out_len = 4 * ((static_cast<int>(len) + 2) / 3);
    std::string out(static_cast<size_t>(out_len) + 1, '\0');
    int actual = EVP_EncodeBlock(reinterpret_cast<unsigned char*>(out.data()), data, static_cast<int>(len));
    out.resize(static_cast<size_t>(actual));
    return out;
}

bool ws_looks_like_ipv4(const std::string& host) {
    int parts = 0;
    size_t i = 0;
    while (i < host.size() && parts < 4) {
        size_t dot = host.find('.', i);
        std::string seg = (dot == std::string::npos) ? host.substr(i) : host.substr(i, dot - i);
        if (seg.empty() || seg.size() > 3) return false;
        int val = 0;
        for (char c : seg) {
            if (!std::isdigit(static_cast<unsigned char>(c))) return false;
            val = val * 10 + (c - '0');
        }
        if (val > 255) return false;
        ++parts;
        if (dot == std::string::npos) return parts == 4;
        i = dot + 1;
    }
    return false;
}

std::string ws_to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string ws_trim(std::string s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}
} // namespace

int64_t ws_connect(const std::string& url, int timeout_ms, const std::string& ca_file) {
    for (char c : url) {
        unsigned char uc = static_cast<unsigned char>(c);
        if (uc <= 0x20 || uc == 0x7F) {
            throw std::runtime_error("ws_connect: URL contains whitespace or control characters");
        }
    }
    bool is_tls = false;
    std::string rest;
    if (url.rfind("ws://", 0) == 0) { is_tls = false; rest = url.substr(5); }
    else if (url.rfind("wss://", 0) == 0) { is_tls = true; rest = url.substr(6); }
    else throw std::runtime_error("ws_connect: URL must start with ws:// or wss://");

    size_t slash = rest.find('/');
    std::string hostport = (slash == std::string::npos) ? rest : rest.substr(0, slash);
    std::string path = (slash == std::string::npos) ? "/" : rest.substr(slash);
    if (hostport.empty()) throw std::runtime_error("ws_connect: empty host");
    std::string host = hostport;
    std::string port = is_tls ? "443" : "80";
    if (hostport.front() == '[') {
        size_t close_br = hostport.find(']');
        if (close_br == std::string::npos) throw std::runtime_error("ws_connect: invalid IPv6 host");
        host = hostport.substr(1, close_br - 1);
        if (close_br + 1 < hostport.size()) {
            if (hostport[close_br + 1] != ':') throw std::runtime_error("ws_connect: invalid authority");
            port = hostport.substr(close_br + 2);
        }
    } else {
        size_t colon = hostport.rfind(':');
        if (colon != std::string::npos) {
            host = hostport.substr(0, colon);
            port = hostport.substr(colon + 1);
        }
    }
    if (host.empty()) throw std::runtime_error("ws_connect: empty host");
    uint32_t port_num = 0;
    const auto [pend, pec] = std::from_chars(port.data(), port.data() + port.size(), port_num);
    if (pec != std::errc{} || pend != port.data() + port.size() || port_num == 0 || port_num > 65535) {
        throw std::runtime_error("ws_connect: invalid port '" + port + "'");
    }

    auto conn = std::make_shared<WsConn>();
    conn->is_tls = is_tls;
    struct WsInitGuard {
        std::shared_ptr<WsConn>& c;
        bool committed = false;
        ~WsInitGuard() {
            if (!committed && c) {
                if (c->ssl) { SSL_free(c->ssl); c->ssl = nullptr; }
                if (c->ctx) { SSL_CTX_free(c->ctx); c->ctx = nullptr; }
                if (c->fd >= 0) { platform::close_socket(c->fd); c->fd = -1; }
            }
        }
    } init_guard{conn};

    conn->fd = platform::tcp_connect(host, port, timeout_ms);

    if (is_tls) {
        conn->ctx = SSL_CTX_new(TLS_client_method());
        if (!conn->ctx) throw std::runtime_error("ws_connect: SSL_CTX_new failed");
        SSL_CTX_set_min_proto_version(conn->ctx, TLS1_2_VERSION);
        SSL_CTX_set_verify(conn->ctx, SSL_VERIFY_PEER, nullptr);
        if (!ca_file.empty()) {
            if (SSL_CTX_load_verify_locations(conn->ctx, ca_file.c_str(), nullptr) != 1) {
                throw std::runtime_error("ws_connect: failed to load CA file '" + ca_file + "'");
            }
        } else {
            SSL_CTX_set_default_verify_paths(conn->ctx);
        }
        conn->ssl = SSL_new(conn->ctx);
        if (!conn->ssl) throw std::runtime_error("ws_connect: SSL_new failed");
        X509_VERIFY_PARAM* param = SSL_get0_param(conn->ssl);
        X509_VERIFY_PARAM_set_hostflags(param, X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS);
        const bool is_ip = (host.find(':') != std::string::npos) || ws_looks_like_ipv4(host);
        if (is_ip) {
            if (X509_VERIFY_PARAM_set1_ip_asc(param, host.c_str()) != 1) {
                throw std::runtime_error("ws_connect: invalid IP literal '" + host + "'");
            }
        } else {
            X509_VERIFY_PARAM_set1_host(param, host.c_str(), host.size());
            SSL_set_tlsext_host_name(conn->ssl, host.c_str());
        }
        SSL_set_fd(conn->ssl, conn->fd);
        if (SSL_connect(conn->ssl) != 1 || SSL_get_verify_result(conn->ssl) != X509_V_OK) {
            throw std::runtime_error("ws_connect: TLS handshake/verification failed for '" + host + "'");
        }
    }

    uint8_t nonce[16];
    RAND_bytes(nonce, 16);
    std::string ws_key = base64_encode_bytes(nonce, 16);

    std::ostringstream req;
    req << "GET " << path << " HTTP/1.1\r\n"
        << "Host: " << hostport << "\r\n"
        << "Upgrade: websocket\r\n"
        << "Connection: Upgrade\r\n"
        << "Sec-WebSocket-Key: " << ws_key << "\r\n"
        << "Sec-WebSocket-Version: 13\r\n\r\n";
    std::string req_s = req.str();
    ws_raw_write(*conn, reinterpret_cast<const uint8_t*>(req_s.data()), req_s.size());

    std::string hdr_buf;
    char ch = 0;
    while (hdr_buf.find("\r\n\r\n") == std::string::npos) {
        ws_raw_read_exact(*conn, reinterpret_cast<uint8_t*>(&ch), 1);
        hdr_buf.push_back(ch);
        if (hdr_buf.size() > 8192) throw std::runtime_error("ws_connect: HTTP upgrade header too large");
    }
    const size_t first_crlf = hdr_buf.find("\r\n");
    const std::string status_line = (first_crlf == std::string::npos) ? hdr_buf : hdr_buf.substr(0, first_crlf);
    if (status_line.rfind("HTTP/1.1 101", 0) != 0 ||
        (status_line.size() > 12 && status_line[12] != ' ')) {
        throw std::runtime_error("ws_connect: server rejected WebSocket upgrade (" + status_line + ")");
    }
    // Verify RFC 6455 Sec-WebSocket-Accept header.
    const std::string accept_input = ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    uint8_t digest[SHA_DIGEST_LENGTH];
    SHA1(reinterpret_cast<const uint8_t*>(accept_input.data()), accept_input.size(), digest);
    const std::string expected_accept = base64_encode_bytes(digest, SHA_DIGEST_LENGTH);
    bool accept_ok = false;
    std::istringstream hss(hdr_buf.substr(first_crlf + 2));
    std::string hline;
    while (std::getline(hss, hline)) {
        size_t colon = hline.find(':');
        if (colon == std::string::npos) continue;
        if (ws_to_lower(ws_trim(hline.substr(0, colon))) == "sec-websocket-accept") {
            accept_ok = (ws_trim(hline.substr(colon + 1)) == expected_accept);
            break;
        }
    }
    if (!accept_ok) {
        throw std::runtime_error("ws_connect: missing or invalid Sec-WebSocket-Accept header");
    }
    conn->open = true;
    init_guard.committed = true;
    std::lock_guard<std::mutex> lk(g_ws_mu);
    int64_t id = g_next_ws_id++;
    g_ws_conns[id] = conn;
    return id;
}

void ws_send_text(int64_t handle, const std::string& msg) {
    std::shared_ptr<WsConn> c;
    {
        std::lock_guard<std::mutex> lk(g_ws_mu);
        auto it = g_ws_conns.find(handle);
        if (it == g_ws_conns.end() || !it->second->open) throw std::runtime_error("ws_send: invalid handle");
        c = it->second;
    }
    std::vector<uint8_t> frame;
    frame.push_back(0x81); // FIN + text frame
    size_t len = msg.size();
    if (len < 126) {
        frame.push_back(static_cast<uint8_t>(0x80 | len));
    } else if (len <= 65535) {
        frame.push_back(0x80 | 126);
        frame.push_back(static_cast<uint8_t>((len >> 8) & 0xFF));
        frame.push_back(static_cast<uint8_t>(len & 0xFF));
    } else {
        frame.push_back(0x80 | 127);
        for (int i = 7; i >= 0; --i) frame.push_back(static_cast<uint8_t>((len >> (i * 8)) & 0xFF));
    }
    uint8_t mask[4];
    RAND_bytes(mask, 4);
    frame.insert(frame.end(), mask, mask + 4);
    for (size_t i = 0; i < len; ++i) {
        frame.push_back(static_cast<uint8_t>(msg[i]) ^ mask[i % 4]);
    }
    ws_raw_write(*c, frame.data(), frame.size());
}

std::string ws_recv_text(int64_t handle) {
    std::shared_ptr<WsConn> c;
    {
        std::lock_guard<std::mutex> lk(g_ws_mu);
        auto it = g_ws_conns.find(handle);
        if (it == g_ws_conns.end() || !it->second->open) throw std::runtime_error("ws_recv: invalid handle");
        c = it->second;
    }
    uint8_t hdr[2];
    ws_raw_read_exact(*c, hdr, 2);
    bool masked = (hdr[1] & 0x80) != 0;
    uint64_t len = hdr[1] & 0x7F;
    if (len == 126) {
        uint8_t ext[2];
        ws_raw_read_exact(*c, ext, 2);
        len = (static_cast<uint64_t>(ext[0]) << 8) | ext[1];
    } else if (len == 127) {
        uint8_t ext[8];
        ws_raw_read_exact(*c, ext, 8);
        len = 0;
        for (int i = 0; i < 8; ++i) len = (len << 8) | ext[i];
        if ((len & (1ULL << 63)) != 0) {
            throw std::runtime_error("ws_recv: invalid WebSocket 64-bit payload length (MSB set)");
        }
    }
    constexpr uint64_t kMaxWsFrameBytes = 16ULL * 1024 * 1024; // 16 MiB cap
    if (len > kMaxWsFrameBytes) {
        throw std::runtime_error("ws_recv: frame payload exceeds maximum allowed size (16 MiB)");
    }
    uint8_t mask[4] = {0, 0, 0, 0};
    if (masked) ws_raw_read_exact(*c, mask, 4);
    std::string payload(static_cast<size_t>(len), '\0');
    if (len > 0) ws_raw_read_exact(*c, reinterpret_cast<uint8_t*>(payload.data()), static_cast<size_t>(len));
    if (masked) {
        for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<char>(static_cast<uint8_t>(payload[i]) ^ mask[i % 4]);
    }
    return payload;
}

void ws_close(int64_t handle) {
    std::lock_guard<std::mutex> lk(g_ws_mu);
    auto it = g_ws_conns.find(handle);
    if (it == g_ws_conns.end()) return;
    auto c = it->second;
    if (c->ssl) { SSL_shutdown(c->ssl); SSL_free(c->ssl); }
    if (c->ctx) SSL_CTX_free(c->ctx);
    if (c->fd >= 0) platform::close_socket(c->fd);
    c->open = false;
    g_ws_conns.erase(it);
}

// ==================== Phase N: Concurrency Primitives ====================

namespace {
struct ChannelObj {
    std::mutex mu;
    std::condition_variable cv_not_empty;
    std::condition_variable cv_not_full;
    std::queue<Value> q;
    size_t capacity = 0;
    bool closed = false;
};

struct MutexObj {
    std::mutex mu;
    std::condition_variable cv;
    bool locked = false;
    std::thread::id owner{};
};

std::mutex g_conc_mu;
std::unordered_map<int64_t, std::shared_ptr<ChannelObj>> g_channels;
std::unordered_map<int64_t, std::shared_ptr<MutexObj>> g_mutexes;
std::unordered_map<int64_t, std::shared_ptr<std::atomic<int64_t>>> g_atomics;
std::unordered_map<int64_t, std::shared_future<Value>> g_futures;

// v4.0.0 used ONE counter for all four kinds, so chan_create()=1 and
// atomic_create()=2 meant that atomic_add(1, ..) looked the handle up in the
// channel map. Handles now come from per-kind ranges so a stale or
// wrong-kind handle always fails loudly instead of aliasing another object.
constexpr int64_t kChanBase = 0x100000000LL;
constexpr int64_t kMutexBase = 0x200000000LL;
constexpr int64_t kAtomicBase = 0x300000000LL;
constexpr int64_t kFutureBase = 0x400000000LL;

int64_t g_next_chan_id = kChanBase;
int64_t g_next_mutex_id = kMutexBase;
int64_t g_next_atomic_id = kAtomicBase;
int64_t g_next_future_id = kFutureBase;
} // namespace

int64_t chan_create(size_t capacity) {
    auto ch = std::make_shared<ChannelObj>();
    ch->capacity = capacity;
    std::lock_guard<std::mutex> lk(g_conc_mu);
    int64_t id = g_next_chan_id++;
    g_channels[id] = ch;
    return id;
}

void chan_send(int64_t handle, const Value& val) {
    std::shared_ptr<ChannelObj> ch;
    {
        std::lock_guard<std::mutex> lk(g_conc_mu);
        auto it = g_channels.find(handle);
        if (it == g_channels.end()) throw std::runtime_error("chan_send: invalid channel");
        ch = it->second;
    }
    std::unique_lock<std::mutex> lk(ch->mu);
    if (ch->capacity > 0) {
        ch->cv_not_full.wait(lk, [&]() { return ch->closed || ch->q.size() < ch->capacity; });
    }
    if (ch->closed) throw std::runtime_error("chan_send on closed channel");
    ch->q.push(val);
    ch->cv_not_empty.notify_one();
}

Value chan_recv(int64_t handle) {
    std::shared_ptr<ChannelObj> ch;
    {
        std::lock_guard<std::mutex> lk(g_conc_mu);
        auto it = g_channels.find(handle);
        if (it == g_channels.end()) throw std::runtime_error("chan_recv: invalid channel");
        ch = it->second;
    }
    std::unique_lock<std::mutex> lk(ch->mu);
    ch->cv_not_empty.wait(lk, [&]() { return ch->closed || !ch->q.empty(); });
    if (ch->q.empty()) return Value{};
    Value v = std::move(ch->q.front());
    ch->q.pop();
    ch->cv_not_full.notify_one();
    return v;
}

void chan_close(int64_t handle) {
    std::shared_ptr<ChannelObj> ch;
    {
        std::lock_guard<std::mutex> lk(g_conc_mu);
        auto it = g_channels.find(handle);
        if (it == g_channels.end()) return;
        ch = it->second;
    }
    std::lock_guard<std::mutex> lk(ch->mu);
    ch->closed = true;
    ch->cv_not_empty.notify_all();
    ch->cv_not_full.notify_all();
}

int64_t mutex_create() {
    std::lock_guard<std::mutex> lk(g_conc_mu);
    int64_t id = g_next_mutex_id++;
    g_mutexes[id] = std::make_shared<MutexObj>();
    return id;
}

void mutex_lock(int64_t handle) {
    std::shared_ptr<MutexObj> m;
    {
        std::lock_guard<std::mutex> lk(g_conc_mu);
        auto it = g_mutexes.find(handle);
        if (it == g_mutexes.end()) throw std::runtime_error("mutex_lock: invalid handle");
        m = it->second;
    }
    const auto self = std::this_thread::get_id();
    std::unique_lock<std::mutex> lk(m->mu);
    if (m->locked && m->owner == self) {
        throw std::runtime_error("mutex_lock: mutex is already locked by current thread");
    }
    m->cv.wait(lk, [&]() { return !m->locked; });
    m->locked = true;
    m->owner = self;
}

void mutex_unlock(int64_t handle) {
    std::shared_ptr<MutexObj> m;
    {
        std::lock_guard<std::mutex> lk(g_conc_mu);
        auto it = g_mutexes.find(handle);
        if (it == g_mutexes.end()) throw std::runtime_error("mutex_unlock: invalid handle");
        m = it->second;
    }
    std::lock_guard<std::mutex> lk(m->mu);
    if (!m->locked || m->owner != std::this_thread::get_id()) {
        throw std::runtime_error("mutex_unlock: mutex is not locked by current thread");
    }
    m->locked = false;
    m->owner = {};
    m->cv.notify_one();
}

int64_t atomic_create(int64_t initial) {
    std::lock_guard<std::mutex> lk(g_conc_mu);
    int64_t id = g_next_atomic_id++;
    g_atomics[id] = std::make_shared<std::atomic<int64_t>>(initial);
    return id;
}

int64_t atomic_load(int64_t handle) {
    std::lock_guard<std::mutex> lk(g_conc_mu);
    auto it = g_atomics.find(handle);
    if (it == g_atomics.end()) throw std::runtime_error("atomic_load: invalid handle");
    return it->second->load();
}

int64_t atomic_add(int64_t handle, int64_t delta) {
    std::lock_guard<std::mutex> lk(g_conc_mu);
    auto it = g_atomics.find(handle);
    if (it == g_atomics.end()) throw std::runtime_error("atomic_add: invalid handle");
    return it->second->fetch_add(delta) + delta;
}

bool atomic_cas(int64_t handle, int64_t expected, int64_t desired) {
    std::lock_guard<std::mutex> lk(g_conc_mu);
    auto it = g_atomics.find(handle);
    if (it == g_atomics.end()) throw std::runtime_error("atomic_cas: invalid handle");
    return it->second->compare_exchange_strong(expected, desired);
}

int64_t future_spawn(std::function<Value()> fn) {
    // Hold a GcPauseGuard from before launch until the worker's return value is
    // published into the shared state so gc_collect() cannot race on captured or
    // returned Value refcounts. Move `pause` into a local so it is released when
    // the worker finishes rather than staying pinned inside `g_futures`.
    auto pause = std::make_shared<GcPauseGuard>();
    std::shared_future<Value> fut = std::async(
        std::launch::async,
        [fn = std::move(fn), pause = std::move(pause)]() mutable -> Value {
            struct ReleaseGuard {
                std::function<Value()>& f;
                std::shared_ptr<GcPauseGuard>& g;
                ~ReleaseGuard() {
                    f = nullptr;
                    g.reset();
                }
            } release{fn, pause};
            return fn();
        }).share();
    std::lock_guard<std::mutex> lk(g_conc_mu);
    int64_t id = g_next_future_id++;
    g_futures[id] = std::move(fut);
    return id;
}

Value future_await(int64_t handle) {
    std::shared_future<Value> fut;
    {
        std::lock_guard<std::mutex> lk(g_conc_mu);
        auto it = g_futures.find(handle);
        if (it == g_futures.end()) throw std::runtime_error("future_await: invalid handle");
        fut = it->second;
    }
    return fut.get();
}

} // namespace rex

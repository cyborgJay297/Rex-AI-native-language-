#include "pkg/pkg_manager.hpp"
#include "runtime/json.hpp"
#include "runtime/net.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace rex {

namespace {
std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::string unquote(const std::string& s) {
    std::string t = trim(s);
    if (t.size() >= 2 && t.front() == '"' && t.back() == '"') {
        return t.substr(1, t.size() - 2);
    }
    return t;
}

std::string quote_toml(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\\' || c == '"' || c == '\n' || c == '\r' || c == '\t') {
            if (c == '\\') out += "\\\\";
            else if (c == '"') out += "\\\"";
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else out += "\\t";
        } else {
            out.push_back(c);
        }
    }
    return out;
}

bool is_safe_pkg_name(const std::string& name) {
    if (name.empty()) return false;
    for (char c : name) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '-') return false;
    }
    return true;
}
} // namespace

SemVer SemVer::parse(const std::string& s) {
    std::string clean = trim(s);
    if (!clean.empty() && clean[0] == 'v') clean = clean.substr(1);
    std::istringstream iss(clean);
    std::string part;
    std::vector<int> nums;
    while (std::getline(iss, part, '.')) {
        if (part.empty()) throw std::runtime_error("Invalid SemVer: " + s);
        if (part.find_first_not_of("0123456789") != std::string::npos) {
            throw std::runtime_error("Invalid SemVer: " + s);
        }
        long long value = std::stoll(part);
        if (value < 0 || value > std::numeric_limits<int>::max()) {
            throw std::runtime_error("Invalid SemVer: " + s);
        }
        nums.push_back(static_cast<int>(value));
    }
    if (nums.size() != 3) throw std::runtime_error("SemVer must have 3 components (major.minor.patch): " + s);
    return SemVer{nums[0], nums[1], nums[2]};
}

std::string SemVer::to_string() const {
    return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
}

int SemVer::compare(const SemVer& o) const {
    if (major != o.major) return major < o.major ? -1 : 1;
    if (minor != o.minor) return minor < o.minor ? -1 : 1;
    if (patch != o.patch) return patch < o.patch ? -1 : 1;
    return 0;
}

bool semver_satisfies(const SemVer& v, const std::string& raw_constraint) {
    std::string c = trim(raw_constraint);
    if (c.empty() || c == "*") return true;
    if (c[0] == '^') {
        SemVer base = SemVer::parse(c.substr(1));
        if (v < base) return false;
        if (base.major > 0) return v.major == base.major;
        if (base.minor > 0) return v.major == 0 && v.minor == base.minor;
        return v.major == 0 && v.minor == 0 && v.patch == base.patch;
    }
    if (c[0] == '~') {
        SemVer base = SemVer::parse(c.substr(1));
        return v >= base && v.major == base.major && v.minor == base.minor;
    }
    if (c.rfind(">=", 0) == 0) return v >= SemVer::parse(c.substr(2));
    if (c.rfind("<=", 0) == 0) return v <= SemVer::parse(c.substr(2));
    if (c.rfind(">", 0) == 0) return v > SemVer::parse(c.substr(1));
    if (c.rfind("<", 0) == 0) return v < SemVer::parse(c.substr(1));
    if (c.rfind("=", 0) == 0) return v == SemVer::parse(c.substr(1));
    return v == SemVer::parse(c);
}

PackageManager::PackageManager(std::string project_dir, std::string registry_dir)
    : project_dir_(std::move(project_dir)), registry_dir_(std::move(registry_dir)) {
    if (registry_dir_.empty()) {
        if (const char* env_reg = std::getenv("REX_REGISTRY")) {
            registry_dir_ = env_reg;
        }
    }
    cache_dir_ = (fs::path(project_dir_) / ".rex_cache").string();
    install_dir_ = (fs::path(project_dir_) / ".rex_pkgs").string();
}

std::string PackageManager::toml_path() const {
    return (fs::path(project_dir_) / "rex.toml").string();
}

std::string PackageManager::lock_path() const {
    return (fs::path(project_dir_) / "rex.lock").string();
}

PackageManager::Manifest PackageManager::read_manifest() const {
    std::ifstream in(toml_path());
    if (!in) throw std::runtime_error("rex.toml not found in '" + project_dir_ + "' (run 'rex init' first)");
    Manifest m;
    std::string section;
    std::string line;
    while (std::getline(in, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        line = trim(line);
        if (line.empty()) continue;
        if (line.front() == '[' && line.back() == ']') {
            section = trim(line.substr(1, line.size() - 2));
            continue;
        }
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = trim(line.substr(0, eq));
        std::string v = unquote(line.substr(eq + 1));
        if (section == "package" || section.empty()) {
            if (k == "name") m.name = v;
            else if (k == "version") m.version = v;
            else if (k == "registry") m.registry = v;
        } else if (section == "dependencies") {
            m.deps[k] = v;
        }
    }
    return m;
}

void PackageManager::write_manifest(const Manifest& m) const {
    std::ofstream out(toml_path(), std::ios::trunc);
    if (!out) throw std::runtime_error("Failed to write rex.toml");
    out << "[package]\n";
    out << "name = \"" << quote_toml(m.name) << "\"\n";
    out << "version = \"" << quote_toml(m.version) << "\"\n";
    if (!m.registry.empty()) out << "registry = \"" << quote_toml(m.registry) << "\"\n";
    out << "\n[dependencies]\n";
    for (const auto& [k, v] : m.deps) {
        out << quote_toml(k) << " = \"" << quote_toml(v) << "\"\n";
    }
}

std::vector<LockEntry> PackageManager::read_lock() const {
    std::ifstream in(lock_path());
    if (!in) return {};
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (trim(content).empty()) return {};
    JsonValue j = JsonValue::parse(content);
    std::vector<LockEntry> entries;
    if (j.is_object()) {
        const auto& obj = std::get<JsonObject>(j.data);
        auto it = obj.find("packages");
        if (it != obj.end() && it->second.is_array()) {
            for (const auto& item : std::get<JsonArray>(it->second.data)) {
                if (!item.is_object()) continue;
                const auto& po = std::get<JsonObject>(item.data);
                LockEntry e;
                if (po.count("name") && po.at("name").is_string()) e.name = std::get<std::string>(po.at("name").data);
                if (po.count("version") && po.at("version").is_string()) e.version = std::get<std::string>(po.at("version").data);
                if (po.count("sha256") && po.at("sha256").is_string()) e.sha256 = std::get<std::string>(po.at("sha256").data);
                if (po.count("source") && po.at("source").is_string()) e.source = std::get<std::string>(po.at("source").data);
                if (po.count("dependencies") && po.at("dependencies").is_array()) {
                    for (const auto& d : std::get<JsonArray>(po.at("dependencies").data)) {
                        if (d.is_string()) e.dependencies.push_back(std::get<std::string>(d.data));
                    }
                }
                entries.push_back(std::move(e));
            }
        }
    }
    return entries;
}

void PackageManager::write_lock(const std::vector<LockEntry>& entries) const {
    JsonArray arr;
    for (const auto& e : entries) {
        JsonObject po;
        po["name"] = JsonValue(e.name);
        po["version"] = JsonValue(e.version);
        po["sha256"] = JsonValue(e.sha256);
        po["source"] = JsonValue(e.source);
        JsonArray deps;
        for (const auto& d : e.dependencies) deps.push_back(JsonValue(d));
        po["dependencies"] = JsonValue(std::move(deps));
        JsonValue entry_val; entry_val.data = std::move(po); arr.push_back(entry_val);
    }
    JsonObject root;
    root["lock_version"] = JsonValue(int64_t{1});
    root["packages"] = JsonValue(std::move(arr));
    std::ofstream out(lock_path(), std::ios::trunc);
    if (!out) throw std::runtime_error("Failed to write rex.lock");
    out << JsonValue(std::move(root)).stringify(2) << "\n";
}

std::map<std::string, std::vector<RegistryPackageVersion>> PackageManager::load_registry() const {
    std::string reg_src = registry_dir_;
    if (reg_src.empty() && fs::exists(toml_path())) {
        reg_src = read_manifest().registry;
    }
    if (reg_src.empty()) {
        throw std::runtime_error(
            "No REX package registry configured. Set REX_REGISTRY=/path/to/registry or 'registry = \"...\"' in rex.toml"
        );
    }

    std::string index_text;
    if (reg_src.rfind("http://", 0) == 0 || reg_src.rfind("https://", 0) == 0) {
        HttpRequest req;
        req.method = "GET";
        req.url = reg_src + (reg_src.back() == '/' ? "index.json" : "/index.json");
        HttpResponse resp = http_request(req);
        if (resp.status < 200 || resp.status >= 300) {
            throw std::runtime_error("Failed to fetch registry index (HTTP " + std::to_string(resp.status) + ")");
        }
        index_text = resp.body;
    } else {
        fs::path idx_path = fs::path(reg_src) / "index.json";
        std::ifstream in(idx_path);
        if (!in) throw std::runtime_error("Registry index.json not found at: " + idx_path.string());
        index_text.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }

    JsonValue j = JsonValue::parse(index_text);
    if (!j.is_object()) throw std::runtime_error("Invalid registry index.json format");
    std::map<std::string, std::vector<RegistryPackageVersion>> reg;
    const auto& root = std::get<JsonObject>(j.data);
    if (!root.count("packages") || !root.at("packages").is_object()) return reg;

    for (const auto& [pkg_name, vers_val] : std::get<JsonObject>(root.at("packages").data)) {
        if (!vers_val.is_array()) continue;
        std::vector<RegistryPackageVersion> vers;
        for (const auto& v_obj : std::get<JsonArray>(vers_val.data)) {
            if (!v_obj.is_object()) continue;
            const auto& vo = std::get<JsonObject>(v_obj.data);
            RegistryPackageVersion rpv;
            if (vo.count("version") && vo.at("version").is_string()) rpv.version = std::get<std::string>(vo.at("version").data);
            if (vo.count("sha256") && vo.at("sha256").is_string()) rpv.sha256 = std::get<std::string>(vo.at("sha256").data);
            if (vo.count("source") && vo.at("source").is_string()) {
                std::string sp = std::get<std::string>(vo.at("source").data);
                if (sp.rfind("http://", 0) != 0 && sp.rfind("https://", 0) != 0) {
                    if (reg_src.rfind("http://", 0) == 0 || reg_src.rfind("https://", 0) == 0) {
                        std::string base = reg_src;
                        if (!base.empty() && base.back() != '/') base = base.substr(0, base.rfind('/') + 1);
                        sp = (!sp.empty() && sp[0] == '/') ? reg_src.substr(0, reg_src.find('/', reg_src.find("://") + 3)) + sp
                                          : base + sp;
                    } else if (fs::path(sp).is_relative()) {
                        sp = (fs::path(reg_src) / sp).string();
                    }
                }
                rpv.source_path = sp;
            }
            if (vo.count("description") && vo.at("description").is_string()) {
                rpv.description = std::get<std::string>(vo.at("description").data);
            }
            if (vo.count("dependencies") && vo.at("dependencies").is_object()) {
                for (const auto& [dk, dv] : std::get<JsonObject>(vo.at("dependencies").data)) {
                    if (dv.is_string()) {
                        rpv.dependencies.push_back(PackageDep{dk, std::get<std::string>(dv.data)});
                    }
                }
            }
            vers.push_back(std::move(rpv));
        }
        std::sort(vers.begin(), vers.end(), [](const auto& a, const auto& b) {
            return SemVer::parse(a.version) > SemVer::parse(b.version);
        });
        reg[pkg_name] = std::move(vers);
    }
    return reg;
}

std::vector<LockEntry> PackageManager::resolve_dependencies(
    const Manifest& m,
    const std::map<std::string, std::vector<RegistryPackageVersion>>& reg) const {
    std::map<std::string, std::vector<std::string>> required_constraints;
    std::vector<std::string> queue;
    for (const auto& [name, con] : m.deps) {
        required_constraints[name].push_back(con);
        queue.push_back(name);
    }

    std::map<std::string, RegistryPackageVersion> selected;
    std::set<std::string> visited;

    while (!queue.empty()) {
        std::string pkg = queue.back();
        queue.pop_back();

        auto reg_it = reg.find(pkg);
        if (reg_it == reg.end() || reg_it->second.empty()) {
            throw std::runtime_error("Package '" + pkg + "' not found in registry");
        }

        const auto& constraints = required_constraints[pkg];
        const RegistryPackageVersion* chosen = nullptr;
        for (const auto& cand : reg_it->second) {
            SemVer sv = SemVer::parse(cand.version);
            bool ok = true;
            for (const auto& c : constraints) {
                if (!semver_satisfies(sv, c)) { ok = false; break; }
            }
            if (ok) { chosen = &cand; break; }
        }

        if (!chosen) {
            std::ostringstream oss;
            oss << "Dependency conflict for package '" << pkg << "': no version satisfies constraints [";
            for (size_t i = 0; i < constraints.size(); ++i) {
                if (i > 0) oss << ", ";
                oss << constraints[i];
            }
            oss << "]";
            throw std::runtime_error(oss.str());
        }

        auto sel_it = selected.find(pkg);
        if (sel_it != selected.end() && sel_it->second.version == chosen->version && visited.count(pkg)) {
            continue;
        }
        selected[pkg] = *chosen;
        visited.insert(pkg);

        for (const auto& dep : chosen->dependencies) {
            required_constraints[dep.name].push_back(dep.constraint);
            queue.push_back(dep.name);
        }
    }

    std::vector<LockEntry> lock;
    for (const auto& [name, ver] : selected) {
        LockEntry e;
        e.name = name;
        e.version = ver.version;
        e.sha256 = ver.sha256;
        e.source = ver.source_path;
        for (const auto& d : ver.dependencies) e.dependencies.push_back(d.name);
        lock.push_back(std::move(e));
    }
    return lock;
}

void PackageManager::install_entry(const LockEntry& entry, const RegistryPackageVersion& ver) const {
    if (!is_safe_pkg_name(entry.name)) {
        throw std::runtime_error("Unsafe package name rejected: " + entry.name);
    }
    fs::create_directories(cache_dir_);
    fs::create_directories(install_dir_);

    std::string cached_file = (fs::path(cache_dir_) / (entry.name + "-" + entry.version + ".rex")).string();
    std::string src = ver.source_path.empty() ? entry.source : ver.source_path;

    if (!fs::exists(cached_file)) {
        if (src.rfind("http://", 0) == 0 || src.rfind("https://", 0) == 0) {
            DownloadOptions opts;
            opts.expected_sha256 = entry.sha256;
            DownloadResult dr = download_file(src, cached_file, opts);
            if (!dr.ok) throw std::runtime_error("Failed downloading package '" + entry.name + "': " + dr.error);
        } else {
            if (!fs::exists(src)) throw std::runtime_error("Package source not found: " + src);
            fs::copy_file(src, cached_file, fs::copy_options::overwrite_existing);
        }
    }

    if (!entry.sha256.empty()) {
        std::string actual = sha256_file(cached_file);
        if (actual != entry.sha256) {
            fs::remove(cached_file);
            throw std::runtime_error("SHA-256 verification failed for package '" + entry.name +
                                     "': expected " + entry.sha256 + ", got " + actual);
        }
    }

    fs::path pkg_dir = fs::path(install_dir_) / entry.name;
    fs::create_directories(pkg_dir);
    fs::copy_file(cached_file, pkg_dir / "lib.rex", fs::copy_options::overwrite_existing);
}

int PackageManager::cmd_init(const std::string& name) {
    fs::create_directories(project_dir_);
    fs::create_directories(fs::path(project_dir_) / "src");
    Manifest m;
    m.name = name.empty() ? fs::path(fs::absolute(project_dir_)).filename().string() : name;
    if (!registry_dir_.empty()) m.registry = registry_dir_;
    write_manifest(m);
    fs::path main_rex = fs::path(project_dir_) / "src" / "main.rex";
    if (!fs::exists(main_rex)) {
        std::ofstream out(main_rex);
        out << "-- " << m.name << " entry point\nprint(\"Hello from " << m.name << "!\")\n";
    }
    std::cout << "Initialized REX package '" << m.name << "' in " << project_dir_ << "\n";
    return 0;
}

int PackageManager::cmd_add(const std::string& pkg, const std::string& constraint) {
    if (!is_safe_pkg_name(pkg)) throw std::runtime_error("Invalid package name: " + pkg);
    Manifest m = read_manifest();
    auto reg = load_registry();
    if (!reg.count(pkg) || reg.at(pkg).empty()) {
        throw std::runtime_error("Package '" + pkg + "' not found in registry");
    }
    m.deps[pkg] = constraint.empty() ? ("^" + reg.at(pkg).front().version) : constraint;
    write_manifest(m);
    std::cout << "Added " << pkg << " (" << m.deps[pkg] << ") to rex.toml\n";
    return cmd_install();
}

int PackageManager::cmd_remove(const std::string& pkg) {
    Manifest m = read_manifest();
    if (m.deps.erase(pkg) == 0) {
        throw std::runtime_error("Package '" + pkg + "' is not in rex.toml dependencies");
    }
    write_manifest(m);
    fs::remove_all(fs::path(install_dir_) / pkg);
    std::cout << "Removed " << pkg << " from rex.toml\n";
    return cmd_install();
}

int PackageManager::cmd_install() {
    Manifest m = read_manifest();
    if (m.deps.empty()) {
        write_lock({});
        std::cout << "No dependencies to install.\n";
        return 0;
    }
    auto reg = load_registry();
    auto existing_lock = read_lock();

    std::vector<LockEntry> lock;
    // Use existing lock if all manifest deps are satisfied by it, else resolve fresh
    bool lock_valid = !existing_lock.empty();
    if (lock_valid) {
        std::map<std::string, LockEntry> by_name;
        for (const auto& e : existing_lock) by_name[e.name] = e;
        for (const auto& [name, con] : m.deps) {
            if (!by_name.count(name) || !semver_satisfies(SemVer::parse(by_name[name].version), con)) {
                lock_valid = false;
                break;
            }
        }
        if (lock_valid) lock = existing_lock;
    }

    if (!lock_valid) {
        lock = resolve_dependencies(m, reg);
        write_lock(lock);
    }

    for (const auto& entry : lock) {
        RegistryPackageVersion ver;
        ver.version = entry.version;
        ver.sha256 = entry.sha256;
        ver.source_path = entry.source;
        install_entry(entry, ver);
        std::cout << "Installed " << entry.name << " v" << entry.version << "\n";
    }
    return 0;
}

int PackageManager::cmd_update() {
    Manifest m = read_manifest();
    auto reg = load_registry();
    auto lock = resolve_dependencies(m, reg);
    write_lock(lock);
    for (const auto& entry : lock) {
        RegistryPackageVersion ver;
        ver.version = entry.version;
        ver.sha256 = entry.sha256;
        ver.source_path = entry.source;
        install_entry(entry, ver);
        std::cout << "Updated " << entry.name << " v" << entry.version << "\n";
    }
    return 0;
}

int PackageManager::cmd_list() {
    auto lock = read_lock();
    if (lock.empty()) {
        std::cout << "(no packages installed)\n";
        return 0;
    }
    for (const auto& e : lock) {
        std::cout << e.name << " " << e.version << " [" << e.sha256.substr(0, 12) << "...]\n";
    }
    return 0;
}

int PackageManager::cmd_search(const std::string& query) {
    auto reg = load_registry();
    int found = 0;
    for (const auto& [name, vers] : reg) {
        if (name.find(query) != std::string::npos ||
            (!vers.empty() && vers.front().description.find(query) != std::string::npos)) {
            std::cout << name << " (" << (vers.empty() ? "?" : vers.front().version) << ") - "
                      << (vers.empty() ? "" : vers.front().description) << "\n";
            ++found;
        }
    }
    if (found == 0) std::cout << "No packages matching '" << query << "'\n";
    return 0;
}

int PackageManager::cmd_info(const std::string& pkg) {
    auto reg = load_registry();
    auto it = reg.find(pkg);
    if (it == reg.end() || it->second.empty()) {
        throw std::runtime_error("Package '" + pkg + "' not found in registry");
    }
    const auto& latest = it->second.front();
    std::cout << "Name: " << pkg << "\n";
    std::cout << "Latest: " << latest.version << "\n";
    std::cout << "Description: " << latest.description << "\n";
    std::cout << "SHA-256: " << latest.sha256 << "\n";
    std::cout << "Versions: ";
    for (size_t i = 0; i < it->second.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << it->second[i].version;
    }
    std::cout << "\n";
    return 0;
}

} // namespace rex
